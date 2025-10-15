#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gera relatórios comparativos para os modelos treinados."""

from __future__ import annotations

import warnings
from pathlib import Path
import unicodedata
from typing import Dict, Iterable, List, Optional

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance

warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning,
    module=r"sklearn\\.utils\\.extmath",
)
warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning,
    message=r".*matmul",
)

# Configurações gerais
DATASET_PATH = Path("processed/dataset_com_features_diferenca.csv")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
PLOTS_DIR = RESULTS_DIR / "plots"
TABLES_DIR = RESULTS_DIR / "tables"
CONFUSION_DIR = RESULTS_DIR / "confusion_matrices"
TARGET_COL = "resultado"
POSSIVEIS_VAZADAS = [
    "gols_mandante",
    "gols_visitante",
    "placar",
    "resultado_real",
    "vencedor",
    "winner",
    "label",
    "target",
]
POSSIVEIS_DATAS = ["data", "Data", "match_date", "partida_data"]
RANDOM_STATE = 42
TEST_SIZE = 0.2
CLASS_LABELS = [0, 1, 2]
CLASS_NAMES = {
    0: "Empate",
    1: "Vitória Mandante",
    2: "Vitória Visitante",
}
RAW_DATASET_PATH = Path("processed/dataset_treinamento.csv")

# Definição dos modelos a serem avaliados
METRIC_COLUMNS = ["accuracy", "macro_f1", "weighted_f1", "macro_precision", "macro_recall"]

# Definição dos modelos a serem avaliados
MODELS_SPEC = [
    {
        "key": "logistic",
        "display": "Regressão Logística",
        "path": MODELS_DIR / "model_logistic.joblib",
        "type": "pipeline",
    },
    {
        "key": "linear",
        "display": "Regressão Linear (classe)",
        "path": MODELS_DIR / "model_linear.joblib",
        "type": "linear_regression_pipeline",
    },
    {
        "key": "knn",
        "display": "KNN",
        "path": MODELS_DIR / "model_knn.joblib",
        "type": "pipeline",
    },
    {
        "key": "bagging_boosting",
        "display": "Bagging/Boosting",
        "path": MODELS_DIR / "model_bagging_boosting.joblib",
        "type": "pipeline",
    },
    {
        "key": "rf_cv",
        "display": "Random Forest (GridSearch)",
        "path": MODELS_DIR / "model_rf_cv.joblib",
        "type": "pipeline",
    },
    {
        "key": "rf",
        "display": "Random Forest Simples",
        "path": MODELS_DIR / "model_rf.joblib",
        "type": "basic",
    },
    {
        "key": "xgboost",
        "display": "XGBoost",
        "path": MODELS_DIR / "model_xgb.joblib",
        "type": "basic",
    },
    {
        "key": "mlp",
        "display": "Rede Neural (MLP)",
        "path": MODELS_DIR / "model_rede_neural.joblib",
        "type": "mlp",
    },
    {
        "key": "mlp_cv",
        "display": "Rede Neural Otimizada",
        "path": MODELS_DIR / "model_rede_neural_otimizado.joblib",
        "type": "mlp",
    },
]


def _slugify_nome(modelo: str) -> str:
    normalizado = unicodedata.normalize('NFKD', modelo)
    ascii_str = normalizado.encode('ASCII', 'ignore').decode('ASCII')
    ascii_str = ascii_str.lower().replace(' ', '_')
    ascii_str = ''.join(ch for ch in ascii_str if ch.isalnum() or ch in ('_', '-'))
    return ascii_str or 'modelo'


def _annotar_barras(
    ax: plt.Axes,
    fmt: str = '{:.3f}',
    padding: int = 3,
    orientation: str = 'vertical',
) -> None:
    orientation = orientation.lower()
    for container in ax.containers:
        if orientation.startswith('h'):
            valores = [patch.get_width() for patch in container]
        else:
            valores = [patch.get_height() for patch in container]
        labels = [fmt.format(v) if np.isfinite(v) else '' for v in valores]
        ax.bar_label(container, labels=labels, padding=padding)


def diagnosticar_valores_invalidos(nome: str, df: pd.DataFrame) -> None:
    """Imprime colunas contendo NaN/Inf para facilitar o debug."""
    possui_problemas = False

    # NaN (inclui objetos)
    colunas_nan = df.columns[df.isna().any()]
    if len(colunas_nan) > 0:
        possui_problemas = True
        print(f"[DIAGNOSTICO] {nome}: colunas com NaN -> {list(colunas_nan)}")

    # Inf/-Inf apenas em colunas numericas
    colunas_numericas = df.select_dtypes(include=[np.number])
    if not colunas_numericas.empty:
        mascara = ~np.isfinite(colunas_numericas.to_numpy())
        if mascara.any():
            possui_problemas = True
            colunas_infinito = colunas_numericas.columns[mascara.any(axis=0)]
            print(f"[DIAGNOSTICO] {nome}: colunas com Inf/-Inf -> {list(colunas_infinito)}")

    if not possui_problemas:
        print(f"[DIAGNOSTICO] {nome}: sem NaN/Inf detectados.")


def extrair_features_de_data(df: pd.DataFrame, coluna: str) -> pd.DataFrame:
    if coluna not in df.columns:
        return df
    convertido = pd.to_datetime(df[coluna], errors="coerce")
    df = df.copy()
    df[f"{coluna}_month"] = convertido.dt.month
    df[f"{coluna}_dow"] = convertido.dt.dayofweek
    df[f"{coluna}_is_weekend"] = convertido.dt.dayofweek.isin([5, 6]).astype("Int64")
    return df.drop(columns=[coluna])


def clip_outliers_by_zscore(df: pd.DataFrame, limite: float = 8.0) -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) == 0:
        return df
    df_clipped = df.copy()
    medias = df_clipped[numeric_cols].mean()
    desvios = df_clipped[numeric_cols].std(ddof=0).replace(0, np.nan)
    z_scores = (df_clipped[numeric_cols] - medias) / desvios
    df_clipped[numeric_cols] = df_clipped[numeric_cols].where(
        z_scores.abs() <= limite,
        np.sign(z_scores) * limite,
    )
    return df_clipped


def preparar_features_gerais(df: pd.DataFrame) -> pd.DataFrame:
    dados = df.copy()
    dados = dados.drop(columns=POSSIVEIS_VAZADAS, errors="ignore")
    for coluna in POSSIVEIS_DATAS:
        if coluna in dados.columns:
            dados = extrair_features_de_data(dados, coluna)
    X = dados.drop(columns=[TARGET_COL], errors="ignore")
    X = X.replace([np.inf, -np.inf], np.nan)

    colunas_all_nan = [c for c in X.columns if X[c].notna().sum() == 0]
    if colunas_all_nan:
        X = X.drop(columns=colunas_all_nan)

    colunas_quase_vazias = [c for c in X.columns if X[c].notna().sum() < 5]
    if colunas_quase_vazias:
        X = X.drop(columns=colunas_quase_vazias)

    X = clip_outliers_by_zscore(X)
    return X


def preparar_features_basicas(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=["id_jogo", TARGET_COL], errors="ignore")


def gerar_divisao_treino_teste(tamanho: int, y: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    indices = np.arange(tamanho)
    estratificacao = y if y.nunique() <= 50 else None
    train_idx, test_idx = train_test_split(
        indices,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=estratificacao,
    )
    return train_idx, test_idx


def mapear_para_classes(predicoes: np.ndarray, classes_validas: Iterable[int]) -> np.ndarray:
    valores = np.asarray(predicoes).reshape(-1)
    classes = np.asarray(sorted(set(int(c) for c in classes_validas)))
    if classes.size == 0:
        raise ValueError("Lista de classes vazia para mapeamento.")
    if classes.size == 1:
        return np.full_like(valores, classes[0], dtype=int)
    diffs = np.abs(valores[:, None] - classes[None, :])
    indices = diffs.argmin(axis=1)
    return classes[indices]


def carregar_scaler(path: Path) -> Optional[object]:
    if not path.exists():
        warnings.warn("Padronizador não encontrado; redes neurais serão ignoradas.")
        return None
    return joblib.load(path)


def avaliar_modelo(
    info: Dict[str, object],
    modelos_cache: Dict[str, object],
    dados_teste: Dict[str, object],
    classes_validas: Iterable[int],
) -> Optional[Dict[str, object]]:
    caminho = info["path"]
    modelo = modelos_cache.get(info["key"])
    if modelo is None:
        if not Path(caminho).exists():
            print(f"[AVISO] Modelo '{info['display']}' não encontrado em {caminho}.")
            return None
        try:
            modelo = joblib.load(caminho)
            modelos_cache[info["key"]] = modelo
        except Exception as exc:  # pragma: no cover
            print(f"[ERRO] Falha ao carregar '{info['display']}': {exc}")
            return None

    X_test_general = dados_teste["X_test_general"]
    X_test_basic = dados_teste["X_test_basic"]
    y_test = dados_teste["y_test"]
    label_order = dados_teste["label_order"]
    scaler = dados_teste.get("scaler")

    try:
        if info["type"] == "pipeline":
            y_pred = modelo.predict(X_test_general)
        elif info["type"] == "linear_regression_pipeline":
            y_pred_continuo = modelo.predict(X_test_general)
            y_pred = mapear_para_classes(y_pred_continuo, classes_validas)
        elif info["type"] == "basic":
            y_pred = modelo.predict(X_test_basic)
        elif info["type"] == "mlp":
            if scaler is None:
                print(
                    f"[AVISO] Sem padronizador para '{info['display']}', pulando.")
                return None
            X_test_scaled = scaler.transform(X_test_basic)
            y_pred = modelo.predict(X_test_scaled)
        else:
            print(f"[AVISO] Tipo desconhecido para '{info['display']}', pulando.")
            return None
    except Exception as exc:  # pragma: no cover
        print(f"[ERRO] Falha ao gerar previsões de '{info['display']}': {exc}")
        return None

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    weighted_f1 = f1_score(y_test, y_pred, average="weighted")
    macro_precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
    macro_recall = recall_score(y_test, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=label_order)
    relatorio = classification_report(
        y_test,
        y_pred,
        labels=label_order,
        target_names=[CLASS_NAMES[l] for l in label_order],
        zero_division=0,
        output_dict=True,
    )

    return {
        "model_key": info["key"],
        "display_name": info["display"],
        "predictions": y_pred,
        "metrics": {
            "accuracy": acc,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "macro_precision": macro_precision,
            "macro_recall": macro_recall,
        },
        "confusion_matrix": cm,
        "classification_report": relatorio,
    }


def salvar_confusion_matrix(cm: np.ndarray, modelo: str, normalizado: bool = False) -> None:
    class_labels = [CLASS_NAMES[label] for label in CLASS_LABELS]
    if normalizado:
        with np.errstate(divide="ignore", invalid="ignore"):
            linha_soma = cm.sum(axis=1, keepdims=True)
            cm_normalizado = cm.astype(float) / np.where(linha_soma == 0, 1, linha_soma)
        matriz = cm_normalizado
        fmt = ".2f"
        sufixo = "_normalizada"
        titulo = f"Matriz de Confusão Normalizada - {modelo}"
    else:
        matriz = cm
        fmt = "d"
        sufixo = ""
        titulo = f"Matriz de Confusão - {modelo}"

    plt.figure(figsize=(7, 5))
    sns.heatmap(
        matriz,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_labels,
        yticklabels=class_labels,
        cbar=False,
    )
    plt.xlabel("Previsto")
    plt.ylabel("Real")
    plt.title(titulo)
    arquivo_base = _slugify_nome(modelo)
    arquivo = CONFUSION_DIR / f"{arquivo_base}_confusao{sufixo}.png"
    plt.tight_layout()
    plt.savefig(arquivo, dpi=200)
    plt.close()


def gerar_graficos_balanceamento(before_path: Path, after_path: Path) -> None:
    datasets = [
        ("Antes da Limpeza", before_path),
        ("Após Limpeza", after_path),
    ]
    registros: List[Dict[str, object]] = []
    classe_ordem = [CLASS_NAMES[label] for label in CLASS_LABELS]
    dataset_ordem: List[str] = []

    for nome, caminho in datasets:
        if not caminho.exists():
            print(f"[AVISO] Dataset '{caminho}' não encontrado; gráfico '{nome}' ignorado.")
            continue
        df = pd.read_csv(caminho)
        if TARGET_COL not in df.columns:
            print(f"[AVISO] Coluna alvo '{TARGET_COL}' ausente em {caminho}.")
            continue
        if nome not in dataset_ordem:
            dataset_ordem.append(nome)
        contagens = (
            df[TARGET_COL]
            .dropna()
            .astype(int)
            .value_counts()
            .reindex(CLASS_LABELS, fill_value=0)
        )
        total = contagens.sum()
        for classe_id, quantidade in contagens.items():
            registros.append({
                "dataset": nome,
                "classe_id": classe_id,
                "classe": CLASS_NAMES.get(classe_id, str(classe_id)),
                "quantidade": int(quantidade),
                "proporcao": (quantidade / total) if total else 0.0,
            })

    if not registros:
        print("[AVISO] Não foi possível gerar os gráficos de balanceamento.")
        return

    df_bal = pd.DataFrame(registros)
    df_bal.sort_values(["dataset", "classe_id"], inplace=True)
    df_bal.to_csv(TABLES_DIR / "balanceamento_classes.csv", index=False)

    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(8, 5))
    ax = sns.barplot(
        data=df_bal,
        x="classe",
        y="quantidade",
        hue="dataset",
        order=classe_ordem,
        hue_order=dataset_ordem or None,
    )
    plt.xlabel("Classe")
    plt.ylabel("Quantidade")
    plt.title("Distribuição de Classes - Antes vs Depois da Limpeza")
    _annotar_barras(ax, fmt="{:.0f}")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "balanceamento_classes_quantidade.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    ax = sns.barplot(
        data=df_bal,
        x="classe",
        y="proporcao",
        hue="dataset",
        order=classe_ordem,
        hue_order=dataset_ordem or None,
    )
    plt.xlabel("Classe")
    plt.ylabel("Proporção")
    plt.title("Proporção de Classes - Antes vs Depois da Limpeza")
    _annotar_barras(ax, fmt="{:.1%}")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "balanceamento_classes_proporcao.png", dpi=200)
    plt.close()


def gerar_importancias_mlp_cv(
    modelo: object,
    scaler: Optional[object],
    X: pd.DataFrame,
    y: pd.Series,
    top_n: int = 20,
) -> None:
    if scaler is None:
        print("[AVISO] Padronizador ausente; não foi possível calcular a importância de features da rede neural.")
        return
    if X.empty:
        print("[AVISO] Conjunto de features vazio para calcular importância da rede neural.")
        return
    try:
        X_scaled = scaler.transform(X)
    except Exception as exc:
        print(f"[ERRO] Falha ao aplicar o scaler nas features para importância: {exc}")
        return

    with warnings.catch_warnings(record=True) as captured_warnings:
        warnings.filterwarnings(
            "ignore",
            category=RuntimeWarning,
            module=r"sklearn\\.utils\\.extmath",
        )
        resultado = permutation_importance(
            modelo,
            X_scaled,
            y,
            n_repeats=20,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    if captured_warnings:
        print(
            f"[AVISO] {len(captured_warnings)} warnings de overflow ignorados durante permutation_importance."
        )

    feature_names = list(X.columns)
    df_importancias = pd.DataFrame({
        "feature": feature_names,
        "importance_mean": resultado.importances_mean,
        "importance_std": resultado.importances_std,
    })
    df_importancias["importance_abs"] = df_importancias["importance_mean"].abs()
    df_importancias.sort_values("importance_abs", ascending=False, inplace=True)
    df_importancias.to_csv(TABLES_DIR / "feature_importance_mlp_cv.csv", index=False)

    if df_importancias.empty:
        return

    top_n = min(top_n, len(df_importancias))
    destaque = df_importancias.head(top_n)
    altura = max(6, 0.4 * top_n)

    plt.figure(figsize=(10, altura))
    ax = sns.barplot(
        data=destaque,
        x="importance_mean",
        y="feature",
        orient="h",
        palette="viridis",
    )
    plt.xlabel("Importância (Permutation)")
    plt.ylabel("Feature")
    plt.title("Ranking de Importância - Rede Neural Otimizada")
    plt.axvline(0.0, color="#444444", linestyle="--", linewidth=1)
    _annotar_barras(ax, fmt="{:.4f}", padding=5, orientation="horizontal")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "feature_importance_mlp_cv.png", dpi=200)
    plt.close()


def salvar_metricas_tabela(df_metricas: pd.DataFrame) -> None:
    metric_cols = [col for col in METRIC_COLUMNS if col in df_metricas.columns]
    df_metricas = df_metricas.copy()
    df_metricas["display_name"] = df_metricas["display_name"].astype(str)
    cols_order = [col for col in (["model_key", "display_name"] + metric_cols) if col in df_metricas.columns]
    df_metricas.loc[:, cols_order].to_csv(TABLES_DIR / "metrics_summary.csv", index=False)

    if not metric_cols:
        return

    melted = df_metricas.melt(
        id_vars=["display_name"],
        value_vars=metric_cols,
        var_name="metric",
        value_name="value",
    )
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6))
    ax = sns.barplot(data=melted, x="display_name", y="value", hue="metric")
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Valor")
    plt.xlabel("Modelo")
    plt.title("Comparativo de Métricas por Modelo")
    plt.legend(title="Métrica", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "comparativo_metricas.png", dpi=200)
    plt.close()

    for metrica in metric_cols:
        plt.figure(figsize=(8, 4))
        ordem = df_metricas.sort_values(metrica, ascending=False)
        ax = sns.barplot(data=ordem, x="display_name", y=metrica, color="#1f77b4")
        plt.xticks(rotation=45, ha="right")
        plt.ylabel(metrica.replace("_", " ").title())
        plt.xlabel("Modelo")
        plt.title(f"Comparativo - {metrica.replace('_', ' ').title()}")
        _annotar_barras(ax)
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / f"comparativo_{metrica}.png", dpi=200)
        plt.close()


def salvar_relatorios_classificacao(relatorios: List[pd.DataFrame]) -> None:
    if not relatorios:
        return
    completo = pd.concat(relatorios, ignore_index=True)
    completo.to_csv(TABLES_DIR / "classification_report_detalhado.csv", index=False)

    por_classe = completo[completo["categoria"].isin(CLASS_NAMES.values())]
    por_classe.to_csv(TABLES_DIR / "classification_report_por_classe.csv", index=False)


def main() -> None:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset '{DATASET_PATH}' não encontrado. Execute os scripts de preparação primeiro."
        )

    for pasta in [RESULTS_DIR, PLOTS_DIR, TABLES_DIR, CONFUSION_DIR]:
        pasta.mkdir(parents=True, exist_ok=True)

    print("Carregando dataset de avaliação...")
    df = pd.read_csv(DATASET_PATH)
    if TARGET_COL not in df.columns:
        raise RuntimeError(f"Coluna alvo '{TARGET_COL}' não encontrada no dataset.")

    gerar_graficos_balanceamento(RAW_DATASET_PATH, DATASET_PATH)

    df = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)
    y = df[TARGET_COL].astype(int)
    classes_validas = sorted(y.unique())

    X_general = preparar_features_gerais(df)
    X_basic = preparar_features_basicas(df)

    if len(X_general) != len(df) or len(X_basic) != len(df):
        raise RuntimeError("As features preparadas não mantiveram o tamanho original do dataset.")

    diagnosticar_valores_invalidos("Features gerais (pre-split)", X_general)
    diagnosticar_valores_invalidos("Features basicas (pre-split)", X_basic)

    train_idx, test_idx = gerar_divisao_treino_teste(len(df), y)
    X_test_general = X_general.iloc[test_idx].copy()
    X_test_basic = X_basic.iloc[test_idx].copy()
    y_test = y.iloc[test_idx].copy()

    diagnosticar_valores_invalidos("Features gerais (teste)", X_test_general)
    diagnosticar_valores_invalidos("Features basicas (teste)", X_test_basic)

    scaler_path = MODELS_DIR / "padronizador_scaler.joblib"
    scaler = None
    try:
        scaler = carregar_scaler(scaler_path)
    except Exception as exc:  # pragma: no cover
        warnings.warn(f"Falha ao carregar padronizador: {exc}")
        scaler = None

    dados_teste = {
        "X_test_general": X_test_general,
        "X_test_basic": X_test_basic,
        "y_test": y_test,
        "label_order": CLASS_LABELS,
        "scaler": scaler,
    }

    modelos_cache: Dict[str, object] = {}
    avaliacoes = []
    relatorios_tabelados: List[pd.DataFrame] = []

    print("Avaliando modelos...")
    for info in MODELS_SPEC:
        resultado = avaliar_modelo(info, modelos_cache, dados_teste, classes_validas)
        if resultado is None:
            continue
        avaliacoes.append(resultado)

        cm = resultado["confusion_matrix"]
        salvar_confusion_matrix(cm, resultado["display_name"], normalizado=False)
        salvar_confusion_matrix(cm, resultado["display_name"], normalizado=True)

        relatorio_dict = resultado["classification_report"]
        relatorio_df = pd.DataFrame(relatorio_dict).T.reset_index().rename(
            columns={"index": "categoria"}
        )
        relatorio_df.insert(0, "modelo", resultado["display_name"])
        relatorios_tabelados.append(relatorio_df)

    if not avaliacoes:
        print("Nenhum modelo pôde ser avaliado.")
        return

    metricas_records = [
        {
            "model_key": r["model_key"],
            "display_name": r["display_name"],
            **r["metrics"],
        }
        for r in avaliacoes
    ]
    metricas_df = pd.DataFrame(metricas_records)
    metricas_df = metricas_df.sort_values("macro_f1", ascending=False).reset_index(drop=True)

    salvar_metricas_tabela(metricas_df)
    salvar_relatorios_classificacao(relatorios_tabelados)

    metricas_df.to_json(TABLES_DIR / "metrics_summary.json", orient="records", indent=2)

    top_n_features = min(20, len(X_test_basic.columns)) if not X_test_basic.empty else 0
    modelo_mlp_cv = modelos_cache.get("mlp_cv")
    if modelo_mlp_cv is None:
        info_mlp = next((info for info in MODELS_SPEC if info["key"] == "mlp_cv"), None)
        if info_mlp and Path(info_mlp["path"]).exists():
            try:
                modelo_mlp_cv = joblib.load(info_mlp["path"])
            except Exception as exc:  # pragma: no cover
                print(f"[ERRO] Falha ao recarregar modelo mlp_cv: {exc}")
                modelo_mlp_cv = None
    if modelo_mlp_cv is not None and top_n_features > 0:
        gerar_importancias_mlp_cv(modelo_mlp_cv, scaler, X_test_basic, y_test, top_n=top_n_features)
    else:
        if modelo_mlp_cv is None:
            print("[AVISO] Modelo mlp_cv indisponível; importância de features não gerada.")
        elif top_n_features == 0:
            print("[AVISO] Sem features disponíveis para calcular importância da rede neural.")

    print("Comparativos gerados com sucesso em 'results/'.")


if __name__ == "__main__":
    main()
