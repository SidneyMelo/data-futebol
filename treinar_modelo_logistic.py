#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Treinamento de Regressão Logística (multiclasse) para 'resultado' com validação
cruzada e busca de hiperparâmetros. Inclui baseline, limpeza forte de features,
e pipeline com alternância de escaladores para robustez.
"""

import os
import sys
import numpy as np
import pandas as pd

os.makedirs('processed', exist_ok=True)
os.makedirs('models', exist_ok=True)

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.dummy import DummyClassifier
import joblib

# =========================
# Configs
# =========================
DATASET_CANDIDATOS = [
    "dataset_com_features_diferenca.csv",
]
ALVO = "resultado"
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_JOBS = -1
CV_SPLITS = 5

# potenciais vazamentos de rótulo
POSSIVEIS_VAZADAS = [
    "gols_mandante", "gols_visitante", "placar", "resultado_real",
    "vencedor", "winner", "label", "target"
]

# =========================
# Utils
# =========================

def achar_dataset():
    for nome in DATASET_CANDIDATOS:
        caminho = os.path.join('processed', nome)
        if os.path.exists(caminho):
            return caminho
    return None


def diagnostico(X: pd.DataFrame, titulo="Diagnóstico"):
    print(f"\n=== {titulo} ===")
    print(f"Shape: {X.shape}")
    faltantes = X.isna().sum().sort_values(ascending=False)
    if (faltantes > 0).any():
        print("Top NaN (até 10):")
        print(faltantes.head(10))
    else:
        print("Sem NaN.")
    num = X.select_dtypes(include=[np.number])
    if not num.empty:
        inf_cols = np.isinf(num).any()
        if inf_cols.any():
            print("Contém ±Inf em:", inf_cols[inf_cols].index.tolist())
        else:
            print("Sem ±Inf em numéricas.")


def extrair_features_de_data(df: pd.DataFrame, col):
    if col not in df.columns:
        return df
    s = pd.to_datetime(df[col], errors="coerce")
    df[col + "_month"] = s.dt.month
    df[col + "_dow"]   = s.dt.dayofweek
    df[col + "_is_weekend"] = s.dt.dayofweek.isin([5,6]).astype("Int64")
    return df.drop(columns=[col])


def clip_outliers_by_zscore(X: pd.DataFrame, z=8.0):
    """Clipa valores numéricos extremos por Z-score (antes da padronização)."""
    Xc = X.copy()
    num_cols = Xc.select_dtypes(include=[np.number]).columns
    if len(num_cols) == 0:
        return Xc
    mu = Xc[num_cols].mean()
    sd = Xc[num_cols].std(ddof=0).replace(0, np.nan)
    Z = (Xc[num_cols] - mu) / sd
    Xc[num_cols] = Xc[num_cols].where(Z.abs() <= z, np.sign(Z) * z)
    return Xc

# =========================
# Main
# =========================

def main():
    caminho = achar_dataset()
    if not caminho:
        print("Nenhum dataset encontrado.")
        sys.exit(1)

    print(f"Carregando dataset: {caminho}")
    df = pd.read_csv(caminho)
    print(f"Linhas: {len(df)}, Colunas: {df.shape[1]}")

    if ALVO not in df.columns:
        raise RuntimeError(f"A coluna alvo '{ALVO}' não existe. Colunas: {df.columns.tolist()}")

    # remove linhas sem alvo
    df = df.dropna(subset=[ALVO]).copy()
    y = df[ALVO]

    # remove possíveis vazadas
    vazadas_presentes = [c for c in POSSIVEIS_VAZADAS if c in df.columns]
    if vazadas_presentes:
        print("Removendo potenciais vazadas:", vazadas_presentes)
        df = df.drop(columns=vazadas_presentes)

    # tratar data -> features derivadas
    for data_nome in ["data", "Data", "match_date", "partida_data"]:
        if data_nome in df.columns:
            df = extrair_features_de_data(df, data_nome)

    # monta X e limpeza grossa
    X = df.drop(columns=[ALVO], errors="ignore")
    # ±inf -> NaN
    X = X.replace([np.inf, -np.inf], np.nan)

    # 1) remove colunas 100% NaN
    all_nan_cols = [c for c in X.columns if X[c].notna().sum() == 0]
    if all_nan_cols:
        print("Removendo colunas 100% NaN:", all_nan_cols)
        X = X.drop(columns=all_nan_cols)

    # 2) remove colunas quase vazias (menos de 5 valores não-nulos)
    near_empty = [c for c in X.columns if X[c].notna().sum() < 5]
    if near_empty:
        print("Removendo colunas quase vazias (<5 válidos):", near_empty)
        X = X.drop(columns=near_empty)

    # 3) clip de outliers por Z-score
    X = clip_outliers_by_zscore(X, z=8.0)

    diagnostico(X, "Diagnóstico após limpeza inicial")

    # identifica tipos
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    print(f"\nNuméricas: {len(num_cols)} | Categóricas: {len(cat_cols)}")

    # split estratificado
    strat = y if y.nunique() <= 50 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=strat
    )
    print(f"Treino: {X_train.shape}, Teste: {X_test.shape}")
    print("Distribuição do alvo (treino):")
    print(y_train.value_counts(normalize=True).rename("prop").round(3))

    # ============ Baseline ============
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train.fillna(0), y_train)  # fillna p/ baseline simples
    base_acc = accuracy_score(y_test, baseline.predict(X_test.fillna(0)))
    base_f1 = f1_score(y_test, baseline.predict(X_test.fillna(0)), average="macro")
    print(f"\nBaseline (Most Frequent) -> acc={base_acc:.4f} | macroF1={base_f1:.4f}")

    # Pipelines por tipo
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("vthreshold", VarianceThreshold(threshold=0.0)),
        ("pca", "passthrough"),
    ])

    # OneHotEncoder compat com versões scikit
    try:
        cat_enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        cat_enc = OneHotEncoder(handle_unknown="ignore", sparse=False)

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", cat_enc)
    ])

    transformers = []
    if num_cols:
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        transformers.append(("cat", cat_pipe, cat_cols))

    pre = ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )

    # Modelo base (será tunado via GridSearch)
    logit = LogisticRegression(
        max_iter=4000,
        solver="saga",            # suporta multinomial + elasticnet
        # multi_class default (>=1.5 usa sempre multinomial futuramente)
        class_weight="balanced",
        random_state=RANDOM_STATE
    )

    pipe = Pipeline([
        ("preprocess", pre),
        ("model", logit)
    ])

    # Grid de hiperparâmetros
    param_grid = {
        "preprocess__num__scaler": [StandardScaler(), RobustScaler(), MinMaxScaler()],
        "preprocess__num__pca": ["passthrough", PCA(n_components=0.95), PCA(n_components=0.9)],
        "model__penalty": ["l2", "elasticnet"],
        "model__C": [3.0, 1.0, 0.5, 0.25, 0.1],
        "model__l1_ratio": [None, 0.3, 0.5],
    }

    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    gs = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring="f1_macro",   # otimiza macro-F1 (classes balanceadas)
        cv=cv,
        n_jobs=N_JOBS,
        verbose=1,
        refit=True,
    )

    print("\nRodando GridSearchCV (pode demorar alguns instantes)...")
    gs.fit(X_train, y_train)
    print(f"Melhor macro-F1 (validação): {gs.best_score_:.4f}")
    print("Melhores parâmetros:")
    print(gs.best_params_)

    best_model = gs.best_estimator_

    print("\nAvaliando no teste...")
    y_pred = best_model.predict(X_test)
    print("Acurácia:", round(accuracy_score(y_test, y_pred), 4))
    print("Matriz de confusão:")
    print(confusion_matrix(y_test, y_pred))
    print("\nRelatório de classificação:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Comparativo com baseline
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    print(f"\nComparativo -> Baseline acc={base_acc:.4f} | macroF1={base_f1:.4f}  ||  LogReg acc={acc:.4f} | macroF1={macro_f1:.4f}")

    # Checagem de finitude no treino
    Xt_train = best_model.named_steps["preprocess"].transform(X_train)
    if hasattr(Xt_train, "toarray"):
        Xt_train = Xt_train.toarray()
    print("\nFinitude pós-preprocess (treino):", "OK" if np.isfinite(Xt_train).all() else "NaN/Inf detectados")

    os.makedirs('models', exist_ok=True)
    modelo_path = os.path.join('models', 'model_logistic.joblib')
    joblib.dump(best_model, modelo_path)
    print(f"\nModelo salvo como: {modelo_path}")


if __name__ == "__main__":
    main()
