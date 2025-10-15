#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Treinamento de um modelo de Regressão Linear (OLS) para prever o alvo
"resultado". Mantém o pipeline padronizado do projeto: higienização de dados,
extração de features temporais, baseline de referência e validação cruzada com
GridSearch alternando pré-processamentos numéricos.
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
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
    mean_squared_error,
)
from sklearn.dummy import DummyClassifier, DummyRegressor
import joblib

# =========================
# Configurações
# =========================
DATASET_CANDIDATOS = [
    "dataset_com_features_diferenca.csv",
]
ALVO = "resultado"
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_JOBS = -1
CV_SPLITS = 5

POSSIVEIS_VAZADAS = [
    "gols_mandante", "gols_visitante", "placar", "resultado_real",
    "vencedor", "winner", "label", "target"
]

try:
    LinearRegression(positive=True)
    _LINEAR_POSITIVE_SUPPORTED = True
except TypeError:
    _LINEAR_POSITIVE_SUPPORTED = False

# =========================
# Utilidades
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
    df[col + "_dow"] = s.dt.dayofweek
    df[col + "_is_weekend"] = s.dt.dayofweek.isin([5, 6]).astype("Int64")
    return df.drop(columns=[col])


def clip_outliers_by_zscore(X: pd.DataFrame, z=8.0):
    """Clipa valores numéricos extremos por Z-score para reduzir influência de outliers."""
    Xc = X.copy()
    num_cols = Xc.select_dtypes(include=[np.number]).columns
    if len(num_cols) == 0:
        return Xc
    mu = Xc[num_cols].mean()
    sd = Xc[num_cols].std(ddof=0).replace(0, np.nan)
    Z = (Xc[num_cols] - mu) / sd
    Xc[num_cols] = Xc[num_cols].where(Z.abs() <= z, np.sign(Z) * z)
    return Xc


def mapear_para_classes(predicoes: np.ndarray, classes_validas: np.ndarray) -> np.ndarray:
    """Projeta valores contínuos para a classe discreta mais próxima."""
    valores = np.asarray(predicoes).reshape(-1)
    classes = np.asarray(classes_validas)
    if classes.size == 0:
        raise ValueError("Lista de classes válidas vazia.")
    if classes.size == 1:
        return np.full_like(valores, classes[0], dtype=classes.dtype)
    diffs = np.abs(valores[:, None] - classes[None, :])
    idx = diffs.argmin(axis=1)
    return classes[idx]


def macro_f1_regression(estimator, X, y):
    """Scorer customizado que arredonda as predições da regressão."""
    raw = estimator.predict(X)
    classes = np.sort(np.unique(y))
    preds = mapear_para_classes(raw, classes)
    return f1_score(y, preds, average="macro")

# =========================
# Treinamento
# =========================

def main():
    caminho = achar_dataset()
    if not caminho:
        print("Nenhum dataset encontrado na pasta processed.")
        sys.exit(1)

    print(f"Carregando dataset: {caminho}")
    df = pd.read_csv(caminho)
    print(f"Linhas: {len(df)}, Colunas: {df.shape[1]}")

    if ALVO not in df.columns:
        raise RuntimeError(f"A coluna alvo '{ALVO}' não existe. Colunas: {df.columns.tolist()}")

    df = df.dropna(subset=[ALVO]).copy()
    y = df[ALVO]
    classes_validas = np.sort(y.unique())

    vazadas_presentes = [c for c in POSSIVEIS_VAZADAS if c in df.columns]
    if vazadas_presentes:
        print("Removendo potenciais vazadas:", vazadas_presentes)
        df = df.drop(columns=vazadas_presentes)

    for data_nome in ["data", "Data", "match_date", "partida_data"]:
        if data_nome in df.columns:
            df = extrair_features_de_data(df, data_nome)

    X = df.drop(columns=[ALVO], errors="ignore")
    X = X.replace([np.inf, -np.inf], np.nan)

    all_nan_cols = [c for c in X.columns if X[c].notna().sum() == 0]
    if all_nan_cols:
        print("Removendo colunas 100% NaN:", all_nan_cols)
        X = X.drop(columns=all_nan_cols)

    near_empty = [c for c in X.columns if X[c].notna().sum() < 5]
    if near_empty:
        print("Removendo colunas quase vazias (<5 válidos):", near_empty)
        X = X.drop(columns=near_empty)

    X = clip_outliers_by_zscore(X, z=8.0)

    diagnostico(X, "Diagnóstico após limpeza inicial")

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    print(f"\nNuméricas: {len(num_cols)} | Categóricas: {len(cat_cols)}")

    strat = y if y.nunique() <= 50 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=strat
    )
    print(f"Treino: {X_train.shape}, Teste: {X_test.shape}")
    print("Distribuição do alvo (treino):")
    print(y_train.value_counts(normalize=True).rename("prop").round(3))

    baseline_clf = DummyClassifier(strategy="most_frequent")
    baseline_clf.fit(X_train.fillna(0), y_train)
    baseline_clf_pred = baseline_clf.predict(X_test.fillna(0))
    base_acc = accuracy_score(y_test, baseline_clf_pred)
    base_f1 = f1_score(y_test, baseline_clf_pred, average="macro")
    print(f"\nBaseline classificatório (Most Frequent) -> acc={base_acc:.4f} | macroF1={base_f1:.4f}")

    baseline_reg = DummyRegressor(strategy="mean")
    baseline_reg.fit(X_train.fillna(0), y_train)
    dummy_reg_pred = mapear_para_classes(baseline_reg.predict(X_test.fillna(0)), classes_validas)
    dummy_reg_f1 = f1_score(y_test, dummy_reg_pred, average="macro")
    dummy_reg_rmse = float(np.sqrt(mean_squared_error(y_test, dummy_reg_pred)))
    print(f"Baseline regressivo (Mean) -> macroF1={dummy_reg_f1:.4f} | RMSE={dummy_reg_rmse:.4f}")

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("vthreshold", VarianceThreshold(threshold=0.0)),
        ("pca", "passthrough"),
    ])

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

    pre = ColumnTransformer(transformers=transformers, remainder="drop")

    try:
        lin_reg = LinearRegression(n_jobs=N_JOBS)
    except TypeError:
        lin_reg = LinearRegression()

    pipe = Pipeline([
        ("preprocess", pre),
        ("model", lin_reg)
    ])

    param_grid = {
        "preprocess__num__scaler": [StandardScaler(), RobustScaler(), MinMaxScaler(), 'passthrough'],
        "preprocess__num__pca": ["passthrough", PCA(n_components=0.95), PCA(n_components=0.9)],
        "model__fit_intercept": [True, False],
    }
    if _LINEAR_POSITIVE_SUPPORTED:
        param_grid["model__positive"] = [False, True]

    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    gs = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring=macro_f1_regression,
        cv=cv,
        n_jobs=N_JOBS,
        verbose=1,
        refit=True,
    )

    print("\nRodando GridSearchCV para Regressão Linear...")
    gs.fit(X_train, y_train)
    print(f"Melhor macro-F1 (validação): {gs.best_score_:.4f}")
    print("Melhores parâmetros:")
    print(gs.best_params_)

    best_model = gs.best_estimator_

    print("\nAvaliando no teste...")
    y_pred_cont = best_model.predict(X_test)
    y_pred = mapear_para_classes(y_pred_cont, classes_validas)
    print("Acurácia:", round(accuracy_score(y_test, y_pred), 4))
    print("Matriz de confusão:")
    print(confusion_matrix(y_test, y_pred))
    print("\nRelatório de classificação:")
    print(classification_report(y_test, y_pred, zero_division=0))

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred_cont)))
    print(f"\nComparativo -> Baseline acc={base_acc:.4f} | macroF1={base_f1:.4f}  ||  Linear acc={acc:.4f} | macroF1={macro_f1:.4f} | RMSE={rmse:.4f}")

    Xt_train = best_model.named_steps["preprocess"].transform(X_train)
    if hasattr(Xt_train, "toarray"):
        Xt_train = Xt_train.toarray()
    print("\nFinitude pós-preprocess (treino):", "OK" if np.isfinite(Xt_train).all() else "NaN/Inf detectados")

    modelo_path = os.path.join('models', 'model_linear.joblib')
    joblib.dump(best_model, modelo_path)
    print(f"\nModelo salvo como: {modelo_path}")


if __name__ == "__main__":
    main()
