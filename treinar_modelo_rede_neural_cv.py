import os
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib

def treinar_rede_neural_otimizada():
    """
    Carrega o dataset, padroniza os dados, usa GridSearchCV para encontrar os melhores
    hiperparâmetros, treina o modelo final com eles, avalia e salva.
    """
    os.makedirs('processed', exist_ok=True)
    os.makedirs('models', exist_ok=True)

    arquivo_dataset = os.path.join('processed', 'dataset_com_features_diferenca.csv')
    try:
        df = pd.read_csv(arquivo_dataset)
    except FileNotFoundError:
        print(f"Erro: Arquivo '{arquivo_dataset}' não encontrado.")
        return

    print(f"Dataset final carregado com {df.shape[0]} jogos.")

    X = df.drop(['id_jogo', 'resultado'], axis=1)
    y = df['resultado']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # --- Padronização (essencial) ---
    print("\nPadronizando os dados...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # --- 1. Definição da Grade de Hiperparâmetros ---
    # Aqui definimos os valores que queremos testar para cada hiperparâmetro.
    # Cuidado: muitas opções podem tornar a busca muito lenta!
    param_grid = {
        'hidden_layer_sizes': [(50, 25), (100, 50), (64, 64, 32)], # Adicionei uma mais profunda
        'alpha': [0.0001, 0.001, 0.01],
        'learning_rate': ['constant', 'adaptive'], # Testar taxa adaptativa
        'learning_rate_init': [0.001, 0.005],
        'activation': ['relu', 'tanh']
    }

    # --- 2. Configuração do GridSearchCV ---
    # Adicione class_weight='balanced' para lidar com classes desbalanceadas
    mlp = MLPClassifier(
        max_iter=500, 
        random_state=42, 
        early_stopping=True,
    )

    # cv=5 significa que usaremos validação cruzada de 5 folds.
    # n_jobs=-1 usa todos os núcleos de CPU disponíveis para acelerar a busca.
    # scoring='accuracy' define a métrica que queremos otimizar.
    grid_search = GridSearchCV(
        estimator=mlp, 
        param_grid=param_grid, 
        cv=5, 
        n_jobs=-1, 
        scoring='accuracy',
        verbose=2 # Mostra o progresso da busca
    )

    print("\nIniciando a busca pelos melhores hiperparâmetros com GridSearchCV...")
    # O Grid Search é treinado nos dados de treino
    grid_search.fit(X_train_scaled, y_train)
    
    print("\nBusca concluída!")
    print(f"Melhores parâmetros encontrados: {grid_search.best_params_}")
    print(f"Melhor acurácia durante a busca (validação cruzada): {grid_search.best_score_:.2%}")

    # --- 3. Usando o Melhor Modelo Encontrado ---
    # O grid_search já retreina o melhor modelo com todos os dados de treino ao final.
    best_model_nn = grid_search.best_estimator_

    # --- 4. Avaliar a Performance do Melhor Modelo ---
    print("\nAvaliando a performance do MELHOR modelo no conjunto de teste...")
    y_pred = best_model_nn.predict(X_test_scaled)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nAcurácia final (Rede Neural Otimizada): {accuracy:.2%}")
    print("\nRelatório de Classificação Final:")
    print(classification_report(y_test, y_pred, target_names=['Empate', 'Vitória Mandante', 'Vitória Visitante']))
    
    # --- 5. Salvar o melhor modelo e o padronizador ---
    joblib.dump(best_model_nn, os.path.join('models', 'model_rede_neural_otimizado.joblib'))
    joblib.dump(scaler, os.path.join('models', 'padronizador_scaler.joblib'))
    print(f"\nModelo Otimizado e Padronizador salvos com sucesso!")
    
    return best_model_nn

if __name__ == '__main__':
    treinar_rede_neural_otimizada()