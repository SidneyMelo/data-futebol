import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler # Usaremos para padronizar os dados
from sklearn.metrics import accuracy_score, classification_report
import joblib

def treinar_rede_neural():
    """
    Carrega o dataset enriquecido, padroniza os dados, treina uma Rede Neural (MLP),
    avalia sua performance e a salva em um arquivo.
    """
    # Garante que as pastas 'processed' e 'models' existem
    os.makedirs('processed', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    #arquivo_dataset = 'dataset_treinamento_final_enriquecido.csv'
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
    
    # --- Etapa Crucial para Redes Neurais: Padronização ---
    print("\nPadronizando os dados...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 3. Inicializar e Treinar o Modelo de Rede Neural
    print("Treinando o modelo de Rede Neural (MLPClassifier)...")
    
    # Arquitetura simples: 2 camadas ocultas com 50 neurônios cada.
    # 'max_iter' é o número de épocas de treinamento.
    model_nn = MLPClassifier(
        hidden_layer_sizes=(50, 25), # 2 camadas, com 50 e 25 neurônios
        activation='relu',           # Função de ativação padrão e eficiente
        solver='adam',               # Otimizador padrão e eficiente
        max_iter=500,                # Aumentamos as iterações para dar tempo de convergir
        random_state=42,
        alpha=0.001,                 # Parâmetro de regularização para combater overfitting
        learning_rate_init=0.001
    )
    
    model_nn.fit(X_train_scaled, y_train)
    print("Treinamento concluído!")

    # 4. Avaliar a Performance do Modelo
    print("\nAvaliando a performance da Rede Neural no conjunto de teste...")
    y_pred = model_nn.predict(X_test_scaled)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nAcurácia (Rede Neural): {accuracy:.2%}")
    print("\nRelatório de Classificação:")
    print(classification_report(y_test, y_pred, target_names=['Empate', 'Vitória Mandante', 'Vitória Visitante']))
    
    # 5. Salvar o modelo e o padronizador
    joblib.dump(model_nn, os.path.join('models', 'modelo_rede_neural.joblib'))
    joblib.dump(scaler, os.path.join('models', 'padronizador_scaler.joblib')) # Precisamos salvar o scaler também!
    print(f"\nModelo e Padronizador salvos com sucesso!")
    
    return model_nn

if __name__ == '__main__':
    treinar_rede_neural()