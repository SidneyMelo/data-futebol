import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import xgboost as xgb # Importamos a biblioteca XGBoost
import joblib

def treinar_modelo_xgboost():
    """
    Carrega o dataset limpo, treina um modelo XGBoost, avalia sua
    performance e o salva em um arquivo.
    """
    os.makedirs('processed', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    #arquivo_dataset = 'dataset_treinamento_final_enriquecido.csv'
    arquivo_dataset = os.path.join('processed', 'dataset_com_features_diferenca.csv')
    try:
        df = pd.read_csv(arquivo_dataset)
    except FileNotFoundError:
        print(f"Erro: Arquivo '{arquivo_dataset}' não encontrado.")
        return

    print(f"Dataset de treinamento carregado com {df.shape[0]} jogos.")

    # 1. Definir as características (X) e o alvo (y)
    X = df.drop(['id_jogo', 'resultado'], axis=1)
    y = df['resultado']

    # 2. Dividir os dados em conjuntos de treino e teste
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Dados divididos em {len(X_train)} jogos para treino e {len(X_test)} para teste.")

    # 3. Inicializar e Treinar o Modelo XGBoost
    print("\nTreinando o modelo XGBoost...")
    
    # O XGBClassifier tem muitos parâmetros (hiperparâmetros) que podem ser ajustados.
    # Vamos começar com uma configuração sólida.
    # 'use_label_encoder=False' e 'eval_metric='mlogloss'' são para evitar avisos comuns.
    model_xgb = xgb.XGBClassifier(
        objective='multi:softmax', # Nosso problema é de classificação com 3 classes
        n_estimators=150,          # Aumentamos um pouco o número de árvores
        learning_rate=0.1,         # Taxa de aprendizado
        max_depth=3,               # Profundidade máxima de cada árvore
        use_label_encoder=False,
        eval_metric='mlogloss',
        random_state=42
    )
    
    model_xgb.fit(X_train, y_train)
    print("Treinamento concluído!")

    # 4. Avaliar a Performance do Modelo
    print("\nAvaliando a performance do modelo XGBoost no conjunto de teste...")
    y_pred = model_xgb.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nNova Acurácia (XGBoost): {accuracy:.2%}")
    print("\nNovo Relatório de Classificação:")
    print(classification_report(y_test, y_pred, target_names=['Empate', 'Vitória Mandante', 'Vitória Visitante']))
    
    # 5. Salvar o Novo Modelo Treinado
    arquivo_modelo = os.path.join('models', 'model_xgb.joblib')
    joblib.dump(model_xgb, arquivo_modelo)
    print(f"\nModelo XGBoost treinado salvo com sucesso como '{arquivo_modelo}'")
    
    return model_xgb

if __name__ == '__main__':
    treinar_modelo_xgboost()