import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

def treinar_modelo_previsao():
    """
    Carrega o dataset limpo, treina um modelo RandomForestClassifier,
    avalia sua performance e o salva em um arquivo.
    """
    #arquivo_dataset = 'dataset_treinamento_final_enriquecido.csv'
    os.makedirs('processed', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    arquivo_dataset = os.path.join('processed', 'dataset_com_features_diferenca.csv')
    try:
        df = pd.read_csv(arquivo_dataset)
    except FileNotFoundError:
        print(f"Erro: Arquivo '{arquivo_dataset}' não encontrado.")
        print("Certifique-se de que o script 'limpar_dataset_final.py' foi executado com sucesso.")
        return

    print(f"Dataset de treinamento carregado com {df.shape[0]} jogos.")

    # 1. Definir as características (X) e o alvo (y)
    # X são todas as colunas, exceto o resultado e o id do jogo
    X = df.drop(['id_jogo', 'resultado'], axis=1)
    y = df['resultado'] # O alvo é a coluna de resultado (0, 1 ou 2)

    # 2. Dividir os dados em conjuntos de treino e teste
    # Usaremos 80% dos dados para treinar e 20% para testar
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Dados divididos em {len(X_train)} jogos para treino e {len(X_test)} para teste.")

    # 3. Inicializar e Treinar o Modelo
    print("\nTreinando o modelo RandomForestClassifier...")
    # 'n_estimators' é o número de "árvores" no modelo. 100 é um bom ponto de partida.
    # 'random_state' garante que o resultado seja reproduzível.
    model = RandomForestClassifier(n_estimators=100, random_state=42, oob_score=True)
    model.fit(X_train, y_train)
    print("Treinamento concluído!")

    # 4. Avaliar a Performance do Modelo
    print("\nAvaliando a performance do modelo no conjunto de teste...")
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nAcurácia do Modelo: {accuracy:.2%}")
    print("\nRelatório de Classificação:")
    # target_names mapeia os números (0, 1, 2) para seus significados
    print(classification_report(y_test, y_pred, target_names=['Empate', 'Vitória Mandante', 'Vitória Visitante']))
    
    # Acurácia "Out-of-Bag" é uma forma de validação interna do RandomForest
    print(f"Acurácia Out-of-Bag (estimativa interna): {model.oob_score_:.2%}")

    # 5. Salvar o Modelo Treinado
    arquivo_modelo = os.path.join('models', 'model_rf.joblib')
    joblib.dump(model, arquivo_modelo)
    print(f"\nModelo treinado salvo com sucesso como '{arquivo_modelo}'")
    
    return model, X.columns

if __name__ == '__main__':
    treinar_modelo_previsao()