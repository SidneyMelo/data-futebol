import os
import pandas as pd

def limpar_dataset_para_treino(arquivo_entrada):
    """
    Carrega o dataset de treinamento e remove as linhas onde os dados de rating
    não foram encontrados para um ou ambos os times.
    """
    try:
        df = pd.read_csv(arquivo_entrada)
    except FileNotFoundError:
        print(f"Erro: Arquivo '{arquivo_entrada}' não encontrado. Execute o script anterior primeiro.")
        return None

    print(f"Dataset carregado com {df.shape[0]} jogos.")

    # Filtramos as linhas onde o rating médio do mandante OU do visitante é 0
    df_limpo = df[(df['rating_mean_mandante'] > 0) & (df['rating_mean_visitante'] > 0)]

    print(f"Dataset limpo. {df_limpo.shape[0]} jogos permaneceram após a limpeza.")
    
    return df_limpo

if __name__ == '__main__':
    ARQUIVO_ENTRADA = os.path.join('processed', 'dataset_treinamento.csv')
    dataset_limpo = limpar_dataset_para_treino(ARQUIVO_ENTRADA)

    if dataset_limpo is not None:
        os.makedirs('processed', exist_ok=True)
        ARQUIVO_SAIDA = os.path.join('processed', 'dataset_treinamento_limpo.csv')
        dataset_limpo.to_csv(ARQUIVO_SAIDA, index=False, encoding='utf-8-sig')

        print(f"\nDataset final para treino salvo como '{ARQUIVO_SAIDA}'")
        print("Este arquivo está pronto para ser usado em um modelo de Machine Learning.")
        print("\nPrévia do dataset limpo:")
        print(dataset_limpo.head())