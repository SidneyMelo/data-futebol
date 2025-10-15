import pandas as pd
import json
import os

def processar_dados_times(pasta_dados):
    """
    Carrega e normaliza os dados detalhados dos times.
    
    Args:
        pasta_dados (str): O caminho para a pasta que contém os arquivos de dados.

    Returns:
        pandas.DataFrame: Um DataFrame com os dados de times processados.
    """
    # --- Caminho do arquivo de entrada ---
    caminho_times = os.path.join(pasta_dados, 'times_com_estatisticas.json')

    # --- Carregamento ---
    try:
        with open(caminho_times, 'r', encoding='utf-8') as f:
            times_data = json.load(f)
    except FileNotFoundError as e:
        print(f"Erro: Arquivo não encontrado. Verifique o caminho: {e.filename}")
        return None

    # --- Processamento e Normalização ---
    
    # Normalizamos o JSON. O Pandas irá automaticamente achatar as
    # 'Estatisticas_Detalhadas' em múltiplas colunas.
    df_times = pd.json_normalize(times_data)
    
    print("Dados de times processados com sucesso!")
    return df_times


if __name__ == '__main__':
    # Define a pasta onde os dados estão localizados
    PASTA_DADOS = 'data'
    
    # Chama a função principal
    times_processado = processar_dados_times(PASTA_DADOS)
    
    if times_processado is not None:
        # Define o nome do arquivo de saída
        ARQUIVO_SAIDA = os.path.join('processed', 'times_processado.csv')

        # Garante que a pasta 'processed' existe antes de salvar
        os.makedirs('processed', exist_ok=True)
        # Salva o resultado em um novo arquivo CSV
        times_processado.to_csv(ARQUIVO_SAIDA, index=False, encoding='utf-8-sig')
        
        print(f"Arquivo '{ARQUIVO_SAIDA}' criado com sucesso!")
        print(f"\nO dataset de times contém {times_processado.shape[1]} colunas.")
        print("\nPrévia dos dados gerados (primeiras 5 colunas):")
        print(times_processado.iloc[:, :5].head())