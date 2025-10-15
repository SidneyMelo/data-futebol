import pandas as pd
import json
import os

def processar_dados_jogadores(pasta_dados):
    """
    Carrega, normaliza e une os dados de jogadores com seus rankings.
    
    Args:
        pasta_dados (str): O caminho para a pasta que contém os arquivos de dados.

    Returns:
        pandas.DataFrame: Um DataFrame com os dados de jogadores processados.
    """
    # --- Caminho dos arquivos de entrada ---
    caminho_banco_jogadores = os.path.join(pasta_dados, 'banco_de_dados_jogadores.json')
    caminho_ranking = os.path.join(pasta_dados, 'ranking_jogadores.json')

    # --- Carregamento ---
    try:
        with open(caminho_banco_jogadores, 'r', encoding='utf-8') as f:
            banco_jogadores_data = json.load(f)
        with open(caminho_ranking, 'r', encoding='utf-8') as f:
            ranking_data = json.load(f)
    except FileNotFoundError as e:
        print(f"Erro: Arquivo não encontrado. Verifique o caminho: {e.filename}")
        return None

    # --- Processamento e Normalização ---
    
    # Normaliza o banco de dados de jogadores com o prefixo para evitar conflitos
    df_banco_jogadores = pd.json_normalize(
        banco_jogadores_data,
        record_path='Jogadores',
        meta=['Time', 'Posicao', 'J', 'V', 'E', 'D', 'SG', 'Gols', 'Ultimos_5', 'Pts'],
        meta_prefix='equipe_'
    )
    
    df_ranking = pd.DataFrame(ranking_data)
    
    # --- União (Merge) ---
    df_jogadores_final = pd.merge(
        df_banco_jogadores,
        df_ranking,
        left_on='Nome',
        right_on='Name',
        how='left'
    )
    
    print("Dados de jogadores processados e unidos com o ranking com sucesso!")
    return df_jogadores_final


if __name__ == '__main__':
    # Define a pasta onde os dados estão localizados
    PASTA_DADOS = 'data'
    
    # Chama a função principal
    jogadores_processado = processar_dados_jogadores(PASTA_DADOS)
    
    if jogadores_processado is not None:
        # Define o nome do arquivo de saída
        ARQUIVO_SAIDA = os.path.join('processed', 'jogadores_processado.csv')
        
        os.makedirs('processed', exist_ok=True)
        
        # Salva o resultado em um novo arquivo CSV
        jogadores_processado.to_csv(ARQUIVO_SAIDA, index=False, encoding='utf-8-sig')
        
        print(f"Arquivo '{ARQUIVO_SAIDA}' criado com sucesso!")
        print("\nPrévia dos dados gerados:")
        print(jogadores_processado.head())