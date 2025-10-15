import pandas as pd
import json
import os

def processar_dados_jogos(pasta_dados):
    """
    Carrega e processa o arquivo aninhado de jogos da CBF, extraindo uma 
    lista plana de todas as partidas.
    
    Args:
        pasta_dados (str): O caminho para a pasta que contém os arquivos de dados.

    Returns:
        pandas.DataFrame: Um DataFrame com os dados de jogos processados.
    """
    # --- Caminho do arquivo de entrada ---
    caminho_jogos = os.path.join(pasta_dados, 'cbf_jogos_rodadas.json')

    # --- Carregamento ---
    try:
        with open(caminho_jogos, 'r', encoding='utf-8') as f:
            jogos_data = json.load(f)
    except FileNotFoundError as e:
        print(f"Erro: Arquivo não encontrado. Verifique o caminho: {e.filename}")
        return None

    # --- Processamento e Extração ---
    
    # Lista para armazenar todos os jogos de todas as rodadas
    lista_de_todos_os_jogos = []
    
    # Iteramos sobre o dicionário de rodadas (ex: 'rodada_23', 'rodada_24')
    for chave_rodada, dados_rodada in jogos_data.items():
        if 'jogos' in dados_rodada and isinstance(dados_rodada['jogos'], list):
            # Iteramos sobre a lista de jogos dentro de cada rodada
            for info_jogo in dados_rodada['jogos']:
                if 'jogo' in info_jogo and isinstance(info_jogo['jogo'], list):
                    # Adicionamos a lista de jogos da rodada atual à nossa lista principal
                    lista_de_todos_os_jogos.extend(info_jogo['jogo'])
    
    # --- Normalização para DataFrame ---
    if not lista_de_todos_os_jogos:
        print("Nenhum jogo encontrado no arquivo. Verifique a estrutura do JSON.")
        return pd.DataFrame() # Retorna um DataFrame vazio

    # Usamos json_normalize para achatar a lista de jogos em um DataFrame limpo
    df_jogos = pd.json_normalize(lista_de_todos_os_jogos)
    
    print(f"Dados de {len(df_jogos)} jogos processados com sucesso!")
    return df_jogos


if __name__ == '__main__':
    # Define a pasta onde os dados estão localizados
    PASTA_DADOS = 'data'
    
    # Chama a função principal
    jogos_processado = processar_dados_jogos(PASTA_DADOS)
    
    if jogos_processado is not None and not jogos_processado.empty:
        # Define o nome do arquivo de saída
        ARQUIVO_SAIDA = os.path.join('processed', 'jogos_processado.csv')

        # Garante que o diretório 'processed' exista
        os.makedirs('processed', exist_ok=True)

        # Salva o resultado em um novo arquivo CSV
        jogos_processado.to_csv(ARQUIVO_SAIDA, index=False, encoding='utf-8-sig')

        print(f"Arquivo '{ARQUIVO_SAIDA}' criado com sucesso!")
        print("\nPrévia dos dados gerados:")
        print(jogos_processado.head())