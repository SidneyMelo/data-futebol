import pandas as pd
import json
import os

def extrair_detalhes_completos(pasta_dados):
    """
    Carrega o JSON original dos jogos e extrai listas detalhadas de lances,
    escalações (atletas) e substituições (alteracoes).

    Args:
        pasta_dados (str): O caminho para a pasta que contém o arquivo JSON dos jogos.

    Returns:
        tuple: Uma tupla contendo três DataFrames (df_lances, df_escalacoes, df_substituicoes).
    """
    caminho_jogos_json = os.path.join(pasta_dados, 'cbf_jogos_rodadas.json')

    try:
        with open(caminho_jogos_json, 'r', encoding='utf-8') as f:
            jogos_data = json.load(f)
    except FileNotFoundError as e:
        print(f"Erro: Arquivo não encontrado. Verifique o caminho: {e.filename}")
        return None, None, None

    # Listas para armazenar os dados extraídos
    lista_lances = []
    lista_escalacoes = []
    lista_substituicoes = []

    print("Iniciando extração completa: lances, escalações e substituições...")

    for chave_rodada, dados_rodada in jogos_data.items():
        if 'jogos' in dados_rodada:
            for info_jogo in dados_rodada['jogos']:
                if 'jogo' in info_jogo:
                    for partida in info_jogo['jogo']:
                        id_jogo = partida.get('id_jogo')
                        
                        # Processa tanto 'mandante' quanto 'visitante'
                        for status_time in ['mandante', 'visitante']:
                            if status_time in partida:
                                time_info = partida[status_time]
                                nome_time = time_info.get('nome')

                                # 1. Extração dos Atletas (Escalações)
                                if 'atletas' in time_info and time_info['atletas']:
                                    for atleta in time_info['atletas']:
                                        atleta['id_jogo'] = id_jogo
                                        atleta['time'] = nome_time
                                        atleta['status_time'] = status_time
                                        lista_escalacoes.append(atleta)
                                
                                # 2. Extração das Alterações (Substituições)
                                if 'alteracoes' in time_info and time_info['alteracoes']:
                                    for alteracao in time_info['alteracoes']:
                                        alteracao['id_jogo'] = id_jogo
                                        alteracao['time'] = nome_time
                                        alteracao['status_time'] = status_time
                                        lista_substituicoes.append(alteracao)

                        # 3. Extração dos Lances (Eventos do Jogo)
                        if 'lances' in partida and partida['lances']:
                            for lance in partida['lances']:
                                lance['id_jogo'] = id_jogo
                                lista_lances.append(lance)

    # Conversão para DataFrames
    df_lances = pd.DataFrame(lista_lances)
    df_escalacoes = pd.DataFrame(lista_escalacoes)
    df_substituicoes = pd.DataFrame(lista_substituicoes)
    
    print(f"Extração concluída: {len(df_lances)} lances, {len(df_escalacoes)} registros de atletas e {len(df_substituicoes)} substituições.")
    
    return df_lances, df_escalacoes, df_substituicoes


if __name__ == '__main__':
    PASTA_DADOS = 'data'
    
    lances, escalacoes, substituicoes = extrair_detalhes_completos(PASTA_DADOS)
    
    os.makedirs('processed', exist_ok=True)
    
    # --- Salvando arquivo de LANCES ---
    if lances is not None and not lances.empty:
        lances.to_csv(os.path.join('processed', 'jogos_lances.csv'), index=False, encoding='utf-8-sig')
        print(f"\nArquivo 'jogos_lances.csv' criado com sucesso!")
        print(lances.head())
        
    # --- Salvando arquivo de ESCALAÇÕES ---
    if escalacoes is not None and not escalacoes.empty:
        escalacoes.to_csv(os.path.join('processed', 'jogos_escalacoes.csv'), index=False, encoding='utf-8-sig')
        print(f"\nArquivo 'jogos_escalacoes.csv' criado com sucesso!")
        print(escalacoes.head())

    # --- Salvando arquivo de SUBSTITUIÇÕES ---
    if substituicoes is not None and not substituicoes.empty:
        substituicoes.to_csv(os.path.join('processed', 'jogos_substituicoes.csv'), index=False, encoding='utf-8-sig')
        print(f"\nArquivo 'jogos_substituicoes.csv' criado com sucesso!")
        print(substituicoes.head())