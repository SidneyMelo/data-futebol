import pandas as pd
import json
import os
import re
import numpy as np

def parse_stat(stat):
    """
    Limpa e converte estatísticas textuais em números.
    Exemplos: '7.6 (78%)' -> 7.6, '8/10' -> 8, '80%' -> 0.80
    """
    if isinstance(stat, (int, float)):
        return float(stat)
    if not isinstance(stat, str):
        return 0.0

    stat = stat.strip()

    # porcentagem
    percent_match = re.search(r'(\d+\.?\d*)\s*%', stat)
    if percent_match:
        return float(percent_match.group(1)) / 100.0

    # primeiro número
    main_number_match = re.search(r'(\d+\.?\d*)', stat)
    if main_number_match:
        return float(main_number_match.group(1))

    return 0.0


def calcular_rating_jogadores(pasta_dados):
    """
    Gera um dataset de jogadores com um rating calculado de 1 a 10.
    """
    caminho_json = os.path.join(pasta_dados, 'banco_de_dados_jogadores.json')
    try:
        df = pd.read_json(caminho_json)
    except FileNotFoundError:
        print(f"Erro: Arquivo '{caminho_json}' não encontrado.")
        return None

    # 1) Expandir e achatar
    df = df.explode('Jogadores').reset_index(drop=True)
    df_jogadores = pd.json_normalize(df['Jogadores'])
    df_jogadores['Time'] = df['Time']
    df_jogadores = df_jogadores.copy()  # garante bloco contíguo

    # 2) Converter colunas de estatísticas para numérico
    stats_cols = df_jogadores.columns[df_jogadores.columns.str.startswith('Estatisticas_Individuais.')]
    for col in stats_cols:
        df_jogadores[col] = df_jogadores[col].apply(parse_stat)

    # 3) Métricas por 90'
    minutes_col = 'Estatisticas_Individuais.Matches.Total_minutes_played'
    minutes_played = df_jogadores[minutes_col].copy()
    # Evita dividir por 0
    minutes_played = minutes_played.replace(0, np.nan)

    # constrói novas colunas em lote (evita fragmentação)
    novas = {}
    # goals/assists per 90
    novas['goals_per90'] = (df_jogadores.get('Estatisticas_Individuais.Attacking.Goals', 0) / minutes_played) * 90
    novas['assists_per90'] = (df_jogadores.get('Estatisticas_Individuais.Passing.Assists', 0) / minutes_played) * 90

    # Algumas fontes já trazem "per_game"; aqui transformamos para per90 de forma simples.
    # Se 'Tackles_per_game' já é por jogo, uma aproximação comum é considerá-lo como taxa ~90'
    novas['tackles_per90'] = df_jogadores.get('Estatisticas_Individuais.Defending.Tackles_per_game', 0)

    # Key passes (se o campo for contagem acumulada, ajusta; se já for per_game, vira proxy)
    key_passes = df_jogadores.get('Estatisticas_Individuais.Passing.Key_passes', 0)
    # se minutes estiver disponível, tenta converter para taxa por 90; caso contrário, usa como está
    with np.errstate(invalid='ignore', divide='ignore'):
        novas['key_passes_per90'] = (key_passes / minutes_played) * 90

    novas_df = pd.DataFrame(novas).fillna(0)
    df_jogadores = pd.concat([df_jogadores, novas_df], axis=1)

    # 4) Normalização Min-Max em lote (vetorizado)
    stats_to_normalize = [
        'goals_per90',
        'assists_per90',
        'tackles_per90',
        'key_passes_per90',
        'Estatisticas_Individuais.Attacking.Goal_conversion',
        'Estatisticas_Individuais.Other_(per_game).Total_duels_won',
        'Estatisticas_Individuais.Passing.Accurate_passes',
    ]

    # garante que todas existam, mesmo que vazias
    for c in stats_to_normalize:
        if c not in df_jogadores.columns:
            df_jogadores[c] = 0.0

    base = df_jogadores[stats_to_normalize].astype(float)
    mins = base.min()
    ranges = base.max() - mins
    # evita divisão por zero substituindo range==0 por NaN
    norm = (base - mins) / ranges.replace(0, np.nan)
    norm = norm.fillna(0)
    norm.columns = [f'{c}_norm' for c in norm.columns]

    df_jogadores = pd.concat([df_jogadores, norm], axis=1)

    # 5) Pesos por posição
    pesos = {
        'Forward': {
            'goals_per90_norm': 0.15,
            'Estatisticas_Individuais.Attacking.Goal_conversion_norm': 0.20,
            'key_passes_per90_norm': 0.20,
            'Estatisticas_Individuais.Other_(per_game).Total_duels_won_norm': 0.15,
            'assists_per90_norm': 0.15,
        },
        'Midfielder': {
            'key_passes_per90_norm': 0.30,
            'Estatisticas_Individuais.Passing.Accurate_passes_norm': 0.25,
            'assists_per90_norm': 0.20,
            'tackles_per90_norm': 0.15,
            'goals_per90_norm': 0.10,
        },
        'Defender': {
            'tackles_per90_norm': 0.40,
            'Estatisticas_Individuais.Other_(per_game).Total_duels_won_norm': 0.30,
            'Estatisticas_Individuais.Passing.Accurate_passes_norm': 0.20,
            'key_passes_per90_norm': 0.10,
        },
    }
    pesos['Goalkeeper'] = pesos['Defender']

    def calcular_rating_bruto(jogador: pd.Series) -> float:
        posicao = jogador.get('Posicao', 'Midfielder')
        pesos_posicao = pesos.get(posicao, pesos['Midfielder'])
        # usa .get nas colunas para não quebrar se alguma normalizada faltar
        return sum(float(jogador.get(stat, 0.0)) * peso for stat, peso in pesos_posicao.items())

    df_jogadores['rating_bruto'] = df_jogadores.apply(calcular_rating_bruto, axis=1)

    # 6) Escala final (1..10)
    df_jogadores['rating'] = 1 + (df_jogadores['rating_bruto'] * 9)

    # 7) Colunas finais
    colunas_finais = [
        'Nome', 'Time', 'Posicao', 'Idade', 'Nacionalidade', 'Numero',
        'goals_per90', 'assists_per90', 'tackles_per90', 'key_passes_per90',
        'rating',
    ]
    # reindex evita KeyError se alguma coluna não existir
    df_final = df_jogadores.reindex(columns=colunas_finais)

    return df_final.sort_values(by='rating', ascending=False)


if __name__ == '__main__':
    PASTA_DADOS = 'data'
    dataset_com_rating = calcular_rating_jogadores(PASTA_DADOS)

    if dataset_com_rating is not None:
        os.makedirs('processed', exist_ok=True)
        ARQUIVO_SAIDA = os.path.join('processed', 'jogadores_com_rating.csv')
        dataset_com_rating.to_csv(ARQUIVO_SAIDA, index=False, encoding='utf-8-sig')

        print(f"Dataset com rating de jogadores criado com sucesso: '{ARQUIVO_SAIDA}'")
        print("\nPrévia dos jogadores com os maiores ratings:")
        print(dataset_com_rating.head(10))