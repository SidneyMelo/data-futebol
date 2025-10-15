import os
import pandas as pd

def adicionar_features_de_forma(jogos_df_com_resultado, num_jogos=5):
    """
    Calcula a forma recente de cada time (pontos, gols, etc.)
    baseado nos últimos 'num_jogos' antes de cada partida.
    """
    # Lida com datas inválidas e ordena os jogos
    jogos_df_com_resultado['data'] = pd.to_datetime(jogos_df_com_resultado['data'], errors='coerce')
    jogos_df_com_resultado.dropna(subset=['data'], inplace=True)
    jogos_df_com_resultado = jogos_df_com_resultado.sort_values(by='data')
    
    times = pd.unique(jogos_df_com_resultado[['mandante.nome', 'visitante.nome']].values.ravel('K'))
    forma_geral = []

    for time in times:
        jogos_time = jogos_df_com_resultado[(jogos_df_com_resultado['mandante.nome'] == time) | (jogos_df_com_resultado['visitante.nome'] == time)]
        
        pontos = jogos_time.apply(lambda row: 3 if (row['mandante.nome'] == time and row['resultado'] == 1) or \
                                                  (row['visitante.nome'] == time and row['resultado'] == 2) else \
                                                  1 if row['resultado'] == 0 else 0, axis=1)
        gols_marcados = jogos_time.apply(lambda row: row['mandante.gols'] if row['mandante.nome'] == time else row['visitante.gols'], axis=1)
        gols_sofridos = jogos_time.apply(lambda row: row['visitante.gols'] if row['mandante.nome'] == time else row['mandante.gols'], axis=1)
        
        forma_time = pd.DataFrame({
            'id_jogo': jogos_time['id_jogo'],
            'time': time,
            f'pontos_ultimos_{num_jogos}': pontos.rolling(window=num_jogos, closed='left').sum(),
            f'gols_marcados_ultimos_{num_jogos}': gols_marcados.rolling(window=num_jogos, closed='left').mean(),
            f'gols_sofridos_ultimos_{num_jogos}': gols_sofridos.rolling(window=num_jogos, closed='left').mean(),
        })
        forma_geral.append(forma_time)

    df_forma = pd.concat(forma_geral)
    df_forma[f'saldo_gols_ultimos_{num_jogos}'] = df_forma[f'gols_marcados_ultimos_{num_jogos}'] - df_forma[f'gols_sofridos_ultimos_{num_jogos}']
    
    return df_forma

if __name__ == '__main__':
    # Carregar os datasets
    df_treino_limpo = pd.read_csv(os.path.join('processed', 'dataset_treinamento_limpo.csv'))
    df_jogos_completo = pd.read_csv(os.path.join('processed', 'jogos_processado.csv'))

    # --- CORREÇÃO APLICADA AQUI ---
    # 1. Definir a função para calcular o resultado
    def definir_resultado(row):
        if row['mandante.gols'] > row['visitante.gols']: return 1
        elif row['mandante.gols'] < row['visitante.gols']: return 2
        else: return 0
    
    # 2. Criar a coluna 'resultado' ANTES de chamar a função de forma
    df_jogos_completo['resultado'] = df_jogos_completo.apply(definir_resultado, axis=1)
    
    print("Calculando a forma recente dos times...")
    forma_times = adicionar_features_de_forma(df_jogos_completo)
    
    # Unir nomes dos times ao dataset de treino para o merge
    df_nomes_times = df_jogos_completo[['id_jogo', 'mandante.nome', 'visitante.nome']]
    df_treino_com_nomes = pd.merge(df_treino_limpo, df_nomes_times, on='id_jogo')
    
    # Unir as features de forma
    df_enriquecido = pd.merge(
        df_treino_com_nomes,
        forma_times,
        left_on=['id_jogo', 'mandante.nome'],
        right_on=['id_jogo', 'time'],
        how='left'
    ).rename(columns={col: f'mandante_{col}' for col in forma_times.columns if col not in ['id_jogo', 'time']})
    
    df_enriquecido = pd.merge(
        df_enriquecido,
        forma_times,
        left_on=['id_jogo', 'visitante.nome'],
        right_on=['id_jogo', 'time'],
        how='left'
    ).rename(columns={col: f'visitante_{col}' for col in forma_times.columns if col not in ['id_jogo', 'time']})
    
    df_enriquecido = df_enriquecido.drop(columns=['time_x', 'time_y', 'mandante.nome', 'visitante.nome'])
    df_enriquecido.dropna(inplace=True)

    os.makedirs('processed', exist_ok=True)
    ARQUIVO_SAIDA = os.path.join('processed', 'dataset_treinamento_final_enriquecido.csv')
    df_enriquecido.to_csv(ARQUIVO_SAIDA, index=False, encoding='utf-8-sig')

    print(f"\nDataset enriquecido com a forma dos times salvo como '{ARQUIVO_SAIDA}'")
    print(f"O novo dataset contém {df_enriquecido.shape[0]} jogos e {df_enriquecido.shape[1]} características.")
    print("Este dataset está pronto para ser usado para treinar um novo modelo.")