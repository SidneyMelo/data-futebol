import pandas as pd
import os

def criar_dataset_treinamento_robusto():
    """
    Cria o dataset de treinamento usando uma chave composta (time + número da camisa)
    para um cruzamento de dados mais preciso e abrangente.
    """
    arquivos_entrada = {
        'ratings': os.path.join('processed', 'jogadores_com_rating.csv'),
        'jogos': os.path.join('processed', 'jogos_processado.csv'),
        'escalacoes': os.path.join('processed', 'jogos_escalacoes.csv')
    }

    try:
        df_ratings = pd.read_csv(arquivos_entrada['ratings'])
        df_jogos = pd.read_csv(arquivos_entrada['jogos'])
        df_escalacoes = pd.read_csv(arquivos_entrada['escalacoes'])
    except FileNotFoundError as e:
        print(f"Erro: Arquivo não encontrado: {e.filename}. Execute os scripts anteriores.")
        return None

    print("Arquivos carregados. Iniciando a montagem robusta do dataset...")

    # --- 1. Preparar os dados para o merge com chave composta ---
    df_titulares = df_escalacoes[df_escalacoes['entrou_jogando'] == True].copy()
    
    # Padronizar os tipos de dados e nomes das colunas
    # No df_ratings
    df_ratings['Numero'] = pd.to_numeric(df_ratings['Numero'], errors='coerce')
    df_ratings.rename(columns={'Time': 'time', 'Numero': 'numero_camisa'}, inplace=True)
    
    # No df_titulares
    df_titulares['numero_camisa'] = pd.to_numeric(df_titulares['numero_camisa'], errors='coerce')
    
    # Remover linhas onde o número da camisa não é válido
    df_ratings.dropna(subset=['numero_camisa'], inplace=True)
    df_titulares.dropna(subset=['numero_camisa'], inplace=True)
    df_ratings['numero_camisa'] = df_ratings['numero_camisa'].astype(int)
    df_titulares['numero_camisa'] = df_titulares['numero_camisa'].astype(int)

    # --- 2. Realizar o MERGE com a chave composta ---
    df_escalacoes_com_rating = pd.merge(
        df_titulares,
        df_ratings,
        on=['time', 'numero_camisa'], # A NOVA CHAVE DE CRUZAMENTO
        how='left'
    )
    
    # Preencher ratings ausentes com a média da posição (fallback)
    df_escalacoes_com_rating['rating'] = df_escalacoes_com_rating.groupby('Posicao')['rating'].transform(
        lambda x: x.fillna(x.mean())
    )
    df_escalacoes_com_rating.dropna(subset=['rating'], inplace=True)

    # 3. Agregar as características por time em cada jogo
    def simplificar_posicao(pos):
        if pos == 'Goalkeeper': return 'Goleiro'
        if pos == 'Defender': return 'Defensor'
        if pos == 'Midfielder': return 'Meio-campo'
        if pos == 'Forward': return 'Atacante'
        return 'Outro'
    df_escalacoes_com_rating['Posicao_Simples'] = df_escalacoes_com_rating['Posicao'].apply(simplificar_posicao)

    agregacoes = {'rating': ['mean', 'max', 'min', 'std'], 'Idade': ['mean']}
    df_agregado = df_escalacoes_com_rating.groupby(['id_jogo', 'status_time']).agg(agregacoes).unstack()
    df_agregado.columns = ['_'.join(col).strip() for col in df_agregado.columns.values]

    df_agregado_posicao = df_escalacoes_com_rating.groupby(['id_jogo', 'status_time', 'Posicao_Simples'])['rating'].mean().unstack(level=['status_time', 'Posicao_Simples'])
    df_agregado_posicao.columns = ['_'.join(col).strip() for col in df_agregado_posicao.columns.values]
    
    df_features = pd.concat([df_agregado, df_agregado_posicao], axis=1).reset_index()

    # 4. Criar a variável alvo
    def definir_resultado(row):
        if row['mandante.gols'] > row['visitante.gols']: return 1
        elif row['mandante.gols'] < row['visitante.gols']: return 2
        else: return 0
    df_jogos['resultado'] = df_jogos.apply(definir_resultado, axis=1)
    df_resultados = df_jogos[['id_jogo', 'resultado']]

    # 5. Montar o Dataset Final
    df_treinamento = pd.merge(df_resultados, df_features, on='id_jogo', how='inner')
    df_treinamento.fillna(0, inplace=True)
    
    print("Dataset de treinamento montado com sucesso!")
    return df_treinamento


if __name__ == '__main__':
    dataset_treinamento = criar_dataset_treinamento_robusto()

    if dataset_treinamento is not None:
        os.makedirs('processed', exist_ok=True)
        ARQUIVO_SAIDA = os.path.join('processed', 'dataset_treinamento.csv')
        dataset_treinamento.to_csv(ARQUIVO_SAIDA, index=False, encoding='utf-8-sig')
        print(f"\nPROCESSO FINALIZADO! O dataset foi salvo como '{ARQUIVO_SAIDA}'")
        print(f"O dataset contém {dataset_treinamento.shape[0]} jogos (linhas) e {dataset_treinamento.shape[1]} características (colunas).")
        print("\nPrévia:")
        print(dataset_treinamento.head())