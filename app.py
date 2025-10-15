import difflib
import os
import re
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from textwrap import dedent
from unidecode import unidecode

# --- Configuração da Página ---
st.set_page_config(
    page_title="Projeto Final - Machine Learning Aplicado I",
    page_icon="⚽",
    layout="wide"
)

DATA_DIR = Path("data")
PROCESSED_DIR = Path("processed")
RESULTS_DIR = Path("results")
PLOTS_DIR = RESULTS_DIR / "plots"
CONFUSION_DIR = RESULTS_DIR / "confusion_matrices"
TABLES_DIR = RESULTS_DIR / "tables"


def render_card_probabilidade(nome, url, valor):
    escudo_html = (
        f'<img src="{url}" width="42" height="42" style="border-radius:50%; border:1px solid rgba(255,255,255,0.25); background:#fff; margin-right:0.75rem;">'
        if url else ""
    )
    header_html = f"{escudo_html}<span>{nome}</span>"
    return dedent(f"""
    <div class="prob-card">
        <div class="prob-card-header">{header_html}</div>
        <div class="prob-card-value">{valor}</div>
    </div>
    """).strip()


def carregar_escudos_times():
    escudos_path_json = PROCESSED_DIR / "times_escudo.json"
    escudos_path_csv = PROCESSED_DIR / "times_escudo.csv"

    registros = []
    if escudos_path_json.exists():
        try:
            registros = json.loads(escudos_path_json.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            registros = []
    if not registros and escudos_path_csv.exists():
        try:
            registros = pd.read_csv(escudos_path_csv).to_dict("records")
        except Exception:
            registros = []

    mapa = {}
    for item in registros:
        nome = (item.get("nome") or "").strip()
        url = (item.get("url_escudo") or "").strip()
        if not nome:
            continue
        chave = unidecode(nome.lower())
        mapa[chave] = url
    return registros, mapa


def buscar_url_escudo(nome_time, mapa_escudos):
    if not nome_time:
        return ""
    chave = unidecode(nome_time.lower())
    if chave in mapa_escudos:
        return mapa_escudos[chave]
    alternativas = difflib.get_close_matches(chave, mapa_escudos.keys(), n=1, cutoff=0.8)
    if alternativas:
        return mapa_escudos[alternativas[0]]
    return ""


def parse_stat(stat):
    if isinstance(stat, (int, float)):
        return float(stat)
    if not isinstance(stat, str):
        return 0.0
    stat = stat.strip()
    percent_match = re.search(r'(\d+\.?\d*)\s*%', stat)
    if percent_match:
        return float(percent_match.group(1)) / 100.0
    main_number_match = re.search(r'(\d+\.?\d*)', stat)
    if main_number_match:
        return float(main_number_match.group(1))
    return 0.0

# --- Funções da Pipeline ---

@st.cache_data
def carregar_dados_com_fotos():
    """
    Carrega todos os dataframes, padroniza os nomes dos times e usa uma busca hierárquica
    robusta para encontrar as fotos dos jogadores.
    """
    try:
        df_ratings = pd.read_csv(os.path.join('processed', 'jogadores_com_rating.csv'))
        df_jogos_historico = pd.read_csv(os.path.join('processed', 'jogos_processado.csv'))
        df_treino_cols = pd.read_csv(os.path.join('processed', 'dataset_com_features_diferenca.csv')).drop(['id_jogo', 'resultado'], axis=1).columns
        df_fotos_unicas = pd.read_csv(os.path.join('processed', 'jogadores_unicos.csv'))

        TEAM_NAME_MAP = {
            'america fc saf': 'América Mineiro',
            'athletico paranaense': 'Athletico-PR', 'athletico-pr': 'Athletico-PR',
            'atletico goianiense': 'Atlético Goianiense',
            'atletico mineiro saf': 'Atlético Mineiro', 'atletico mineiro': 'Atlético Mineiro', 'atletico-mg': 'Atlético Mineiro',
            'botafogo': 'Botafogo',
            'ceara sc': 'Ceará',
            'corinthians': 'Corinthians',
            'criciuma': 'Criciúma',
            'cruzeiro saf': 'Cruzeiro', 'cruzeiro': 'Cruzeiro',
            'cuiaba': 'Cuiabá',
            'ec bahia saf': 'Bahia', 'bahia': 'Bahia',
            'ec juventude': 'Juventude', 'juventude': 'Juventude',
            'ec vitoria': 'Vitória', 'vitoria': 'Vitória',
            'flamengo': 'Flamengo',
            'fluminense': 'Fluminense',
            'fortaleza ec saf': 'Fortaleza', 'fortaleza': 'Fortaleza',
            'gremio': 'Grêmio',
            'internacional': 'Internacional',
            'palmeiras': 'Palmeiras',
            'red bull bragantino': 'RB Bragantino', 'bragantino-sp': 'RB Bragantino',
            'santos fc': 'Santos', 'santos': 'Santos',
            'sao paulo': 'São Paulo',
            'vasco da gama s.a.f.': 'Vasco da Gama', 'vasco da gama saf': 'Vasco da Gama', 'vasco': 'Vasco da Gama'
        }

        def limpar_e_normalizar(texto):
            if not isinstance(texto, str): return ""
            texto = re.sub(r'^\d{1,2}\s*-\s*', '', texto)
            texto = unidecode(texto.lower().strip())
            return texto
        
        def padronizar_nome_time(nome_time):
            nome_norm = limpar_e_normalizar(nome_time)
            # Retorna o nome original padronizado, não o normalizado
            return TEAM_NAME_MAP.get(nome_norm, nome_time)

        # 1. Padronizar nomes de times em todos os dataframes
        df_ratings['Time'] = df_ratings['Time'].apply(padronizar_nome_time)
        df_fotos_unicas['time'] = df_fotos_unicas['time'].apply(padronizar_nome_time)
        df_jogos_historico['mandante.nome'] = df_jogos_historico['mandante.nome'].apply(padronizar_nome_time)
        df_jogos_historico['visitante.nome'] = df_jogos_historico['visitante.nome'].apply(padronizar_nome_time)

        # 2. Preparar o dataframe de fotos para mapeamento
        df_fotos_unicas['nome_norm'] = df_fotos_unicas['nome'].apply(limpar_e_normalizar)
        df_fotos_unicas['apelido_norm'] = df_fotos_unicas['apelido'].apply(limpar_e_normalizar)
        df_fotos_unicas['numero_camisa'] = pd.to_numeric(df_fotos_unicas['numero_camisa'], errors='coerce').fillna(0).astype(int)
        df_fotos_unicas.dropna(subset=['foto'], inplace=True)
        
        # 3. Criar mapas de busca otimizados
        map_by_number = df_fotos_unicas.drop_duplicates(subset=['time', 'numero_camisa']).set_index(['time', 'numero_camisa'])['foto']
        map_by_name = df_fotos_unicas.drop_duplicates(subset=['time', 'nome_norm']).set_index(['time', 'nome_norm'])['foto']
        map_by_nickname = df_fotos_unicas.dropna(subset=['apelido_norm']).drop_duplicates(subset=['time', 'apelido_norm']).set_index(['time', 'apelido_norm'])['foto']
        
        # 4. Preparar o dataframe de ratings para a busca
        df_ratings_com_fotos = df_ratings.copy()
        df_ratings_com_fotos['Nome_norm'] = df_ratings_com_fotos['Nome'].apply(limpar_e_normalizar)
        df_ratings_com_fotos['Numero'] = pd.to_numeric(df_ratings_com_fotos['Numero'], errors='coerce').fillna(0).astype(int)

        # 5. Função de busca hierárquica
        def encontrar_foto_robusto(row):
            time_jogador = row['Time']
            nome_norm = row['Nome_norm']
            numero = row['Numero']
            placeholder_url = 'https://cdn-icons-png.flaticon.com/512/847/847969.png'

            # Tentativa 1: Time (exato) + Número (exato)
            if numero > 0:
                foto = map_by_number.get((time_jogador, numero))
                if pd.notna(foto): return foto

            # Tentativa 2: Time (exato) + Nome/Apelido (exato)
            foto = map_by_name.get((time_jogador, nome_norm))
            if pd.notna(foto): return foto
            
            foto = map_by_nickname.get((time_jogador, nome_norm))
            if pd.notna(foto): return foto

            # Tentativa 3: Lógica "subset de palavras"
            mapa_time_filtrado = df_fotos_unicas[df_fotos_unicas['time'] == time_jogador]
            search_words = set(nome_norm.split())
            if not search_words: # Evita erro se o nome for vazio
                print(f"\n--- [FALHA] Nome inválido para: {row['Nome']} ({time_jogador}) ---")
                return placeholder_url

            for _, map_row in mapa_time_filtrado.iterrows():
                if pd.notna(map_row['nome_norm']) and search_words.issubset(set(map_row['nome_norm'].split())):
                    return map_row['foto']
                if pd.notna(map_row['apelido_norm']) and search_words.issubset(set(map_row['apelido_norm'].split())):
                    return map_row['foto']
            
            print(f"\n--- [FALHA] Não foi encontrada foto para: {row['Nome']} ({time_jogador}) | Num: {numero} ---")
            print(f"--- Chaves normalizadas usadas: time='{time_jogador}', nome='{nome_norm}' ---")
            return placeholder_url

        df_ratings_com_fotos['foto'] = df_ratings_com_fotos.apply(encontrar_foto_robusto, axis=1)
        df_ratings_com_fotos.drop(columns=['Nome_norm'], inplace=True)
        
        return df_ratings_com_fotos, df_jogos_historico, df_treino_cols

    except FileNotFoundError as e:
        st.error(f"Erro ao carregar ficheiro de dados: {e.filename}. Verifique se todos os ficheiros necessários estão na pasta (incluindo jogadores_unicos.csv).")
        return None, None, None

@st.cache_resource
def carregar_modelo_e_scaler():
    """Carrega o modelo e o padronizador de forma otimizada."""
    try:
        model = joblib.load(os.path.join('models', 'model_rede_neural_otimizado.joblib'))
        scaler = joblib.load(os.path.join('models', 'padronizador_scaler.joblib'))
        return model, scaler
    except FileNotFoundError as e:
        st.error(f"Erro ao carregar ficheiro de modelo: {e.filename}. Verifique se os ficheiros .joblib estão na pasta.")
        return None, None
        
# ... (As funções de cálculo da pipeline 'calcular_features_da_escalacao', 'calcular_features_de_forma', 'prever_jogo' permanecem as mesmas) ...
def calcular_features_da_escalacao(escalacao_nomes, df_ratings_completo):
    df_escalacao = df_ratings_completo[df_ratings_completo['Nome'].isin(escalacao_nomes)].copy()
    if df_escalacao.empty: return {'rating_mean': 0, 'rating_max': 0, 'rating_min': 0, 'rating_std': 0, 'Idade_mean': 0, 'rating_Atacante': 0, 'rating_Defensor': 0, 'rating_Goleiro': 0, 'rating_Meio-campo': 0, 'rating_Outro': 0}
    def simplificar_posicao(pos):
        if pos == 'Goalkeeper': return 'Goleiro'
        if pos == 'Defender': return 'Defensor'
        if pos == 'Midfielder': return 'Meio-campo'
        if pos == 'Forward': return 'Atacante'
        return 'Outro'
    df_escalacao['Posicao_Simples'] = df_escalacao['Posicao'].apply(simplificar_posicao)
    features = {'rating_mean': df_escalacao['rating'].mean(),'rating_max': df_escalacao['rating'].max(),'rating_min': df_escalacao['rating'].min(),'rating_std': df_escalacao['rating'].std(),'Idade_mean': df_escalacao['Idade'].mean()}
    rating_pos = df_escalacao.groupby('Posicao_Simples')['rating'].mean()
    for pos in ['Atacante', 'Defensor', 'Goleiro', 'Meio-campo', 'Outro']: features[f'rating_{pos}'] = rating_pos.get(pos, 0)
    return features

def calcular_features_de_forma(time_nome, df_jogos_historico, num_jogos=5):
    df_jogos_historico['data'] = pd.to_datetime(df_jogos_historico['data'], errors='coerce', dayfirst=True)
    df_jogos_historico.dropna(subset=['data'], inplace=True)
    df_jogos_historico = df_jogos_historico.sort_values(by='data', ascending=False)
    jogos_time = df_jogos_historico[(df_jogos_historico['mandante.nome'] == time_nome) | (df_jogos_historico['visitante.nome'] == time_nome)].head(num_jogos)
    if jogos_time.empty: return {f'pontos_ultimos_{num_jogos}': 0, f'gols_marcados_ultimos_{num_jogos}': 0, f'gols_sofridos_ultimos_{num_jogos}': 0, f'saldo_gols_ultimos_{num_jogos}': 0}
    def definir_resultado(row):
        if row['mandante.gols'] > row['visitante.gols']: return 1
        elif row['mandante.gols'] < row['visitante.gols']: return 2
        else: return 0
    jogos_time['resultado'] = jogos_time.apply(definir_resultado, axis=1)
    pontos = jogos_time.apply(lambda row: 3 if (row['mandante.nome'] == time_nome and row['resultado'] == 1) or (row['visitante.nome'] == time_nome and row['resultado'] == 2) else 1 if row['resultado'] == 0 else 0, axis=1).sum()
    gols_marcados = jogos_time.apply(lambda row: row['mandante.gols'] if row['mandante.nome'] == time_nome else row['visitante.gols'], axis=1).mean()
    gols_sofridos = jogos_time.apply(lambda row: row['visitante.gols'] if row['mandante.nome'] == time_nome else row['mandante.gols'], axis=1).mean()
    return {f'pontos_ultimos_{num_jogos}': pontos, f'gols_marcados_ultimos_{num_jogos}': gols_marcados, f'gols_sofridos_ultimos_{num_jogos}': gols_sofridos, f'saldo_gols_ultimos_{num_jogos}': gols_marcados - gols_sofridos}

def prever_jogo(time_mandante_nome, escalacao_mandante, time_visitante_nome, escalacao_visitante, df_ratings, df_jogos_historico, df_treino_cols, model, scaler):
    features_escalacao_mandante = calcular_features_da_escalacao(escalacao_mandante, df_ratings)
    features_escalacao_visitante = calcular_features_da_escalacao(escalacao_visitante, df_ratings)
    features_forma_mandante = calcular_features_de_forma(time_mandante_nome, df_jogos_historico)
    features_forma_visitante = calcular_features_de_forma(time_visitante_nome, df_jogos_historico)
    vetor_features = {}
    for chave, valor in features_escalacao_mandante.items(): vetor_features[f'{chave}_mandante'] = valor
    for chave, valor in features_forma_mandante.items(): vetor_features[f'mandante_{chave}'] = valor
    for chave, valor in features_escalacao_visitante.items(): vetor_features[f'{chave}_visitante'] = valor
    for chave, valor in features_forma_visitante.items(): vetor_features[f'visitante_{chave}'] = valor
    df_jogo = pd.DataFrame([vetor_features], columns=df_treino_cols)
    df_jogo.fillna(0, inplace=True)
    dados_padronizados = scaler.transform(df_jogo)
    probabilidades = model.predict_proba(dados_padronizados)[0]
    return {'Empate': round(probabilidades[0] * 100, 2), 'Vitória do Mandante': round(probabilidades[1] * 100, 2), 'Vitória do Visitante': round(probabilidades[2] * 100, 2)}


# --- Função para gerar o Campo de Futebol ---
def gerar_campo_html(escalacao_mandante_df, escalacao_visitante_df):
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>
        body {{ margin: 0; padding: 0; }}
        .campo {{
            background-image: url('https://upload.wikimedia.org/wikipedia/commons/thumb/8/82/Soccer_Field_Transparant.svg/2048px-Soccer_Field_Transparant.svg.png');
            background-size: cover; 
            background-position: center; 
            background-repeat: no-repeat;
            width: 100%; 
            height: 100%;
            position: absolute; 
            top: 0; 
            left: 0; 
            border-radius: 12px;
        }}
        .jogador-botao {{
            position: absolute; transform: translate(-50%, -50%); width: 70px; height: 70px;
            border-radius: 50%; background-size: cover; background-position: center;
            border: 3px solid white; box-shadow: 0 4px 8px rgba(0,0,0,0.4); display: flex;
            flex-direction: column; justify-content: flex-end; align-items: center;
            color: white; text-align: center;
        }}
        .jogador-info {{
            font-size: 10px; font-family:sans-serif; font-weight: bold; background-color: rgba(0,0,0,0.6);
            width: 100%; border-bottom-left-radius: 35px; border-bottom-right-radius: 35px;
            padding-bottom: 2px;
        }}
        .mandante {{ border-color: #FF4B4B; }}
        .visitante {{ border-color: #1E90FF; }}
    </style>
    </head>
    <body>
    <div class="campo">
    """
    
    def simplificar_posicao(pos):
        if pos == 'Goalkeeper': return 'Goalkeeper'
        if pos == 'Defender': return 'Defender'
        if pos == 'Midfielder': return 'Midfielder'
        if pos == 'Forward': return 'Forward'
        return 'Outro'
        
    def gerar_posicoes_html(df_escalacao, is_mandante):
        jogadores_por_pos = {
            'Goalkeeper': [], 'Defender': [], 'Midfielder': [], 'Forward': [], 'Outro': []
        }
        for _, jogador in df_escalacao.iterrows():
            pos_cat = simplificar_posicao(jogador['Posicao'])
            jogadores_por_pos[pos_cat].append(jogador)
            
        posicoes_verticais = {
            'Goalkeeper': 15, 'Defender': 30, 'Midfielder': 50, 'Forward': 70, 'Outro': 85
        }
        
        team_html = ""
        cor_borda = "mandante" if is_mandante else "visitante"

        for pos, top_percent in posicoes_verticais.items():
            jogadores = jogadores_por_pos[pos]
            num_jogadores = len(jogadores)
            if num_jogadores == 0:
                continue
            
            espacamento = 100 / (num_jogadores + 1)
            
            for i, jogador in enumerate(jogadores):
                left_percent = (i + 1) * espacamento
                # Ajusta 'top' para metade superior (mandante) ou inferior (visitante)
                top_final = top_percent / 2 if is_mandante else 100 - (top_percent / 2)

                team_html += f"""
                <div class="jogador-botao {cor_borda}" style="top: {top_final}%; left: {left_percent}%; background-image: url('{jogador['foto']}')">
                    <div class="jogador-info">{jogador['Nome'].split()[0]}<br>{jogador['rating']:.2f}</div>
                </div>
                """
        return team_html

    html += gerar_posicoes_html(escalacao_mandante_df, is_mandante=True)
    html += gerar_posicoes_html(escalacao_visitante_df, is_mandante=False)
        
    html += """
    </div>
    </body>
    </html>
    """
    return html

def formatar_nome_confusao(confusion_path):
    nome = Path(confusion_path).stem
    nome = nome.replace("_confusao_normalizada", "").replace("_confusao", "")
    nome = nome.replace("_", " ")
    nome = re.sub(r"\s+", " ", nome).strip()
    return nome.title()

def gerar_cards_estatisticas(stats_dict):
    labels = {
        'times_coletados': "Times coletados",
        'jogadores_coletados': "Jogadores catalogados",
        'jogos_processados': "Jogos com detalhes",
        'linhas_dataset_bruto': "Linhas do dataset bruto",
        'colunas_dataset_bruto': "Colunas do dataset bruto"
    }
    cards = [
        f"""
        <div class="stat-card">
            <div class="stat-value">{stats_dict[chave]:,}</div>
            <div class="stat-label">{labels[chave]}</div>
        </div>
        """.strip()
        for chave in labels.keys() if chave in stats_dict
    ]
    if not cards:
        return ""
    style = """
    <style>
        .stat-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 1rem;
            margin: 1.5rem 0 0.5rem 0;
        }
        .stat-card {
            background: linear-gradient(145deg, #1f2933, #11161c);
            border-radius: 12px;
            padding: 1rem;
            border: 1px solid rgba(255, 255, 255, 0.08);
            box-shadow: 0 6px 16px rgba(0, 0, 0, 0.35);
            color: #eef2f6;
            text-align: center;
        }
        .stat-card .stat-value {
            font-size: 1.75rem;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }
        .stat-card .stat-label {
            font-size: 0.9rem;
            letter-spacing: 0.02em;
            text-transform: uppercase;
            opacity: 0.85;
        }
    </style>
    """
    return style + f'<div class="stat-grid">{"".join(cards)}</div>'

def gerar_visao_rating():
    style = """
    <style>
        .feature-panels {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 1.25rem;
            margin-top: 1.25rem;
        }
        .feature-panel {
            background: #111827;
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 14px;
            padding: 1rem 1.1rem;
            box-shadow: 0 4px 14px rgba(0,0,0,0.35);
            color: #e5e7eb;
        }
        .feature-panel h4 {
            margin: 0 0 0.75rem 0;
            font-size: 1.05rem;
        }
        .feature-panel ul {
            margin: 0;
            padding-left: 1.1rem;
            font-size: 0.92rem;
            line-height: 1.4;
        }
        .feature-highlight {
            background: linear-gradient(135deg, #1d4ed8, #0d9488);
            color: #f8fafc;
            padding: 1.2rem;
            border-radius: 14px;
            margin-top: 1.25rem;
            box-shadow: 0 6px 18px rgba(13,148,136,0.35);
        }
        .feature-highlight strong {
            display: block;
            font-size: 1.1rem;
            margin-bottom: 0.4rem;
        }
    </style>
    """
    content = """
    <div class="feature-panels">
        <div class="feature-panel">
            <h4>Rating por posição</h4>
            <ul>
                <li><strong>Atacantes:</strong> gols/90, assistências/90, passes-chave/90, conversão de chutes, duelos ganhos.</li>
                <li><strong>Meias:</strong> passes-chave/90, passes certos, assistências/90, desarmes/90, gols/90.</li>
                <li><strong>Defensores/Goleiros:</strong> desarmes/90, duelos ganhos, passes certos, passes-chave.</li>
            </ul>
        </div>
        <div class="feature-panel">
            <h4>Forma recente</h4>
            <ul>
                <li>Pontos conquistados nos últimos 5 jogos.</li>
                <li>Médias de gols marcados e sofridos no recorte recente.</li>
                <li>Saldo de gols e consistência defensiva/ofensiva.</li>
            </ul>
        </div>
        <div class="feature-panel">
            <h4>Diferença de forças</h4>
            <ul>
                <li>Comparação direta de médias de rating por time.</li>
                <li>Avaliação das métricas por posição (ex.: força do meio-campo vs defesa adversária).</li>
                <li>Indicadores de experiência (idade média) e equilíbrio da escalação.</li>
            </ul>
        </div>
    </div>
    <div class="feature-highlight">
        <strong>Como o rating é calculado?</strong>
        Estatísticas “por 90 minutos” são normalizadas e combinadas com pesos específicos para cada posição,
        garantindo que atacantes, meias, defensores e goleiros sejam avaliados pelos atributos mais relevantes
        às suas funções.
    </div>
    """
    return style + content

@st.cache_data
def carregar_resumo_coleta():
    resumo = {
        'stats': {},
        'raw_times_sample': None,
        'raw_jogadores_sample': None,
        'dataset_bruto_sample': None
    }

    raw_path = DATA_DIR / "banco_de_dados_jogadores.json"
    if raw_path.exists():
        try:
            raw_data = json.loads(raw_path.read_text(encoding="utf-8"))
            resumo['stats']['times_coletados'] = len(raw_data)
            resumo['stats']['jogadores_coletados'] = sum(len(time.get('Jogadores', [])) for time in raw_data)

            df_times_raw = pd.DataFrame(raw_data)
            cols_times = [col for col in ['Time', 'Posicao', 'J', 'V', 'E', 'D', 'SG', 'Gols', 'Ultimos_5', 'Pts'] if col in df_times_raw.columns]
            if cols_times:
                resumo['raw_times_sample'] = df_times_raw[cols_times].head(5)

            df_jogadores_raw = pd.json_normalize(raw_data, record_path='Jogadores', meta=['Time'])
            if 'Estatisticas_Individuais.Average_Sofascore_Rating' in df_jogadores_raw.columns:
                df_jogadores_raw = df_jogadores_raw.rename(columns={'Estatisticas_Individuais.Average_Sofascore_Rating': 'Rating Sofascore'})
            preferred_player_cols = ['Time', 'Nome', 'Posicao', 'Numero', 'Idade', 'Rating Sofascore', 'Nacionalidade']
            cols_players = [col for col in preferred_player_cols if col in df_jogadores_raw.columns]
            if cols_players:
                resumo['raw_jogadores_sample'] = df_jogadores_raw[cols_players].head(5)
        except (json.JSONDecodeError, KeyError, ValueError):
            pass

    jogos_path = PROCESSED_DIR / "jogos_processado.csv"
    if jogos_path.exists():
        try:
            df_jogos = pd.read_csv(jogos_path)
            resumo['stats']['jogos_processados'] = df_jogos.shape[0]
        except (pd.errors.ParserError, FileNotFoundError):
            pass

    dataset_bruto_path = PROCESSED_DIR / "dataset_treinamento.csv"
    if dataset_bruto_path.exists():
        try:
            df_dataset_bruto = pd.read_csv(dataset_bruto_path)
            linhas, colunas = df_dataset_bruto.shape
            resumo['stats']['linhas_dataset_bruto'] = linhas
            resumo['stats']['colunas_dataset_bruto'] = colunas
            resumo['dataset_bruto_sample'] = df_dataset_bruto.head(5)
        except (pd.errors.ParserError, FileNotFoundError):
            pass

    return resumo

@st.cache_data
def carregar_amostras_features():
    amostras = {}

    # Amostra de rating
    raw_path = DATA_DIR / "banco_de_dados_jogadores.json"
    if raw_path.exists():
        try:
            raw_data = json.loads(raw_path.read_text(encoding="utf-8"))
            df_raw = pd.DataFrame(raw_data).explode('Jogadores').reset_index(drop=True)
            df_jogadores = pd.json_normalize(df_raw['Jogadores'])
            df_jogadores['Time'] = df_raw['Time']

            stats_cols = [col for col in df_jogadores.columns if col.startswith('Estatisticas_Individuais.')]
            for col in stats_cols:
                df_jogadores[col] = df_jogadores[col].apply(parse_stat)

            minutes_col = 'Estatisticas_Individuais.Matches.Total_minutes_played'
            if minutes_col in df_jogadores.columns:
                minutes_played = df_jogadores[minutes_col].replace({0: np.nan})
            else:
                minutes_played = pd.Series(np.nan, index=df_jogadores.index)

            gols_total = df_jogadores['Estatisticas_Individuais.Attacking.Goals'] if 'Estatisticas_Individuais.Attacking.Goals' in df_jogadores else 0
            assist_total = df_jogadores['Estatisticas_Individuais.Passing.Assists'] if 'Estatisticas_Individuais.Passing.Assists' in df_jogadores else 0
            tackles_game = df_jogadores['Estatisticas_Individuais.Defending.Tackles_per_game'] if 'Estatisticas_Individuais.Defending.Tackles_per_game' in df_jogadores else 0
            key_passes_total = df_jogadores['Estatisticas_Individuais.Passing.Key_passes'] if 'Estatisticas_Individuais.Passing.Key_passes' in df_jogadores else 0

            df_jogadores['goals_per90'] = (gols_total / minutes_played) * 90
            df_jogadores['assists_per90'] = (assist_total / minutes_played) * 90
            df_jogadores['tackles_per90'] = (
                tackles_game * (minutes_played / 90) / minutes_played
            ) * 90
            df_jogadores['key_passes_per90'] = (
                key_passes_total * (minutes_played / 90) / minutes_played
            ) * 90
            df_jogadores.replace([np.inf, -np.inf], np.nan, inplace=True)
            df_jogadores.fillna(0, inplace=True)

            stats_to_normalize = [
                'goals_per90',
                'assists_per90',
                'tackles_per90',
                'key_passes_per90',
                'Estatisticas_Individuais.Attacking.Goal_conversion',
                'Estatisticas_Individuais.Other_(per_game).Total_duels_won',
                'Estatisticas_Individuais.Passing.Accurate_passes'
            ]

            for stat in stats_to_normalize:
                if stat not in df_jogadores.columns:
                    continue
                min_val = df_jogadores[stat].min()
                max_val = df_jogadores[stat].max()
                if (max_val - min_val) > 0:
                    df_jogadores[f'{stat}_norm'] = (df_jogadores[stat] - min_val) / (max_val - min_val)
                else:
                    df_jogadores[f'{stat}_norm'] = 0.0

            pesos = {
                'Forward': {
                    'goals_per90_norm': 0.15,
                    'Estatisticas_Individuais.Attacking.Goal_conversion_norm': 0.20,
                    'key_passes_per90_norm': 0.20,
                    'Estatisticas_Individuais.Other_(per_game).Total_duels_won_norm': 0.15,
                    'assists_per90_norm': 0.15
                },
                'Midfielder': {
                    'key_passes_per90_norm': 0.30,
                    'Estatisticas_Individuais.Passing.Accurate_passes_norm': 0.25,
                    'assists_per90_norm': 0.20,
                    'tackles_per90_norm': 0.15,
                    'goals_per90_norm': 0.10
                },
                'Defender': {
                    'tackles_per90_norm': 0.40,
                    'Estatisticas_Individuais.Other_(per_game).Total_duels_won_norm': 0.30,
                    'Estatisticas_Individuais.Passing.Accurate_passes_norm': 0.20,
                    'key_passes_per90_norm': 0.10
                }
            }
            pesos['Goalkeeper'] = pesos['Defender']

            def calcular_rating_bruto(row):
                pesos_posicao = pesos.get(row['Posicao'], pesos['Midfielder'])
                total = 0.0
                for stat_norm, peso in pesos_posicao.items():
                    total += row.get(stat_norm, 0.0) * peso
                return total

            df_jogadores['rating_bruto'] = df_jogadores.apply(calcular_rating_bruto, axis=1)
            df_jogadores['rating'] = 1 + (df_jogadores['rating_bruto'] * 9)

            df_sample = df_jogadores.sort_values(by='rating', ascending=False).head(1)
            if not df_sample.empty:
                sample = df_sample.iloc[0]
                label_map = {
                    'goals_per90_norm': 'Gols/90',
                    'assists_per90_norm': 'Assistências/90',
                    'tackles_per90_norm': 'Desarmes/90',
                    'key_passes_per90_norm': 'Passes-chave/90',
                    'Estatisticas_Individuais.Attacking.Goal_conversion_norm': 'Conversão de finalizações',
                    'Estatisticas_Individuais.Other_(per_game).Total_duels_won_norm': 'Duelos ganhos',
                    'Estatisticas_Individuais.Passing.Accurate_passes_norm': 'Passes certos'
                }
                componentes = []
                pesos_posicao = pesos.get(sample['Posicao'], pesos['Midfielder'])
                for stat_norm, peso in pesos_posicao.items():
                    valor_norm = float(sample.get(stat_norm, 0.0))
                    base_col = stat_norm.replace('_norm', '')
                    valor_bruto = float(sample.get(base_col, 0.0))
                    componentes.append({
                        'Atributo': label_map.get(stat_norm, base_col.split('.')[-1].replace('_', ' ').title()),
                        'Valor bruto': valor_bruto,
                        'Valor normalizado': valor_norm,
                        'Peso': peso,
                        'Peso × valor norm.': valor_norm * peso
                    })
                rating_final = 1 + 9 * sum(item['Peso × valor norm.'] for item in componentes)
                amostras['rating'] = {
                    'jogador': sample.get('Nome', 'Jogador'),
                    'posicao': sample.get('Posicao', 'Posição'),
                    'rating_final': rating_final,
                    'componentes': componentes
                }
        except Exception:
            pass

    dataset_path = PROCESSED_DIR / "dataset_com_features_diferenca.csv"
    if dataset_path.exists():
        try:
            df_feat = pd.read_csv(dataset_path)
            if not df_feat.empty:
                sample_feat = df_feat.iloc[0]
                forma = {}
                for campo in ['pontos', 'gols_marcados', 'gols_sofridos', 'saldo_gols']:
                    mandante_col = f'mandante_{campo}_ultimos_5'
                    visitante_col = f'visitante_{campo}_ultimos_5'
                    diff_col = f'diferenca_{campo}_ultimos_5'
                    if mandante_col in sample_feat and visitante_col in sample_feat:
                        forma[campo] = {
                            'Mandante': float(sample_feat[mandante_col]),
                            'Visitante': float(sample_feat[visitante_col]),
                            'Diferença': float(sample_feat.get(diff_col, 0.0))
                        }
                diferencas = {}
                for campo in ['rating_mean', 'rating_max', 'idade_mean', 'pontos_ultimos_5', 'saldo_gols_ultimos_5']:
                    col = f'diferenca_{campo}'
                    if col in sample_feat:
                        diferencas[col] = float(sample_feat[col])
                amostras['forma'] = forma
                amostras['diferencas'] = diferencas
        except Exception:
            pass

    return amostras

# --- Carregar Dados e Modelos ---
DF_RATINGS, DF_JOGOS_HISTORICO, DF_TREINO_COLS = carregar_dados_com_fotos()
MODEL, SCALER = carregar_modelo_e_scaler()

# --- Interface do Usuário ---
st.title("Projeto Final - Machine Learning Aplicado I ⚽")
st.markdown("Escale os times, posicione os jogadores em campo e veja a previsão do resultado com base em nosso modelo de Machine Learning.")

if DF_RATINGS is not None and MODEL is not None:
    tab_apresentacao, tab_predicao = st.tabs(["Apresentação", "Predição"])

    with tab_apresentacao:
        resumo_coleta = carregar_resumo_coleta()
        st.markdown("![Logo UEA](https://www.uea.edu.br/wp-content/uploads/2024/03/uea_01.svg)", width=300)
        st.header("Prevendo Resultados do Brasileirão com Machine Learning")
        st.markdown("")
        st.markdown("""
                    **Equipe:**
                    > Alexandra Amaro de Lima  
                        Carlos Alberto Mota  
                        Edney Farias da Silva  
                        Maria Juliana Monte  
                        Sidney Vitor Melo do Nascimento  """)
        st.markdown(
            "**O que fizemos:** Desenvolvemos uma solução completa de Machine Learning, da coleta ao aplicativo, "
            "para prever resultados do Brasileirão."
        )
        st.divider()

        st.subheader("O Problema e Nosso Objetivo")
        st.markdown(
            """
            - **Desafio:** Prever resultados de futebol é difícil devido à variabilidade elevada e ao fator sorte.
            - **Pergunta norteadora:** É viável, com dados públicos e Machine Learning, estimar vitória do mandante, empate ou vitória do visitante?
            - **Objetivo:** Construir um pipeline ponta a ponta que:
                - Coleta e prepara dados confiáveis.
                - Treina e otimiza múltiplos modelos.
                - Entrega uma aplicação prática para o usuário final.
            """
        )
        st.divider()

        st.subheader("Coleta de Dados e Construção do Dataset")
        st.markdown(
            """
            - Não existia um dataset pronto; construímos tudo do zero.
            - **Fontes principais:**
                - Sofascore: estatísticas detalhadas de times e jogadores.
                - API da CBF: dados oficiais de jogos, rodadas e escalações.
            - **Processo resumido:** web scraping robusto percorreu centenas de páginas, consolidando tabelas,
              informações de cada time e dados individuais dos atletas, gerando um dataset exclusivo com mais de 100 features por jogo.
            """
        )
        stats_resumo = resumo_coleta.get('stats', {})
        if stats_resumo:
            cards_html = gerar_cards_estatisticas(stats_resumo)
            if cards_html:
                st.markdown(cards_html, unsafe_allow_html=True)

        raw_times_sample = resumo_coleta.get('raw_times_sample')
        if raw_times_sample is not None:
            st.caption("Amostra das estatísticas brutas coletadas por equipe (fonte: Sofascore / CBF).")
            st.dataframe(raw_times_sample, use_container_width=True)

        raw_jogadores_sample = resumo_coleta.get('raw_jogadores_sample')
        if raw_jogadores_sample is not None:
            st.caption("Exemplo de jogadores coletados com dados básicos e rating original.")
            st.dataframe(raw_jogadores_sample, use_container_width=True)

        dataset_bruto_sample = resumo_coleta.get('dataset_bruto_sample')
        if dataset_bruto_sample is not None:
            st.caption("Amostra do dataset bruto montado a partir da raspagem e engenharia inicial.")
            st.dataframe(dataset_bruto_sample, use_container_width=True)

        st.markdown(
            """
            **Processo de limpeza e preparação:** padronizamos nomes de clubes e jogadores, tratamos dados faltantes
            (idade, posições e ratings), convertendo formatos inconsistentes de gols/saldos e garantindo tipos numéricos
            coerentes para todas as features antes da modelagem.
            """
        )
        st.markdown(
            """
            Exemplos aplicados:
            - **Normalização de nomes:** remoção de acentos, números de ordenação e sinônimos para unificar chaves (ex.: “América FC SAF” → “América Mineiro”).
            - **Conversão de formatos:** separação de campos como `"45:10"` em variáveis numéricas (`gols_marcados`, `gols_sofridos`) e transformação de JSONs de súmulas/árbitros em colunas estruturadas em `processed/jogos_processado.csv`.
            - **Tratamento de faltantes:** imputação de idade/posição a partir de fontes secundárias e remoção de registros sem histórico suficiente.
            - **Cálculo de atributos derivados:** agregação de estatísticas individuais para montar `jogadores_com_rating.csv` e diferenças entre mandante/visitante no `dataset_treinamento.csv`.
            """
        )

        if PLOTS_DIR.exists():
            balance_quant = PLOTS_DIR / "balanceamento_classes_quantidade.png"
            balance_prop = PLOTS_DIR / "balanceamento_classes_proporcao.png"
            if balance_quant.exists() or balance_prop.exists():
                st.markdown("**Resultado da coleta: distribuição das classes na base final.**")
                col_bal1, col_bal2 = st.columns(2)
                if balance_quant.exists():
                    col_bal1.image(
                        str(balance_quant),
                        caption="Quantidade de partidas por classe (Mandante, Empate, Visitante)",
                        use_container_width=True
                    )
                if balance_prop.exists():
                    col_bal2.image(
                        str(balance_prop),
                        caption="Proporção relativa das classes após balanceamento",
                        use_container_width=True
                    )
        st.divider()

        st.subheader("Engenharia de Features")
        st.markdown(
            """
            1. **Rating dos jogadores:** condensamos dezenas de estatísticas (gols, passes, desarmes) em uma nota de 1 a 10,
               ponderada pela posição em campo.
            2. **Forma recente:** calculamos pontos, saldo e médias de gols dos últimos 5 jogos para capturar o momentum das equipes.
            3. **Diferença de forças:** criamos features comparativas, como `diferenca_rating_mean`, para medir a disparidade entre elencos.
            """
        )
        st.markdown(
            """
            <div style="margin: 1rem 0; padding: 1rem; border: 1px solid rgba(255,255,255,0.08); border-radius: 12px; background: rgba(17,24,39,0.6);">
                <strong>Normalização dos atributos individuais:</strong><br>
                antes de combinar as métricas no rating, aplicamos uma normalização min-max sobre cada estatística por90.<br>
                <span style="display:inline-block; margin-top:0.6rem; padding:0.35rem 0.6rem; background:rgba(30,64,175,0.35); border-radius:6px; font-family:monospace;">
                    x′ = ( x − xmin ) / ( xmax − xmin )
                </span><br>
                Isso garante que indicadores em escalas distintas (percentuais, contagens, médias) fiquem comparáveis na faixa 0–1
                e que os pesos por posição tenham efeito consistente.
            </div>
            """,
            unsafe_allow_html=True
        )
        st.markdown(gerar_visao_rating(), unsafe_allow_html=True)

        amostras_features = carregar_amostras_features()
        rating_sample = amostras_features.get('rating')
        forma_sample = amostras_features.get('forma')
        diferencas_sample = amostras_features.get('diferencas')

        if rating_sample or forma_sample or diferencas_sample:
            st.markdown("**Amostras reais dos cálculos:**")

            if rating_sample:
                st.markdown(f"**Cálculo de rating – {rating_sample['jogador']} ({rating_sample['posicao']})**")
                componentes_df = pd.DataFrame(rating_sample['componentes'])
                cols_order = ['Atributo', 'Valor bruto', 'Valor normalizado', 'Peso', 'Peso × valor norm.']
                componentes_df = componentes_df[cols_order]
                st.table(componentes_df.round({'Valor bruto': 2, 'Valor normalizado': 3, 'Peso': 2, 'Peso × valor norm.': 3}))
                st.caption(f"Rating final = 1 + 9 × Σ(Peso × valor normalizado) = {rating_sample['rating_final']:.2f}")

            if forma_sample or diferencas_sample:
                col_forma, col_diferencas = st.columns(2)
            else:
                col_forma = col_diferencas = None

            if forma_sample and col_forma is not None:
                with col_forma:
                    st.markdown("**Forma recente (últimos 5 jogos)**")
                    forma_rows = []
                    label_map = {
                        'pontos': 'Pontos',
                        'gols_marcados': 'Gols marcados',
                        'gols_sofridos': 'Gols sofridos',
                        'saldo_gols': 'Saldo de gols'
                    }
                    for chave, valores in forma_sample.items():
                        forma_rows.append({
                            'Indicador': label_map.get(chave, chave.replace('_', ' ').title()),
                            'Mandante': valores['Mandante'],
                            'Visitante': valores['Visitante'],
                            'Diferença': valores['Diferença']
                        })
                    if forma_rows:
                        forma_df = pd.DataFrame(forma_rows)
                        st.table(forma_df.round(2))

            if diferencas_sample and col_diferencas is not None:
                with col_diferencas:
                    st.markdown("**Diferença de forças**")
                    diff_rows = []
                    for chave, valor in diferencas_sample.items():
                        label = chave.replace('diferenca_', '').replace('_', ' ').title()
                        diff_rows.append({'Indicador': label, 'Diferença': valor})
                    if diff_rows:
                        diff_df = pd.DataFrame(diff_rows)
                        st.table(diff_df.round(3))

            if forma_sample or diferencas_sample:
                st.markdown(
                    """
                    <div style="margin-top:1rem; padding:1rem; border:1px solid rgba(255,255,255,0.1); border-radius:10px; background:rgba(15,23,42,0.5);">
                        <strong>Como esses indicadores são calculados?</strong><br><br>
                        <em>Forma recente:</em> ordenamos os jogos por data e, para cada equipe, computamos os últimos cinco resultados.
                        Vitória rende 3 pontos, empate 1 ponto e derrota 0. Os campos de gols marcados/sofridos e saldo são médias por partida
                        nesse intervalo, permitindo comparar ritmo ofensivo e solidez defensiva.<br><br>
                        <em>Diferença de forças:</em> depois de gerar as features de mandante e visitante, fazemos uma subtração direta
                        (mandante − visitante). Assim, <code>diferenca_rating_mean</code> mostra o quanto o rating médio dos titulares da casa
                        está acima (ou abaixo) do adversário, enquanto <code>diferenca_pontos_ultimos_5</code> indica a vantagem recente em termos
                        de resultados.<br><br>
                        Os valores aparecem em escalas distintas porque respeitam a unidade original de cada métrica: pontos recentes variam de
                        −15 a +15, ratings ficam na escala 1‑10, médias de gols giram em torno de 0‑3. Manter essa granularidade facilita a leitura
                        e evita perder contexto sobre a magnitude real de cada indicador.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        st.divider()

        dataset_treinamento_path = PROCESSED_DIR / "dataset_com_features_diferenca.csv"
        if dataset_treinamento_path.exists():
            try:
                df_preview = pd.read_csv(dataset_treinamento_path, nrows=5)
                if df_preview.columns[0].startswith('\ufeff'):
                    df_preview.rename(columns={df_preview.columns[0]: df_preview.columns[0].replace('\ufeff', '')}, inplace=True)
                rows_count = sum(1 for _ in open(dataset_treinamento_path, encoding='utf-8-sig')) - 1
                st.subheader("Dataset de Treinamento")
                st.markdown(
                    f"""
                    - **Registros (linhas):** {rows_count:,}
                    - **Atributos (colunas):** {df_preview.shape[1]}
                    """
                )
                st.caption("Amostra das primeiras linhas do dataset utilizado para treinar e avaliar os modelos.")
                st.dataframe(df_preview, use_container_width=True)
            except Exception:
                st.warning("Não foi possível carregar o dataset de treinamento para exibição.")

        st.divider()

        st.subheader("Treinamento e Avaliação dos Modelos")
        st.markdown(
            """
            - Avaliamos uma linha completa de algoritmos clássicos e modernos.
            - **Modelos testados:** Regressão Logística, KNN, Random Forest (simples e otimizada), XGBoost e Redes Neurais MLP (simples e otimizada).
            - **Otimização avançada:** GridSearchCV explorou centenas de combinações de hiperparâmetros.
            - **Vencedor:** a Rede Neural Otimizada apresentou a melhor performance geral.
            """
        )
        st.markdown(
            """
            **Hiperparâmetros da Rede Neural Otimizada:**

            - Camadas escondidas: `(128, 64)`
            - Ativação: `ReLU`
            - Otimizador: `Adam` com taxa de aprendizado adaptativa
            - Regularização L2 (`alpha`): `0.0005`
            - `batch_size`: `256`, `max_iter`: `150`
            - `early_stopping`: `True`
            """
        )
        comparativo_metricas = PLOTS_DIR / "comparativo_metricas.png"
        feature_importance = PLOTS_DIR / "feature_importance_mlp_cv.png"
        if comparativo_metricas.exists() or feature_importance.exists():
            st.markdown("**Destaques visuais da modelagem:**")
            if comparativo_metricas.exists():
                st.image(
                    str(comparativo_metricas),
                    caption="Comparativo das principais métricas entre os modelos",
                    use_container_width=True
                )
            if feature_importance.exists():
                st.image(
                    str(feature_importance),
                    caption="Importância das variáveis na Rede Neural otimizada",
                    use_container_width=True
                )
        st.divider()

        st.subheader("Resultados e o que Alcançamos")
        st.markdown(
            """
            - A Rede Neural Otimizada superou palpites aleatórios e estratégias baseadas apenas na classe dominante.
            - O modelo aprendeu padrões relevantes: força relativa dos elencos, forma recente e impacto individual dos atletas.
            - Respondendo à pergunta inicial: sim, é possível prever resultados do Brasileirão com Machine Learning de maneira consistente.
            """
        )
        metrics_path = TABLES_DIR / "metrics_summary.csv"
        if metrics_path.exists():
            metrics_df = pd.read_csv(metrics_path)
            metrics_df = metrics_df.rename(columns={
                'display_name': 'Modelo',
                'accuracy': 'Acurácia',
                'macro_f1': 'Macro F1',
                'weighted_f1': 'Weighted F1',
                'macro_precision': 'Macro Precision',
                'macro_recall': 'Macro Recall'
            })
            metric_cols = ['Acurácia', 'Macro F1', 'Weighted F1', 'Macro Precision', 'Macro Recall']
            metrics_df[metric_cols] = metrics_df[metric_cols].round(3)
            st.markdown("**Resumo numérico das métricas avaliadas:**")
            st.dataframe(metrics_df[['Modelo'] + metric_cols], use_container_width=True)

        if CONFUSION_DIR.exists():
            normalized_matrices = sorted(CONFUSION_DIR.glob("*normalizada*.png"))
            if normalized_matrices:
                st.markdown("**Aprofunde-se por modelo:** visualize a matriz de confusão normalizada.")
                selected_conf = st.selectbox(
                    "Escolha o modelo para inspecionar a matriz de confusão",
                    normalized_matrices,
                    format_func=formatar_nome_confusao
                )
                st.image(
                    str(selected_conf),
                    caption=f"Matriz de confusão - {formatar_nome_confusao(selected_conf)}",
                    use_container_width=True
                )
        st.divider()

        st.subheader("Demonstração da Aplicação Prática")
        st.markdown(
            """
            - A aplicação Streamlit “Prancheta Tática com IA” torna todo o pipeline tangível.
            - Passos da demonstração:
                1. Selecionar mandante e visitante.
                2. Escalar 11 jogadores por time para visualizar o campo tático com fotos e ratings.
                3. Executar a predição e analisar as probabilidades de cada desfecho.
            """
        )
        st.info("Para mostrar na prática, altere para a aba 'Predição' e faça a simulação em tempo real.")
        st.divider()

        st.subheader("Conclusão")
        st.markdown(
            """
            - Cumprimos todas as etapas do projeto: problema, coleta, feature engineering, modelagem e entrega.
            - Aprendizados: dados de qualidade e engenharia de features são decisivos; modelos bem otimizados extraem valor mesmo em cenários caóticos como o futebol.
            - Obrigado!
            """
        )

    with tab_predicao:
        st.header("Simulação em Tempo Real")
        _, mapa_escudos = carregar_escudos_times()
        pred_state = st.session_state.setdefault("predicao", {})

        col_selecao, col_campo = st.columns([1, 2])

        with col_selecao:
            st.subheader("Escalações")
            lista_times = sorted(DF_RATINGS['Time'].unique())
            default_mandante_index = min(5, max(len(lista_times) - 1, 0))
            time_mandante = st.selectbox("Selecione o time da casa:", lista_times, index=default_mandante_index, key="mandante")
            escudo_mandante = buscar_url_escudo(time_mandante, mapa_escudos)

            jogadores_mandante = DF_RATINGS[DF_RATINGS['Time'] == time_mandante].sort_values('rating', ascending=False)
            jogadores_mandante['display'] = jogadores_mandante['Nome'] + " (" + jogadores_mandante['Posicao'] + " | Rating: " + jogadores_mandante['rating'].round(2).astype(str) + ")"
            escalacao_mandante = st.multiselect("Escale os 11 titulares:", options=jogadores_mandante['display'], max_selections=11, key="escalacao_m")
            nomes_escalacao_mandante = [nome.split(" (")[0] for nome in escalacao_mandante]
            df_escalacao_mandante = DF_RATINGS[
                DF_RATINGS['Nome'].isin(nomes_escalacao_mandante) & (DF_RATINGS['Time'] == time_mandante)
            ]

            st.subheader("Time Visitante")
            lista_times_visitante = [t for t in lista_times if t != time_mandante]
            default_visitante_index = min(12, max(len(lista_times_visitante) - 1, 0)) if lista_times_visitante else 0
            time_visitante = st.selectbox(
                "Selecione o time visitante:",
                lista_times_visitante,
                index=default_visitante_index,
                key="visitante"
            )
            escudo_visitante = buscar_url_escudo(time_visitante, mapa_escudos)

            jogadores_visitante = DF_RATINGS[DF_RATINGS['Time'] == time_visitante].sort_values('rating', ascending=False)
            jogadores_visitante['display'] = jogadores_visitante['Nome'] + " (" + jogadores_visitante['Posicao'] + " | Rating: " + jogadores_visitante['rating'].round(2).astype(str) + ")"
            escalacao_visitante = st.multiselect("Escale os 11 titulares:", options=jogadores_visitante['display'], max_selections=11, key="escalacao_v")
            nomes_escalacao_visitante = [nome.split(" (")[0] for nome in escalacao_visitante]
            df_escalacao_visitante = DF_RATINGS[
                DF_RATINGS['Nome'].isin(nomes_escalacao_visitante) & (DF_RATINGS['Time'] == time_visitante)
            ]

        with col_campo:
            st.subheader("Campo de Jogo")
            campo_html = gerar_campo_html(df_escalacao_mandante, df_escalacao_visitante)
            components.html(campo_html, height=850, scrolling=False)

        escalacao_mandante_ord = sorted(nomes_escalacao_mandante)
        escalacao_visitante_ord = sorted(nomes_escalacao_visitante)
        lineup_changed = (
            pred_state.get('time_mandante') != time_mandante
            or pred_state.get('time_visitante') != time_visitante
            or pred_state.get('jogadores_mandante') != escalacao_mandante_ord
            or pred_state.get('jogadores_visitante') != escalacao_visitante_ord
        )

        if lineup_changed:
            pred_state.pop('probabilidades', None)
            pred_state.pop('chart_df', None)

        pred_state['time_mandante'] = time_mandante
        pred_state['time_visitante'] = time_visitante
        pred_state['jogadores_mandante'] = escalacao_mandante_ord
        pred_state['jogadores_visitante'] = escalacao_visitante_ord
        st.session_state['predicao'] = pred_state

        st.divider()

        if st.button("⚡ Realizar Predição", type="primary", use_container_width=True):
            if len(escalacao_mandante) != 11 or len(escalacao_visitante) != 11:
                st.warning("⚠️ Por favor, escale exatamente 11 jogadores para cada time.")
            else:
                with st.spinner("Analisando dados e rodando o modelo... Por favor, aguarde."):
                    previsao = prever_jogo(
                        time_mandante,
                        nomes_escalacao_mandante,
                        time_visitante,
                        nomes_escalacao_visitante,
                        DF_RATINGS,
                        DF_JOGOS_HISTORICO,
                        DF_TREINO_COLS,
                        MODEL,
                        SCALER
                    )

                prob_mandante = previsao['Vitória do Mandante']
                prob_empate = previsao['Empate']
                prob_visitante = previsao['Vitória do Visitante']

                prob_df = pd.DataFrame({
                    'Resultado': [f"Vitória {time_mandante}", "Empate", f"Vitória {time_visitante}"],
                    'Probabilidade (%)': [prob_mandante, prob_empate, prob_visitante],
                    'Cores': ["#FF4B4B", "#FFA500", "#1E90FF"]
                })

                pred_state['probabilidades'] = {
                    'mandante': prob_mandante,
                    'empate': prob_empate,
                    'visitante': prob_visitante
                }
                pred_state['chart_df'] = prob_df
                st.session_state['predicao'] = pred_state

        probs = pred_state.get('probabilidades')
        chart_df = pred_state.get('chart_df')

        if probs and chart_df is not None:
            st.subheader("📊 Resultado da Predição")
            st.bar_chart(chart_df, x='Resultado', y='Probabilidade (%)', color='Cores')

            st.markdown(
                """
                <style>
                .prob-card {
                    background: linear-gradient(145deg, rgba(17,24,39,0.9), rgba(15,23,42,0.7));
                    border: 1px solid rgba(255,255,255,0.08);
                    border-radius: 14px;
                    padding: 1rem;
                    box-shadow: 0 6px 18px rgba(15,23,42,0.45);
                    display: flex;
                    flex-direction: column;
                    gap: 0.6rem;
                    align-items: flex-start;
                }
                .prob-card-header {
                    display: flex;
                    align-items: center;
                    font-weight: 600;
                    font-size: 1rem;
                    color: #e5e7eb;
                }
                .prob-card-header span {
                    line-height: 1.2;
                }
                .prob-card-value {
                    font-size: 1.65rem;
                    font-weight: 700;
                    color: #38bdf8;
                }
                </style>
                """,
                unsafe_allow_html=True
            )

            col_res1, col_res2, col_res3 = st.columns(3)
            with col_res1:
                st.markdown(
                    render_card_probabilidade(f"Vitória {time_mandante}", escudo_mandante, f"{probs['mandante']}%"),
                    unsafe_allow_html=True
                )
            with col_res2:
                st.markdown(
                    render_card_probabilidade("Empate", "", f"{probs['empate']}%"),
                    unsafe_allow_html=True
                )
            with col_res3:
                st.markdown(
                    render_card_probabilidade(f"Vitória {time_visitante}", escudo_visitante, f"{probs['visitante']}%"),
                    unsafe_allow_html=True
                )
        else:
            st.info('Selecione 11 titulares para cada lado e clique em "⚡ Realizar Predição" para visualizar o resultado.')

else:
    st.error("Não foi possível carregar os componentes necessários para a aplicação. Verifique os ficheiros no diretório.")
