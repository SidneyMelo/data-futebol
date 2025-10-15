import os
import pandas as pd

df = pd.read_csv(os.path.join('processed', 'dataset_treinamento_final_enriquecido.csv'))

# --- Crie novas features de diferença ---
# A diferença de rating médio pode ser um forte preditor
df['diferenca_rating_mean'] = df['rating_mean_mandante'] - df['rating_mean_visitante']

# A diferença de "forma" recente (pontos nos últimos jogos) é crucial
df['diferenca_pontos_ultimos_5'] = df['mandante_pontos_ultimos_5'] - df['visitante_pontos_ultimos_5']

# A diferença no saldo de gols também indica a performance ofensiva/defensiva
df['diferenca_saldo_gols_ultimos_5'] = df['mandante_saldo_gols_ultimos_5'] - df['visitante_saldo_gols_ultimos_5']

# Você pode fazer isso para outras métricas também
df['diferenca_rating_max'] = df['rating_max_mandante'] - df['rating_max_visitante']
df['diferenca_idade_mean'] = df['Idade_mean_mandante'] - df['Idade_mean_visitante']

# Salve este novo dataset e use-o para treinar seu modelo
# Lembre-se de remover as colunas originais se for usar as de diferença, para evitar redundância
# Ex: df_treino = df.drop(['rating_mean_mandante', 'rating_mean_visitante'], axis=1)

os.makedirs('processed', exist_ok=True)
df.to_csv(os.path.join('processed', 'dataset_com_features_diferenca.csv'), index=False)