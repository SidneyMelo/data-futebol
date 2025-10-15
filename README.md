# ⚽ Previsão de Resultados de Futebol com Machine Learning

Este projeto apresenta um pipeline completo para automação da preparação de dados, treinamento de múltiplos modelos de Machine Learning e geração de relatórios comparativos para prever resultados de partidas de futebol. Ao final, uma aplicação web interativa construída com Streamlit permite testar as previsões.

## ✨ Principais Funcionalidades

  - **Pipeline de ETL:** Automação da extração, tratamento, limpeza e engenharia de features a partir de dados brutos de partidas.
  - **Múltiplos Modelos:** Treinamento e avaliação de 9 algoritmos diferentes, desde modelos lineares simples até redes neurais e ensembles como XGBoost e Random Forest.
  - **Análise Comparativa:** Geração automática de relatórios com métricas de performance, matrizes de confusão e rankings de importância de features.
  - **Aplicação Interativa:** Interface web com Streamlit para realizar previsões em tempo real, selecionando dois times e obtendo o resultado mais provável.

## 🛠️ Tecnologias Utilizadas

  - **Linguagem:** Python 3.9+
  - **Bibliotecas de ML/Dados:** Pandas, Scikit-learn, XGBoost, Matplotlib, Seaborn
  - **Aplicação Web:** Streamlit
  - **Serialização de Modelos:** Joblib

## 📂 Estrutura do Projeto

```
.
├── 📂 data/             # Dados brutos do projeto
├── 📂 processed/        # Saídas intermediárias geradas pelo pipeline
├── 📂 models/           # Modelos treinados e serializados (.joblib)
├── 📂 results/          # Relatórios, gráficos e tabelas finais
│   ├── 📂 plots/
│   └── 📂 tables/
├── 📜 01-processar_jogadores.py
├── ...                  # Scripts de 01 a 09 para o pipeline de dados
├── 📜 treinar_modelo_*.py # Scripts para treinamento de cada modelo
├── 📜 10-comparativos.py  # Script para gerar relatórios consolidados
└── 📜 app.py             # Aplicação web com Streamlit
```

## 🚀 Instalação e Configuração

**1. Clone o repositório**

```bash
git clone https://github.com/SEU-USUARIO/SEU-REPOSITORIO.git
cd SEU-REPOSITORIO
```

**2. Crie e ative um ambiente virtual**

```bash
# Linux/macOS
python3 -m venv .venv
source .venv/bin/activate

# Windows
python -m venv .venv
.venv\Scripts\activate
```

**3. Instale as dependências**

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## ⚙️ Como Executar

Você pode executar cada etapa individualmente ou rodar o pipeline completo com o script de execução rápida.

### Execução Passo a Passo

Execute os scripts na ordem numérica para garantir que os dados sejam processados corretamente.

**1. Pipeline de Preparação de Dados**

```bash
python 01-processar_jogadores.py
python 02-processar_jogos.py
# ... e assim por diante até o script 09
python 09-enriquecer_dataset_com_feature_diferenca.py
```

Ao final desta etapa, o arquivo `processed/dataset_com_features_diferenca.csv` estará pronto para o treinamento.

**2. Treinamento dos Modelos**
Cada script treina um modelo e o salva na pasta `models/`.

```bash
python treinar_modelo_logistic.py       # Regressão Logística
python treinar_modelo_rf_cv.py          # Random Forest com GridSearch
python treinar_modelo_rede_neural_cv.py # MLP otimizada com GridSearch
# ... execute os demais scripts de treinamento
```

*Atenção: Modelos com validação cruzada (CV) podem levar mais tempo para serem executados.*

**3. Geração de Relatórios Comparativos**

```bash
python 10-comparativos.py
```

### Execução Completa (Script)

Para rodar todo o fluxo de uma vez (em ambiente Linux/macOS):

```bash
# Pipeline de Dados
for i in $(seq -w 1 9); do
    python ${i}-*.py
done

# Treinamento dos Modelos
python treinar_modelo_logistic.py
python treinar_modelo_linear.py
python treinar_modelo_knn.py
python treinar_modelo_bagging_boosting.py
python treinar_modelo_rf_cv.py
python treinar_modelo_rf.py
python treinar_modelo_xgboost.py
python treinar_modelo_rede_neural.py
python treinar_modelo_rede_neural_cv.py

# Relatórios Finais
python 10-comparativos.py
```

## 📊 Aplicação Web com Streamlit

Após treinar os modelos, você pode iniciar a interface interativa para fazer previsões.

```bash
streamlit run app.py
```

A aplicação carregará os modelos da pasta `models/` e permitirá que você escolha dois times para prever o resultado da partida.

![tela do app streamlit para predição](https://i.ibb.co/d0ndL2yZ/app-ss.png)

## 📈 Resultados Gerados

O script `10-comparativos.py` gera os seguintes artefatos na pasta `results/`:

  - **Gráficos de balanceamento** das classes antes e depois da limpeza.
  - **Tabelas de métricas** (Acurácia, Precisão, Recall, F1-Score) para cada modelo.
  - **Matrizes de confusão** (absolutas e normalizadas) para análise de erros.
  - **Ranking de importância de features** do melhor modelo (MLP otimizada).
