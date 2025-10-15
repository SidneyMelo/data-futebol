Projeto Final - Machine Learning Aplicada I
============

Automação completa para preparação de dados de partidas de futebol, treino de
modelos de previsão de resultados e geração de relatorios comparativos.


Requisitos
----------
- Python 3.9+ (recomendado usar o mesmo interpretador do projeto)
- pip e venv
- Git (opcional, somente para controle de versao)


Instalacao
----------
1. Clone ou copie o repositorio.
2. Crie e ative um ambiente virtual:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   ```

3. Instale as dependencias:

   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```


Estrutura Principal
-------------------
- `data/`: dados brutos do projeto.
- `processed/`: saidas intermediarias geradas durante o pipeline.
- `models/`: modelos treinados (.joblib).
- `results/`: tabelas e graficos comparativos.
- `01-...` ate `09-...`: scripts de preparacao/engenharia de dados.
- `treinar_modelo_*.py`: rotinas de treino para cada algoritmo.
- `10-comparativos.py`: gera relatorios consolidados dos modelos.


Pipeline de Dados
-----------------
Execute os scripts na ordem abaixo. Cada etapa espera que a anterior tenha sido
concluida com sucesso.

```bash
python 01-processar_jogadores.py
python 02-processar_jogos.py
python 03-processar_times.py
python 04-extrair_detalhes_jogos.py
python 05-gerar_dataset_rating.py
python 06-criar_dataset_treinamento.py
python 07-limpar_dataset_final.py
python 08-enriquecer_dataset_com_forma.py
python 09-enriquecer_dataset_com_feature_diferenca.py
```

Ao final, o arquivo `processed/dataset_com_features_diferenca.csv` concentrara
as features utilizadas pelos modelos.


Treinamento dos Modelos
-----------------------
Cada script salva automaticamente o artefato treinado na pasta `models/` usando
o formato `.joblib`.

```bash
python treinar_modelo_logistic.py          # Regressao Logistica
python treinar_modelo_linear.py            # Regressao Linear (classificacao)
python treinar_modelo_knn.py               # k-NN
python treinar_modelo_bagging_boosting.py  # Ensemble Bagging/Boosting
python treinar_modelo_rf_cv.py             # Random Forest com GridSearch
python treinar_modelo_rf.py                # Random Forest simples
python treinar_modelo_xgboost.py           # XGBoost
python treinar_modelo_rede_neural.py       # MLP basica
python treinar_modelo_rede_neural_cv.py    # MLP otimizada (GridSearch)
```

Observacoes:
- Alguns modelos fazem validacao cruzada extensa; aguarde a finalizacao antes
  de iniciar o proximo.
- Os treinos assumem que o pipeline de dados foi executado e que os arquivos da
  pasta `processed/` estao disponiveis.


Relatorios Comparativos
-----------------------
Com os modelos prontos, gere os diagnosticos consolidados:

```bash
python 10-comparativos.py
```

Esse script produz:
- graficos de balanceamento antes/depois da limpeza (`results/plots/`),
- metricas resumidas por modelo (`results/tables/metrics_summary.*`),
- matrizes de confusao (absolutas e normalizadas),
- ranking de importancia de features do melhor modelo (MLP otimizada).


Execucao Rapida
---------------
Para rodar todo o fluxo em sequencia (apos instalar dependencias):

```bash
for script in 01 02 03 04 05 06 07 08 09; do
    python ${script}-*
done

python treinar_modelo_logistic.py
python treinar_modelo_linear.py
python treinar_modelo_knn.py
python treinar_modelo_bagging_boosting.py
python treinar_modelo_rf_cv.py
python treinar_modelo_rf.py
python treinar_modelo_xgboost.py
python treinar_modelo_rede_neural.py
python treinar_modelo_rede_neural_cv.py
python 10-comparativos.py
```

Adapte o snippet acima conforme o shell utilizado (Windows PowerShell/CMD
precisara de scripts separados).


Aplicacao Web (Streamlit)
------------------------
Um prototipo de interface esta disponivel em `app.py`. Depois de treinar os modelos, execute:

```bash
streamlit run app.py
```

A aplicação permite escolher dois times, aplica o mesmo pipeline de preprocessamento e exibe a previsao do resultado. Certifique-se de que a pasta `models/` contenha os artefatos `.joblib` recem-treinados antes de iniciar o Streamlit.
