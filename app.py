import streamlit as st
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk
from nltk.corpus import stopwords
import numpy as np
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_squared_error, mean_absolute_error
import plotly.graph_objects as go

# Configuração da página
st.set_page_config(page_title="SIPA - Dashboard", layout="wide")
st.title("SIPA - Sistema de Inteligência de Preços e Análise de Sentimento")

# 1. Carregamento dos dados em cache para o app ficar rápido
@st.cache_data
def load_data():
    # Carrega o dataset unificado que você acabou de criar
    df = pd.read_csv('dataset_unificado.csv')
    
    # Carrega a tabela de clientes para pegar o estado (customer_state)
    df_customers = pd.read_csv('olist_customers_dataset.csv')
    df = pd.merge(df, df_customers[['customer_id', 'customer_state']], on='customer_id', how='left')
    
    return df

df = load_data()

# 2. Criando a barra lateral (Sidebar) com os filtros exigidos
st.sidebar.header("Filtros do Painel")

# Filtro de Categoria
categorias = ['Todas'] + list(df['product_category_name'].dropna().unique())
categoria_selecionada = st.sidebar.selectbox("Selecione a Categoria:", categorias)

# Filtro de Estado
estados = ['Todos'] + list(df['customer_state'].dropna().unique())
estado_selecionado = st.sidebar.selectbox("Selecione o Estado:", estados)

# 3. Aplicando os filtros no DataFrame
df_filtrado = df.copy()

if categoria_selecionada != 'Todas':
    df_filtrado = df_filtrado[df_filtrado['product_category_name'] == categoria_selecionada]

if estado_selecionado != 'Todos':
    df_filtrado = df_filtrado[df_filtrado['customer_state'] == estado_selecionado]

# 4. Exibindo os primeiros indicadores (KPIs)
st.markdown("### Indicadores de Performance")
col1, col2, col3 = st.columns(3)

col1.metric("Total de Pedidos", len(df_filtrado['order_id'].unique()))
col2.metric("Receita Total (R$)", f"{df_filtrado['price'].sum():,.2f}")
col3.metric("Avaliação Média", f"{df_filtrado['review_score'].mean():.2f}")

st.dataframe(df_filtrado.head(100)) # Mostra uma amostra dos dados na tela

# Baixando as stopwords (palavras comuns como 'o', 'a', 'de', 'que') para ignorá-las na análise
nltk.download('stopwords', quiet=True)
stop_words_pt = stopwords.words('portuguese')

st.markdown("---")
st.markdown("### Monitor de Qualidade (Fase 2 - NLP e Engenharia)")

# ==========================================
# 1. Pipeline de Pré-processamento (Engenharia de Atributos)
# ==========================================
st.write("Preparando os dados para a modelagem futura...")

# Selecionando algumas colunas numéricas e categóricas de exemplo para o pipeline
features_numericas = ['price', 'freight_value']
features_categoricas = ['customer_state']

# Criando os transformadores
numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown='ignore')

# Montando o pipeline (ColumnTransformer)
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, features_numericas),
        ('cat', categorical_transformer, features_categoricas)
    ])

# Aplicando o pipeline nos dados filtrados (apenas para demonstração da transformação)
dados_transformados = preprocessor.fit_transform(df_filtrado.dropna(subset=['price', 'freight_value', 'customer_state']))
st.success("Pipeline de pré-processamento (Scaler e OneHotEncoder) configurado e aplicado com sucesso!")

# ==========================================
# 2. NLP: Análise de Sentimento com TF-IDF
# ==========================================
st.markdown("#### Análise de Termos nas Avaliações (TF-IDF)")

# Separando reviews positivos (nota 4 e 5) e negativos (nota 1 e 2)
reviews_positivos = df_filtrado[df_filtrado['review_score'] >= 4]['review_comment_message'].astype(str)
reviews_negativos = df_filtrado[df_filtrado['review_score'] <= 2]['review_comment_message'].astype(str)

# Função estatística para extrair as top N palavras usando TF-IDF
def get_top_tfidf_words(text_series, top_n=10):
    if text_series.empty or text_series.str.strip().eq('').all():
        return []
        
    vectorizer = TfidfVectorizer(max_features=top_n, stop_words=stop_words_pt)
    tfidf_matrix = vectorizer.fit_transform(text_series)
    
    # Pegando as palavras e suas pontuações médias
    words = vectorizer.get_feature_names_out()
    scores = tfidf_matrix.mean(axis=0).A1
    
    # Criando um dataframe com os resultados e ordenando
    df_words = pd.DataFrame({'Termo': words, 'Relevância': scores})
    return df_words.sort_values(by='Relevância', ascending=False)

col_pos, col_neg = st.columns(2)

with col_pos:
    st.markdown("**Principais termos - Avaliações Positivas 🟢**")
    top_pos_words = get_top_tfidf_words(reviews_positivos)
    if not top_pos_words.empty:
        st.dataframe(top_pos_words, hide_index=True)
    else:
        st.info("Não há textos suficientes nas avaliações positivas para esta seleção.")

with col_neg:
    st.markdown("**Principais termos - Avaliações Negativas 🔴**")
    top_neg_words = get_top_tfidf_words(reviews_negativos)
    if not top_neg_words.empty:
        st.dataframe(top_neg_words, hide_index=True)
    else:
        st.info("Não há textos suficientes nas avaliações negativas para esta seleção.")

st.markdown("---")
st.markdown("### Máquina do Tempo (Fase 3 - Séries Temporais)")

# 1. Agrupar vendas por período 
st.write("Agrupando o volume de vendas por semana...")

# Garantir que a coluna de data é datetime e criar um índice temporal
df_ts = df_filtrado.copy()
df_ts['order_purchase_timestamp'] = pd.to_datetime(df_ts['order_purchase_timestamp'])
df_ts = df_ts.set_index('order_purchase_timestamp')

# Resampling: Contando o número de pedidos (order_id) por Semana ('W')
vendas_semanais = df_ts['order_id'].resample('W').count()

# Removendo a última semana caso ela esteja incompleta (para não enviesar a queda do gráfico)
vendas_semanais = vendas_semanais.iloc[:-1]

# Verificação de segurança: Só podemos fazer séries temporais se tivermos um volume histórico razoável
if len(vendas_semanais) > 10:
    
    # 2. Decomposição da Série 
    st.markdown("#### Decomposição: Tendência e Sazonalidade")
    # A decomposição separa o sinal real da tendência e do ruído estatístico
    decomposicao = seasonal_decompose(vendas_semanais, model='additive')
    
    fig_decomp = go.Figure()
    fig_decomp.add_trace(go.Scatter(x=vendas_semanais.index, y=decomposicao.observed, name='Volume Observado'))
    fig_decomp.add_trace(go.Scatter(x=vendas_semanais.index, y=decomposicao.trend, name='Tendência (Suavizada)'))
    fig_decomp.update_layout(height=400, margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig_decomp, use_container_width=True)

    # 3. Treinar modelo preditivo de demanda 
    st.markdown("#### Previsão de Demanda Futura")
    
    # Separando os dados em Treino (80%) e Teste (20%)
    tamanho_treino = int(len(vendas_semanais) * 0.8)
    treino = vendas_semanais.iloc[:tamanho_treino]
    teste = vendas_semanais.iloc[tamanho_treino:]
    
    # Utilizando o modelo de Suavização Exponencial (Holt-Winters)
    modelo = ExponentialSmoothing(treino, trend='add', seasonal=None, initialization_method="estimated")
    modelo_ajustado = modelo.fit()
    
    # Fazendo a previsão para o período de teste e projetando mais 12 semanas para o futuro
    previsao_teste = modelo_ajustado.forecast(len(teste))
    previsao_futuro = modelo_ajustado.forecast(len(teste) + 12) 
    
    # 4. Validar com métricas de erro (RMSE/MAE) 
    rmse = np.sqrt(mean_squared_error(teste, previsao_teste))
    mae = mean_absolute_error(teste, previsao_teste)
    
    col1, col2 = st.columns(2)
    col1.metric("RMSE (Raiz do Erro Quadrático Médio)", f"{rmse:.2f}")
    col2.metric("MAE (Erro Absoluto Médio)", f"{mae:.2f}")
    
    # 5. Integrar o gráfico de previsão no dashboard 
    fig_prev = go.Figure()
    fig_prev.add_trace(go.Scatter(x=treino.index, y=treino, mode='lines', name='Dados de Treino', line=dict(color='blue')))
    fig_prev.add_trace(go.Scatter(x=teste.index, y=teste, mode='lines', name='Dados de Teste (Real)', line=dict(color='green')))
    fig_prev.add_trace(go.Scatter(x=previsao_futuro.index, y=previsao_futuro, mode='lines', name='Previsão do Modelo', line=dict(color='red', dash='dash')))
    fig_prev.update_layout(height=400, margin=dict(l=0, r=0, t=30, b=0))
    
    st.plotly_chart(fig_prev, use_container_width=True)
    
else:
    st.warning("O filtro selecionado não possui histórico suficiente para gerar uma previsão temporal confiável.")