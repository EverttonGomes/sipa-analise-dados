import pandas as pd

# 1. Carregamento dos dados
# Certifique-se de que os arquivos CSV estão no mesmo diretório
# ou atualize os caminhos abaixo.
print("Carregando os datasets...")
df_orders = pd.read_csv('olist_orders_dataset.csv')
df_items = pd.read_csv('olist_order_items_dataset.csv')
df_products = pd.read_csv('olist_products_dataset.csv')
df_reviews = pd.read_csv('olist_order_reviews_dataset.csv')

# 2. Unificação (Merge) das tabelas
print("Unificando as tabelas...")
# Juntando pedidos e itens de pedidos
df_merged = pd.merge(df_orders, df_items, on='order_id', how='inner')

# Adicionando os dados dos produtos
df_merged = pd.merge(df_merged, df_products, on='product_id', how='inner')

# Adicionando as avaliações (reviews) dos clientes
# Usamos 'left' aqui caso algum pedido não tenha review, para não perdermos a venda
df_merged = pd.merge(df_merged, df_reviews, on='order_id', how='left')

# 3. Tratamento de Dados
print("Iniciando tratamento de nulos, datas e duplicatas...")

# 3.1 Conversão de colunas de data para o tipo datetime
date_columns = [
    'order_purchase_timestamp', 'order_approved_at', 
    'order_delivered_carrier_date', 'order_delivered_customer_date', 
    'order_estimated_delivery_date', 'shipping_limit_date',
    'review_creation_date', 'review_answer_timestamp'
]

for col in date_columns:
    if col in df_merged.columns:
        df_merged[col] = pd.to_datetime(df_merged[col], errors='coerce')

# 3.2 Tratamento de valores nulos
# Preenchendo as mensagens de review nulas com strings vazias para não quebrar o algoritmo de NLP depois
df_merged['review_comment_message'] = df_merged['review_comment_message'].fillna('')
df_merged['review_comment_title'] = df_merged['review_comment_title'].fillna('')

# Produtos sem categoria receberão o rótulo 'outros'
df_merged['product_category_name'] = df_merged['product_category_name'].fillna('outros')

# 3.3 Remoção de duplicatas
df_merged = df_merged.drop_duplicates()

print("Processamento concluído!")
print(f"Tamanho do dataset unificado: {df_merged.shape}")

# Salvando os dados consolidados em um arquivo CSV
df_merged.to_csv('dataset_unificado.csv', index=False)
print("Arquivo dataset_unificado.csv salvo com sucesso no disco!")