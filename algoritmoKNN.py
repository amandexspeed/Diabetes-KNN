# Funções auxiliares para carregamento e análise
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import accuracy_score
from sklearn.metrics import classification_report
from sklearn.neighbors import KNeighborsClassifier


def carregar_dados(url_treino, url_teste):
    """Carrega os datasets de treinamento e teste a partir de URLs."""
    try:
        df_treino = pd.read_csv(url_treino)
        print(f"Base de treinamento carregada com sucesso de: {url_treino}")
        df_teste = pd.read_csv(url_teste)
        print(f"Base de testes carregada com sucesso de: {url_teste}")
        return df_treino, df_teste
    except Exception as e:
        print(f"Erro ao carregar os dados. Verifique as URLs: {e}")
        return None, None

def plotar_resultados(X_teste, y_teste, previsoes, titulo):
    """Gera um gráfico de dispersão para comparar previsões com valores reais."""
    # Usando as colunas 'Glucose' e 'BMI' para a visualização,
    # que são importantes para o diagnóstico de diabetes.
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle(titulo, fontsize=16)

    # Gráfico 1: Valores Reais
    axes[0].scatter(X_teste['Glucose'], X_teste['BMI'], c=y_teste, cmap='viridis', s=50, alpha=0.7)
    axes[0].set_title('Valores Reais (Ground Truth)')
    axes[0].set_xlabel('Glicose')
    axes[0].set_ylabel('IMC (BMI)')
    axes[0].legend(handles=[
        plt.Line2D([0], [0], marker='o', color='w', label='Não Diabetes', markersize=10, markerfacecolor='purple'),
        plt.Line2D([0], [0], marker='o', color='w', label='Diabetes', markersize=10, markerfacecolor='yellow')
    ])

    # Gráfico 2: Previsões do Modelo
    axes[1].scatter(X_teste['Glucose'], X_teste['BMI'], c=previsoes, cmap='viridis', s=50, alpha=0.7)
    axes[1].set_title('Previsões do Modelo KNN')
    axes[1].set_xlabel('Glicose')
    axes[1].set_ylabel('IMC (BMI)')
    axes[1].legend(handles=[
        plt.Line2D([0], [0], marker='o', color='w', label='Não Diabetes', markersize=10, markerfacecolor='purple'),
        plt.Line2D([0], [0], marker='o', color='w', label='Diabetes', markersize=10, markerfacecolor='yellow')
    ])

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

def executar_knn(df_treino, df_teste, titulo_analise, titulo_plot):
    """Executa a análise KNN e gera um relatório e um gráfico."""
    print(f"\n--- {titulo_analise} ---")
    
    # Separando as features (X) e o target (y)
    X_treino = df_treino.iloc[:, :-1]
    y_treino = df_treino.iloc[:, -1]
    X_teste = df_teste.iloc[:, :-1]
    y_teste = df_teste.iloc[:, -1]

    print("\nDimensões da base de treinamento:")
    print(f"X_treino: {X_treino.shape}")
    print(f"y_treino: {y_treino.shape}")
    print("\nDimensões da base de testes:")
    print(f"X_teste: {X_teste.shape}")
    print(f"y_teste: {y_teste.shape}")

    # Criação e Treinamento do Modelo KNN
    k = 5
    knn_model = KNeighborsClassifier(n_neighbors=k)
    knn_model.fit(X_treino, y_treino)
    print(f"\nModelo KNN com K={k} treinado com sucesso!")
    
    # Validação e Previsões
    previsoes = knn_model.predict(X_teste)
    precisao = accuracy_score(y_teste, previsoes)
    
    print("\n--- Resultados da Validação ---")
    print(f"Precisão do modelo na base de testes: {precisao:.2f}")
    
    # Exibindo um relatório de classificação mais detalhado
    print("\nRelatório de Classificação:")
    print(classification_report(y_teste, previsoes))
    
    # Plotando os resultados
    plotar_resultados(X_teste, y_teste, previsoes, titulo_plot)

# --- Execução da análise para os dados brutos ---
df_treino_bruto, df_teste_bruto = carregar_dados(url_treinamento_bruto, url_teste_bruto)
if df_treino_bruto is not None and df_teste_bruto is not None:
    executar_knn(df_treino_bruto, df_teste_bruto, 
                 "Análise com Dados Brutos (sem pré-processamento)",
                 "Comparação de Classificação com Dados Brutos")

# --- Execução da análise para os dados processados ---
df_treino_processado, df_teste_processado = carregar_dados(url_treinamento_processado, url_teste_processado)
if df_treino_processado is not None and df_teste_processado is not None:
    executar_knn(df_treino_processado, df_teste_processado, 
                 "Análise com Dados Processados (limpos e normalizados)",
                 "Comparação de Classificação com Dados Processados")

# --- Exemplo de previsão para novos dados (usando o modelo processado) ---
print("\n--- Exemplo de Previsão para Novos Dados ---")

if df_treino_processado is not None:
    X_treino_proc = df_treino_processado.iloc[:, :-1]
    y_treino_proc = df_treino_processado.iloc[:, -1]
    
    # Re-treinando o modelo com dados processados para a previsão final
    knn_model_proc = KNeighborsClassifier(n_neighbors=5)
    knn_model_proc.fit(X_treino_proc, y_treino_proc)

    # Exemplo de um novo paciente. Lembre-se que este novo dado também deve ser processado
    # de forma similar aos dados de treinamento antes de ser usado na previsão.
    novo_paciente_proc = np.array([[6, 148, 72, 35, 0, 33.6, 0.627, 50]])
    previsao_novo = knn_model_proc.predict(novo_paciente_proc)

    print(f"Dados do novo paciente (brutos): {novo_paciente_proc}")
    if previsao_novo[0] == 1:
        print("Previsão (modelo processado): O paciente tem diabetes.")
    else:
        print("Previsão (modelo processado): O paciente não tem diabetes.")