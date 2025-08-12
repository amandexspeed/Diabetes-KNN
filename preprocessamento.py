import pandas as pd
import numpy as np
from sklearn import preprocessing

remover_outliers = True
url_treinamento = "https://raw.githubusercontent.com/amandexspeed/Diabetes-IA/refs/heads/main/treinamento.csv"
url_teste = "https://raw.githubusercontent.com/amandexspeed/Diabetes-KNN/refs/heads/main/teste.csv"

def carregar_dados(url_treino, url_teste):
    """Carrega os datasets de treinamento e teste a partir de URLs."""
    try:
        # Carrega os dados usando pandas com separador vírgula e codificação UTF-8
        # Isso garante que os dados sejam lidos corretamente, especialmente se contiverem caracteres especiais
        df_treino = pd.read_csv(url_treino, sep=',',encoding='utf-8')
        print(f"Base de treinamento carregada com sucesso de: {url_treino}")
        df_teste = pd.read_csv(url_teste, sep=',',encoding='utf-8')
        print(f"Base de testes carregada com sucesso de: {url_teste}")
        return df_treino, df_teste
    
    except Exception as e:
        print(f"Erro ao carregar os dados. Verifique as URLs: {e}")
        return None, None

def carregar_dados_tratados(url_treino, url_teste):
    """Carrega os datasets de treinamento e teste a partir de URLs com tratamento de dados."""
    df_treino, df_teste = carregar_dados(url_treino, url_teste)
    
    if df_treino is not None and df_teste is not None:
        # Realiza o pré-processamento necessário
        df_treino = df_treino.dropna()
        df_teste = df_teste.dropna()
        
        # Filtra apenas linhas onde nenhum dos atributos é zero
        df_treino = df_treino[(df_treino[['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']] != 0).all(axis=1)]
        df_teste = df_teste[(df_teste[['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']] != 0).all(axis=1)]

        # Normalizando os dados
        normalizar(df_treino, df_teste)

        if remover_outliers:
            from sklearn.ensemble import IsolationForest
            outlier_detector = IsolationForest(contamination=0.1, random_state=42)
            outliers_treino = outlier_detector.fit_predict(df_treino.iloc[:, :-1]) == -1
            outliers_teste = outlier_detector.fit_predict(df_teste.iloc[:, :-1]) == -1
            
            df_treino = df_treino[~outliers_treino]
            df_teste = df_teste[~outliers_teste]

        return df_treino, df_teste
    
    return None, None

print("Pré-processando dados...")


def normalizar(df_treino, df_teste):
    """Normaliza os dados de treinamento e teste."""
    scaler = preprocessing.StandardScaler()
    
    # Normalizando os dados de treinamento
    atributos_treinamento = df_treino[['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']].values
    df_treino[['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']] = scaler.fit_transform(atributos_treinamento)
    
    # Normalizando os dados de teste
    atributos_teste = df_teste[['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']].values
    df_teste[['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']] = scaler.transform(atributos_teste)
    
    print("Dados normalizados com sucesso!")

    return df_treino, df_teste

if __name__ == "__main__":
    print("Dados pré-processados:")
    df_treino, df_teste = carregar_dados_tratados(url_treinamento, url_teste)
    if df_treino is not None and df_teste is not None:
        print("Dados de treinamento e teste carregados e pré-processados com sucesso!")
        print(f"Dimensões do conjunto de treinamento: {df_treino.shape}")
        print(f"Dimensões do conjunto de teste: {df_teste.shape}")