# =============================================================
# INICIATIVA 4.0 — Detecção de Anomalias em Redes Industriais
# ETAPA 1: Treinamento do Modelo
# =============================================================
# Dataset: UNSW-NB15
# Download: https://research.unsw.edu.au/projects/unsw-nb15-dataset
#
# Arquivos necessários:
#   - UNSW_NB15_training-set.csv
#   - UNSW_NB15_testing-set.csv
#
# Execute este script UMA VEZ para gerar os arquivos:
#   - modelo_anomalia.pkl
#   - scaler.pkl
#   - colunas.pkl
# =============================================================

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

print("=" * 60)
print("  TREINAMENTO — DETECÇÃO DE ANOMALIAS EM REDE INDUSTRIAL")
print("=" * 60)


# ----------------------------------------------------------
# 1. CARREGAMENTO DOS DADOS
# ----------------------------------------------------------
print("\n[1/6] Carregando dataset UNSW-NB15...")

TRAIN_PATH = "UNSW_NB15_training-set.csv"
TEST_PATH  = "UNSW_NB15_testing-set.csv"

if not os.path.exists(TRAIN_PATH):
    print(f"\n  ERRO: Arquivo '{TRAIN_PATH}' não encontrado.")
    print("  Baixe em: https://research.unsw.edu.au/projects/unsw-nb15-dataset")
    print("  Coloque os CSVs na mesma pasta deste script.\n")
    exit(1)

df_train = pd.read_csv(TRAIN_PATH)
df_test  = pd.read_csv(TEST_PATH)

print(f"  Treino:  {df_train.shape[0]:,} registros, {df_train.shape[1]} colunas")
print(f"  Teste:   {df_test.shape[0]:,} registros")


# ----------------------------------------------------------
# 2. PRÉ-PROCESSAMENTO
# ----------------------------------------------------------
print("\n[2/6] Pré-processando dados...")

# Features numéricas mais relevantes para detectar anomalias
# em tráfego de rede industrial (protocolos ICS/SCADA)
FEATURES = [
    'dur',      # duração da conexão
    'spkts',    # pacotes enviados pela origem
    'dpkts',    # pacotes enviados pelo destino
    'sbytes',   # bytes enviados pela origem
    'dbytes',   # bytes enviados pelo destino
    'rate',     # taxa de transferência
    'sttl',     # TTL da origem
    'dttl',     # TTL do destino
    'sload',    # carga de bits por segundo (origem)
    'dload',    # carga de bits por segundo (destino)
    'sloss',    # pacotes perdidos (origem)
    'dloss',    # pacotes perdidos (destino)
    'sinpkt',   # intervalo entre pacotes (origem)
    'dinpkt',   # intervalo entre pacotes (destino)
    'sjit',     # jitter da origem
    'djit',     # jitter do destino
    'tcprtt',   # round-trip time TCP
    'synack',   # tempo SYN → SYN-ACK
    'ackdat',   # tempo SYN-ACK → ACK
]

# Mantém apenas features que existem no dataset
FEATURES = [f for f in FEATURES if f in df_train.columns]
print(f"  Features utilizadas: {len(FEATURES)}")
print(f"  {FEATURES}")

# Separa X e y
X_train = df_train[FEATURES].copy()
X_test  = df_test[FEATURES].copy()

# Label: 0 = normal, 1 = ataque
# O Isolation Forest usa -1 (anomalia) e 1 (normal)
y_test = df_test['label'].values if 'label' in df_test.columns else None

# Trata valores ausentes
X_train.fillna(0, inplace=True)
X_test.fillna(0, inplace=True)

# Remove infinitos
X_train.replace([np.inf, -np.inf], 0, inplace=True)
X_test.replace([np.inf, -np.inf], 0, inplace=True)

print(f"  Valores nulos tratados ✓")


# ----------------------------------------------------------
# 3. NORMALIZAÇÃO
# ----------------------------------------------------------
print("\n[3/6] Normalizando features...")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print("  StandardScaler aplicado ✓")


# ----------------------------------------------------------
# 4. TREINAMENTO — ISOLATION FOREST
# ----------------------------------------------------------
print("\n[4/6] Treinando modelo Isolation Forest...")
print("  (Isso pode levar 1-2 minutos...)")

# contamination = proporção esperada de anomalias no dataset
# 0.08 = estimativa de 8% de tráfego malicioso (conservador para ambiente industrial)
model = IsolationForest(
    n_estimators=200,        # número de árvores
    contamination=0.08,      # proporção de anomalias esperada
    max_samples='auto',
    random_state=42,
    n_jobs=-1,               # usa todos os núcleos disponíveis
    verbose=0
)

model.fit(X_train_scaled)
print("  Modelo treinado ✓")


# ----------------------------------------------------------
# 5. AVALIAÇÃO
# ----------------------------------------------------------
print("\n[5/6] Avaliando modelo no conjunto de teste...")

# Predição: -1 = anomalia, 1 = normal
y_pred_raw = model.predict(X_test_scaled)
scores     = model.decision_function(X_test_scaled)

# Converte para 0/1 para comparar com labels reais
# -1 (anomalia do modelo) → 1 (ataque no dataset)
#  1 (normal do modelo)   → 0 (normal no dataset)
y_pred_label = np.where(y_pred_raw == -1, 1, 0)

if y_test is not None:
    print("\n  Relatório de Classificação:")
    print(classification_report(y_test, y_pred_label,
                                 target_names=["Normal", "Ataque"]))

    # Matriz de confusão
    cm = confusion_matrix(y_test, y_pred_label)
    print(f"  Verdadeiros Negativos (Normal correto):   {cm[0][0]:,}")
    print(f"  Falsos Positivos (Normal → Ataque):       {cm[0][1]:,}")
    print(f"  Falsos Negativos (Ataque → Normal):       {cm[1][0]:,}")
    print(f"  Verdadeiros Positivos (Ataque correto):   {cm[1][1]:,}")

    # Gráfico da matriz de confusão
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=["Normal", "Ataque"],
                yticklabels=["Normal", "Ataque"])
    plt.title("Matriz de Confusão — Isolation Forest")
    plt.ylabel("Real")
    plt.xlabel("Predito")
    plt.tight_layout()
    plt.savefig("matriz_confusao.png", dpi=150)
    print("\n  Gráfico salvo: matriz_confusao.png ✓")

# Distribuição dos scores de anomalia
plt.figure(figsize=(8, 3))
plt.hist(scores[y_pred_raw == 1],  bins=50, alpha=0.7, color='#22d3ee', label='Normal')
plt.hist(scores[y_pred_raw == -1], bins=50, alpha=0.7, color='#f97316', label='Anomalia')
plt.axvline(0, color='red', linestyle='--', linewidth=1, label='Threshold')
plt.xlabel("Anomaly Score")
plt.ylabel("Frequência")
plt.title("Distribuição dos Scores de Anomalia")
plt.legend()
plt.tight_layout()
plt.savefig("distribuicao_scores.png", dpi=150)
print("  Gráfico salvo: distribuicao_scores.png ✓")


# ----------------------------------------------------------
# 6. SALVAR MODELO
# ----------------------------------------------------------
print("\n[6/6] Salvando modelo e artefatos...")

joblib.dump(model,   "modelo_anomalia.pkl")
joblib.dump(scaler,  "scaler.pkl")
joblib.dump(FEATURES, "colunas.pkl")

print("  modelo_anomalia.pkl ✓")
print("  scaler.pkl          ✓")
print("  colunas.pkl         ✓")

print("\n" + "=" * 60)
print("  TREINAMENTO CONCLUÍDO!")
print("  Agora execute: streamlit run app.py")
print("=" * 60 + "\n")