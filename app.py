# =============================================================
# INICIATIVA 4.0 — Detecção de Anomalias em Redes Industriais
# ETAPA 2: Dashboard de Monitoramento
# =============================================================
# Execute com: streamlit run app.py
# =============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import os

# ----------------------------------------------------------
# CONFIGURAÇÃO DA PÁGINA
# ----------------------------------------------------------
st.set_page_config(
    page_title="ICS Security Monitor",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS customizado — tema industrial escuro
st.markdown("""
<style>
    /* Fundo principal */
    .stApp { background-color: #080c14; }
    .stApp > header { background-color: #080c14; }

    /* Sidebar */
    [data-testid="stSidebar"] { background-color: #0f1829; border-right: 1px solid #1e3a5f; }

    /* Métricas */
    [data-testid="stMetricValue"] { color: #38bdf8; font-size: 2rem !important; }
    [data-testid="stMetricLabel"] { color: #475569 !important; font-size: 0.7rem !important; letter-spacing: 2px; }

    /* Textos */
    p, li, span { color: #94a3b8; }
    h1, h2, h3 { color: #e2e8f0; }

    /* Dataframe */
    [data-testid="stDataFrame"] { border: 1px solid #1e3a5f; border-radius: 8px; }

    /* Botões */
    .stButton > button {
        background-color: #1e3a5f;
        color: #e2e8f0;
        border: 1px solid #2563eb;
        border-radius: 6px;
    }

    /* Alert box */
    .alert-box {
        background: #120a05;
        border: 1px solid #7c2d12;
        border-left: 4px solid #f97316;
        border-radius: 6px;
        padding: 12px 16px;
        margin: 6px 0;
    }
    .alert-title { color: #f97316; font-weight: bold; font-size: 0.85rem; }
    .alert-detail { color: #94a3b8; font-size: 0.75rem; margin-top: 4px; }

    /* Status badge */
    .badge-normal { background: #0e3a47; color: #22d3ee; padding: 2px 10px; border-radius: 12px; font-size: 0.75rem; }
    .badge-alert  { background: #431407; color: #f97316; padding: 2px 10px; border-radius: 12px; font-size: 0.75rem; }

    /* Divisor */
    hr { border-color: #1e3a5f; }
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------
# CARREGAMENTO DO MODELO
# ----------------------------------------------------------
@st.cache_resource
def carregar_modelo():
    """Carrega modelo treinado, scaler e lista de colunas."""
    try:
        model   = joblib.load("modelo_anomalia.pkl")
        scaler  = joblib.load("scaler.pkl")
        colunas = joblib.load("colunas.pkl")
        return model, scaler, colunas
    except FileNotFoundError:
        return None, None, None

model, scaler, FEATURES = carregar_modelo()


# ----------------------------------------------------------
# FUNÇÕES AUXILIARES
# ----------------------------------------------------------
def classificar_ataque(row):
    """
    Classifica o tipo de anomalia baseado nas características do pacote.
    Lógica heurística para demonstração — em produção usaria um classificador
    multiclasse treinado com os labels do UNSW-NB15.
    """
    if row['sbytes'] > 50000 or row['dbytes'] > 50000:
        return "DoS / DDoS"
    elif row['dur'] < 0.001 and row['spkts'] > 50:
        return "Reconnaissance"
    elif row['sjit'] > 100 or row['djit'] > 100:
        return "Fuzzing"
    elif row['synack'] > 1.0:
        return "Backdoor"
    else:
        return "Exploits"

def analisar_dataframe(df_raw):
    """Aplica modelo ao dataframe e retorna resultados enriquecidos."""
    cols_presentes = [c for c in FEATURES if c in df_raw.columns]
    X = df_raw[cols_presentes].copy()
    X.fillna(0, inplace=True)
    X.replace([np.inf, -np.inf], 0, inplace=True)

    # Preenche colunas ausentes com zero
    for col in FEATURES:
        if col not in X.columns:
            X[col] = 0
    X = X[FEATURES]

    X_scaled = scaler.transform(X)
    preds    = model.predict(X_scaled)
    scores   = model.decision_function(X_scaled)

    df_resultado = df_raw.copy()
    df_resultado['anomalia']      = preds          # -1 ou 1
    df_resultado['score']         = scores.round(4)
    df_resultado['status']        = np.where(preds == -1, '⚠ ANOMALIA', '✓ Normal')
    df_resultado['tipo_ataque']   = df_resultado.apply(
        lambda r: classificar_ataque(r) if r['anomalia'] == -1 else '—', axis=1
    )
    df_resultado['timestamp_str'] = [
        datetime.now().strftime("%H:%M:%S") for _ in range(len(df_resultado))
    ]
    return df_resultado


# ----------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛡️ ICS Security Monitor")
    st.markdown("**Iniciativa 4.0** — Detecção de Anomalias em Redes Industriais")
    st.markdown("---")

    if model is None:
        st.error("⚠️ Modelo não encontrado!\n\nExecute primeiro:\n```\npython treinar_modelo.py\n```")
    else:
        st.success("✅ Modelo carregado")
        st.markdown(f"**Features:** {len(FEATURES)}")
        st.markdown("**Algoritmo:** Isolation Forest")
        st.markdown("**Dataset:** UNSW-NB15")

    st.markdown("---")
    st.markdown("#### Modo de Operação")
    modo = st.radio(
        "Selecione:",
        ["📂 Analisar Arquivo CSV", "▶️ Simulação em Tempo Real"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("#### Configurações")
    threshold = st.slider(
        "Sensibilidade do Alerta",
        min_value=0.0, max_value=1.0, value=0.5, step=0.05,
        help="Quanto maior, mais alertas serão gerados"
    )
    velocidade = st.slider(
        "Velocidade da Simulação (ms)",
        min_value=50, max_value=1000, value=200, step=50
    )

    st.markdown("---")
    st.markdown("#### Sobre o Projeto")
    st.caption(
        "**Fase 1:** Dataset público UNSW-NB15\n\n"
        "**Fase 2:** Dados reais via Node-RED + InfluxDB\n\n"
        "Tecnologias: Python · Scikit-learn · Streamlit · Plotly"
    )


# ----------------------------------------------------------
# CABEÇALHO PRINCIPAL
# ----------------------------------------------------------
col_title, col_status = st.columns([3, 1])
with col_title:
    st.markdown("## 🛡️ Monitor de Segurança — Rede Industrial")
    st.caption("Detecção de anomalias com Machine Learning · Isolation Forest · UNSW-NB15")
with col_status:
    st.markdown("<br>", unsafe_allow_html=True)
    if model:
        st.markdown('<span class="badge-normal">● SISTEMA ATIVO</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge-alert">● MODELO AUSENTE</span>', unsafe_allow_html=True)

st.markdown("---")

# Para se o modelo não estiver carregado
if model is None:
    st.warning("Execute `python treinar_modelo.py` para gerar o modelo antes de usar o dashboard.")
    st.stop()


# ==============================================================
# MODO 1: ANALISAR ARQUIVO CSV
# ==============================================================
if modo == "📂 Analisar Arquivo CSV":
    st.markdown("### 📂 Análise de Arquivo de Tráfego")
    st.caption("Faça upload de um arquivo CSV no formato UNSW-NB15 ou compatível.")

    uploaded = st.file_uploader(
        "Carregar arquivo de tráfego (.csv)",
        type=["csv"],
        help="Use os arquivos de teste do UNSW-NB15 ou dados exportados do seu ambiente"
    )

    if uploaded is not None:
        with st.spinner("Analisando tráfego..."):
            df_raw = pd.read_csv(uploaded)
            df = analisar_dataframe(df_raw)

        total     = len(df)
        anomalias = (df['anomalia'] == -1).sum()
        normais   = total - anomalias
        taxa      = (anomalias / total * 100) if total > 0 else 0

        # --- Métricas ---
        st.markdown("#### 📊 Resumo da Análise")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Pacotes Analisados", f"{total:,}")
        c2.metric("Anomalias Detectadas", f"{anomalias:,}", delta=f"{taxa:.1f}% do total", delta_color="inverse")
        c3.metric("Tráfego Normal", f"{normais:,}")
        c4.metric("Taxa de Ameaça", f"{taxa:.2f}%")

        st.markdown("---")

        # --- Gráficos ---
        col_g1, col_g2 = st.columns(2)

        with col_g1:
            st.markdown("#### Distribuição Normal vs Anomalia")
            fig_pie = px.pie(
                values=[normais, anomalias],
                names=["Normal", "Anomalia"],
                color_discrete_sequence=["#22d3ee", "#f97316"],
                hole=0.5
            )
            fig_pie.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#94a3b8",
                legend=dict(font=dict(color="#94a3b8"))
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with col_g2:
            st.markdown("#### Mapa de Anomalias — Duração × Bytes")
            if 'dur' in df.columns and 'sbytes' in df.columns:
                fig_scatter = px.scatter(
                    df.sample(min(2000, len(df))),
                    x='dur', y='sbytes',
                    color='status',
                    color_discrete_map={"✓ Normal": "#22d3ee", "⚠ ANOMALIA": "#f97316"},
                    opacity=0.6,
                    hover_data=['tipo_ataque', 'score']
                )
                fig_scatter.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="#080c14",
                    font_color="#94a3b8",
                    xaxis=dict(gridcolor="#1e3a5f"),
                    yaxis=dict(gridcolor="#1e3a5f"),
                    legend=dict(font=dict(color="#94a3b8"))
                )
                st.plotly_chart(fig_scatter, use_container_width=True)

        # --- Tipos de ataque ---
        if anomalias > 0:
            st.markdown("#### 🔴 Tipos de Anomalia Detectados")
            tipo_counts = df[df['anomalia'] == -1]['tipo_ataque'].value_counts().reset_index()
            tipo_counts.columns = ['Tipo', 'Quantidade']
            fig_bar = px.bar(
                tipo_counts, x='Tipo', y='Quantidade',
                color_discrete_sequence=["#f97316"]
            )
            fig_bar.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="#080c14",
                font_color="#94a3b8",
                xaxis=dict(gridcolor="#1e3a5f"),
                yaxis=dict(gridcolor="#1e3a5f"),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        # --- Tabela de resultados ---
        st.markdown("#### 📋 Registros Analisados")
        colunas_exibir = ['status', 'tipo_ataque', 'score'] + \
                         [c for c in ['dur', 'sbytes', 'dbytes', 'spkts', 'dpkts', 'proto'] if c in df.columns]
        filtro = st.selectbox("Filtrar por:", ["Todos", "Apenas Anomalias", "Apenas Normal"])
        if filtro == "Apenas Anomalias":
            df_exibir = df[df['anomalia'] == -1][colunas_exibir]
        elif filtro == "Apenas Normal":
            df_exibir = df[df['anomalia'] == 1][colunas_exibir]
        else:
            df_exibir = df[colunas_exibir]

        st.dataframe(
            df_exibir.head(500).style.apply(
                lambda row: ['background-color: rgba(249,115,22,0.08)' if row['status'] == '⚠ ANOMALIA'
                             else '' for _ in row], axis=1
            ),
            use_container_width=True, height=300
        )

        # Download
        csv_export = df[colunas_exibir].to_csv(index=False).encode('utf-8')
        st.download_button(
            "⬇️ Exportar Resultados (.csv)",
            data=csv_export,
            file_name="resultado_anomalias.csv",
            mime="text/csv"
        )

    else:
        st.info("👆 Faça upload de um arquivo CSV para iniciar a análise.\n\nUse o dataset de teste: `UNSW_NB15_testing-set.csv`")


# ==============================================================
# MODO 2: SIMULAÇÃO EM TEMPO REAL
# ==============================================================
else:
    st.markdown("### ▶️ Simulação de Monitoramento em Tempo Real")
    st.caption("O sistema lê o dataset linha por linha, simulando tráfego de rede ao vivo.")

    dataset_path = "UNSW_NB15_testing-set.csv"

    if not os.path.exists(dataset_path):
        st.error(f"Arquivo `{dataset_path}` não encontrado na pasta atual.")
        st.info("Coloque o arquivo de teste do UNSW-NB15 na mesma pasta do `app.py`.")
        st.stop()

    @st.cache_data
    def carregar_dataset_completo():
        return pd.read_csv(dataset_path)

    df_full = carregar_dataset_completo()
    st.info(f"Dataset carregado: **{len(df_full):,} registros** disponíveis para simulação.")

    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 4])
    iniciar = col_btn1.button("▶️ Iniciar", type="primary")
    parar   = col_btn2.button("⏹ Parar")

    # Placeholders dinâmicos
    st.markdown("---")
    ph_metricas = st.empty()
    ph_alertas  = st.empty()
    col_l, col_r = st.columns([3, 2])
    with col_l:
        ph_grafico = st.empty()
    with col_r:
        ph_stream = st.empty()

    if iniciar:
        historico     = []
        alertas_lista = []
        batch_size    = 20   # processa 20 pacotes por vez

        total_passos = len(df_full) // batch_size

        for passo in range(min(total_passos, 300)):  # máx 300 iterações para demo
            if parar:
                break

            # Pega o batch atual
            inicio = passo * batch_size
            fim    = inicio + batch_size
            batch  = df_full.iloc[inicio:fim].copy()

            # Analisa
            resultado = analisar_dataframe(batch)
            historico.append(resultado)
            df_hist = pd.concat(historico, ignore_index=True)

            # Coleta alertas novos
            novos_alertas = resultado[resultado['anomalia'] == -1]
            for _, row in novos_alertas.iterrows():
                alertas_lista.insert(0, {
                    'Hora':    row['timestamp_str'],
                    'Tipo':    row['tipo_ataque'],
                    'Score':   row['score'],
                    'Status':  '⚠ ANOMALIA'
                })
            alertas_lista = alertas_lista[:10]  # mantém últimos 10

            # --- Atualiza métricas ---
            total     = len(df_hist)
            anomalias = (df_hist['anomalia'] == -1).sum()
            taxa      = (anomalias / total * 100) if total > 0 else 0

            with ph_metricas.container():
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Pacotes Monitorados", f"{total:,}")
                m2.metric("Anomalias Detectadas", f"{anomalias:,}")
                m3.metric("Taxa de Ameaça", f"{taxa:.1f}%")
                m4.metric("Alertas Ativos", len(alertas_lista))

            # --- Atualiza alertas ---
            with ph_alertas.container():
                if alertas_lista:
                    for alerta in alertas_lista[:4]:
                        st.markdown(
                            f'<div class="alert-box">'
                            f'<div class="alert-title">⚠ {alerta["Tipo"]} — Score: {alerta["Score"]}</div>'
                            f'<div class="alert-detail">Detectado às {alerta["Hora"]}</div>'
                            f'</div>',
                            unsafe_allow_html=True
                        )

            # --- Atualiza gráfico de linha temporal ---
            with ph_grafico.container():
                df_tempo = df_hist.copy()
                df_tempo['indice'] = range(len(df_tempo))
                df_tempo['é_anomalia'] = (df_tempo['anomalia'] == -1).astype(int)

                # Janela rolante de anomalias
                df_tempo['anomalias_acumuladas'] = df_tempo['é_anomalia'].cumsum()

                fig_linha = go.Figure()
                fig_linha.add_trace(go.Scatter(
                    x=df_tempo['indice'],
                    y=df_tempo['anomalias_acumuladas'],
                    mode='lines',
                    line=dict(color='#f97316', width=2),
                    name='Anomalias acumuladas',
                    fill='tozeroy',
                    fillcolor='rgba(249,115,22,0.1)'
                ))
                fig_linha.update_layout(
                    title="Anomalias Acumuladas ao Longo do Tempo",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="#080c14",
                    font_color="#94a3b8",
                    xaxis=dict(gridcolor="#1e3a5f", title="Pacotes processados"),
                    yaxis=dict(gridcolor="#1e3a5f", title="Total de anomalias"),
                    height=280,
                    margin=dict(t=40, b=20)
                )
                st.plotly_chart(fig_linha, use_container_width=True)

            # --- Stream de pacotes ao vivo ---
            with ph_stream.container():
                st.markdown("**Stream ao vivo — últimos pacotes**")
                ultimos = df_hist.tail(15)[['status', 'tipo_ataque', 'score']].copy()
                ultimos.columns = ['Status', 'Tipo', 'Score']
                st.dataframe(
                    ultimos.style.apply(
                        lambda row: ['background-color: rgba(249,115,22,0.1)'
                                     if row['Status'] == '⚠ ANOMALIA' else '' for _ in row],
                        axis=1
                    ),
                    use_container_width=True, height=320
                )

            time.sleep(velocidade / 1000)

        st.success(f"✅ Simulação concluída — {len(df_hist):,} pacotes analisados.")