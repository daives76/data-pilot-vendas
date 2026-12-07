import plotly.express as px
import streamlit as st

from src.agent import run_agent
from src.data_prep import load_clean_data
from src.metrics import (
    calcular_clientes_unicos,
    calcular_receita_media_por_cliente,
    calcular_receita_mensal,
    calcular_receita_total,
    calcular_taxa_cancelamento,
    calcular_ticket_medio,
    calcular_top_cidades,
    calcular_total_pedidos,
)

st.set_page_config(page_title="Data Pilot", page_icon="📊", layout="wide")


@st.cache_data
def get_data():
    return load_clean_data()


def format_brl(value: float) -> str:
    return f"R$ {value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def render_dashboard(df):
    st.title("📊 Data Pilot — Painel de Vendas")

    categorias = ["Todas"] + sorted(df["categoria"].dropna().unique().tolist())
    categoria = st.sidebar.selectbox("Filtrar por categoria", categorias)

    receita = calcular_receita_total(df, categoria)
    pedidos = calcular_total_pedidos(df, categoria)
    ticket = calcular_ticket_medio(df, categoria)
    clientes = calcular_clientes_unicos(df, categoria)
    cancelamento = calcular_taxa_cancelamento(df, categoria)
    receita_cliente = calcular_receita_media_por_cliente(df, categoria)

    c1, c2, c3 = st.columns(3)
    c1.metric("Receita Total", format_brl(receita))
    c2.metric("Pedidos Concluídos", f"{pedidos}")
    c3.metric("Ticket Médio", format_brl(ticket))

    c4, c5, c6 = st.columns(3)
    c4.metric("Clientes Únicos", f"{clientes}")
    c5.metric("Taxa de Cancelamento", f"{cancelamento:.2f}%")
    c6.metric("Receita Média por Cliente", format_brl(receita_cliente))

    st.divider()

    col_left, col_right = st.columns(2)

    with col_left:
        mensal_df = calcular_receita_mensal(df, categoria)
        fig_mensal = px.line(
            mensal_df,
            x="mes",
            y="receita",
            markers=True,
            title="Receita Mensal (Pedidos Concluídos)",
            labels={"mes": "Mês", "receita": "Receita (R$)"},
        )
        st.plotly_chart(fig_mensal, use_container_width=True)

    with col_right:
        cidades_df = calcular_top_cidades(df, top_n=5, categoria=categoria)
        fig_cidades = px.bar(
            cidades_df,
            x="receita",
            y="cidade",
            orientation="h",
            title="Top 5 Cidades por Receita",
            labels={"cidade": "Cidade", "receita": "Receita (R$)"},
        )
        fig_cidades.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_cidades, use_container_width=True)


def render_chat(df):
    st.title("💬 Data Pilot — Conversa com os Dados")
    st.caption(
        "Pergunte em português. O Python calcula as métricas exatas e a IA explica os resultados."
    )

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []
    if "agent_history" not in st.session_state:
        st.session_state.agent_history = []

    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ex: Qual foi a receita total de Eletrônicos?"):
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Consultando métricas..."):
                reply, new_history = run_agent(
                    prompt, df, st.session_state.agent_history
                )
            st.markdown(reply)

        st.session_state.chat_messages.append({"role": "assistant", "content": reply})
        st.session_state.agent_history = new_history


def main():
    df = get_data()
    menu = st.sidebar.radio(
        "Menu",
        ["Painel de Vendas", "Conversa com os Dados"],
    )

    if menu == "Painel de Vendas":
        render_dashboard(df)
    else:
        render_chat(df)


if __name__ == "__main__":
    main()
