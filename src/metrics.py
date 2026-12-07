import pandas as pd


def _filtrar_dados(
    df: pd.DataFrame,
    categoria: str | None = None,
    data_inicio: str | None = None,
    data_fim: str | None = None,
    apenas_concluidos: bool = True,
) -> pd.DataFrame:
    """Filter sales DataFrame by status, category, and optional date range."""
    filtrado = df.copy()

    if apenas_concluidos:
        filtrado = filtrado[filtrado["status"] == "concluido"]

    if categoria and categoria != "Todas":
        filtrado = filtrado[
            filtrado["categoria"].str.lower() == categoria.strip().lower()
        ]

    if data_inicio:
        filtrado = filtrado[filtrado["data"] >= pd.to_datetime(data_inicio)]

    if data_fim:
        filtrado = filtrado[filtrado["data"] <= pd.to_datetime(data_fim)]

    return filtrado


def calcular_receita_total(
    df: pd.DataFrame,
    categoria: str | None = None,
    data_inicio: str | None = None,
    data_fim: str | None = None,
) -> float:
    """Return total revenue for completed orders."""
    filtrado = _filtrar_dados(df, categoria, data_inicio, data_fim, apenas_concluidos=True)
    return round(float(filtrado["receita"].sum()), 2)


def calcular_total_pedidos(
    df: pd.DataFrame,
    categoria: str | None = None,
    data_inicio: str | None = None,
    data_fim: str | None = None,
) -> int:
    """Return total number of completed orders."""
    filtrado = _filtrar_dados(df, categoria, data_inicio, data_fim, apenas_concluidos=True)
    return int(filtrado["pedido_id"].nunique())


def calcular_ticket_medio(
    df: pd.DataFrame,
    categoria: str | None = None,
    data_inicio: str | None = None,
    data_fim: str | None = None,
) -> float:
    """Return average order value (receita / pedidos) for completed orders."""
    pedidos = calcular_total_pedidos(df, categoria, data_inicio, data_fim)
    if pedidos == 0:
        return 0.0
    receita = calcular_receita_total(df, categoria, data_inicio, data_fim)
    return round(receita / pedidos, 2)


def calcular_clientes_unicos(
    df: pd.DataFrame,
    categoria: str | None = None,
    data_inicio: str | None = None,
    data_fim: str | None = None,
) -> int:
    """Return count of unique customers with completed orders."""
    filtrado = _filtrar_dados(df, categoria, data_inicio, data_fim, apenas_concluidos=True)
    return int(filtrado["cliente_id"].nunique())


def calcular_taxa_cancelamento(
    df: pd.DataFrame,
    categoria: str | None = None,
    data_inicio: str | None = None,
    data_fim: str | None = None,
) -> float:
    """Return cancellation rate (%) over all orders in the filtered scope."""
    filtrado = _filtrar_dados(df, categoria, data_inicio, data_fim, apenas_concluidos=False)
    total = len(filtrado)
    if total == 0:
        return 0.0
    cancelados = int((filtrado["status"] == "cancelado").sum())
    return round((cancelados / total) * 100, 2)


def calcular_receita_media_por_cliente(
    df: pd.DataFrame,
    categoria: str | None = None,
    data_inicio: str | None = None,
    data_fim: str | None = None,
) -> float:
    """Return average revenue per unique customer for completed orders."""
    clientes = calcular_clientes_unicos(df, categoria, data_inicio, data_fim)
    if clientes == 0:
        return 0.0
    receita = calcular_receita_total(df, categoria, data_inicio, data_fim)
    return round(receita / clientes, 2)


def calcular_receita_mensal(
    df: pd.DataFrame,
    categoria: str | None = None,
) -> pd.DataFrame:
    """Return monthly revenue for completed orders sorted chronologically."""
    filtrado = _filtrar_dados(df, categoria, apenas_concluidos=True)
    if filtrado.empty:
        return pd.DataFrame(columns=["mes", "receita"])

    mensal = (
        filtrado.assign(mes=filtrado["data"].dt.to_period("M").astype(str))
        .groupby("mes", as_index=False)["receita"]
        .sum()
        .sort_values("mes")
    )
    mensal["receita"] = mensal["receita"].round(2)
    return mensal


def calcular_top_cidades(
    df: pd.DataFrame,
    top_n: int = 5,
    categoria: str | None = None,
    data_inicio: str | None = None,
    data_fim: str | None = None,
) -> pd.DataFrame:
    """Return top N cities by revenue for completed orders."""
    filtrado = _filtrar_dados(df, categoria, data_inicio, data_fim, apenas_concluidos=True)
    if filtrado.empty:
        return pd.DataFrame(columns=["cidade", "receita"])

    top = (
        filtrado.groupby("cidade", as_index=False)["receita"]
        .sum()
        .sort_values("receita", ascending=False)
        .head(top_n)
    )
    top["receita"] = top["receita"].round(2)
    return top
