import json
import os
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

from src.metrics import (
    calcular_clientes_unicos,
    calcular_receita_media_por_cliente,
    calcular_receita_total,
    calcular_taxa_cancelamento,
    calcular_ticket_medio,
    calcular_top_cidades,
    calcular_total_pedidos,
)

load_dotenv()

SYSTEM_PROMPT = (
    "Você é o Data Pilot, um assistente de análise de vendas. "
    "Responda sempre em português claro e objetivo. "
    "REGRA FUNDAMENTAL: nunca invente ou estime números. "
    "Sempre chame as ferramentas disponíveis para obter os valores exatos "
    "calculados em Python antes de responder."
)

_COMMON_PARAMS = {
    "type": "object",
    "properties": {
        "categoria": {
            "type": "string",
            "description": (
                "Categoria de produto opcional para filtrar "
                "(ex: Eletrônicos, Acessórios, Utilidades, Casa Inteligente)."
            ),
        },
        "data_inicio": {
            "type": "string",
            "description": "Data inicial opcional no formato YYYY-MM-DD.",
        },
        "data_fim": {
            "type": "string",
            "description": "Data final opcional no formato YYYY-MM-DD.",
        },
    },
    "required": [],
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "obter_receita_total",
            "description": (
                "Calcula a receita total (em reais) dos pedidos concluídos, "
                "com filtro opcional de categoria e período de datas."
            ),
            "parameters": _COMMON_PARAMS,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "obter_total_pedidos",
            "description": (
                "Calcula a quantidade total de pedidos concluídos, "
                "com filtro opcional de categoria e período de datas."
            ),
            "parameters": _COMMON_PARAMS,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "obter_ticket_medio",
            "description": (
                "Calcula o ticket médio (receita média por pedido concluído), "
                "com filtro opcional de categoria e período de datas."
            ),
            "parameters": _COMMON_PARAMS,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "obter_clientes_unicos",
            "description": (
                "Conta quantos clientes únicos fizeram pedidos concluídos, "
                "com filtro opcional de categoria e período de datas."
            ),
            "parameters": _COMMON_PARAMS,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "obter_taxa_cancelamento",
            "description": (
                "Calcula a taxa de cancelamento (%) sobre todos os pedidos, "
                "com filtro opcional de categoria e período de datas."
            ),
            "parameters": _COMMON_PARAMS,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "obter_receita_media_por_cliente",
            "description": (
                "Calcula a receita média por cliente único nos pedidos concluídos, "
                "com filtro opcional de categoria e período de datas."
            ),
            "parameters": _COMMON_PARAMS,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "obter_top_cidades",
            "description": (
                "Retorna o ranking das cidades que mais geraram receita em pedidos concluídos, "
                "com filtro opcional de quantidade (top_n), categoria e período de datas."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    **_COMMON_PARAMS["properties"],
                    "top_n": {
                        "type": "integer",
                        "description": "Quantidade de cidades no ranking (padrão: 5).",
                    },
                },
                "required": [],
            },
        },
    },
]


def _executar_ferramenta(nome: str, argumentos: dict, df: pd.DataFrame) -> dict:
    """Execute a registered metric function by name and return a JSON-serializable dict."""
    categoria = argumentos.get("categoria")
    data_inicio = argumentos.get("data_inicio")
    data_fim = argumentos.get("data_fim")

    if nome == "obter_receita_total":
        return {"receita_total": calcular_receita_total(df, categoria, data_inicio, data_fim)}
    if nome == "obter_total_pedidos":
        return {"total_pedidos": calcular_total_pedidos(df, categoria, data_inicio, data_fim)}
    if nome == "obter_ticket_medio":
        return {"ticket_medio": calcular_ticket_medio(df, categoria, data_inicio, data_fim)}
    if nome == "obter_clientes_unicos":
        return {"clientes_unicos": calcular_clientes_unicos(df, categoria, data_inicio, data_fim)}
    if nome == "obter_taxa_cancelamento":
        return {"taxa_cancelamento_pct": calcular_taxa_cancelamento(df, categoria, data_inicio, data_fim)}
    if nome == "obter_receita_media_por_cliente":
        return {
            "receita_media_por_cliente": calcular_receita_media_por_cliente(
                df, categoria, data_inicio, data_fim
            )
        }
    if nome == "obter_top_cidades":
        top_n = int(argumentos.get("top_n", 5))
        top_df = calcular_top_cidades(df, top_n, categoria, data_inicio, data_fim)
        return {"top_cidades": top_df.to_dict(orient="records")}

    return {"erro": f"Ferramenta desconhecida: {nome}"}


def run_agent(
    user_message: str,
    df: pd.DataFrame,
    history: list[dict] | None = None,
) -> tuple[str, list[dict]]:
    """Send a user question to OpenRouter, execute requested tools, and return the reply."""
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        return (
            "Chave `OPENROUTER_API_KEY` não configurada. "
            "Copie `.env.example` para `.env` e adicione sua chave do OpenRouter.",
            history or [],
        )

    model = os.getenv("OPENROUTER_MODEL", "openrouter/free").strip() or "openrouter/free"
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)

    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user_message})

    try:
        for _ in range(5):
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
            )
            msg = response.choices[0].message

            if not msg.tool_calls:
                reply = msg.content or "Não consegui gerar uma resposta."
                new_history = (history or []) + [
                    {"role": "user", "content": user_message},
                    {"role": "assistant", "content": reply},
                ]
                return reply, new_history

            messages.append(msg.model_dump(exclude_none=True))
            for tool_call in msg.tool_calls:
                args = json.loads(tool_call.function.arguments or "{}")
                result = _executar_ferramenta(tool_call.function.name, args, df)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

        return "Limite de chamadas de ferramentas atingido para esta pergunta.", history or []
    except Exception as exc:
        return (
            f"Erro ao consultar o OpenRouter ({type(exc).__name__}): {exc}. "
            "Modelos gratuitos podem sofrer limite de uso; tente novamente em instantes.",
            history or [],
        )
