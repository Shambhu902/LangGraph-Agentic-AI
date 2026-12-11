
import os
import asyncio
import threading
import requests
import aiosqlite

from typing import TypedDict, Annotated

from dotenv import load_dotenv

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_core.messages import BaseMessage
from langchain_core.tools import tool, BaseTool

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_mcp_adapters.client import MultiServerMCPClient


# -------------------
# Environment
# -------------------

load_dotenv(override=True)

os.environ["GOOGLE_GENAI_API_VERSION"] = "v1beta"


# -------------------
# Dedicated Async Loop
# -------------------

_ASYNC_LOOP = asyncio.new_event_loop()

_ASYNC_THREAD = threading.Thread(
    target=_ASYNC_LOOP.run_forever,
    daemon=True
)

_ASYNC_THREAD.start()


def _submit_async(coro):
    return asyncio.run_coroutine_threadsafe(
        coro,
        _ASYNC_LOOP
    )


def run_async(coro):
    return _submit_async(coro).result()


def submit_async_task(coro):
    """Schedule a coroutine on the backend event loop."""
    return _submit_async(coro)


# -------------------
# 1. LLM - Gemini
# -------------------

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)


# -------------------
# 2. Tools
# -------------------

search_tool = DuckDuckGoSearchRun(region="us-en")


@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch the latest stock price for a given symbol.
    Examples: AAPL, TSLA
    Uses Alpha Vantage API.
    """

    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")

    if not api_key:
        return {
            "error": "Alpha Vantage API key is missing"
        }

    url = "https://www.alphavantage.co/query"

    params = {
        "function": "GLOBAL_QUOTE",
        "symbol": symbol,
        "apikey": api_key
    }

    try:
        response = requests.get(
            url,
            params=params,
            timeout=15
        )

        response.raise_for_status()

        return response.json()

    except requests.exceptions.RequestException as e:
        return {
            "error": str(e)
        }


# -------------------
# 3. MCP Servers
# -------------------

mcp_servers = {
    "expense": {
        "transport": "streamable_http",
        "url": "https://splendid-gold-dingo.fastmcp.app/mcp"
    }
}

# Configure the local math MCP server through .env
math_server_path = os.getenv("MATH_MCP_SERVER_PATH")

if math_server_path:
    mcp_servers["arith"] = {
        "transport": "stdio",
        "command": "python3",
        "args": [math_server_path]
    }


client = MultiServerMCPClient(mcp_servers)


def load_mcp_tools() -> list[BaseTool]:
    try:
        return run_async(client.get_tools())

    except Exception as e:
        print("MCP tools loading error:", e)
        return []


mcp_tools = load_mcp_tools()


# -------------------
# 4. Bind Tools to Gemini
# -------------------

tools = [
    search_tool,
    get_stock_price,
    *mcp_tools
]

llm_with_tools = llm.bind_tools(tools)


# -------------------
# 5. State
# -------------------

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# -------------------
# 6. Nodes
# -------------------

async def chat_node(state: ChatState):
    """
    Gemini node that can answer questions
    or request tool execution.
    """

    messages = state["messages"]

    response = await llm_with_tools.ainvoke(messages)

    return {
        "messages": [response]
    }


tool_node = ToolNode(tools)


# -------------------
# 7. Async Checkpointer
# -------------------

async def _init_checkpointer():

    conn = await aiosqlite.connect(
        database="chatbot.db"
    )

    return AsyncSqliteSaver(conn)


checkpointer = run_async(_init_checkpointer())


# -------------------
# 8. Graph
# -------------------

graph = StateGraph(ChatState)

graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")

graph.add_conditional_edges(
    "chat_node",
    tools_condition
)

graph.add_edge("tools", "chat_node")


chatbot = graph.compile(
    checkpointer=checkpointer
)


# -------------------
# 9. Retrieve All Threads
# -------------------

async def _alist_threads():

    all_threads = set()

    async for checkpoint in checkpointer.alist(None):

        all_threads.add(
            checkpoint.config["configurable"]["thread_id"]
        )

    return list(all_threads)


def retrieve_all_threads():
    return run_async(_alist_threads())
