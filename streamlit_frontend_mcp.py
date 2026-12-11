
import queue
import uuid

import streamlit as st

from langgraph_mcp_backend import (
    chatbot,
    retrieve_all_threads,
    submit_async_task
)

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage
)


# =========================== Utilities ===========================

def generate_thread_id():
    return str(uuid.uuid4())


def reset_chat():

    thread_id = generate_thread_id()

    st.session_state["thread_id"] = thread_id

    add_thread(thread_id)

    st.session_state["message_history"] = []


def add_thread(thread_id):

    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def load_conversation(thread_id):

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    # Async state retrieval using backend event loop
    future = submit_async_task(
        chatbot.aget_state(config)
    )

    state = future.result()

    return state.values.get("messages", [])


def format_content(content):

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        result = []

        for item in content:
            if isinstance(item, dict) and "text" in item:
                result.append(item["text"])
            else:
                result.append(str(item))

        return "".join(result)

    return str(content)


# ======================= Session Initialization ===================

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

add_thread(st.session_state["thread_id"])


# ============================ Sidebar ============================

st.sidebar.title("LangGraph MCP Chatbot")


if st.sidebar.button("New Chat"):

    reset_chat()

    st.rerun()


st.sidebar.header("My Conversations")


for thread_id in st.session_state["chat_threads"][::-1]:

    if st.sidebar.button(str(thread_id), key=str(thread_id)):

        st.session_state["thread_id"] = thread_id

        messages = load_conversation(thread_id)

        temp_messages = []

        for msg in messages:

            if isinstance(msg, HumanMessage):

                temp_messages.append({
                    "role": "user",
                    "content": format_content(msg.content)
                })

            elif isinstance(msg, AIMessage):

                # Skip messages containing only tool calls
                if msg.content:

                    temp_messages.append({
                        "role": "assistant",
                        "content": format_content(msg.content)
                    })

        st.session_state["message_history"] = temp_messages

        st.rerun()


# ============================ Main UI ============================

st.title("LangGraph MCP Chatbot")


# Render conversation history

for message in st.session_state["message_history"]:

    with st.chat_message(message["role"]):

        st.write(message["content"])


user_input = st.chat_input("Type here...")


if user_input:

    # ------------------- User Message -------------------

    st.session_state["message_history"].append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.write(user_input)


    # ------------------- Configuration -------------------

    CONFIG = {
        "configurable": {
            "thread_id": st.session_state["thread_id"]
        },
        "metadata": {
            "thread_id": st.session_state["thread_id"]
        },
        "run_name": "chat_turn"
    }


    # ------------------- Assistant Streaming -------------------

    with st.chat_message("assistant"):

        status_holder = {
            "box": None
        }


        def ai_only_stream():

            event_queue = queue.Queue()


            async def run_stream():

                try:

                    async for message_chunk, metadata in chatbot.astream(
                        {
                            "messages": [
                                HumanMessage(content=user_input)
                            ]
                        },
                        config=CONFIG,
                        stream_mode="messages"
                    ):

                        event_queue.put(
                            (message_chunk, metadata)
                        )

                except Exception as exc:

                    event_queue.put(("error", exc))

                finally:

                    event_queue.put(None)


            # Schedule async streaming on backend event loop
            submit_async_task(run_stream())


            while True:

                item = event_queue.get()

                if item is None:
                    break

                message_chunk, metadata = item


                if message_chunk == "error":
                    raise metadata


                # Detect assistant tool calls
                if isinstance(message_chunk, AIMessage):

                    tool_calls = getattr(
                        message_chunk,
                        "tool_calls",
                        []
                    )

                    if tool_calls:

                        tool_names = ", ".join(
                            call["name"] for call in tool_calls
                        )

                        if status_holder["box"] is None:

                            status_holder["box"] = st.status(
                                f"🔧 Using {tool_names}...",
                                expanded=True
                            )

                        else:

                            status_holder["box"].update(
                                label=f"🔧 Using {tool_names}...",
                                state="running",
                                expanded=True
                            )


                    # Stream assistant response only
                    if message_chunk.content:

                        content = format_content(
                            message_chunk.content
                        )

                        if content:
                            yield content


                # Detect tool execution
                elif isinstance(message_chunk, ToolMessage):

                    tool_name = getattr(
                        message_chunk,
                        "name",
                        "tool"
                    )

                    if status_holder["box"] is None:

                        status_holder["box"] = st.status(
                            f"🔧 Using {tool_name}...",
                            expanded=True
                        )

                    else:

                        status_holder["box"].update(
                            label=f"🔧 Using {tool_name}...",
                            state="running",
                            expanded=True
                        )


        # Display streaming response
        ai_message = st.write_stream(
            ai_only_stream()
        )


        # Complete tool status
        if status_holder["box"] is not None:

            status_holder["box"].update(
                label="✅ Tool finished",
                state="complete",
                expanded=False
            )


    # ------------------- Save Assistant Message -------------------

    st.session_state["message_history"].append({
        "role": "assistant",
        "content": ai_message
    })
