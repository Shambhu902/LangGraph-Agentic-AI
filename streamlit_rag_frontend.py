
import uuid

import streamlit as st

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage
)

from langgraph_rag_backend import (
    chatbot,
    ingest_pdf,
    retrieve_all_threads,
    thread_document_metadata,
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

    thread_id = str(thread_id)

    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def load_conversation(thread_id):

    config = {
        "configurable": {
            "thread_id": str(thread_id)
        }
    }

    state = chatbot.get_state(config)

    return state.values.get("messages", [])


def format_content(content):

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        result = []

        for item in content:

            if isinstance(item, dict) and "text" in item:
                result.append(item["text"])

        return "".join(result)

    return str(content)


# ======================= Session Initialization ===================

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = [
        str(thread_id) for thread_id in retrieve_all_threads()
    ]

if "ingested_docs" not in st.session_state:
    st.session_state["ingested_docs"] = {}


add_thread(st.session_state["thread_id"])

thread_key = str(st.session_state["thread_id"])

thread_docs = st.session_state["ingested_docs"].setdefault(
    thread_key, {}
)

threads = st.session_state["chat_threads"][::-1]

selected_thread = None


# ============================ Sidebar ============================

st.sidebar.title("LangGraph PDF Chatbot")

st.sidebar.markdown(
    f"**Thread ID:** `{thread_key}`"
)


# New Chat
if st.sidebar.button("New Chat", use_container_width=True):

    reset_chat()

    st.rerun()


# PDF Information
doc_meta = thread_document_metadata(thread_key)

if doc_meta:

    st.sidebar.success(
        f"Using `{doc_meta.get('filename')}` "
        f"({doc_meta.get('chunks')} chunks from "
        f"{doc_meta.get('documents')} pages)"
    )

elif thread_docs:

    latest_doc = list(thread_docs.values())[-1]

    st.sidebar.success(
        f"Using `{latest_doc.get('filename')}` "
        f"({latest_doc.get('chunks')} chunks from "
        f"{latest_doc.get('documents')} pages)"
    )

else:

    st.sidebar.info("No PDF indexed yet.")


# PDF Upload
uploaded_pdf = st.sidebar.file_uploader(
    "Upload a PDF for this chat",
    type=["pdf"],
    key=f"pdf_uploader_{thread_key}"
)


if uploaded_pdf:

    if uploaded_pdf.name in thread_docs:

        st.sidebar.info(
            f"`{uploaded_pdf.name}` already processed for this chat."
        )

    else:

        try:

            with st.sidebar.status(
                "Indexing PDF...",
                expanded=True
            ) as status_box:

                summary = ingest_pdf(
                    uploaded_pdf.getvalue(),
                    thread_id=thread_key,
                    filename=uploaded_pdf.name
                )

                thread_docs[uploaded_pdf.name] = summary

                status_box.update(
                    label="✅ PDF indexed successfully",
                    state="complete",
                    expanded=False
                )

            st.rerun()

        except Exception as e:

            st.sidebar.error(
                f"PDF indexing failed: {str(e)}"
            )


# Previous Conversations
st.sidebar.subheader("Past Conversations")

if not threads:

    st.sidebar.write("No past conversations yet.")

else:

    for thread_id in threads:

        if st.sidebar.button(
            str(thread_id),
            key=f"side-thread-{thread_id}"
        ):

            selected_thread = str(thread_id)


# ============================ Main Layout ========================

st.title("Multi Utility Chatbot")

st.caption(
    "Chat with your PDF, search the web, calculate numbers "
    "and check stock prices."
)


# ============================ Chat History ========================

for message in st.session_state["message_history"]:

    with st.chat_message(message["role"]):

        st.write(message["content"])


# ============================ User Input ==========================

user_input = st.chat_input(
    "Ask about your document or use tools..."
)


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
            "thread_id": thread_key
        },
        "metadata": {
            "thread_id": thread_key
        },
        "run_name": "chat_turn"
    }


    # ------------------- Assistant Streaming -------------------

    with st.chat_message("assistant"):

        status_holder = {
            "box": None
        }


        def ai_only_stream():

            for message_chunk, metadata in chatbot.stream(
                {
                    "messages": [
                        HumanMessage(content=user_input)
                    ]
                },
                config=CONFIG,
                stream_mode="messages"
            ):

                # Detect tool execution
                if isinstance(message_chunk, ToolMessage):

                    tool_name = getattr(
                        message_chunk,
                        "name",
                        "tool"
                    )

                    if status_holder["box"] is None:

                        status_holder["box"] = st.status(
                            f"🔧 Using `{tool_name}`...",
                            expanded=True
                        )

                    else:

                        status_holder["box"].update(
                            label=f"🔧 Using `{tool_name}`...",
                            state="running",
                            expanded=True
                        )


                # Stream assistant response
                if isinstance(message_chunk, AIMessage):

                    if message_chunk.content:

                        content = format_content(
                            message_chunk.content
                        )

                        if content:
                            yield content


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


    # ------------------- Document Information -------------------

    doc_meta = thread_document_metadata(thread_key)

    if doc_meta:

        st.caption(
            f"Document indexed: {doc_meta.get('filename')} "
            f"(chunks: {doc_meta.get('chunks')}, "
            f"pages: {doc_meta.get('documents')})"
        )


# ============================ Thread Switching ====================

if selected_thread:

    st.session_state["thread_id"] = selected_thread

    messages = load_conversation(selected_thread)

    temp_messages = []

    for msg in messages:

        if isinstance(msg, HumanMessage):

            temp_messages.append({
                "role": "user",
                "content": format_content(msg.content)
            })

        elif isinstance(msg, AIMessage):

            # Ignore empty AI messages containing only tool calls
            if msg.content:

                temp_messages.append({
                    "role": "assistant",
                    "content": format_content(msg.content)
                })

    st.session_state["message_history"] = temp_messages

    st.session_state["ingested_docs"].setdefault(
        selected_thread, {}
    )

    st.rerun()


st.divider()
