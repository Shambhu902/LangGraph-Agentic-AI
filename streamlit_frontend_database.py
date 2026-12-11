
import streamlit as st
from langgraph_database_backend import chatbot, retrieve_all_threads
from langchain_core.messages import HumanMessage
import uuid

#utility function to generate unique thread id
def generate_thread_id():
    thread_id = uuid.uuid4()
    return thread_id

def reset_chat():
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    add_thread(st.session_state['thread_id'])
    st.session_state['message_history'] = []

def add_thread(thread_id):
    if thread_id not in st.session_state['chat_thread']:
        st.session_state['chat_thread'].append(thread_id)

def load_conversation(thread_id):
    return chatbot.get_state(config={'configurable': {'thread_id': thread_id}}).values['messages']

# Session Setup
if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

if 'chat_thread' not in st.session_state:
    st.session_state['chat_thread'] = retrieve_all_threads()

add_thread(st.session_state['thread_id'])


#Sidebar UI

st.sidebar.title("LangGraph Chatbot")

if st.sidebar.button("New Chat"):
    reset_chat()

st.sidebar.markdown("My Conversation")

for thread_id in st.session_state['chat_thread'][::-1]:  # Display in reverse order
    if st.sidebar.button(str(thread_id)):
        st.session_state['thread_id'] = thread_id
        messages = load_conversation(thread_id)

        temp_messages = []

        for msg in messages:
            if isinstance(msg, HumanMessage):
                temp_messages.append({'role': 'user', 'content': msg.content})
            else:
                temp_messages.append({'role': 'assistant', 'content': msg.content})

        st.session_state['message_history'] = temp_messages





#******Main Chat UI******


# Display previous conversation
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.write(message['content'])


# Get user input
user_input = st.chat_input("Type your message here...")

if user_input:

    # Display and store user message
    with st.chat_message('user'):
        st.write(user_input)

    st.session_state['message_history'].append({
        'role': 'user',
        'content': user_input
    })
    CONFIG = {
        'configurable': {'thread_id': st.session_state['thread_id']},
        'metadata': {
            "thread_id": str(st.session_state['thread_id']),
        },
        "run_name": "chat_turn",
        }
    # Generate assistant response
    with st.chat_message('assistant'):

        ai_message = st.write_stream(
            message_chunk.content
            for message_chunk, metadata in chatbot.stream(
                {'messages': [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode='messages'
            )
            if message_chunk.content
        )

    # Store assistant response
    st.session_state['message_history'].append({
        'role': 'assistant',
        'content': ai_message
    })
