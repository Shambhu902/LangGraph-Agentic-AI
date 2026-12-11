
import streamlit as st
from langgraph_backend import chatbot
from langchain_core.messages import HumanMessage

# Configuration
CONFIG = {'configurable': {'thread_id': 'thread-1'}}

# Initialize chat history
if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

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
