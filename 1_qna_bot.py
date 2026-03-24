from dotenv import load_dotenv
load_dotenv()

import os
import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage

if not os.getenv("GOOGLE_API_KEY"):
    st.error("Missing GOOGLE_API_KEY")
    st.stop()

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

st.title("🤖 AskBuddy - AI QnA Bot")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Show chat history
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).markdown(msg["content"])

query = st.chat_input("Ask anything?")

if query:
    # 1️⃣ Save user message
    st.session_state.messages.append(
        {"role": "user", "content": query}
    )
    st.chat_message("user").markdown(query)

    # 2️⃣ Build memory ONLY from session_state
    chat_history = []
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            chat_history.append(HumanMessage(content=msg["content"]))
        else:
            chat_history.append(AIMessage(content=msg["content"]))

    # 3️⃣ Call Gemini
    res = llm.invoke(chat_history)
    

    # 4️⃣ Save & show AI response
    st.chat_message("ai").markdown(res.content)
    st.session_state.messages.append(
        {"role": "ai", "content": res.content}
    )
