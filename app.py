import streamlit as st
from dotenv import load_dotenv
from openai import APIConnectionError, OpenAIError

from langgraph_bdcc.rag_graph import ask, ask_offline

load_dotenv()

st.set_page_config(page_title="Agentic RAG LangGraph", page_icon="LG", layout="wide")

st.title("Chatbot Agentic RAG avec LangGraph")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Bonjour. Pose-moi une question sur LangGraph, RAG ou le TP.",
        }
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Votre question")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Execution du graphe LangGraph..."):
            try:
                result = ask(prompt)
                answer = result["answer"]
            except APIConnectionError:
                result = ask_offline(prompt)
                result["route"] = "offline"
                answer = (
                    "Je n'arrive pas a joindre l'API OpenAI pour le moment. "
                    "Je passe donc en mode local pour que le TP reste testable.\n\n"
                    f"{result['answer']}"
                )
            except OpenAIError as exc:
                result = {}
                answer = f"Erreur OpenAI: `{exc}`"

            st.markdown(answer)

            with st.expander("Details LangGraph"):
                st.write(f"Route choisie: `{result.get('route', '')}`")
                st.write(f"Question reformulee: {result.get('rewritten_question') or 'Non'}")
                st.write(f"Tentatives de reformulation: {result.get('attempts', 0)}")
                sources = [
                    document.metadata.get("source", "inconnue")
                    for document in result.get("documents", [])
                ]
                st.write(f"Sources: {', '.join(sources) if sources else 'Aucune'}")

    st.session_state.messages.append({"role": "assistant", "content": answer})
