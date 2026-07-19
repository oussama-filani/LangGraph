from __future__ import annotations

import os
from typing import Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

load_dotenv()


DEFAULT_DOCUMENTS = [
    Document(
        page_content=(
            "LangGraph est une bibliotheque pour construire des workflows agentiques "
            "avec des graphes. Un graphe contient un etat partage, des noeuds et des "
            "transitions. Il est utile pour les agents qui ont besoin de cycles, de "
            "conditions et de controle explicite."
        ),
        metadata={"source": "cours-langgraph"},
    ),
    Document(
        page_content=(
            "Un systeme RAG combine retrieval et generation. Le retrieval cherche des "
            "documents pertinents dans une base vectorielle. Le modele genere ensuite "
            "une reponse fondee sur ce contexte."
        ),
        metadata={"source": "cours-rag"},
    ),
    Document(
        page_content=(
            "Un chatbot Agentic RAG peut decider s'il doit rechercher des documents, "
            "evaluer leur pertinence, reformuler la question si le contexte est faible "
            "et produire une reponse finale avec sources."
        ),
        metadata={"source": "architecture-agentic-rag"},
    ),
    Document(
        page_content=(
            "LangGraph Studio permet d'inspecter le graphe, de lancer des executions, "
            "de visualiser le state et de deboguer chaque noeud du workflow."
        ),
        metadata={"source": "langgraph-studio"},
    ),
]


class RagState(TypedDict):
    question: str
    rewritten_question: str
    route: Literal["retrieve", "direct"]
    documents: list[Document]
    answer: str
    attempts: int


class RouteDecision(BaseModel):
    route: Literal["retrieve", "direct"] = Field(
        description="Use retrieve for questions about LangGraph/RAG/course content, direct otherwise."
    )


class GradeDecision(BaseModel):
    relevant: bool = Field(description="True if the documents help answer the question.")


def _chat_model(temperature: float = 0) -> ChatOpenAI:
    return ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        temperature=temperature,
    )


def _build_retriever():
    embeddings = OpenAIEmbeddings(
        model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    )
    vector_store = InMemoryVectorStore.from_documents(DEFAULT_DOCUMENTS, embeddings)
    return vector_store.as_retriever(search_kwargs={"k": 3})


_RETRIEVER = None


def get_retriever():
    global _RETRIEVER
    if _RETRIEVER is None:
        _RETRIEVER = _build_retriever()
    return _RETRIEVER


def route_question(state: RagState) -> dict[str, str]:
    llm = _chat_model().with_structured_output(RouteDecision)
    decision = llm.invoke(
        [
            SystemMessage(
                content=(
                    "Tu routes une question utilisateur. Reponds 'retrieve' si une "
                    "recherche documentaire peut aider; sinon reponds 'direct'."
                )
            ),
            HumanMessage(content=state["question"]),
        ]
    )
    return {"route": decision.route, "attempts": state.get("attempts", 0)}


def direct_answer(state: RagState) -> dict[str, str]:
    llm = _chat_model(temperature=0.2)
    response = llm.invoke(
        [
            SystemMessage(content="Reponds clairement en francais et reste concis."),
            HumanMessage(content=state["question"]),
        ]
    )
    return {"answer": response.content}


def retrieve(state: RagState) -> dict[str, list[Document]]:
    query = state.get("rewritten_question") or state["question"]
    return {"documents": get_retriever().invoke(query)}


def grade_documents(state: RagState) -> dict[str, list[Document]]:
    llm = _chat_model().with_structured_output(GradeDecision)
    question = state.get("rewritten_question") or state["question"]
    kept: list[Document] = []

    for document in state["documents"]:
        decision = llm.invoke(
            [
                SystemMessage(
                    content=(
                        "Evalue si le document aide a repondre a la question. "
                        "Reponds uniquement avec le schema demande."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Question: {question}\n\n"
                        f"Document: {document.page_content}"
                    )
                ),
            ]
        )
        if decision.relevant:
            kept.append(document)

    return {"documents": kept}


def should_rewrite_or_answer(state: RagState) -> Literal["rewrite", "answer"]:
    if state["documents"] or state.get("attempts", 0) >= 1:
        return "answer"
    return "rewrite"


def rewrite_question(state: RagState) -> dict[str, str | int]:
    llm = _chat_model(temperature=0.2)
    response = llm.invoke(
        [
            SystemMessage(
                content=(
                    "Reformule la question pour ameliorer une recherche RAG. "
                    "Garde le meme sens et n'ajoute pas de details inventes."
                )
            ),
            HumanMessage(content=state["question"]),
        ]
    )
    return {
        "rewritten_question": response.content,
        "attempts": state.get("attempts", 0) + 1,
    }


def generate_answer(state: RagState) -> dict[str, str]:
    question = state.get("rewritten_question") or state["question"]
    context = "\n\n".join(
        f"Source: {doc.metadata.get('source', 'inconnue')}\n{doc.page_content}"
        for doc in state["documents"]
    )
    if not context:
        context = "Aucun document pertinent n'a ete trouve."

    llm = _chat_model(temperature=0.1)
    response = llm.invoke(
        [
            SystemMessage(
                content=(
                    "Tu es un assistant de TP LangGraph. Reponds en francais. "
                    "Utilise le contexte fourni. Si le contexte est insuffisant, dis-le."
                )
            ),
            HumanMessage(content=f"Question: {question}\n\nContexte:\n{context}"),
        ]
    )
    return {"answer": response.content}


def select_route(state: RagState) -> Literal["retrieve", "direct"]:
    return state["route"]


builder = StateGraph(RagState)
builder.add_node("route_question", route_question)
builder.add_node("direct_answer", direct_answer)
builder.add_node("retrieve", retrieve)
builder.add_node("grade_documents", grade_documents)
builder.add_node("rewrite_question", rewrite_question)
builder.add_node("generate_answer", generate_answer)

builder.add_edge(START, "route_question")
builder.add_conditional_edges(
    "route_question",
    select_route,
    {"retrieve": "retrieve", "direct": "direct_answer"},
)
builder.add_edge("direct_answer", END)
builder.add_edge("retrieve", "grade_documents")
builder.add_conditional_edges(
    "grade_documents",
    should_rewrite_or_answer,
    {"rewrite": "rewrite_question", "answer": "generate_answer"},
)
builder.add_edge("rewrite_question", "retrieve")
builder.add_edge("generate_answer", END)

graph = builder.compile()


def ask(question: str) -> RagState:
    return graph.invoke(
        {
            "question": question,
            "rewritten_question": "",
            "route": "retrieve",
            "documents": [],
            "answer": "",
            "attempts": 0,
        }
    )


def ask_offline(question: str) -> RagState:
    """Small deterministic fallback used when the OpenAI API is unreachable."""
    query_terms = {
        term.strip(".,;:!?()[]{}").lower()
        for term in question.split()
        if len(term.strip(".,;:!?()[]{}")) > 2
    }

    scored_documents = []
    for document in DEFAULT_DOCUMENTS:
        content = document.page_content.lower()
        score = sum(1 for term in query_terms if term in content)
        if score:
            scored_documents.append((score, document))

    documents = [
        document
        for _, document in sorted(scored_documents, key=lambda item: item[0], reverse=True)
    ][:3]

    if not documents:
        documents = DEFAULT_DOCUMENTS[:2]

    sources = ", ".join(document.metadata.get("source", "inconnue") for document in documents)
    context = " ".join(document.page_content for document in documents)
    answer = (
        "Mode local sans API OpenAI. "
        "D'apres les documents du TP, "
        f"{context} "
        f"Sources: {sources}."
    )

    return {
        "question": question,
        "rewritten_question": "",
        "route": "retrieve",
        "documents": documents,
        "answer": answer,
        "attempts": 0,
    }
