from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class BasicState(TypedDict):
    topic: str
    introduction: str
    concepts: list[str]
    conclusion: str


def write_introduction(state: BasicState) -> dict[str, str]:
    topic = state["topic"]
    return {
        "introduction": (
            f"LangGraph permet de construire des applications LLM sous forme de graphe. "
            f"Dans ce TP, le sujet traite de: {topic}."
        )
    }


def list_concepts(state: BasicState) -> dict[str, list[str]]:
    return {
        "concepts": [
            "State: objet partage entre les noeuds",
            "Node: fonction qui transforme le state",
            "Edge: transition entre deux noeuds",
            "Conditional edge: branchement selon une decision",
            "Compiled graph: application executable",
        ]
    }


def write_conclusion(state: BasicState) -> dict[str, str]:
    concepts = ", ".join(state["concepts"])
    return {"conclusion": f"Le workflow a traverse les concepts suivants: {concepts}."}


builder = StateGraph(BasicState)
builder.add_node("introduction", write_introduction)
builder.add_node("concepts", list_concepts)
builder.add_node("conclusion", write_conclusion)
builder.add_edge(START, "introduction")
builder.add_edge("introduction", "concepts")
builder.add_edge("concepts", "conclusion")
builder.add_edge("conclusion", END)

graph = builder.compile()


def run_basic_demo(topic: str = "les bases de LangGraph") -> None:
    result = graph.invoke({"topic": topic})
    print(result["introduction"])
    print()
    for concept in result["concepts"]:
        print(f"- {concept}")
    print()
    print(result["conclusion"])
