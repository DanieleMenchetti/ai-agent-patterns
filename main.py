from typing import TypedDict, List, Dict, Any
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.3
)

class ToTState(TypedDict):
    question: str
    queue: List[Dict[str, Any]]
    depth: int
    max_depth: int
    beam_size: int
    result: str
    best_thoughts_path: Dict[str, Any]

def expand_nodes(state: ToTState):
    print("\n##### EXPAND NODES #####\n")

    new_queue = []

    for node in state["queue"]:
        thoughts_path = node["thoughts_path"]

        print(f"\n\n# Thoughts path: {thoughts_path}")

        prompt = f"""
        You are expanding a Tree of Thought.

        Current reasoning path:
        {thoughts_path}

        Generate 3 next reasoning steps.
        Return each step on a new line.
        """

        res = llm.invoke(prompt)

        steps = [
            l.strip("- ").strip()
            for l in res.content.split("\n")
            if l.strip()
        ]

        for step in steps:
            new_node = {
                "thoughts_path": thoughts_path + [step],
                "score": 0.0
            }
            new_queue.append(new_node)

            print("\n\n# New node:", new_node)

    return {"queue": new_queue}


def evaluate_nodes(state: ToTState):
    print("\n##### EVALUATE NODES #####\n")

    evaluated = []

    for node in state["queue"]:

        prompt = f"""
        Score this reasoning path from 1 to 10.

        Question: {state['question']}
        Path: {node['thoughts_path']}

        Return only a number.
        """

        res = llm.invoke(prompt).content

        digits = "".join([c for c in res if c.isdigit()])
        score = float(digits) if digits else 5.0

        node["score"] = score
        evaluated.append(node)
    
    print("# Evaluated nodes:", evaluated)
    return {"queue": evaluated}


def prune(state: ToTState):
    print("\n##### PRUNE NODES #####\n")

    sorted_nodes = sorted(
        state["queue"],
        key=lambda x: x["score"],
        reverse=True
    )

    top = sorted_nodes[: state["beam_size"]]

    print("\n\n# Pruned queue", top)
    print("\n\n# Depth", state["depth"]+1)
    return {
        "queue": top,
        "depth": state["depth"] + 1
    }


def should_continue(state: ToTState):
    print("\n\n# Should continue?", state["depth"] < state["max_depth"])
    return state["depth"] < state["max_depth"]


def final_answer(state: ToTState):
    best = max(state["queue"], key=lambda x: x["score"])

    prompt = f"""
    Given the best reasoning path:

    {best['thoughts_path']}

    Answer the question clearly and completely:
    {state['question']}
    """

    res = llm.invoke(prompt)

    return {
        "result": res.content,
        "best_thoughts_path": best
    }


if __name__ == "__main__":
    builder = StateGraph(ToTState)

    builder.add_node("expand", expand_nodes)
    builder.add_node("evaluate", evaluate_nodes)
    builder.add_node("prune", prune)
    builder.add_node("final", final_answer)

    builder.set_entry_point("expand")

    builder.add_edge("expand", "evaluate")
    builder.add_edge("evaluate", "prune")

    builder.add_conditional_edges(
        "prune",
        should_continue,
        {
            True: "expand",
            False: "final"
        }
    )

    builder.add_edge("final", END)

    graph = builder.compile()

    result = graph.invoke({
        "question": "How can I design a scalable multi-agent AI system?",
        "queue": [
            {
                "thoughts_path": ["Problem: How can I design a scalable multi-agent AI system?"],
                "score": 0.0
            }
        ],
        "depth": 0,
        "max_depth": 2,
        "beam_size": 2,
        "result": ""
    })

    print("\n############# FINAL ANSWER #############")

    print(result["result"])
    print("\n# Best thoughts path:", result["best_thoughts_path"]['thoughts_path'])
    print("\n# Best thoughts path score:", result["best_thoughts_path"]['score'])
    


