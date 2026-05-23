from typing import TypedDict, Optional

from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END

from pydantic import BaseModel, Field

load_dotenv()

class ReflectionState(TypedDict):
    user_input: str
    critique: Optional[str]
    current_answer: Optional[str]
    score: float
    iteration: int

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.3,
)

def draft_node(state: ReflectionState):
    print("\n\n############### DRAFT_NODE ##################")
    print(f"[INPUT]: user_input:\n{state['user_input']}")

    prompt = f"""
    You are a helpful assistant.

    Question:
    {state['user_input']}

    Write a clear, structured answer.
    The answer must not exceed 100 words. If necessary, truncate the explanation.
    """

    res = llm.invoke(prompt)

    current_answer = res.content
    iteration = state["iteration"] + 1

    print(f"[OUTPUT]: current_answer:\n{current_answer}")
    print(f"[OUTPUT]: iteration:\n{iteration}")

    return {
        "current_answer": current_answer,
        "iteration": iteration
    }

class CritiqueOutput(BaseModel):
    critique: str
    score: float = Field(..., ge=0, le=10)
    
def critique_node(state: ReflectionState):
    print("\n\n############# CRITIQUE_NODE ###############")
    print(f"[INPUT]: user_input:\n{state['user_input']}")
    print(f"\n[INPUT]: current_answer:\n{state['current_answer']}")

    prompt = f"""
    You are a strict senior reviewer.

    TASK:
    {state['user_input']}

    ANSWER:
    {state['current_answer']}

    Evaluate based on:
    - correctness
    - completeness
    - relevance
    - clarity

    Return structured output.
    """

    structured_llm = llm.with_structured_output(CritiqueOutput)
    result = structured_llm.invoke(prompt)

    print(f"[OUTPUT]: critique:\n{result.critique}")
    print(f"[OUTPUT]: score:\n{result.score}")

    return {
        "critique": result.critique,
        "score": result.score
    }


def revise_node(state: ReflectionState):
    print("\n\n################ REVISE_NODE ###################")
    print(f"[INPUT]: user_input:\n{state['user_input']}")
    print(f"\n[INPUT]: current_answer:\n{state['current_answer']}")
    print(f"\n[INPUT]: critique:\n{state['critique']}")

    prompt = f"""
    You are improving an answer.

    Original question:
    {state['user_input']}

    Current answer:
    {state['current_answer']}

    Critique:
    {state['critique']}

    Rewrite a better clear and structured answer.
    The answer must not exceed 100 words. If necessary, truncate the explanation.
    Do not add extra thoughts.
    Write only the answer.
    """

    res = llm.invoke(prompt)

    iteration = state["iteration"] + 1
    current_answer = res.content

    print(f"[OUTPUT]: iteration:\n{iteration}")
    print(f"[OUTPUT]: current_answer:\n{current_answer}")

    return {
        "current_answer": current_answer,
        "iteration": iteration
    }

MAX_ITERATIONS = 3
SCORE_THRESHOLD = 8.5

def should_continue(state: ReflectionState):
    print("\n\n################# SHOULD_CONTINUE #####################")
    print(f"[INPUT]: score:\n{state['score']}")
    print(f"\n[INPUT]: iteration:\n{state['iteration']}")

    if state["score"] >= SCORE_THRESHOLD:
        return END

    if state["iteration"] >= MAX_ITERATIONS:
        return END

    return "revise"

if __name__ == "__main__":
    builder = StateGraph(ReflectionState)

    builder.add_node("draft", draft_node)
    builder.add_node("critique", critique_node)
    builder.add_node("revise", revise_node)

    builder.set_entry_point("draft")

    builder.add_edge("draft", "critique")

    builder.add_conditional_edges(
        "critique",
        should_continue,
        {
            "revise": "revise",
            END: END
        }
    )
    builder.add_edge("revise", "critique")

    graph = builder.compile()

    result = graph.invoke({
        "user_input": "Explain vector databases for RAG systems with examples.",
        "critique": None,
        "current_answer": None,
        "score": 0.0,
        "iteration": 0
    })

    print("\n================ FINAL RESULT ================\n")
    print("USER_INPUT:\n", result.get("user_input"))
    print("\nANSWER:\n", result.get("current_answer"))
    print("\nSCORE:\n", result.get("score"))
    print("\nITERATION:\n", result.get("iteration"))