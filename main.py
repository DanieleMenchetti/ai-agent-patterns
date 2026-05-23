import operator
from typing import TypedDict, List, Tuple, Annotated

from pydantic import BaseModel, Field

from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv

load_dotenv()

class PlanExecuteState(TypedDict):
    user_input: str
    plan: List[str]
    past_steps: Annotated[List[Tuple[str, str]], operator.add]
    response: str


llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.3,
)


class PlannerOutput(BaseModel):
    steps: List[str] = Field(
        description="Ordered list of executable steps"
    )


class ExecutorOutput(BaseModel):
    result: str = Field(
        description="Execution result for the current task"
    )


class ReplannerOutput(BaseModel):
    is_complete: bool = Field(
        description="Whether the objective is complete"
    )

    response: str = Field(
        default="",
        description="Final response if completed"
    )

    steps: List[str] = Field(
        default_factory=list,
        description="Remaining steps if more work is needed"
    )

def planner_node(state: PlanExecuteState):

    print("\n\n############# PLANNER_NODE ###############")

    print(f"[INPUT]: user_input:\n{state['user_input']}")

    prompt = f"""
    You are an expert planning agent.

    Your task is to create a concise step-by-step plan
    to solve the user's request.

    RULES:
    - Produce only actionable steps
    - Keep the plan concise
    - Maximum 5 steps
    - Avoid unnecessary details
    - Steps must be logically ordered

    USER REQUEST:
    {state['user_input']}
    """

    structured_llm = llm.with_structured_output(PlannerOutput)

    result = structured_llm.invoke(prompt)

    print(f"\n[OUTPUT]: generated_plan:\n{result.steps}")

    return {
        "plan": result.steps
    }

def executor_node(state: PlanExecuteState):

    print("\n\n############# EXECUTOR_NODE ###############")

    current_task = state["plan"][0]

    print(f"[INPUT]: current_task:\n{current_task}")

    prompt = f"""
    You are an execution agent.

    Your task is to execute the following step.

    STEP:
    {current_task}

    RULES:
    - Be concise
    - Be accurate
    - Produce a useful result
    - Focus only on the current step
    """

    structured_llm = llm.with_structured_output(ExecutorOutput)

    result = structured_llm.invoke(prompt)

    print(f"\n[OUTPUT]: execution_result:\n{result.result}")

    return {
        "past_steps": [
            (current_task, result.result)
        ],
        "plan": state["plan"][1:]
    }

def replanner_node(state: PlanExecuteState):

    print("\n\n############# REPLANNER_NODE ###############")

    print(f"[INPUT]: user_input:\n{state['user_input']}")
    print(f"\n[INPUT]: remaining_plan:\n{state['plan']}")
    print(f"\n[INPUT]: past_steps:\n{state['past_steps']}")

    prompt = f"""
    You are a replanning agent.

    USER REQUEST:
    {state['user_input']}

    REMAINING PLAN:
    {state['plan']}

    COMPLETED STEPS:
    {state['past_steps']}

    TASK:
    1. Decide whether the objective is fully completed
    2. If completed:
    - set is_complete=True
    - generate a final response
    3. Otherwise:
    - set is_complete=False
    - generate only the remaining steps

    RULES:
    - Do not repeat completed work
    - Keep the plan concise
    - Only include missing work
    """

    structured_llm = llm.with_structured_output(ReplannerOutput)

    result = structured_llm.invoke(prompt)

    print(f"\n[OUTPUT]: is_complete:\n{result.is_complete}")

    if result.is_complete:

        print(f"\n[OUTPUT]: final_response:\n{result.response}")

        return {
            "response": result.response
        }

    print(f"\n[OUTPUT]: updated_plan:\n{result.steps}")

    return {
        "plan": result.steps
    }

def router(state: PlanExecuteState):

    print("\n\n############# ROUTER ###############")

    if state.get("response"):

        print("[ROUTER]: END")

        return END

    if not state.get("plan"):

        print("[ROUTER]: END (empty plan)")

        return END

    print("[ROUTER]: executor_node")

    return "executor_node"


if __name__ == "__main__":
    builder = StateGraph(PlanExecuteState)

    builder.add_node("planner_node", planner_node)
    builder.add_node("executor_node", executor_node)
    builder.add_node("replanner_node", replanner_node)

    builder.add_edge(START, "planner_node")

    builder.add_edge("planner_node", "executor_node")

    builder.add_edge("executor_node", "replanner_node")

    builder.add_conditional_edges(
        "replanner_node",
        router
    )

    graph = builder.compile()

    result = graph.invoke({
        "user_input": "Compare LangGraph, CrewAI, and AutoGen for building production-grade AI agents.",
        "plan": [],
        "past_steps": [],
        "response": ""
    })

    print("\n============== FINAL RESPONSE ================\n")
    print(result.get("response", "No response generated"))