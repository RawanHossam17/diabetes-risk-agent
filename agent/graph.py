import json
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from agent.state import AgentState

MAX_ITERATIONS = 5

FALLBACK_PROMPT = (
    "The iteration limit is reached. Do not request more tools. "
    "Say what was found from the tool results and what is still unresolved. "
    "Do not invent values or sources."
)


def error_result(tool_name, message):
    return json.dumps({"status": "error", "tool": tool_name, "data": None, "error": message})


def build_graph(llm, tools, system_prompt):
    llm_with_tools = llm.bind_tools(tools)
    tools_by_name = {t.name: t for t in tools}

    def llm_node(state: AgentState):
        count = state["iteration_count"] + 1
        entry = {"iteration": count}
        try:
            response = llm_with_tools.invoke(
                [SystemMessage(content=system_prompt)] + state["messages"]
            )
        except Exception as e: 
            entry.update(action="llm_error", tool_output=str(e))
            reply = AIMessage(content=f"Sorry, the language model is unavailable: {e}")
            return {"messages": [reply], "iteration_count": count, "last_tool_error": str(e),
                    "execution_log": state["execution_log"] + [entry]}

        if not response.tool_calls:
            entry.update(action="finish_or_ask_user")
            return {"messages": [response], "iteration_count": count,
                    "execution_log": state["execution_log"] + [entry]}

        response = response.model_copy(update={"tool_calls": response.tool_calls[:1]})
        return {"messages": [response], "iteration_count": count}

    def route_after_llm(state: AgentState):
        last = state["messages"][-1]
        if not (isinstance(last, AIMessage) and last.tool_calls):
            return END
        if state["iteration_count"] >= state["max_iterations"]:
            return "max_iteration_fallback"
        return "tool_node"

    def tool_node(state: AgentState):
        call = state["messages"][-1].tool_calls[0]
        name, args = call["name"], call["args"]
        try:
            if name not in tools_by_name:
                output = error_result(name, "Unknown tool")
            else:
                output = tools_by_name[name].invoke(args)
        except Exception as e:
            output = error_result(name, str(e))

        try:
            parsed = json.loads(output)
            parsed.get("status")
        except (TypeError, ValueError, AttributeError):
            output = error_result(name, "Tool did not return valid JSON")
            parsed = json.loads(output)

        entry = {"iteration": state["iteration_count"], "action": "call_tool",
                 "tool_name": name, "tool_input": args, "tool_output": parsed}
        failed = parsed.get("status") == "error"
        return {
            "messages": [ToolMessage(content=output, tool_call_id=call["id"], name=name)],
            "tool_results": state["tool_results"] + [parsed],
            "execution_log": state["execution_log"] + [entry],
            "last_tool_error": parsed.get("error") if failed else None,
        }

    def max_iteration_fallback(state: AgentState):
        call = state["messages"][-1].tool_calls[0]
        skipped = ToolMessage(
            content=error_result(call["name"], "Not executed: iteration limit reached"),
            tool_call_id=call["id"], name=call["name"],
        )
        system = SystemMessage(content=system_prompt + "\n\n" + FALLBACK_PROMPT)
        try:
            reply = llm.invoke([system] + state["messages"] + [skipped])
        except Exception as e:
            reply = AIMessage(content=f"Sorry, the language model is unavailable: {e}")
        entry = {"iteration": state["iteration_count"], "action": "iteration_limit",
                 "tool_name": call["name"], "tool_input": call["args"],
                 "tool_output": "not executed"}
        return {"messages": [skipped, reply],
                "execution_log": state["execution_log"] + [entry]}

    graph = StateGraph(AgentState)
    graph.add_node("llm_node", llm_node)
    graph.add_node("tool_node", tool_node)
    graph.add_node("max_iteration_fallback", max_iteration_fallback)

    graph.add_edge(START, "llm_node")
    graph.add_conditional_edges(
        "llm_node", route_after_llm,
        ["tool_node", END, "max_iteration_fallback"],
    )
    graph.add_edge("tool_node", "llm_node")
    graph.add_edge("max_iteration_fallback", END)

    return graph.compile(checkpointer=MemorySaver())


def run_turn(app, user_text, thread_id="default"):
    state = app.invoke(
        {"messages": [HumanMessage(content=user_text)],
         "iteration_count": 0, "max_iterations": MAX_ITERATIONS,
         "tool_results": [], "execution_log": [], "last_tool_error": None},
        config={"configurable": {"thread_id": thread_id}},
    )
    # return state["messages"][-1].content, state["execution_log"]
    return state["messages"][-1].text, state["execution_log"]
