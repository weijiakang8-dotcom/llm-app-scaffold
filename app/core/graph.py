from typing import Literal
from langgraph.graph import StateGraph, START, END
from app.core.state import AgentState
from app.services.rag import execute_rag
from app.services.tools import execute_salary_tool
from openai import OpenAI
from app.config import settings

client = OpenAI(api_key=settings.DEEPSEEK_API_KEY, base_url=settings.DEEPSEEK_BASE_URL)

def router_node(state: AgentState):
    q = state["question"]
    if any(k in q for k in ["算", "工资", "底薪", "数字"]):
        intent = "tool"
    elif any(k in q for k in ["文档", "脚手架", "制度", "规章"]):
        intent = "rag"
    else:
        intent = "chat"
    return {"intent": intent}

def rag_node(state: AgentState):
    ctx, ans = execute_rag(state["question"])
    return {"context": ctx, "answer": ans}

def tool_node(state: AgentState):
    ans = execute_salary_tool(state["question"])
    return {"context": "工具调用", "answer": ans}

def chat_node(state: AgentState):
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": state["question"]}]
    )
    return {"context": "直连模型", "answer": resp.choices[0].message.content}

def route_decision(state: AgentState) -> Literal["rag_path", "tool_path", "chat_path"]:
    intent = state["intent"]
    return f"{intent}_path" if intent in ["rag", "tool"] else "chat_path"

workflow = StateGraph(AgentState)
workflow.add_node("router", router_node)
workflow.add_node("rag_path", rag_node)
workflow.add_node("tool_path", tool_node)
workflow.add_node("chat_path", chat_node)

workflow.add_edge(START, "router")
workflow.add_conditional_edges("router", route_decision, {
    "rag_path": "rag_path",
    "tool_path": "tool_path",
    "chat_path": "chat_path"
})
workflow.add_edge("rag_path", END)
workflow.add_edge("tool_path", END)
workflow.add_edge("chat_path", END)

agent_app = workflow.compile()