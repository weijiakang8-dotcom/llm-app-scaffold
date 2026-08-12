import os
from dotenv import load_dotenv
from openai import OpenAI
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from loguru import logger

load_dotenv()
api_key = os.getenv("DEEPSEEK_API_KEY")
client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

# 1. 定义 Agent 的“大脑状态”（State）
# 所有的节点（Node）都通过修改这个共同的状态来传递数据
class AgentState(TypedDict):
    user_input: str
    intermediate_thought: str
    final_answer: str

logger.info("正在初始化 Agent 状态机...")

# 2. 定义第一个节点：思考节点（模拟 Agent 分析用户意图）
def think_node(state: AgentState):
    question = state["user_input"]
    logger.info(f"【节点1 - 思考中】收到用户输入: {question}")
    
    # 模拟大模型思考过程
    thought = f"经分析，用户的问题是关于 '{question}' 的，我需要调用知识库来解答。"
    
    # 将思考结果写回状态字典中
    return {"intermediate_thought": thought}

# 3. 定义第二个节点：行动与回答节点（模拟 Agent 给出最终答案）
def act_node(state: AgentState):
    thought = state["intermediate_thought"]
    logger.info(f"【节点2 - 行动中】基于思考结果: {thought}")
    
    # 组装最终回复
    answer = f"Agent 已经成功处理您的请求。内部思考过程是：[{thought}]"
    
    return {"final_answer": answer}

# 4. 用 LangGraph 把节点串联成一张有向图（Graph）
workflow = StateGraph(AgentState)

# 把两个节点注册进图里
workflow.add_node("thinker", think_node)
workflow.add_node("actor", act_node)

# 定义连线（Edge）：从 START 开始 -> 走到 thinker -> 走到 actor -> 走到 END 结束
workflow.add_edge(START, "thinker")
workflow.add_edge("thinker", "actor")
workflow.add_edge("actor", END)

# 编译成可执行的流水线
app = workflow.compile()

logger.success("Agent 状态机编译成功！")

# 5. 运行这个状态机
initial_state = {"user_input": "如何精通AI应用开发？", "intermediate_thought": "", "final_answer": ""}
logger.info("开始驱动 Agent 状态机运转...")

result = app.invoke(initial_state)

logger.success("Agent 执行完毕，最终输出结果：")
logger.info(result["final_answer"])