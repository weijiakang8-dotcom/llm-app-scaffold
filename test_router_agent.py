import os
from typing import TypedDict, Literal
from dotenv import load_dotenv
from openai import OpenAI
from langgraph.graph import StateGraph, START, END
from loguru import logger

load_dotenv()
api_key = os.getenv("DEEPSEEK_API_KEY")
client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

# 1. 定义 Agent 的共享账本（状态）
class RouterState(TypedDict):
    user_input: str
    intent: str  # 意图类型: 'rag' | 'tool' | 'chat'
    final_output: str

# 2. 节点 A：总指挥分类节点（Router Node）
def classify_intent_node(state: RouterState):
    question = state["user_input"]
    logger.info(f"【路由节点】正在分析用户意图：{question}")
    
    # 模拟让大模型分析意图（这里用简易逻辑演示判断）
    if "算" in question or "底薪" in question or "数字" in question:
        intent = "tool"
    elif "制度" in question or "脚手架" in question or "文档" in question:
        intent = "rag"
    else:
        intent = "chat"
        
    logger.info(f"【路由决策】分类结果为：[{intent}]")
    return {"intent": intent}

# 3. 节点 B：工具处理节点
def tool_node(state: RouterState):
    logger.info("【Tools 节点】正在调用外部工具计算数字...")
    return {"final_output": "【工具执行完毕】：已为您精准计算出数值。"}

# 4. 节点 C：RAG 检索节点
def rag_node(state: RouterState):
    logger.info("【RAG 节点】正在去本地 Chroma 数据库捞资料...")
    return {"final_output": "【RAG 检索完毕】：根据企业知识库文档，规则如下..."}

# 5. 节点 D：普通闲聊节点
def chat_node(state: RouterState):
    logger.info("【Chat 节点】直接让大模型进行日常回答...")
    return {"final_output": "【闲聊回复】：你好！有什么我可以帮你的？"}

# 6. 条件岔路口：根据 intent 决定把数据流发给谁
def route_decision(state: RouterState) -> Literal["tool_branch", "rag_branch", "chat_branch"]:
    intent = state["intent"]
    if intent == "tool":
        return "tool_branch"
    elif intent == "rag":
        return "rag_branch"
    else:
        return "chat_branch"

# 7. 构建状态图
workflow = StateGraph(RouterState)

# 注册所有节点
workflow.add_node("router", classify_intent_node)
workflow.add_node("tool_branch", tool_node)
workflow.add_node("rag_branch", rag_node)
workflow.add_node("chat_branch", chat_node)

# 建立连线：从起点到路由节点
workflow.add_edge(START, "router")

# 建立“条件边”：从路由节点出来后，根据 route_decision 的返回值决定走向
workflow.add_conditional_edges(
    "router",
    route_decision,
    {
        "tool_branch": "tool_branch",
        "rag_branch": "rag_branch",
        "chat_branch": "chat_branch"
    }
)

# 分支干完活后，统一走向 END
workflow.add_edge("tool_branch", END)
workflow.add_edge("rag_branch", END)
workflow.add_edge("chat_branch", END)

# 编译流程图
app = workflow.compile()

# 测试运行：输入一个需要查文档的问题
test_input = {"user_input": "请帮我查一下公司的脚手架搭建文档", "intent": "", "final_output": ""}
result = app.invoke(test_input)

logger.success("最终执行结果：")
logger.success(result["final_output"])