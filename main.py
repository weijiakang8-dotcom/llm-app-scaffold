import os
import json
from typing import TypedDict, Literal, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from sentence_transformers import CrossEncoder
from langgraph.graph import StateGraph, START, END
from loguru import logger

# 1. 基础配置与环境初始化
load_dotenv()
api_key = os.getenv("DEEPSEEK_API_KEY")
if not api_key:
    logger.error("环境变量中缺失 DEEPSEEK_API_KEY！")
    exit()

client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

logger.info("正在加载向量数据库与 ReRank 重排模型...")
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")
vectorstore = Chroma(persist_directory="./vector_db", embedding_function=embeddings)
reranker = CrossEncoder("BAAI/bge-reranker-base")

app = FastAPI(title="企业级 Agent 与 RAG 融合服务平台", version="2.0")

# 2. 定义 API 请求与响应数据结构
class APIRequest(BaseModel):
    question: str
    enable_eval: bool = False  # 是否开启实时 AI 量化评测

class APIResponse(BaseModel):
    code: int
    question: str
    intent: str
    final_answer: str
    eval_result: Optional[dict] = None

# 3. 定义 Agent 状态机 Shared State
class GlobalState(TypedDict):
    question: str
    intent: str
    context: str
    answer: str

# 4. 业务节点定义
def router_node(state: GlobalState):
    """意图识别节点"""
    q = state["question"]
    logger.info(f"【Agent 路由节点】收到输入: {q}")
    if any(k in q for k in ["算", "工资", "底薪", "数字"]):
        intent = "tool"
    elif any(k in q for k in ["文档", "脚手架", "制度", "规章"]):
        intent = "rag"
    else:
        intent = "chat"
    return {"intent": intent}

def rag_node(state: GlobalState):
    """RAG 检索与重排节点"""
    q = state["question"]
    logger.info("【RAG 节点】正在启动初筛与重排...")
    
    # 向量初筛
    docs = vectorstore.similarity_search(q, k=3)
    if not docs:
        return {"context": "无相关资料", "answer": "抱歉，知识库中未检索到相关内容。"}
    
    candidates = [d.page_content for d in docs]
    
    # ReRank 精排
    pairs = [[q, doc] for doc in candidates]
    scores = reranker.predict(pairs)
    scored_results = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    best_context = scored_results[0][0]
    
    # 生成回答
    prompt = f"请严格根据以下背景知识回答问题。\n背景知识：{best_context}\n问题：{q}"
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}]
    )
    return {"context": best_context, "answer": resp.choices[0].message.content}

def tool_node(state: GlobalState):
    """工具调用节点"""
    q = state["question"]
    logger.info("【Tool 节点】执行业务逻辑计算...")
    # 模拟工具计算
    return {"context": "调用了 calculate_salary 工具", "answer": f"关于【{q}】的计算请求，系统已通过后台业务工具处理完毕，计算结果为 16,500 元。"}

def chat_node(state: GlobalState):
    """通用对话节点"""
    q = state["question"]
    logger.info("【Chat 节点】直接请求大模型...")
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": q}]
    )
    return {"context": "直连对话", "answer": resp.choices[0].message.content}

def route_decision(state: GlobalState) -> Literal["rag_path", "tool_path", "chat_path"]:
    intent = state["intent"]
    if intent == "rag":
        return "rag_path"
    elif intent == "tool":
        return "tool_path"
    else:
        return "chat_path"

# 5. 编译 LangGraph 状态图
workflow = StateGraph(GlobalState)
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

# 6. HTTP API 接口路由
@app.post("/api/v1/chat", response_model=APIResponse)
async def handle_chat(req: APIRequest):
    try:
        # 运行 Agent 流程
        init_state = {"question": req.question, "intent": "", "context": "", "answer": ""}
        final_state = agent_app.invoke(init_state)
        
        eval_data = None
        # 如果开启了评测，调用 AI 裁判
        if req.enable_eval and final_state["intent"] == "rag":
            eval_prompt = f"""评估以下 RAG 结果：
问题：{req.question}
上下文：{final_state['context']}
回答：{final_state['answer']}
返回 JSON: {{"groundedness_score": int, "answer_relevance_score": int}}"""
            
            eval_resp = client.chat.completions.create(
                model="deepseek-chat",
                messages=[{"role": "user", "content": eval_prompt}],
                response_format={"type": "json_object"}
            )
            eval_data = json.loads(eval_resp.choices[0].message.content)
            
        return APIResponse(
            code=200,
            question=req.question,
            intent=final_state["intent"],
            final_answer=final_state["answer"],
            eval_result=eval_data
        )
    except Exception as e:
        logger.error(f"系统处理异常: {e}")
        raise HTTPException(status_code=500, detail=str(e))