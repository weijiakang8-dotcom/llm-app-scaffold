import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from loguru import logger

# 1. 初始化 FastAPI 应用
app = FastAPI(title="企业级 RAG 智能知识库", version="1.0")

# 2. 启动时加载环境变量和本地向量数据库
load_dotenv()
api_key = os.getenv("DEEPSEEK_API_KEY")
if not api_key:
    logger.error("保险柜里没找到钥匙！")
    exit()

client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

logger.info("正在加载本地向量数据库...")
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")
vectorstore = Chroma(persist_directory="./vector_db", embedding_function=embeddings)

# 3. 用 Pydantic 规范前端发过来的请求格式（门卫大爷再次上岗！）
class QueryRequest(BaseModel):
    question: str

# 4. 定义一个 HTTP POST 接口，路径叫 /ask
@app.post("/ask")
async def ask_rag(request: QueryRequest):
    user_question = request.question
    logger.info(f"收到外部网络请求，用户提问：【{user_question}】")
    
    try:
        # 步骤 A：去向量数据库捞知识
        docs = vectorstore.similarity_search(user_question, k=1)
        retrieved_knowledge = docs[0].page_content if docs else "无相关知识"
        
        # 步骤 B：组装开卷考试 Prompt
        prompt = f"""你是一个严谨的 AI 研发助手。请严格根据下面提供的【参考背景知识】来回答用户的【问题】。
如果背景知识里没有提到，就回答“我不知道”，千万不要自己瞎编。

【参考背景知识】：
{retrieved_knowledge}

【问题】：
{user_question}
"""
        # 步骤 C：让大模型生成回答
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}]
        )
        
        answer = response.choices[0].message.content
        logger.success("接口处理成功，已返回答案。")
        
        # 步骤 D：以标准 JSON 格式把结果吐给前端
        return {
            "code": 200,
            "question": user_question,
            "retrieved_knowledge": retrieved_knowledge,
            "answer": answer
        }
        
    except Exception as e:
        logger.error(f"接口报错：{e}")
        raise HTTPException(status_code=500, detail=str(e))