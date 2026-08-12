from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from sentence_transformers import CrossEncoder
from openai import OpenAI
from app.config import settings
from loguru import logger

client = OpenAI(api_key=settings.DEEPSEEK_API_KEY, base_url=settings.DEEPSEEK_BASE_URL)
embeddings = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)
vectorstore = Chroma(persist_directory=settings.VECTOR_DB_DIR, embedding_function=embeddings)
reranker = CrossEncoder(settings.RERANK_MODEL)

def execute_rag(question: str) -> tuple[str, str]:
    logger.info(f"[RAG Service] 开始初筛与 ReRank 重排: {question}")
    docs = vectorstore.similarity_search(question, k=3)
    if not docs:
        return "无相关资料", "抱歉，知识库中未检索到相关内容。"
    
    candidates = [d.page_content for d in docs]
    pairs = [[question, doc] for doc in candidates]
    scores = reranker.predict(pairs)
    best_context = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)[0][0]
    
    prompt = f"请严格根据以下背景知识回答问题。\n背景知识：{best_context}\n问题：{question}"
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}]
    )
    return best_context, resp.choices[0].message.content