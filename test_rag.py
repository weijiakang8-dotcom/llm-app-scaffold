import os
from dotenv import load_dotenv
from openai import OpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from loguru import logger

# 1. 基础配置：开保险柜，叫快递员
load_dotenv()
api_key = os.getenv("DEEPSEEK_API_KEY")
if not api_key:
    logger.error("保险柜里没找到钥匙！")
    exit()

client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

# 2. 连接本地数据库（直接连刚才建好的 vector_db 文件夹）
logger.info("1. 正在连接本地向量数据库...")
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")
# 注意：这里不需要再存数据了，直接告诉它去哪里读数据
vectorstore = Chroma(persist_directory="./vector_db", embedding_function=embeddings)

# 3. 模拟用户提问 & 检索私有知识 (Retrieval)
user_question = "怎么搭建脚手架？"
logger.info(f"2. 用户提问：【{user_question}】")

docs = vectorstore.similarity_search(user_question, k=1)
retrieved_knowledge = docs[0].page_content
logger.info(f"3. 从数据库捞到了最相关的私有知识：【{retrieved_knowledge}】")

# 4. 把知识和问题打包，交给大模型 (Generation)
logger.info("4. 正在布置'开卷考试'，让大模型组织语言...")

# 这是 RAG 最核心的魔法：写一段“提示词”（Prompt），把背景知识塞进去
prompt = f"""你是一个严谨的 AI 研发助手。请严格根据下面提供的【参考背景知识】来回答用户的【问题】。
如果背景知识里没有提到，就回答“我不知道”，千万不要自己瞎编。

【参考背景知识】：
{retrieved_knowledge}

【问题】：
{user_question}
"""

try:
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )
    logger.success("\n🎉 大模型基于私有知识，给出了完美的最终回答：")
    logger.success(response.choices[0].message.content)
except Exception as e:
    logger.error(f"生成回答时出错了：{e}")