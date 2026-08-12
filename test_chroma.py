from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from loguru import logger

logger.info("1. 准备切肉刀...")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=50, chunk_overlap=10)

long_document = (
    "大模型应用开发非常有趣。第一步我们需要学习如何搭建工程化脚手架，包括日志和环境变量。"
    "第二步是理解RAG系统的核心，也就是检索增强生成。"
    "在RAG中，Embedding向量化和Text Splitter文档切块是两个最基础但也最重要的环节。"
    "只要掌握了这些，你就能让大模型回答企业内部的私有知识了。"
)

chunks = text_splitter.split_text(long_document)
logger.info(f"文档已切成 {len(chunks)} 块。")

logger.info("2. 唤醒本地的开源数学家...")
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")

logger.info("3. 建立本地向量数据库，把切好的文本变成向量存进去...")
# 这里我们在当前目录下建一个叫 vector_db 的文件夹，用来持久化保存数据
vectorstore = Chroma.from_texts(
    texts=chunks, 
    embedding=embeddings,
    persist_directory="./vector_db"
)
logger.success("数据存入 Chroma 数据库成功！")

logger.info("4. 开始模拟用户提问，进行向量检索！")
user_question = "怎么搭建脚手架？"
logger.info(f"用户提问：【{user_question}】")

# 让 Chroma 数据库去算一算，哪一块文本的向量，和用户问题的向量夹角最小（最相似）
# k=1 表示只拿最相似的那 1 块
docs = vectorstore.similarity_search(user_question, k=1)

logger.success("检索完成！找到最匹配的私有知识：")
logger.info(docs[0].page_content)