from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger

logger.info("准备一把锋利的'切肉刀'...")

# 1. 设定切块的规矩
# chunk_size=50：每一块最多 50 个字符
# chunk_overlap=10：为了防止一句话被从中间硬生生劈开，我们让相邻的两块有 10 个字的重叠（上下文缓冲）
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=50,
    chunk_overlap=10,
)

# 模拟一份长文档
long_document = (
    "大模型应用开发非常有趣。第一步我们需要学习如何搭建工程化脚手架，包括日志和环境变量。"
    "第二步是理解RAG系统的核心，也就是检索增强生成。"
    "在RAG中，Embedding向量化和Text Splitter文档切块是两个最基础但也最重要的环节。"
    "只要掌握了这些，你就能让大模型回答企业内部的私有知识了。"
)

logger.info(f"原文总长度：{len(long_document)} 个字符。")

# 2. 一刀切下去！
chunks = text_splitter.split_text(long_document)

logger.success(f"切块完成！总共切成了 {len(chunks)} 块：")

# 把切好的每一小块打印出来看看
for i, chunk in enumerate(chunks):
    logger.info(f"第 {i+1} 块: 【{chunk}】")