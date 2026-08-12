from langchain_huggingface import HuggingFaceEmbeddings
from loguru import logger

logger.info("正在唤醒本地的'数学家'（开源向量模型）...")
logger.info("如果是第一次运行，它会自动从网上下载模型权重（大约几十MB），请耐心等它走完进度条~")

try:
    # 1. 加载本地开源的 Embedding 模型
    # BAAI/bge-small-zh-v1.5 是北京智源人工智能研究院开源的优秀中文模型
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")
    
    text = "AI应用开发真是太有意思了！"
    logger.info(f"准备对这句话进行向量化：【{text}】")
    
    # 2. 调用 embed_query 方法，把文字变成数字暗号
    vector = embeddings.embed_query(text)
    
    logger.success("本地转换成功！彻底摆脱云端 API 限制！")
    logger.info(f"这句话变成了一个 {len(vector)} 维的向量！")
    logger.info(f"它的前5个数字坐标长这样：{vector[:5]}...")

except Exception as e:
    logger.error(f"本地转换出错了：{e}")