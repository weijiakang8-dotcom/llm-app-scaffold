from sentence_transformers import CrossEncoder
from loguru import logger

logger.info("正在加载本地的'精细化裁判'（ReRanker 模型）...")
# BCEmbedding 或 BAAI 出品的 bge-reranker-large 是业界非常能打的开源重排模型
# 这里我们用一个轻量快速的中文重排模型
reranker = CrossEncoder("BAAI/bge-reranker-base")

user_question = "服务器故障代码ERR-9527怎么处理？"

# 假设向量数据库给我们初筛出了 3 个候选文本片段（其中只有第 2 个包含精确代码）
candidates = [
    "服务器常规维护指南：定期清理日志，检查CPU和内存占用率，确保散热正常。",
    "系统异常排查手册：当遇到故障代码ERR-9527时，请立即重启网卡并联系运维主管。",
    "数据库连接超时通常是因为网络抖动，可以通过调整timeout参数来缓解。"
]

logger.info(f"用户提问：【{user_question}】")
logger.info(f"初筛出来的候选文本数量：{len(candidates)} 个")

# 1. 让裁判模型（CrossEncoder）把问题和每一个候选文本拼在一起打分
# 它的原理是让问题和文本做深度交叉注意力计算，准确度远高于单纯算向量夹角
pairs = [[user_question, doc] for doc in candidates]
scores = reranker.predict(pairs)

# 2. 把候选文本和它们的分数绑在一起，按分数从高到低排序
scored_results = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)

logger.success("重排（ReRank）打分完成！最终精选结果：")
for i, (doc, score) in enumerate(scored_results):
    logger.info(f"排名 {i+1} (得分: {score:.4f}): 【{doc}】")