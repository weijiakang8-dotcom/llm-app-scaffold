import os
import json
from dotenv import load_dotenv
from openai import OpenAI
from loguru import logger

load_dotenv()
api_key = os.getenv("DEEPSEEK_API_KEY")
client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

# 模拟一次 RAG 系统运行的输入与输出
user_question = "公司的脚手架怎么搭建？"
retrieved_context = "第一步我们需要学习如何搭建工程化脚手架，包括日志和环境变量。"
generated_answer = "根据文档，搭建工程化脚手架的第一步是配置日志和环境变量。"

logger.info("正在启动 AI 裁判员，对 RAG 输出进行自动化【真实性与相关度】打分...")

# 构造给裁判模型的 Prompt，强制它以结构化 JSON 吐出评分和理由
eval_prompt = f"""你是一个极其严谨的 AI 评测专家。请根据以下内容，对 RAG 系统的回答进行量化打分（0-10分）。

【用户问题】: {user_question}
【检索到的上下文】: {retrieved_context}
【大模型生成的回答】: {generated_answer}

请评估两个维度：
1. groundedness (忠实度)：回答是否完全基于上下文？有没有瞎编？
2. answer_relevance (相关度)：回答是否正面解答了用户的问题？

必须严格返回 JSON 格式，包含以下字段：
{{
  "groundedness_score": int,
  "groundedness_reason": "简短原因",
  "answer_relevance_score": int,
  "answer_relevance_reason": "简短原因"
}}
"""

try:
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": eval_prompt}],
        response_format={"type": "json_object"}
    )
    
    eval_result = json.loads(response.choices[0].message.content)
    
    logger.success("🏆 自动化评测完成！裁判员打分如下：")
    logger.info(f"忠实度得分: {eval_result['groundedness_score']}/10 | 原因: {eval_result['groundedness_reason']}")
    logger.info(f"相关度得分: {eval_result['answer_relevance_score']}/10 | 原因: {eval_result['answer_relevance_reason']}")

except Exception as e:
    logger.error(f"评测过程出错: {e}")