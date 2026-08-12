import json
from openai import OpenAI
from app.config import settings

client = OpenAI(api_key=settings.DEEPSEEK_API_KEY, base_url=settings.DEEPSEEK_BASE_URL)

def evaluate_rag_output(question: str, context: str, answer: str) -> dict:
    prompt = f"""评估以下 RAG 结果：
问题：{question}
上下文：{context}
回答：{answer}
返回 JSON: {{"groundedness_score": int, "answer_relevance_score": int, "reason": "简短分析"}}"""

    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"}
    )
    return json.loads(resp.choices[0].message.content)