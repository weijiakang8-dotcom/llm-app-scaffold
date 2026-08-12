import os
from dotenv import load_dotenv
from openai import OpenAI
from loguru import logger
from pydantic import BaseModel

# 1. 给门卫大爷定规矩：必须要交出姓名、年龄、核心技能，缺一不可！而且数据类型必须对！
class ResumeInfo(BaseModel):
    name: str
    age: int
    core_skill: str

load_dotenv()
api_key = os.getenv("DEEPSEEK_API_KEY")

if not api_key:
    logger.error("保险柜里没找到 DEEPSEEK_API_KEY！")
    exit()

client = OpenAI(
    api_key=api_key, 
    base_url="https://api.deepseek.com"
)

logger.info("正在让大模型提取信息...")

try:
    # 2. 发送请求，并强硬要求大模型必须按 JSON 格式输出
    response = client.chat.completions.create(
        model="deepseek-chat",
        response_format={"type": "json_object"}, # 这行很关键，强制输出格式
        messages=[
            {"role": "system", "content": "你是一个严谨的信息提取助手。请提取用户的姓名(name)、年龄(age)和核心技能(core_skill)，并严格以 JSON 格式输出。"},
            {"role": "user", "content": "我叫魏家康，今年22岁，我平时喜欢用Python和Java写代码，最近在猛攻AI应用开发。"}
        ]
    )
    
    # 3. 拿到大模型交上来的原始纸条
    raw_content = response.choices[0].message.content
    logger.info(f"大模型交上来的原始小纸条：\n{raw_content}")
    
    # 4. 门卫大爷开始搜身检查！
    # 尝试把大模型输出的字符串，转换成我们在上面规定的 ResumeInfo 格式
    parsed_info = ResumeInfo.model_validate_json(raw_content)
    
    logger.success("门卫大爷检查通过！格式完全正确。")
    # 检查通过后，我们就可以像调用对象属性一样，安全地使用这些数据了
    logger.info(f"安全提取成功 -> 姓名: {parsed_info.name}, 技能: {parsed_info.core_skill}")

except Exception as e:
    logger.error(f"出错了（可能是大模型没按规矩办事，被门卫大爷拦下了）：{e}")