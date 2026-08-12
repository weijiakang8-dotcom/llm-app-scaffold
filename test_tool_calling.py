import os
import json
from dotenv import load_dotenv
from openai import OpenAI
from loguru import logger

load_dotenv()
api_key = os.getenv("DEEPSEEK_API_KEY")
client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

# 1. 定义一个真正的 Python 函数（也就是大模型可以调用的“工具”）
def calculate_salary(base: int, bonus: int) -> str:
    """计算员工的总薪资。当需要计算工资时必须调用此工具。"""
    total = base + bonus
    logger.success(f"【工具被触发】正在执行计算：基础底薪 {base} + 绩效奖金 {bonus} = {total}")
    return json.dumps({"total_salary": total}, ensure_ascii=False)

# 2. 用标准的 OpenAI 格式把工具的“说明书”打包好，告诉大模型我们有哪些武器
tools = [
    {
        "type": "function",
        "function": {
            "name": "calculate_salary",
            "description": "计算员工的总薪资，输入基础底薪和绩效奖金",
            "parameters": {
                "type": "object",
                "properties": {
                    "base": {"type": "integer", "description": "基础底薪"},
                    "bonus": {"type": "integer", "description": "绩效奖金"}
                },
                "required": ["base", "bonus"]
            }
        }
    }
]

# 3. 模拟用户提问
user_question = "我底薪是 12000，绩效奖金是 4500，帮我算算我总共能拿多少钱？"
logger.info(f"用户提问：【{user_question}】")

messages = [{"role": "user", "content": user_question}]

# 4. 第一次请求大模型：让它判断是否需要调用工具
logger.info("正在将问题提交给大模型，让它决定是否需要调用工具...")
response = client.chat.completions.create(
    model="deepseek-chat",
    messages=messages,
    tools=tools, # 把武器库亮出来
    tool_choice="auto"
)

response_message = response.choices[0].message

# 5. 检查大模型是不是决定调用工具了
if response_message.tool_calls:
    logger.info("大模型识破了意图：它决定不自己瞎算，而是呼叫外部工具！")
    
    # 拿到大模型点名要调用的工具名字和参数
    tool_call = response_message.tool_calls[0]
    function_name = tool_call.function.name
    function_args = json.loads(tool_call.function.arguments)
    
    logger.info(f"大模型点名调用的工具: {function_name}")
    logger.info(f"大模型解析出来的传入参数: {function_args}")
    
    # 在 Python 里真正执行这个函数
    if function_name == "calculate_salary":
        tool_result = calculate_salary(
            base=function_args.get("base"),
            bonus=function_args.get("bonus")
        )
        
        # 6. 把工具跑出来的结果再塞回给大模型，让它组织最终的优雅回答
        messages.append(response_message) # 把大模型的工具呼叫记录追加进去
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": tool_result
        })
        
        logger.info("正在把工具计算的结果喂回给大模型，生成最终回复...")
        final_response = client.chat.completions.create(
            model="deepseek-chat",
            messages=messages
        )
        
        logger.success("最终完美回答：")
        logger.success(final_response.choices[0].message.content)
else:
    logger.info(f"大模型直接回答了：{response_message.content}")