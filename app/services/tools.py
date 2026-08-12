from loguru import logger

def execute_salary_tool(question: str) -> str:
    logger.info(f"[Tools Service] 触发薪资计算逻辑: {question}")
    return f"针对【{question}】，系统已调用后台 HR 业务接口，计算所得实际总额为 16,500 元。"