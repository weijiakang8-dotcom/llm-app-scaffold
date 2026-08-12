from pydantic import BaseModel
from typing import Optional, Any, Dict

class ChatRequest(BaseModel):
    question: str
    enable_eval: bool = False

class ChatResponse(BaseModel):
    code: int
    question: str
    intent: str
    final_answer: str
    context: Optional[str] = None
    eval_result: Optional[Dict[str, Any]] = None