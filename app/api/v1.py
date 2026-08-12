from fastapi import APIRouter, HTTPException
from app.models.schemas import ChatRequest, ChatResponse
from app.core.graph import agent_app
from app.services.eval import evaluate_rag_output

router = APIRouter()

@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest):
    try:
        init_state = {"question": req.question, "intent": "", "context": "", "answer": ""}
        final_state = agent_app.invoke(init_state)
        
        eval_res = None
        if req.enable_eval and final_state["intent"] == "rag":
            eval_res = evaluate_rag_output(
                req.question, final_state["context"], final_state["answer"]
            )
            
        return ChatResponse(
            code=200,
            question=req.question,
            intent=final_state["intent"],
            final_answer=final_state["answer"],
            context=final_state["context"],
            eval_result=eval_res
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))