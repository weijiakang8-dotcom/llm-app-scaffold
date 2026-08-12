from fastapi import FastAPI
from app.api.v1 import router as api_v1_router

app = FastAPI(title="企业级 Agent & RAG 微服务", version="2.0.0")

app.include_router(api_v1_router, prefix="/api/v1")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)