from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.recsys.config import Config
from src.recsys.persistence import load_model

app = FastAPI(title="Interest-aware Recommendation API")
cfg = Config()
model = None


class RecommendationResponse(BaseModel):
    rank: int
    user_id: int
    item_id: int
    title: str
    category: str
    score: float
    explanation: str


@app.on_event("startup")
def startup():
    global model
    model = load_model(cfg.model_path)




@app.get("/")
def root():
    return {
        "message": "Прототип рекомендательной системы работает",
        "docs": "/docs",
        "health": "/health",
        "example": "/recommend/1?top_k=10"
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/recommend/{user_id}", response_model=list[RecommendationResponse])
def recommend(user_id: int, top_k: int = 10):
    if model is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    recs = model.recommend(user_id=user_id, top_k=top_k, explain=True)
    return recs[["rank", "user_id", "item_id", "title", "category", "score", "explanation"]].to_dict("records")
