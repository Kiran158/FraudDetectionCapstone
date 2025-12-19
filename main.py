from fastapi import FastAPI

from router import train_router, predict_router

app = FastAPI(title="Invoice Fraud Detection API")

@app.get("/health")
def health_check():
    return {"status": "ok"}

app.include_router(train_router)
app.include_router(predict_router)
