
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.earnings import router as earnings_router
from api.price import router as price_router
from api.data import router as data_router

app = FastAPI(title="Nu Previsions", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

app.include_router(earnings_router)
app.include_router(price_router)
app.include_router(data_router)

@app.get("/health")
def health():
    return {"status": "ok", "version": "2.0.0"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
