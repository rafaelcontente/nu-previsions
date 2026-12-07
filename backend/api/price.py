from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel, Field
from typing import Literal
from datetime import datetime
import uuid
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules.forecasting.price_forecast import PriceForecaster

router = APIRouter(prefix="/api/price", tags=["price"])

class PriceRequest(BaseModel):
    ticker: str
    asset_type: Literal["stock", "crypto"] = "stock"
    horizon_days: int = Field(5, ge=1, le=30)
    lookback_days: int = Field(365, ge=60, le=3650)
    n_simulations: int = Field(5000, ge=1000, le=50000)
    use_lstm: bool = True

jobs = {}

@router.post("/run")
async def run_price(req: PriceRequest, bg: BackgroundTasks):
    job_id = str(uuid.uuid4())
    jobs[job_id] = {"job_id": job_id, "status": "running", "preset": "price",
                    "created_at": datetime.now().isoformat(), "result": None, "error": None}
    bg.add_task(_run_price_job, job_id, req)
    return jobs[job_id]

def _run_price_job(job_id: str, req: PriceRequest):
    try:
        forecaster = PriceForecaster(
            asset_type=req.asset_type,
            horizon_days=req.horizon_days,
            lookback_days=req.lookback_days,
            n_simulations=req.n_simulations,
            use_lstm=req.use_lstm,
        )
        result = forecaster.run(req.ticker)
        jobs[job_id]["status"] = "completed"
        jobs[job_id]["result"] = result
    except Exception as e:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["error"] = str(e)

@router.get("/{job_id}")
async def get_price_result(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Job não encontrado")
    return jobs[job_id]
