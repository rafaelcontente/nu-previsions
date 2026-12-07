
from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime
import uuid
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules.data_ingestion.nu_data_pipeline import NuDataPipeline
from modules.forecasting.nu_forecast import NuForecaster
from modules.neurosymbolic.nu_verifier import NuVerifier
from modules.reporting.nu_report import NuReport

router = APIRouter(prefix="/api/earnings", tags=["earnings"])

class EarningsRequest(BaseModel):
    ticker: str
    start_date: str = "2021-01-01"
    end_date: Optional[str] = None
    horizon: int = Field(4, ge=1, le=8)
    alpha: float = Field(0.10, ge=0.01, le=0.5)
    seed: int = 42

jobs = {}

@router.post("/run")
async def run_earnings(req: EarningsRequest, bg: BackgroundTasks):
    job_id = str(uuid.uuid4())
    jobs[job_id] = {"job_id": job_id, "status": "running", "preset": "earnings",
                    "created_at": datetime.now().isoformat(), "result": None, "error": None}
    bg.add_task(_run_earnings_job, job_id, req)
    return jobs[job_id]

def _run_earnings_job(job_id: str, req: EarningsRequest):
    try:
        pipeline = NuDataPipeline(ticker=req.ticker, start=req.start_date, end=req.end_date)
        df = pipeline.run()
        forecaster = NuForecaster(alpha=req.alpha, seed=req.seed)
        forecast = forecaster.predict(df, horizon=req.horizon)
        verifier = NuVerifier()
        verified = verifier.verify(forecast, df)
        report = NuReport().to_dict(verified, forecast)
        jobs[job_id]["status"] = "completed"
        jobs[job_id]["result"] = report
    except Exception as e:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["error"] = str(e)

@router.get("/{job_id}")
async def get_earnings_result(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Job não encontrado")
    return jobs[job_id]
