
from fastapi import APIRouter
from typing import Literal

router = APIRouter(prefix="/api/data", tags=["data"])

@router.get("/search")
async def search_tickers(q: str, asset_type: Literal["stock", "crypto"] = "stock"):
    import yfinance as yf
    if asset_type == "crypto":
        import requests
        try:
            r = requests.get(f"https://api.coingecko.com/api/v3/search?query={q}", timeout=5)
            coins = r.json().get("coins", [])[:10]
            return [{"symbol": c["symbol"].upper() + "-USD", "name": c["name"], "type": "crypto"} for c in coins]
        except Exception:
            return []
    else:
        try:
            results = yf.Ticker(q).info
            if results.get("symbol"):
                return [{"symbol": results["symbol"], "name": results.get("shortName", ""), "type": "stock"}]
        except Exception:
            pass
        return []

@router.get("/available")
async def list_available_assets():
    return {
        "stocks": ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "NVDA", "META", "NU", "VALE", "PETR4.SA"],
        "crypto": ["BTC-USD", "ETH-USD", "SOL-USD", "ADA-USD", "XRP-USD"],
    }
