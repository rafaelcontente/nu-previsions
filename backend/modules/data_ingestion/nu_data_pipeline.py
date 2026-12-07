
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from pathlib import Path

class NuDataPipeline:
    """Ingestão de dados para earnings (EPS trimestral)."""
    
    def __init__(self, ticker: str, start: str = "2021-01-01", end: str = None):
        self.ticker = ticker
        self.start = start
        self.end = end or datetime.now().strftime("%Y-%m-%d")
    
    def run(self) -> pd.DataFrame:
        stock = yf.Ticker(self.ticker)
        hist = stock.history(start=self.start, end=self.end)
        if hist.empty:
            raise ValueError(f"Sem dados para {self.ticker}")
        
        hist = hist.reset_index()
        hist["Date"] = pd.to_datetime(hist["Date"]).dt.date
        
        # Features básicas
        hist["return"] = hist["Close"].pct_change()
        hist["volatility_20d"] = hist["return"].rolling(20).std()
        hist["sma_50"] = hist["Close"].rolling(50).mean()
        hist["sma_200"] = hist["Close"].rolling(200).mean()
        
        return hist.dropna()

    def get_quarterly_financials(self) -> pd.DataFrame:
        """Tenta obter dados trimestrais (income statement)."""
        stock = yf.Ticker(self.ticker)
        try:
            inc = stock.quarterly_financials
            if inc.empty:
                return pd.DataFrame()
            return inc.T
        except Exception:
            return pd.DataFrame()
