import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from .lstm_forecast import LSTMPriceForecaster

class PriceForecaster:
    def __init__(self, asset_type: str = "stock", horizon_days: int = 5,
                 lookback_days: int = 365, n_simulations: int = 5000,
                 use_lstm: bool = True):
        self.asset_type = asset_type
        self.horizon = horizon_days
        self.lookback = lookback_days
        self.n_simulations = n_simulations
        self.use_lstm = use_lstm
    
    def _fetch_data(self, ticker: str) -> pd.DataFrame:
        end = datetime.now()
        start = end - timedelta(days=self.lookback)
        ticker_yf = ticker if self.asset_type == "crypto" and "-USD" in ticker else ticker
        df = yf.download(ticker_yf, start=start, end=end, auto_adjust=True, progress=False)
        if df.empty:
            raise ValueError(f"Sem dados para {ticker_yf}")
        if isinstance(df.columns, pd.MultiIndex):
            df = df.droplevel(1, axis=1)
        return df
    
    def _compute_features(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df["Close"]
        df = df.copy()
        df["SMA_50"] = close.rolling(50).mean()
        df["SMA_200"] = close.rolling(200).mean()
        delta = close.diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = -delta.where(delta < 0, 0).rolling(14).mean()
        rs = gain / (loss + 1e-9)
        df["RSI_14"] = 100 - (100 / (1 + rs))
        df["Volatility"] = close.pct_change().rolling(20).std()
        df["Volatility_Mean_30"] = df["Volatility"].rolling(30).mean()
        return df.dropna()
    
    def _monte_carlo(self, current_price: float, drift: float, volatility: float) -> dict:
        dt = 1/252
        steps = self.horizon
        Z = np.random.standard_normal((self.n_simulations, steps))
        log_returns = ((drift - 0.5 * volatility**2) * dt + volatility * np.sqrt(dt) * Z)
        paths = current_price * np.exp(np.cumsum(log_returns, axis=1))
        final = paths[:, -1]
        returns = (final - current_price) / current_price
        step_sample = max(1, steps // 50)
        return {
            "paths": paths[:, ::step_sample].tolist(),
            "mean_price": float(final.mean()),
            "median_price": float(np.median(final)),
            "p5": float(np.percentile(final, 5)),
            "p25": float(np.percentile(final, 25)),
            "p75": float(np.percentile(final, 75)),
            "p95": float(np.percentile(final, 95)),
            "prob_profit": float((returns > 0).mean()),
            "mean_return": float(returns.mean()),
            "std_return": float(returns.std()),
        }
    
    def _symbolic_rules(self, df: pd.DataFrame) -> list:
        last = df.iloc[-1]
        rules = []
        rsi = last.get("RSI_14", 50)
        if rsi < 30:
            rules.append({"name": "RSI_oversold", "activation": 0.7, "signal": "bullish"})
        elif rsi > 70:
            rules.append({"name": "RSI_overbought", "activation": 0.7, "signal": "bearish"})
        else:
            rules.append({"name": "RSI_neutral", "activation": 0.3, "signal": "neutral"})
        
        close, sma50, sma200 = last["Close"], last.get("SMA_50"), last.get("SMA_200")
        if pd.notna(sma50) and pd.notna(sma200):
            if close > sma50 > sma200:
                rules.append({"name": "Trend_bullish", "activation": 0.6, "signal": "bullish"})
            elif close < sma50 < sma200:
                rules.append({"name": "Trend_bearish", "activation": 0.6, "signal": "bearish"})
            else:
                rules.append({"name": "Trend_neutral", "activation": 0.3, "signal": "neutral"})
        return rules
    
    def run(self, ticker: str) -> dict:
        df = self._fetch_data(ticker)
        df = self._compute_features(df)
        current_price = float(df["Close"].iloc[-1])
        returns = df["Close"].pct_change().dropna()
        drift = float(returns.mean() * 252)
        volatility = float(returns.std() * np.sqrt(252))
        
        # Monte Carlo (sempre)
        mc = self._monte_carlo(current_price, drift, volatility)
        
        # LSTM (opcional)
        lstm_pred = None
        if self.use_lstm and len(df) > 100:
            try:
                lstm = LSTMPriceForecaster(lookback=60, horizon=self.horizon, epochs=50)
                loss = lstm.train(df)
                lstm_pred = lstm.predict(df, n_steps=self.horizon).tolist()
            except Exception as e:
                print(f"LSTM failed: {e}")
        
        rules = self._symbolic_rules(df)
        
        return {
            "ticker": ticker,
            "asset_type": self.asset_type,
            "current_price": current_price,
            "horizon_days": self.horizon,
            "drift_annual": drift,
            "volatility_annual": volatility,
            "monte_carlo": mc,
            "lstm_predictions": lstm_pred,
            "symbolic_rules": rules,
            "last_close": current_price,
            "generated_at": datetime.now().isoformat(),
        }
