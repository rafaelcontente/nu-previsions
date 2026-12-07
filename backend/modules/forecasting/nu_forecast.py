
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

class NuForecaster:
    """Ensemble SARIMAX + Ridge para EPS."""
    
    def __init__(self, alpha: float = 0.10, seed: int = 42):
        self.alpha = alpha
        self.seed = seed
        np.random.seed(seed)
    
    def predict(self, df: pd.DataFrame, horizon: int = 4) -> dict:
        """Previsão simples baseada em tendência + Ridge."""
        close = df["Close"].values
        n = len(close)
        
        # Ridge com features temporais
        X = np.column_stack([
            np.arange(n),
            np.sin(np.arange(n) * 2 * np.pi / 4),  # sazonalidade trimestral
            np.sin(np.arange(n) * 2 * np.pi / 52), # sazonalidade semanal
        ])
        y = close
        
        # Split cronológico
        split = int(n * 0.8)
        X_tr, X_te = X[:split], X[split:]
        y_tr, y_te = y[:split], y[split:]
        
        model = Ridge(alpha=1.0)
        model.fit(X_tr, y_tr)
        y_pred_te = model.predict(X_te)
        mae = float(mean_absolute_error(y_te, y_pred_te))
        
        # Previsão horizonte
        future_idx = np.arange(n, n + horizon)
        future_X = np.column_stack([
            future_idx,
            np.sin(future_idx * 2 * np.pi / 4),
            np.sin(future_idx * 2 * np.pi / 52),
        ])
        eps_pred = model.predict(future_X)
        
        # Monte Carlo simples
        n_sims = 5000
        noise = np.random.normal(0, mae, (n_sims, horizon))
        sims = eps_pred[None, :] + noise
        p5, p50, p95 = np.percentile(sims, [5, 50, 95], axis=0)
        
        return {
            "eps_pred": float(eps_pred[-1]),
            "eps_series": eps_pred.tolist(),
            "mae": mae,
            "p5": float(p5[-1]),
            "p50": float(p50[-1]),
            "p95": float(p95[-1]),
            "coefficients": dict(zip(["trend", "quarterly", "weekly"], model.coef_.tolist())),
            "simulations": sims.tolist(),
        }
