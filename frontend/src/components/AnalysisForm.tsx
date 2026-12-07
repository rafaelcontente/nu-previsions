"use client";
import { useState } from "react";
import { Loader2 } from "lucide-react";

type Preset = "earnings" | "price";
interface Props { preset: Preset; onSubmit: (params: any) => void; disabled: boolean; }

export default function AnalysisForm({ preset, onSubmit, disabled }: Props) {
  const [ticker, setTicker] = useState(preset === "earnings" ? "NU" : "AAPL");
  const [startDate, setStartDate] = useState("2021-01-01");
  const [horizon, setHorizon] = useState(preset === "earnings" ? 4 : 5);
  
  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (preset === "earnings") {
      onSubmit({ ticker, start_date: startDate, horizon: Number(horizon), alpha: 0.10, seed: 42 });
    } else {
      onSubmit({ 
        ticker, 
        asset_type: ticker.includes("USD") ? "crypto" : "stock", 
        horizon_days: Number(horizon), 
        lookback_days: 365, 
        n_simulations: 5000 
      });
    }
  };

  return (
    <form onSubmit={handleSubmit} className="p-6 rounded-xl border border-slate-800 bg-slate-900/50">
      <div className="grid md:grid-cols-4 gap-4">
        <div>
          <label className="block text-sm text-slate-400 mb-2">Ticker</label>
          <input 
            type="text" 
            value={ticker} 
            onChange={(e) => setTicker(e.target.value.toUpperCase())} 
            placeholder="NU, AAPL, BTC-USD" 
            className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-800 text-white focus:border-purple-500 outline-none transition"
            required 
          />
        </div>
        {preset === "earnings" && (
          <div>
            <label className="block text-sm text-slate-400 mb-2">Data início</label>
            <input 
              type="date" 
              value={startDate} 
              onChange={(e) => setStartDate(e.target.value)} 
              className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-800 text-white" 
            />
          </div>
        )}
        <div>
          <label className="block text-sm text-slate-400 mb-2">
            {preset === "earnings" ? "Horizonte (trimestres)" : "Horizonte (dias)"}
          </label>
          <input 
            type="number" 
            min={1} 
            max={preset === "earnings" ? 8 : 30} 
            value={horizon} 
            onChange={(e) => setHorizon(e.target.value)} 
            className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-800 text-white" 
          />
        </div>
        <div className="flex items-end">
          <button 
            type="submit" 
            disabled={disabled} 
            className="w-full px-4 py-2 bg-purple-600 hover:bg-purple-500 disabled:bg-slate-700 disabled:cursor-not-allowed rounded-lg font-medium transition flex items-center justify-center gap-2"
          >
            {disabled ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" />
                A analisar…
              </>
            ) : (
              "Analisar"
            )}
          </button>
        </div>
      </div>
      <p className="text-xs text-slate-500 mt-4">
        {preset === "earnings"
          ? "Previsão de EPS trimestral com SARIMAX + Ridge + Conformal Prediction"
          : "Previsão de preço com Monte Carlo + regras neuro-simbólicas (RSI, tendência)"}
      </p>
    </form>
  );
}
