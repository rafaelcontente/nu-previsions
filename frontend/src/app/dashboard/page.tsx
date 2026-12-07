"use client";
import { useState, useEffect } from "react";
import { useSearchParams } from "next/navigation";
import AnalysisForm from "@/components/AnalysisForm";
import EarningsResults from "@/components/EarningsResults";
import PriceResults from "@/components/PriceResults";
import { Share2 } from "lucide-react";

type Preset = "earnings" | "price";
type JobStatus = "idle" | "running" | "completed" | "failed";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export default function Dashboard() {
  const searchParams = useSearchParams();
  const [preset, setPreset] = useState<Preset>((searchParams.get("preset") as Preset) || "earnings");
  const [status, setStatus] = useState<JobStatus>("idle");
  const [jobId, setJobId] = useState<string | null>(null);
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);
  const [lastParams, setLastParams] = useState<any>(null);

  // FIX: limpar resultado ao mudar de preset
  const handlePresetChange = (newPreset: Preset) => {
    setPreset(newPreset);
    setResult(null);
    setJobId(null);
    setStatus("idle");
    setError(null);
  };

  useEffect(() => {
    if (status !== "running" || !jobId) return;
    const interval = setInterval(async () => {
      try {
        const res = await fetch(`${API_BASE}/api/${preset}/${jobId}`);
        const data = await res.json();
        if (data.status === "completed") { 
          setResult(data.result); 
          setStatus("completed"); 
        } else if (data.status === "failed") { 
          setError(data.error); 
          setStatus("failed"); 
        }
      } catch (e) {}
    }, 1500);
    return () => clearInterval(interval);
  }, [jobId, status, preset]);

  const handleSubmit = async (params: any) => {
    setStatus("running"); 
    setError(null); 
    setResult(null);
    setLastParams(params);
    
    const url = new URL(window.location.href);
    url.searchParams.set("preset", preset);
    url.searchParams.set("ticker", params.ticker);
    url.searchParams.set("horizon", params.horizon_days || params.horizon);
    window.history.replaceState({}, "", url.toString());
    
    try {
      const res = await fetch(`${API_BASE}/api/${preset}/run`, {
        method: "POST", 
        headers: { "Content-Type": "application/json" }, 
        body: JSON.stringify(params),
      });
      const data = await res.json();
      setJobId(data.job_id);
    } catch (e: any) { 
      setError(e.message); 
      setStatus("failed"); 
    }
  };

  const handleShare = () => {
    if (navigator.share) {
      navigator.share({
        title: "Nu Previsions - Análise",
        text: `Análise de ${lastParams?.ticker} com Nu Previsions`,
        url: window.location.href,
      });
    } else {
      navigator.clipboard.writeText(window.location.href);
      alert("Link copiado para a área de transferência!");
    }
  };

  return (
    <div className="max-w-7xl mx-auto px-6 py-10">
      <div className="flex items-center justify-between mb-8">
        <h1 className="text-3xl font-bold">Dashboard</h1>
        <div className="flex gap-2">
          {status === "completed" && (
            <button 
              onClick={handleShare}
              className="px-4 py-2 rounded-lg border border-slate-700 hover:border-purple-500 transition flex items-center gap-2 text-sm"
            >
              <Share2 className="w-4 h-4" />
              Partilhar
            </button>
          )}
          <div className="flex gap-2 p-1 bg-slate-900 rounded-lg border border-slate-800">
            <button 
              onClick={() => handlePresetChange("earnings")} 
              className={`px-4 py-2 rounded-md text-sm font-medium transition ${
                preset === "earnings" ? "bg-purple-600 text-white" : "text-slate-400 hover:text-white"
              }`}
            >
              Earnings
            </button>
            <button 
              onClick={() => handlePresetChange("price")} 
              className={`px-4 py-2 rounded-md text-sm font-medium transition ${
                preset === "price" ? "bg-purple-600 text-white" : "text-slate-400 hover:text-white"
              }`}
            >
              Preço
            </button>
          </div>
        </div>
      </div>

      <AnalysisForm preset={preset} onSubmit={handleSubmit} disabled={status === "running"} />

      {status === "running" && (
        <div className="mt-10 p-8 rounded-xl border border-slate-800 bg-slate-900/50 text-center">
          <div className="inline-flex flex-col items-center gap-4">
            <div className="relative">
              <div className="w-12 h-12 border-4 border-purple-500/30 rounded-full"></div>
              <div className="absolute top-0 left-0 w-12 h-12 border-4 border-purple-500 border-t-transparent rounded-full animate-spin"></div>
            </div>
            <div>
              <p className="text-slate-400 font-medium">A analisar {lastParams?.ticker}…</p>
              <p className="text-xs text-slate-500 mt-1">Isto pode demorar 10-30 segundos</p>
            </div>
          </div>
        </div>
      )}

      {status === "failed" && error && (
        <div className="mt-10 p-6 rounded-xl border border-red-500/30 bg-red-500/10 text-red-300">
          <strong>Erro:</strong> {error}
        </div>
      )}

      {status === "completed" && result && (
        <div className="mt-10">
          {preset === "earnings" ? <EarningsResults data={result} /> : <PriceResults data={result} />}
        </div>
      )}
    </div>
  );
}
