"use client";
import { useState, useEffect } from "react";
import { useSearchParams } from "next/navigation";
import AnalysisForm from "@/components/AnalysisForm";
import EarningsResults from "@/components/EarningsResults";
import PriceResults from "@/components/PriceResults";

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

  useEffect(() => {
    if (status !== "running" || !jobId) return;
    const interval = setInterval(async () => {
      try {
        const res = await fetch(`${API_BASE}/api/${preset}/${jobId}`);
        const data = await res.json();
        if (data.status === "completed") { setResult(data.result); setStatus("completed"); }
        else if (data.status === "failed") { setError(data.error); setStatus("failed"); }
      } catch (e) {}
    }, 1500);
    return () => clearInterval(interval);
  }, [jobId, status, preset]);

  const handleSubmit = async (params: any) => {
    setStatus("running"); setError(null); setResult(null);
    try {
      const res = await fetch(`${API_BASE}/api/${preset}/run`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(params),
      });
      const data = await res.json();
      setJobId(data.job_id);
    } catch (e: any) { setError(e.message); setStatus("failed"); }
  };

  return (
    <div className="max-w-7xl mx-auto px-6 py-10">
      <div className="flex items-center justify-between mb-8">
        <h1 className="text-3xl font-bold">Dashboard</h1>
        <div className="flex gap-2 p-1 bg-slate-900 rounded-lg border border-slate-800">
          <button onClick={() => setPreset("earnings")} className={`px-4 py-2 rounded-md text-sm font-medium transition ${preset === "earnings" ? "bg-purple-600 text-white" : "text-slate-400 hover:text-white"}`}>Earnings</button>
          <button onClick={() => setPreset("price")} className={`px-4 py-2 rounded-md text-sm font-medium transition ${preset === "price" ? "bg-purple-600 text-white" : "text-slate-400 hover:text-white"}`}>Preço</button>
        </div>
      </div>
      <AnalysisForm preset={preset} onSubmit={handleSubmit} disabled={status === "running"} />
      {status === "running" && (
        <div className="mt-10 p-8 rounded-xl border border-slate-800 bg-slate-900/50 text-center">
          <div className="inline-block w-8 h-8 border-2 border-purple-500 border-t-transparent rounded-full animate-spin mb-4" />
          <p className="text-slate-400">A analisar…</p>
        </div>
      )}
      {status === "failed" && error && <div className="mt-10 p-6 rounded-xl border border-red-500/30 bg-red-500/10 text-red-300"><strong>Erro:</strong> {error}</div>}
      {status === "completed" && result && (preset === "earnings" ? <EarningsResults data={result} /> : <PriceResults data={result} />)}
    </div>
  );
}
