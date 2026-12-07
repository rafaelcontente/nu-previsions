"use client";
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, Area, AreaChart } from "recharts";

export default function PriceResults({ data }: { data: any }) {
  const mc = data.monte_carlo;
  const current = data.current_price;
  const paths = mc.paths;
  const nSteps = paths[0].length;
  const fanData = Array.from({ length: nSteps }, (_, t) => {
    const values = paths.map((p: number[]) => p[t]).sort((a: number, b: number) => a - b);
    return { day: t + 1, p5: values[Math.floor(values.length * 0.05)], p25: values[Math.floor(values.length * 0.25)], p50: values[Math.floor(values.length * 0.50)], p75: values[Math.floor(values.length * 0.75)], p95: values[Math.floor(values.length * 0.95)] };
  });
  return (
    <div className="space-y-6">
      <div className="grid md:grid-cols-4 gap-4">
        <KpiCard label="Preço atual" value={`$${current.toFixed(2)}`} />
        <KpiCard label="Preço médio (MC)" value={`$${mc.mean_price.toFixed(2)}`} />
        <KpiCard label="IC 90%" value={`[$${mc.p5.toFixed(2)}, $${mc.p95.toFixed(2)}]`} />
        <KpiCard label="Prob. lucro" value={`${(mc.prob_profit * 100).toFixed(1)}%`} positive={mc.prob_profit > 0.5} />
      </div>
      <div className="p-6 rounded-xl border border-slate-800 bg-slate-900/50">
        <h3 className="font-semibold mb-4">Fan Chart — Trajetórias Monte Carlo</h3>
        <ResponsiveContainer width="100%" height={350}>
          <AreaChart data={fanData}>
            <defs>
              <linearGradient id="g95" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#a855f7" stopOpacity={0.3} /><stop offset="100%" stopColor="#a855f7" stopOpacity={0} /></linearGradient>
              <linearGradient id="g50" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#a855f7" stopOpacity={0.6} /><stop offset="100%" stopColor="#a855f7" stopOpacity={0.2} /></linearGradient>
            </defs>
            <XAxis dataKey="day" stroke="#64748b" />
            <YAxis stroke="#64748b" domain={["auto", "auto"]} />
            <Tooltip contentStyle={{ backgroundColor: "#0f172a", border: "1px solid #334155", borderRadius: "8px" }} />
            <Area type="monotone" dataKey="p95" stroke="none" fill="url(#g95)" />
            <Area type="monotone" dataKey="p5" stroke="none" fill="#0f172a" />
            <Area type="monotone" dataKey="p75" stroke="none" fill="url(#g50)" />
            <Area type="monotone" dataKey="p25" stroke="none" fill="#0f172a" />
            <Line type="monotone" dataKey="p50" stroke="#a855f7" strokeWidth={2} dot={false} />
          </AreaChart>
        </ResponsiveContainer>
      </div>
      <div className="p-6 rounded-xl border border-slate-800 bg-slate-900/50">
        <h3 className="font-semibold mb-4">Regras Neuro-Simbólicas</h3>
        <div className="space-y-3">
          {data.symbolic_rules.map((rule: any) => (
            <div key={rule.name} className="flex items-center justify-between p-3 rounded-lg bg-slate-950/50">
              <div><div className="font-medium">{rule.name.replace("_", " ")}</div><div className="text-xs text-slate-500">Ativação: {(rule.activation * 100).toFixed(0)}%</div></div>
              <span className={`px-3 py-1 rounded-full text-xs font-medium ${rule.signal === "bullish" ? "bg-green-500/20 text-green-400" : rule.signal === "bearish" ? "bg-red-500/20 text-red-400" : "bg-slate-700 text-slate-400"}`}>{rule.signal}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
function KpiCard({ label, value, positive }: { label: string; value: string; positive?: boolean }) {
  return (<div className="p-4 rounded-xl border border-slate-800 bg-slate-900/50"><div className="text-xs text-slate-500 mb-1">{label}</div><div className={`text-xl font-semibold ${positive === true ? "text-green-400" : positive === false ? "text-red-400" : "text-white"}`}>{value}</div></div>);
}
