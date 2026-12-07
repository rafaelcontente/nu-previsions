"use client";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer } from "recharts";

export default function EarningsResults({ data }: { data: any }) {
  return (
    <div className="space-y-6">
      <div className="grid md:grid-cols-3 gap-4">
        <KpiCard label="EPS previsto" value={`$${data.eps_pred?.toFixed(2) ?? "—"}`} />
        <KpiCard label="MAE validação" value={data.mae?.toFixed(4) ?? "—"} />
        <KpiCard label="Veredicto" value={data.verdict ?? "—"} />
      </div>
      {data.coefficients && (
        <div className="p-6 rounded-xl border border-slate-800 bg-slate-900/50">
          <h3 className="font-semibold mb-4">Coeficientes Ridge</h3>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={Object.entries(data.coefficients).map(([k, v]) => ({ feature: k, value: v as number }))} layout="vertical">
              <XAxis type="number" stroke="#64748b" />
              <YAxis dataKey="feature" type="category" stroke="#64748b" width={100} />
              <Tooltip contentStyle={{ backgroundColor: "#0f172a", border: "1px solid #334155" }} />
              <Bar dataKey="value" fill="#a855f7" radius={[0, 4, 4, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}
    </div>
  );
}
function KpiCard({ label, value }: { label: string; value: string }) {
  return (<div className="p-4 rounded-xl border border-slate-800 bg-slate-900/50"><div className="text-xs text-slate-500 mb-1">{label}</div><div className="text-xl font-semibold text-white">{value}</div></div>);
}
