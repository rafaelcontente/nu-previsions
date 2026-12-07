"use client";
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, Area, AreaChart, ReferenceLine } from "recharts";
import { TrendingUp, TrendingDown, Minus } from "lucide-react";

export default function PriceResults({ data }: { data: any }) {
  // Proteção contra dados malformados
  if (!data?.monte_carlo?.paths) {
    return (
      <div className="p-6 rounded-xl border border-red-500/30 bg-red-500/10 text-red-300">
        <strong>Dados inválidos:</strong> O resultado não contém trajetórias Monte Carlo.
        Tenta novamente ou verifica o backend.
      </div>
    );
  }

  const mc = data.monte_carlo;
  const current = data.current_price;
  const paths = mc.paths;
  const nSteps = paths[0].length;
  
  const today = new Date();
  const dates = Array.from({ length: nSteps }, (_, i) => {
    const d = new Date(today);
    d.setDate(d.getDate() + i + 1);
    return d.toLocaleDateString("pt-PT", { day: "2-digit", month: "short" });
  });

  const fanData = Array.from({ length: nSteps }, (_, t) => {
    const values = paths.map((p: number[]) => p[t]).sort((a: number, b: number) => a - b);
    return {
      day: t + 1,
      date: dates[t],
      p5: values[Math.floor(values.length * 0.05)],
      p25: values[Math.floor(values.length * 0.25)],
      p50: values[Math.floor(values.length * 0.50)],
      p75: values[Math.floor(values.length * 0.75)],
      p95: values[Math.floor(values.length * 0.95)],
    };
  });

  const probProfit = mc.prob_profit;
  const trendIcon = probProfit > 0.55 ? TrendingUp : probProfit < 0.45 ? TrendingDown : Minus;
  const TrendIcon = trendIcon;
  const trendColor = probProfit > 0.55 ? "text-green-400" : probProfit < 0.45 ? "text-red-400" : "text-slate-400";

  return (
    <div className="space-y-6">
      <div className="grid md:grid-cols-4 gap-4">
        <KpiCard label="Preço atual" value={`$${current.toFixed(2)}`} />
        <KpiCard label="Preço médio (MC)" value={`$${mc.mean_price.toFixed(2)}`} />
        <KpiCard label="IC 90%" value={`[$${mc.p5.toFixed(2)}, $${mc.p95.toFixed(2)}]`} />
        <KpiCard 
          label="Prob. lucro" 
          value={`${(probProfit * 100).toFixed(1)}%`} 
          positive={probProfit > 0.5}
          icon={<TrendIcon className={`w-5 h-5 ${trendColor}`} />}
        />
      </div>

      <div className="p-6 rounded-xl border border-slate-800 bg-slate-900/50">
        <div className="flex items-center justify-between mb-4">
          <h3 className="font-semibold">Fan Chart — Trajetórias Monte Carlo</h3>
          <div className="text-xs text-slate-500">
            Horizonte: {data.horizon_days} dias | Simulações: 5000
          </div>
        </div>
        <ResponsiveContainer width="100%" height={400}>
          <AreaChart data={fanData} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
            <defs>
              <linearGradient id="g95" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#a855f7" stopOpacity={0.3} />
                <stop offset="100%" stopColor="#a855f7" stopOpacity={0} />
              </linearGradient>
              <linearGradient id="g50" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#a855f7" stopOpacity={0.6} />
                <stop offset="100%" stopColor="#a855f7" stopOpacity={0.2} />
              </linearGradient>
            </defs>
            <XAxis 
              dataKey="date" 
              stroke="#64748b" 
              tick={{ fill: "#94a3b8", fontSize: 12 }}
              interval="preserveStartEnd"
            />
            <YAxis 
              stroke="#64748b" 
              domain={["auto", "auto"]}
              tick={{ fill: "#94a3b8", fontSize: 12 }}
              tickFormatter={(v) => `$${v.toFixed(0)}`}
            />
            <Tooltip 
              contentStyle={{ 
                backgroundColor: "#0f172a", 
                border: "1px solid #334155", 
                borderRadius: "8px",
                boxShadow: "0 4px 6px -1px rgba(0, 0, 0, 0.3)"
              }}
              formatter={(value: number) => [`$${value.toFixed(2)}`, undefined]}
              labelFormatter={(label) => `Dia ${label}`}
            />
            <ReferenceLine 
              y={current} 
              stroke="#64748b" 
              strokeDasharray="3 3" 
              label={{ value: `Atual: $${current.toFixed(2)}`, position: "right", fill: "#94a3b8", fontSize: 11 }}
            />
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
          {data.symbolic_rules?.map((rule: any) => (
            <div key={rule.name} className="flex items-center justify-between p-3 rounded-lg bg-slate-950/50">
              <div>
                <div className="font-medium">{rule.name.replace(/_/g, " ")}</div>
                <div className="text-xs text-slate-500">Ativação: {(rule.activation * 100).toFixed(0)}%</div>
              </div>
              <span className={`px-3 py-1 rounded-full text-xs font-medium ${
                rule.signal === "bullish" ? "bg-green-500/20 text-green-400" :
                rule.signal === "bearish" ? "bg-red-500/20 text-red-400" :
                "bg-slate-700 text-slate-400"
              }`}>
                {rule.signal}
              </span>
            </div>
          ))}
        </div>
      </div>

      <div className="grid md:grid-cols-3 gap-4">
        <div className="p-4 rounded-xl border border-slate-800 bg-slate-900/50">
          <div className="text-xs text-slate-500 mb-1">Drift anual</div>
          <div className="text-lg font-semibold text-white">{(data.drift_annual * 100).toFixed(1)}%</div>
        </div>
        <div className="p-4 rounded-xl border border-slate-800 bg-slate-900/50">
          <div className="text-xs text-slate-500 mb-1">Volatilidade anual</div>
          <div className="text-lg font-semibold text-white">{(data.volatility_annual * 100).toFixed(1)}%</div>
        </div>
        <div className="p-4 rounded-xl border border-slate-800 bg-slate-900/50">
          <div className="text-xs text-slate-500 mb-1">Retorno esperado</div>
          <div className={`text-lg font-semibold ${mc.mean_return > 0 ? "text-green-400" : "text-red-400"}`}>
            {(mc.mean_return * 100).toFixed(2)}%
          </div>
        </div>
      </div>

      {data.lstm_predictions && (
        <div className="p-6 rounded-xl border border-slate-800 bg-slate-900/50">
          <h3 className="font-semibold mb-4">Previsão LSTM (dias à frente)</h3>
          <div className="grid grid-cols-5 gap-2">
            {data.lstm_predictions.map((pred: number, i: number) => (
              <div key={i} className="p-3 rounded-lg bg-slate-950/50 text-center">
                <div className="text-xs text-slate-500">Dia {i+1}</div>
                <div className="text-lg font-semibold text-purple-400">${pred.toFixed(2)}</div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

function KpiCard({ label, value, positive, icon }: { label: string; value: string; positive?: boolean; icon?: React.ReactNode }) {
  return (
    <div className="p-4 rounded-xl border border-slate-800 bg-slate-900/50">
      <div className="flex items-center justify-between mb-1">
        <div className="text-xs text-slate-500">{label}</div>
        {icon}
      </div>
      <div className={`text-xl font-semibold ${positive === true ? "text-green-400" : positive === false ? "text-red-400" : "text-white"}`}>
        {value}
      </div>
    </div>
  );
}
