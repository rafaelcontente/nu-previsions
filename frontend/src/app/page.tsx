import Link from "next/link";
import { TrendingUp, Brain, Shield, Zap } from "lucide-react";

export default function Home() {
  return (
    <div className="max-w-7xl mx-auto px-6 py-20">
      <section className="text-center py-20">
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-purple-500/10 border border-purple-500/20 text-purple-400 text-sm mb-6">
          <Brain className="w-4 h-4" /> IA Neuro-Simbólica
        </div>
        <h1 className="text-5xl md:text-6xl font-bold tracking-tight mb-6">
          Previsão financeira<br />
          <span className="bg-gradient-to-r from-purple-400 to-pink-400 bg-clip-text text-transparent">
            rigorosa e auditável
          </span>
        </h1>
        <p className="text-xl text-slate-400 max-w-2xl mx-auto mb-10">
          Dois presets prontos. Escolhe o teu ativo, o sistema faz o resto.
        </p>
        <Link href="/dashboard" className="inline-flex items-center gap-2 px-6 py-3 bg-purple-600 hover:bg-purple-500 rounded-lg font-medium transition">
          <Zap className="w-4 h-4" /> Começar análise
        </Link>
      </section>

      <section className="grid md:grid-cols-2 gap-6 mt-20">
        <PresetCard icon={<TrendingUp className="w-6 h-6" />} title="Preset Earnings" description="Previsão de EPS trimestral com SARIMAX + Ridge + Conformal Prediction." features={["EPS, Receita, Margem", "Intervalo conformal 90%", "Regras neuro-simbólicas"]} href="/dashboard?preset=earnings" color="blue" />
        <PresetCard icon={<TrendingUp className="w-6 h-6" />} title="Preset Preço" description="Previsão de preço de ações e crypto para 3 dias a 1 semana." features={["Ações e Crypto", "Monte Carlo com IC 90%", "Regras RSI, Tendência"]} href="/dashboard?preset=price" color="purple" />
      </section>

      <section className="mt-32">
        <h2 className="text-3xl font-bold text-center mb-12">Porquê Nu Previsions?</h2>
        <div className="grid md:grid-cols-3 gap-8">
          <Feature icon={<Brain className="w-6 h-6" />} title="Neuro-Simbólico" desc="Redes neurais + regras de domínio." />
          <Feature icon={<Shield className="w-6 h-6" />} title="Auditável" desc="Cada decisão registada em audit trail." />
          <Feature icon={<Zap className="w-6 h-6" />} title="Universal" desc="Qualquer ticker, qualquer mercado." />
        </div>
      </section>
    </div>
  );
}

function PresetCard({ icon, title, description, features, href, color }: any) {
  const colorMap: any = { blue: "from-blue-500/20 to-blue-600/5 border-blue-500/20 hover:border-blue-500/40", purple: "from-purple-500/20 to-purple-600/5 border-purple-500/20 hover:border-purple-500/40" };
  return (
    <a href={href} className={`block p-8 rounded-2xl border bg-gradient-to-br ${colorMap[color]} transition group`}>
      <div className="mb-4">{icon}</div>
      <h3 className="text-2xl font-semibold mb-3">{title}</h3>
      <p className="text-slate-400 mb-6">{description}</p>
      <ul className="space-y-2 text-sm text-slate-300">
        {features.map((f: string) => (<li key={f} className="flex items-center gap-2"><div className="w-1.5 h-1.5 rounded-full bg-current" /> {f}</li>))}
      </ul>
      <div className="mt-6 text-sm font-medium text-slate-400 group-hover:text-white transition">Usar preset →</div>
    </a>
  );
}

function Feature({ icon, title, desc }: any) {
  return (
    <div className="p-6 rounded-xl border border-slate-800 bg-slate-900/30">
      <div className="w-12 h-12 rounded-lg bg-purple-500/10 text-purple-400 flex items-center justify-center mb-4">{icon}</div>
      <h3 className="font-semibold mb-2">{title}</h3>
      <p className="text-sm text-slate-400">{desc}</p>
    </div>
  );
}
