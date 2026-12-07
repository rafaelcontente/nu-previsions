import type { Metadata } from "next";
import "./globals.css";
import Link from "next/link";

export const metadata: Metadata = {
  title: "Nu Previsions — Previsão Financeira Neuro-Simbólica",
  description: "Plataforma universal de previsão de earnings e preços",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="pt" className="dark">
      <body className="bg-slate-950 text-slate-100 antialiased">
        <div className="min-h-screen flex flex-col">
          <header className="border-b border-slate-800 bg-slate-900/50 backdrop-blur sticky top-0 z-50">
            <div className="max-w-7xl mx-auto px-6 py-4 flex items-center justify-between">
              <Link href="/" className="flex items-center gap-2">
                <div className="w-8 h-8 bg-purple-600 rounded-lg flex items-center justify-center font-bold">N</div>
                <span className="font-semibold text-lg">Nu Previsions</span>
              </Link>
              <nav className="flex gap-6 text-sm text-slate-400">
                <Link href="/dashboard" className="hover:text-white transition">Dashboard</Link>
                <a href="https://github.com/rafaelcontente/nu-previsions" target="_blank" className="hover:text-white transition">GitHub</a>
              </nav>
            </div>
          </header>
          <main className="flex-1">{children}</main>
          <footer className="border-t border-slate-800 py-6 text-center text-sm text-slate-500">
            Nu Previsions © 2026 — Sistema educacional, não constitui aconselhamento financeiro.
          </footer>
        </div>
      </body>
    </html>
  );
}
