import { Brain, Sparkles, Zap } from "lucide-react";

/**
 * RecruitIQ top navigation bar.
 * Shows the logo, product name, version badge, and currently active model stack.
 */
export default function Header({ modelUsed, bm25Ready }) {
  const defaultModel = "MiniLM-L6-v2 + BM25 + RRF(k=60) · offline";

  return (
    <header className="riq-header">
      <div className="riq-header__brand">
        <div className="riq-header__logo">
          <Brain size={18} className="text-white" />
        </div>
        <div>
          <div className="riq-header__title">
            RecruitIQ
          </div>
          <div className="riq-header__subtitle">
            India Runs · Track 01 · Hybrid Semantic Candidate Ranker
          </div>
        </div>
      </div>

      <div className="flex items-center gap-2">
        {/* RRF badge */}
        <div className="flex items-center gap-1.5 text-xs font-mono text-emerald-400 bg-emerald-950 border border-emerald-800 px-2.5 py-1.5 rounded-full">
          <Zap size={10} />
          RRF + BM25
        </div>

        {/* Model badge */}
        <div className="riq-header__badge">
          <Sparkles size={11} />
          {modelUsed || defaultModel}
        </div>
      </div>
    </header>
  );
}
