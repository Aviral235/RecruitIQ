import { useState } from "react";
import { Download, TrendingUp, Loader2 } from "lucide-react";

import Header       from "./components/Header";
import Sidebar      from "./components/Sidebar";
import CandidateCard, { TIERS } from "./components/CandidateCard";

const API = "http://localhost:8000";

// ── Main App ──────────────────────────────────────────────────────────────────

export default function App() {
  const [jd,         setJd]         = useState("");
  const [candidates, setCandidates] = useState(null);
  const [results,    setResults]    = useState(null);
  const [meta,       setMeta]       = useState(null);
  const [loading,    setLoading]    = useState(false);
  const [error,      setError]      = useState("");
  const [topN,       setTopN]       = useState("10");
  const [filter,     setFilter]     = useState("all");
  const [fileName,   setFileName]   = useState("");
  const [bm25Ready,  setBm25Ready]  = useState(false);

  // ── Ranking ────────────────────────────────────────────────────────────────
  const rank = async () => {
    if (!jd.trim())          { setError("Please enter a job description"); return; }
    if (jd.trim().length < 20) { setError("Job description is too short."); return; }
    if (!candidates)         { setError("Please upload a candidates JSON file"); return; }

    setError(""); setLoading(true); setResults(null);

    try {
      const res = await fetch(`${API}/rank`, {
        method:  "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          job_description:   jd,
          candidates,
          top_n:             topN === "all" ? null : parseInt(topN),
          use_vector_filter: true,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        const msg =
          typeof data.detail === "string"   ? data.detail :
          Array.isArray(data.detail)        ? data.detail.map(
            (e) => `${(e.loc || []).join("→")}: ${e.msg}`
          ).join(" | ")                     : JSON.stringify(data.detail);
        throw new Error(msg);
      }
      setResults(data.ranked_candidates);
      setMeta(data.meta);
      // Fetch health to get bm25 status (once per session)
      fetch(`${API}/health`)
        .then((r) => r.json())
        .then((h) => setBm25Ready(h.bm25_ready === true))
        .catch(() => {});
    } catch (e) {
      setError(
        `Error: ${e.message}. Is the backend running? ` +
        `(uvicorn backend.server:app --port 8000)`
      );
    } finally {
      setLoading(false);
    }
  };

  // ── CSV export ─────────────────────────────────────────────────────────────
  const exportCSV = () => {
    if (!results) return;
    const esc = (v) => {
      const s = String(v ?? "");
      return s.includes(",") || s.includes('"') || s.includes("\n")
        ? `"${s.replace(/"/g, '""')}"`
        : s;
    };
    const headers = ["candidate_id", "rank", "score", "reasoning"];
    const rows = results.map((c) => [
      esc(c.candidate_id || ""),
      esc(c.rank || ""),
      esc((c.score || 0).toFixed(4)),
      esc(c.reasoning || c.justification || ""),
    ]);
    const csv  = [headers, ...rows].map((r) => r.join(",")).join("\n");
    const link = document.createElement("a");
    link.href     = "data:text/csv;charset=utf-8," + encodeURIComponent(csv);
    link.download = "recruitiq_submission.csv";
    link.click();
  };

  // ── Filtered results ───────────────────────────────────────────────────────
  const filtered = results
    ? filter === "all" ? results : results.filter((c) => c.tier === filter)
    : [];

  // ── Render ─────────────────────────────────────────────────────────────────
  return (
    <div className="min-h-screen bg-slate-950 font-sans">
      <Header modelUsed={meta?.model_used} bm25Ready={bm25Ready} />

      <div className="flex min-h-[calc(100vh-65px)]">
        <Sidebar
          jd={jd}               setJd={setJd}
          candidates={candidates} setCandidates={setCandidates}
          fileName={fileName}   setFileName={setFileName}
          topN={topN}           setTopN={setTopN}
          loading={loading}
          error={error}
          meta={meta}
          onRank={rank}
          apiBase={API}
        />

        {/* ── Main content panel ────────────────────────────────── */}
        <main className="flex-1 p-6 overflow-y-auto">

          {/* Empty state */}
          {!results && !loading && (
            <div className="flex flex-col items-center justify-center h-full text-center gap-4 text-slate-500">
              <TrendingUp size={48} strokeWidth={1} />
              <div className="text-xl font-semibold text-slate-400">Ready to rank</div>
              <div className="text-sm max-w-xs">
                Upload a candidates JSON, paste a JD, and hit{" "}
                <span className="text-indigo-400 font-medium">Rank Candidates</span> to get
                your AI-powered shortlist — 100% offline, no API key needed.
              </div>
            </div>
          )}

          {/* Loading state */}
          {loading && (
            <div className="flex flex-col items-center justify-center h-full gap-4">
              <Loader2 size={40} className="animate-spin text-indigo-400" />
              <div className="text-slate-400 font-mono text-sm">
                Running hybrid semantic pipeline…
              </div>
              <div className="text-slate-600 text-xs font-mono">
                Stage 1: Multi-field embedding → Stage 2: BM25 + dense scoring → Stage 3: RRF fusion
              </div>
            </div>
          )}

          {/* Results */}
          {results && (
            <div>
              {/* Toolbar */}
              <div className="flex items-center justify-between mb-5">
                <div>
                  <h2 className="text-xl font-bold text-white">Ranked Shortlist</h2>
                  <p className="text-sm text-slate-400 mt-0.5">
                    Click any card to expand full AI reasoning + platform signals
                  </p>
                </div>
                <div className="flex gap-2 flex-wrap">
                  {/* Tier filters */}
                  <div className="flex gap-1">
                    {["all", "strong_fit", "good_fit", "fair_fit", "not_recommended"].map((f) => (
                      <button
                        key={f}
                        onClick={() => setFilter(f)}
                        className={`text-xs px-3 py-1.5 rounded-lg border transition-colors font-mono
                          ${filter === f
                            ? "bg-indigo-600 border-indigo-500 text-white"
                            : "bg-slate-800 border-slate-700 text-slate-400 hover:border-slate-500"}`}
                      >
                        {f === "all" ? "All" : TIERS[f]?.label || f}
                      </button>
                    ))}
                  </div>
                  {/* CSV export */}
                  <button
                    onClick={exportCSV}
                    className="flex items-center gap-1.5 text-xs bg-slate-800 border border-slate-700
                               text-slate-300 px-3 py-1.5 rounded-lg hover:border-slate-500 transition-colors"
                  >
                    <Download size={12} /> Export CSV
                  </button>
                </div>
              </div>

              {/* Candidate list */}
              <div className="space-y-3">
                {filtered.map((c, i) => (
                  <CandidateCard
                    key={c.candidate_id || i}
                    candidate={c}
                    rank={results.indexOf(c) + 1}
                  />
                ))}
                {filtered.length === 0 && (
                  <div className="text-center text-slate-500 py-12">
                    No candidates in this tier.
                  </div>
                )}
              </div>
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
