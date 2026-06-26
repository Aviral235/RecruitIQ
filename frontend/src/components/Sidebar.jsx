import { Users, Sparkles, Loader2 } from "lucide-react";

const DEFAULT_JD = `Senior AI/ML Engineer — Product Team

We are looking for a Senior AI/ML Engineer to join our product engineering team.

Requirements:
- 4+ years of experience in machine learning or AI engineering
- Proficiency in Python, NLP, LLMs, and model fine-tuning
- Experience with embeddings, vector search (Pinecone, Weaviate, FAISS, Milvus)
- Background in building and deploying production ML pipelines
- Strong understanding of Transformer architectures and modern LLM APIs
- Familiarity with MLOps tools: Airflow, MLflow, Weights & Biases

Nice to Have:
- Experience at a high-growth startup or AI product company
- Open source contributions in ML/AI
- Knowledge of RAG systems and semantic search`;

/**
 * Sidebar panel — holds the job description input, file upload,
 * shortlist-size picker, rank button, errors, and post-rank stats.
 */
export default function Sidebar({
  jd, setJd,
  candidates, setCandidates,
  fileName, setFileName,
  topN, setTopN,
  loading, error,
  meta,
  onRank,
  apiBase,
}) {
  /* ── file upload ─────────────────────────────────────────────── */
  const handleFileUpload = (e) => {
    const file = e.target.files[0];
    if (!file) return;
    setFileName(file.name);
    const reader = new FileReader();
    reader.onload = (ev) => {
      try {
        const data = JSON.parse(ev.target.result);
        const list = Array.isArray(data) ? data : data.candidates || [];
        setCandidates(list);
      } catch (err) {
        // error is surfaced by parent via onRank validation
        console.error("JSON parse error:", err);
      }
    };
    reader.readAsText(file);
  };

  /* ── load demo data from backend ────────────────────────────── */
  const loadSampleData = async () => {
    try {
      const res = await fetch(`${apiBase}/load-dataset`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: "data/sample_candidates.json" }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to load sample dataset");
      setCandidates(data.candidates || []);
      setFileName("sample_candidates.json");
      setJd(DEFAULT_JD);
    } catch (e) {
      console.error("Demo load error:", e.message);
    }
  };

  return (
    <aside className="riq-sidebar">
      {/* JD textarea */}
      <div>
        <label className="riq-label">Job Description</label>
        <textarea
          value={jd}
          onChange={(e) => setJd(e.target.value)}
          placeholder="Paste the job description here..."
          className="riq-textarea"
        />
      </div>

      {/* File upload */}
      <div>
        <div className="riq-sidebar__file-header">
          <label className="riq-label">Candidates File (.json)</label>
          <button onClick={loadSampleData} className="riq-link-btn">
            <Sparkles size={10} /> Load Demo Data
          </button>
        </div>
        <label className="riq-upload-zone">
          <Users size={14} className="text-slate-400" />
          <span className="text-sm text-slate-400">
            {candidates
              ? `${candidates.length} candidates — ${fileName}`
              : "Upload JSON file"}
          </span>
          <input
            type="file"
            accept=".json,.jsonl"
            onChange={handleFileUpload}
            className="hidden"
          />
        </label>
      </div>

      {/* Shortlist size picker */}
      <div>
        <label className="riq-label">Shortlist Size</label>
        <select
          value={topN}
          onChange={(e) => setTopN(e.target.value)}
          className="riq-select"
        >
          <option value="5">Top 5</option>
          <option value="10">Top 10</option>
          <option value="20">Top 20</option>
          <option value="50">Top 50</option>
          <option value="all">All</option>
        </select>
      </div>

      {/* Rank button */}
      <button onClick={onRank} disabled={loading} className="riq-btn-primary">
        {loading ? (
          <Loader2 size={16} className="animate-spin" />
        ) : (
          <Sparkles size={16} />
        )}
        {loading ? "Ranking…" : "Rank Candidates"}
      </button>

      {/* Error banner */}
      {error && <div className="riq-error">{error}</div>}

      {/* Post-rank stats grid */}
      {meta && (
        <div className="riq-stats-grid">
          {[
            ["Analyzed", meta.total_analyzed],
            ["Shortlisted", meta.shortlisted],
            ["Avg Score", (meta.avg_score * 100).toFixed(1)],
            ["Top Score", (meta.top_score * 100).toFixed(1)],
          ].map(([label, value]) => (
            <div key={label} className="riq-stat-card">
              <div className="riq-stat-card__value">{value}</div>
              <div className="riq-stat-card__label">{label}</div>
            </div>
          ))}
        </div>
      )}
    </aside>
  );
}
