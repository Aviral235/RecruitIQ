# RecruitIQ — Submission Summary
### India Runs Hackathon 2025 · Track 01: Data & AI Challenge

---

## Problem Addressed

> *"Recruiters go through hundreds of profiles and still often miss the right person — because keyword filters can't see what actually matters."*

RecruitIQ replaces keyword-match ATS filters with a **three-stage hybrid semantic AI system** that ranks candidates the way a great recruiter would — by reading the full picture: career narrative, skill depth, behavioural engagement, platform signals — and provides a deterministic, machine-verifiable audit card for every ranking decision.

---

## How It Works

```
Job Description
      │
      ▼
┌──────────────────────────────────────────────────────────┐
│  Stage 1 · Multi-Field Late-Pooling Embedding            │
│                                                          │
│  Zone 1: headline + summary      (weight 0.30)           │
│  Zone 2: career history x3       (weight 0.45) ← richest │
│  Zone 3: skill inventory         (weight 0.25)           │
│                                                          │
│  Each zone independently encoded → weighted L2-pool      │
│  → Dense ANN pre-filter (top 300 by cosine similarity)   │
└────────────────────────┬─────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────────┐
│  Stage 2 · Vectorized Multi-Signal Scorer                │
│  (SkillEmbeddingCache — zero per-skill encode() calls)   │
│                                                          │
│  D1  Semantic Fit          (0–30 pts)                    │
│      Vectorized: pre-computed c_embs @ jd_emb            │
│                                                          │
│  D2  Skills Depth          (0–25 pts)                    │
│      Proficiency × endorsements × duration               │
│      + platform-verified assessment scores               │
│      + taxonomy-aliased semantic similarity (O(1) cache) │
│                                                          │
│  D3  Experience & Career   (0–20 pts)                    │
│      Years vs JD req + career-history embedding          │
│      + education institution tier prestige               │
│                                                          │
│  D4  Engagement Signals    (0–15 pts)                    │
│      open_to_work, profile completeness,                 │
│      interview completion rate, notice period,           │
│      verified contacts                                   │
│                                                          │
│  D5  Platform Activity     (0–10 pts)                    │
│      GitHub activity, saved-by-recruiters,               │
│      connection count, endorsements received             │
└────────────────────────┬─────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────────┐
│  Stage 3 · Reciprocal Rank Fusion  (k=60)                │
│                                                          │
│  Ranker A: Dense bi-encoder rank list                    │
│  Ranker B: BM25Okapi sparse retrieval rank list          │
│  Ranker C: Hard multi-signal score rank list             │
│                                                          │
│  RRF(d) = Σ  1 / (k + rank_r(d))                        │
│  → Pareto-optimal consensus — immune to score-scale      │
└────────────────────────┬─────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────────┐
│  Deterministic Explainability Card (zero LLM)            │
│                                                          │
│  {                                                       │
│    "hire_confidence":        "HIGH|MEDIUM|LOW|DISQUALIFY"│
│    "hard_skills_met":        [...],                      │
│    "soft_matches":           [...],                      │
│    "missing_criticals":      [...],                      │
│    "experience_delta_years": +2.9,                       │
│    "skill_coverage_pct":     63.6,                       │
│    "assessment_verified":    {"React": 87},              │
│    "red_flags":              [...]                       │
│  }                                                       │
│                                                          │
│  6 rule-based red flag detectors (no hallucination):     │
│  ghost profile · exp inflation · assessment gap ·        │
│  job-hopper · unverified identity · domain mismatch      │
└────────────────────────┬─────────────────────────────────┘
                         │
                         ▼
         React Dashboard + output/submission.csv
```

---

## Requirements Checklist

| Requirement | How RecruitIQ v2 Fulfils It |
|---|---|
| Read & understand the JD | `parse_jd()` extracts structured requirements; multi-field late-pooling embeds JD semantically without truncation |
| Look at career history | `_d3_experience_career()` embeds last 3 job descriptions; career zone gets highest pooling weight (0.45) to prevent truncation |
| Look at skills | `_d2_skills_depth()` weights proficiency level, endorsements, duration, and platform assessment scores via `SkillEmbeddingCache` (O(1) lookup) |
| Look at behavioural signals | `_d4_engagement()` uses `open_to_work_flag`, `interview_completion_rate`, `recruiter_response_rate`, `notice_period_days`, verified contacts |
| Look at platform activity | `_d5_platform()` uses `github_activity_score`, `saved_by_recruiters_30d`, `connection_count`, `endorsements_received` |
| Deliver a recruiter-trusted shortlist | `hire_confidence` badge + 5-dimension score breakdown + deterministic audit card in React dashboard |
| Semantic search | Multi-field late-pooling bi-encoder + BM25 sparse ranker fused via RRF |
| Transparent / explainable output | `build_explainability_card()` — deterministic, zero LLM, machine-verifiable JSON per candidate |
| No API keys | 100% offline — no network calls, no external APIs |
| Vocabulary mismatch robustness | BM25 handles exact-term recall; RRF fuses with dense for paraphrase recall |

---

## Key Technical Differentiators vs Standard Pipelines

| Standard JD→Vector→Cosine Pipeline | RecruitIQ v2 |
|---|---|
| Single blob embedding truncates senior profiles | Multi-field late-pooling — career history never truncated |
| Per-skill `model.encode()` in loop — O(N×S) calls | `SkillEmbeddingCache` — 1 batch call, O(1) per-skill lookup |
| Pure dense retrieval — vocabulary mismatch kills recall | RRF(dense + BM25 + hard-signal) — Pareto-optimal fusion |
| Score-scale dominance (one metric swallows others) | RRF immune to scale — each ranker contributes `1/(k+rank)` |
| LLM-generated explanations — slow, hallucination risk | Deterministic audit cards — zero LLM, 6 rule-based detectors |

---

## Reproduce the Results

```bash
# 1. Install dependencies (Python 3.14+)
pip install -r requirements.txt

# 2. Run the ranker against the sample dataset
python rank.py --candidates data/sample_candidates.json --out output/submission.csv

# 3. Run with a custom JD and top-N shortlist
python rank.py \
  --jd data/sample_jd.txt \
  --candidates data/candidates.jsonl \
  --top 10

# 4. (Optional) Start the visual dashboard
# In terminal 1 (from the recruitiq/ directory):
python -m uvicorn backend.server:app --port 8000
# In terminal 2 (from the recruitiq/ directory):
cd frontend && npm install && npm run dev
# Open http://localhost:5173
```

---

## Output Files

| File | Description |
|------|-------------|
| `output/submission.csv` | Hackathon submission format: `candidate_id, rank, score, reasoning` |
| `output/ranked_candidates.json` | Full structured output: 5-dimension scores + explainability card per candidate |

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Embedding model | `all-MiniLM-L6-v2` (sentence-transformers, CPU, multi-field late-pooling) |
| Sparse retrieval | `BM25Okapi` (rank-bm25) |
| Rank fusion | Reciprocal Rank Fusion — k=60 (Cormack et al. 2009) |
| Scoring engine | Vectorized `MultiSignalScorer` + `SkillEmbeddingCache` (NumPy) |
| Explainability | Deterministic `build_explainability_card()` — zero LLM |
| API backend | FastAPI + Uvicorn |
| Frontend | React 18 + Vite + Tailwind CSS |
| Data format | JSON / JSONL (official Redrob schema) |
| Python version | 3.11+ (strict type annotations throughout) |

**Runs 100% offline. No GPU required. No API keys.**
