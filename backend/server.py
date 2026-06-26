"""
RecruitIQ — FastAPI Backend (v2)
Exposes the hybrid semantic ranker as a REST API for the React dashboard.
Runs 100% offline — no external API calls required.

New in v2:
  - Explainability card attached to every ranked candidate response
  - model_used reflects RRF + BM25 upgrade
  - /score-single also returns explainability card
"""

import json
import sys
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).parent.parent))
from pipeline.ranker import (
    run_pipeline, load_candidates, parse_jd,
    MultiSignalScorer, EMBED_MODEL, HAS_SBERT, HAS_BM25,
    batch_embed_candidates, get_model,
)
from pipeline.explainer import build_explainability_card

app = FastAPI(
    title="RecruitIQ API",
    description=(
        "Offline AI candidate ranking — multi-field late-pooling embeddings, "
        "BM25 sparse retrieval, and Reciprocal Rank Fusion"
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Request models ────────────────────────────────────────────────────────────

class RankRequest(BaseModel):
    job_description:   str
    candidates:        List[Dict[str, Any]]
    top_n:             Optional[int] = None
    use_vector_filter: bool = True


class SingleScoreRequest(BaseModel):
    job_description: str
    candidate:       Dict[str, Any]


class LoadDatasetRequest(BaseModel):
    path: str = "data/sample_candidates.json"


# ── Schema normalizer ─────────────────────────────────────────────────────────

def normalize_candidate(c: dict) -> dict:
    """Normalize both real Redrob schema and simple flat schema to real schema shape."""
    if "profile" in c and isinstance(c.get("profile"), dict):
        return c

    skills_raw = c.get("skills", [])
    if skills_raw and isinstance(skills_raw[0], str):
        skills = [
            {"name": s, "proficiency": "intermediate",
             "endorsements": 0, "duration_months": 12}
            for s in skills_raw
        ]
    else:
        skills = skills_raw or []

    career_raw = c.get("career_history", "")
    if isinstance(career_raw, str):
        career = [{
            "company": c.get("company", "N/A"),
            "title": c.get("current_role", ""),
            "start_date": "2020-01-01", "end_date": None,
            "duration_months": 24, "is_current": True,
            "industry": "Technology", "company_size": "51-200",
            "description": career_raw,
        }]
    elif isinstance(career_raw, list) and career_raw and isinstance(career_raw[0], str):
        career = [{
            "company": c.get("company", "N/A"),
            "title": c.get("current_role", ""),
            "start_date": "2020-01-01", "end_date": None,
            "duration_months": 24, "is_current": True,
            "industry": "Technology", "company_size": "51-200",
            "description": " ".join(career_raw),
        }]
    else:
        career = career_raw or []

    beh  = c.get("behavioral_signals", "")
    plat = c.get("platform_activity", "")

    comp_m   = re.search(r'completeness:\s*([\d.]+)', beh)
    rr_m     = re.search(r'response rate:\s*([\d.]+)', beh)
    notice_m = re.search(r'notice period:\s*([\d.]+)', beh)
    github_m = re.search(r'GitHub activity score:\s*([\d.]+)', plat)
    conn_m   = re.search(r'Connection count:\s*([\d.]+)', plat)

    return {
        "candidate_id": c.get("id", c.get("candidate_id", "")),
        "profile": {
            "anonymized_name":    c.get("name", "Anonymous"),
            "headline":           c.get("current_role", ""),
            "summary":            c.get("summary", ""),
            "location":           c.get("location", ""),
            "country":            "India",
            "years_of_experience": float(c.get("years_experience", 0) or 0),
            "current_title":      c.get("current_role", ""),
            "current_company":    c.get("company", ""),
            "current_company_size": "51-200",
            "current_industry":   "Technology",
        },
        "career_history": career,
        "education":      [],
        "skills":         skills,
        "certifications": [
            {"name": cert, "issuer": "N/A", "year": 2023}
            for cert in c.get("certifications", [])
        ],
        "redrob_signals": {
            "profile_completeness_score": float(comp_m.group(1)) if comp_m else 70.0,
            "signup_date":                "2025-01-01",
            "last_active_date":           "2026-01-01",
            "open_to_work_flag":          True,
            "profile_views_received_30d": 10,
            "applications_submitted_30d": 2,
            "recruiter_response_rate":    float(rr_m.group(1))     if rr_m     else 0.5,
            "avg_response_time_hours":    48.0,
            "skill_assessment_scores":    {},
            "connection_count":           int(float(conn_m.group(1))) if conn_m else 200,
            "endorsements_received":      10,
            "notice_period_days":         int(float(notice_m.group(1))) if notice_m else 30,
            "expected_salary_range_inr_lpa": {"min": 10, "max": 20},
            "preferred_work_mode":        "hybrid",
            "willing_to_relocate":        True,
            "github_activity_score":      float(github_m.group(1)) if github_m else -1,
            "search_appearance_30d":      50,
            "saved_by_recruiters_30d":    2,
            "interview_completion_rate":  0.75,
            "offer_acceptance_rate":      -1,
            "verified_email":             True,
            "verified_phone":             False,
            "linkedin_connected":         False,
        },
    }


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health() -> dict:
    return {
        "status":      "ok",
        "model":       EMBED_MODEL,
        "sbert_ready": HAS_SBERT,
        "bm25_ready":  HAS_BM25,
        "mode":        "offline — no API keys required",
        "version":     "2.0.0 (RRF + BM25 + multi-field late-pooling)",
    }


@app.post("/rank")
def rank_candidates(req: RankRequest) -> dict:
    if not req.job_description.strip():
        raise HTTPException(status_code=400, detail="job_description is required")
    if not req.candidates:
        raise HTTPException(status_code=400, detail="candidates list is empty")

    normalized = [normalize_candidate(c) for c in req.candidates]

    try:
        ranked = run_pipeline(
            jd_text    = req.job_description,
            candidates = normalized,
            top_n      = req.top_n,
            use_vector = req.use_vector_filter,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    # Strip internal numpy arrays before JSON serialisation
    clean: list[dict] = []
    for c in ranked:
        clean.append({k: v for k, v in c.items() if not k.startswith("_")})

    scores = [c.get("score", 0) for c in clean]
    return {
        "ranked_candidates": clean,
        "meta": {
            "total_analyzed": len(normalized),
            "shortlisted":    len(clean),
            "avg_score":      round(sum(scores) / len(scores), 4) if scores else 0,
            "top_score":      round(max(scores), 4) if scores else 0,
            "model_used": (
                f"{EMBED_MODEL} + BM25 + RRF(k=60) + "
                "Multi-Signal Scorer (offline)"
                if HAS_BM25 else
                f"{EMBED_MODEL} + Multi-Signal Scorer (offline)"
            ),
        },
    }


@app.post("/score-single")
def score_single(req: SingleScoreRequest) -> dict:
    if not req.job_description.strip():
        raise HTTPException(status_code=400, detail="job_description is required")
    c      = normalize_candidate(req.candidate)
    jd_req = parse_jd(req.job_description)
    scorer = MultiSignalScorer()
    result = scorer.evaluate(req.job_description, c, jd_req)

    # Add explainability card
    merged = {**c, **result}
    merged["explainability"] = build_explainability_card(
        candidate=merged,
        jd_text=req.job_description,
        raw_score=result.get("score", 0.0),
    )
    return {k: v for k, v in merged.items() if not k.startswith("_")}


@app.post("/load-dataset")
def load_dataset(req: LoadDatasetRequest) -> dict:
    path = Path(req.path)
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"File not found: {req.path}. Try data/sample_candidates.json",
        )
    try:
        cands = load_candidates(str(path))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to parse: {e}")
    return {"candidates": cands, "count": len(cands)}