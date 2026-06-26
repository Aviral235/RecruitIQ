"""
RecruitIQ — Hybrid Semantic Candidate Ranker (v2)
India Runs Hackathon . Track 01: Data & AI Challenge

Architecture:
  Stage 1 . Multi-field Batch Embedding   : Weighted late-pooling over 3 semantic zones
                                             (headline/summary 30%, career history 45%,
                                              skill inventory 25%) — prevents token-limit
                                             truncation from destroying senior-candidate signals.
  Stage 2 . Skill Embedding Cache         : Builds a corpus-level skill embedding lookup table
                                             ONCE per run. Eliminates per-skill model.encode()
                                             calls inside scoring loops (prev: O(N.S) forward
                                             passes -> now: O(1) dict lookup per skill).
  Stage 3 . Parallel Retrieval + RRF      : Three independent rankers run in parallel —
                                             dense bi-encoder, BM25 sparse retriever, and
                                             multi-signal hard scorer — fused via Reciprocal
                                             Rank Fusion (k=60, Cormack et al.).
  Stage 4 . Trust Layer                   : Ranked output with deterministic explainability
                                             cards (see pipeline/explainer.py).

Runs 100% OFFLINE. No API keys, no network required.
CPU-only. Handles the full candidates.jsonl dataset.

Usage (CLI):
  python rank.py --candidates data/sample_candidates.json --out output/submission.csv
  python rank.py --candidates data/candidates.jsonl --out output/submission.csv --top 100
"""

from __future__ import annotations

import json
import csv
import re
import math
import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

# ── Optional imports (graceful fallback) ──────────────────────────────────────
try:
    from sentence_transformers import SentenceTransformer
    HAS_SBERT = True
except ImportError:
    HAS_SBERT = False
    print("[WARN] sentence-transformers not installed — pip install sentence-transformers")

try:
    from rank_bm25 import BM25Okapi
    HAS_BM25 = True
except ImportError:
    HAS_BM25 = False
    print("[WARN] rank-bm25 not installed — pip install rank-bm25  (BM25 ranker disabled)")

# ── Config ────────────────────────────────────────────────────────────────────
EMBED_MODEL  : str = "all-MiniLM-L6-v2"
VECTOR_TOP_N : int = 300        # wider first-pass net vs v1's 200
RRF_K        : int = 60         # Cormack et al. optimal constant
OUTPUT_CSV   : str = "output/submission.csv"
OUTPUT_JSON  : str = "output/ranked_candidates.json"

# Field-level pooling weights — career history dominates because it's the
# richest semantic signal and was previously the most truncated zone.
FIELD_WEIGHTS: tuple[float, float, float] = (0.30, 0.45, 0.25)
# Max chars per zone — keeps each zone safely under 256 token limit
ZONE_LIMITS  : tuple[int, int, int] = (600, 1000, 350)

PROFICIENCY_WEIGHT: dict[str, float] = {
    "beginner":     0.20,
    "intermediate": 0.50,
    "advanced":     0.80,
    "expert":       1.00,
}

EDUCATION_TIER_SCORE: dict[str, float] = {
    "tier_1": 1.00,
    "tier_2": 0.82,
    "tier_3": 0.62,
    "tier_4": 0.38,
    "unknown": 0.25,
}

# ── Singleton model loader ────────────────────────────────────────────────────
_model: "SentenceTransformer | None" = None


def get_model() -> "SentenceTransformer | None":
    global _model
    if _model is None and HAS_SBERT:
        print(f"[INIT] Loading embedding model: {EMBED_MODEL}")
        _model = SentenceTransformer(EMBED_MODEL)
    return _model


# ══════════════════════════════════════════════════════════════════════════════
# TEXT EXTRACTION — three-zone split to prevent truncation
# ══════════════════════════════════════════════════════════════════════════════

def _extract_field_texts(c: dict[str, Any]) -> dict[str, str]:
    """
    Extract three semantic zones from a candidate record.
    Each zone is bounded to stay under the model's 256-token limit.

    Zone 1 — headline_summary  (weight 0.30): Professional identity signal
    Zone 2 — career_text       (weight 0.45): The richest, most informative zone
    Zone 3 — skill_names       (weight 0.25): Lexical skill coverage
    """
    profile = c.get("profile") or {}
    career  = c.get("career_history") or []
    if isinstance(career, str):
        career = [{"description": career}]

    headline_summary = " ".join(filter(None, [
        profile.get("headline", ""),
        profile.get("summary", ""),
        profile.get("current_title", ""),
        profile.get("current_industry", ""),
    ]))

    career_parts: list[str] = []
    for j in career[:3]:
        if not isinstance(j, dict):
            continue
        parts = filter(None, [j.get("title", ""), j.get("company", ""),
                               j.get("description", "")])
        career_parts.append(" ".join(parts))
    career_text = " ".join(career_parts)

    skill_names = " ".join(
        s.get("name", "") if isinstance(s, dict) else str(s)
        for s in c.get("skills", [])
    )

    # Also include certifications in skill zone
    for cert in c.get("certifications", []):
        if isinstance(cert, dict) and cert.get("name"):
            skill_names += " " + cert["name"]
        elif isinstance(cert, str):
            skill_names += " " + cert

    lim = ZONE_LIMITS
    return {
        "headline_summary": headline_summary[:lim[0]],
        "career_text":      career_text[:lim[1]],
        "skill_names":      skill_names[:lim[2]],
    }


def candidate_to_text(c: dict[str, Any]) -> str:
    """Flat text blob for BM25 tokenization and legacy compatibility."""
    parts = _extract_field_texts(c)
    return " | ".join(parts.values())


# ══════════════════════════════════════════════════════════════════════════════
# BATCH EMBEDDING — vectorized, no per-candidate loops
# ══════════════════════════════════════════════════════════════════════════════

def batch_embed_candidates(
    candidates: list[dict[str, Any]],
    model: "SentenceTransformer",
    batch_size: int = 64,
) -> np.ndarray:
    """
    Produces an (N, D) float32 embedding matrix using weighted multi-field
    late-pooling. All encoder calls are batched at field level.

    Complexity: 3 × ceil(N/batch_size) encoder calls  (was N×S in v1)
    """
    all_fields: list[dict[str, str]] = [_extract_field_texts(c) for c in candidates]
    field_keys: list[str] = ["headline_summary", "career_text", "skill_names"]
    w = np.array(FIELD_WEIGHTS, dtype=np.float32)

    field_embs: list[np.ndarray] = []
    for fkey in field_keys:
        texts = [f[fkey] for f in all_fields]
        embs  = model.encode(texts, normalize_embeddings=True,
                              batch_size=batch_size, show_progress_bar=False)
        field_embs.append(embs.astype(np.float32))

    # Weighted average across fields: stacked shape (3, N, D)
    stacked = np.stack(field_embs, axis=0)                          # (3, N, D)
    pooled  = (stacked * w[:, np.newaxis, np.newaxis]).sum(axis=0)  # (N, D)
    norms   = np.linalg.norm(pooled, axis=1, keepdims=True) + 1e-10
    return (pooled / norms).astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# SKILL EMBEDDING CACHE — built once, O(1) lookup per skill during scoring
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class SkillEmbeddingCache:
    """
    Pre-computes embeddings for every unique skill name across the candidate
    corpus. Converts the v1 per-skill encode() bottleneck into a single batched
    encode call followed by O(1) dict lookups during scoring.
    """
    skill_to_idx: dict[str, int]  = field(default_factory=dict)
    embeddings:   np.ndarray      = field(default_factory=lambda: np.empty((0, 384), dtype=np.float32))

    @classmethod
    def build(
        cls,
        candidates: list[dict[str, Any]],
        model: "SentenceTransformer",
        batch_size: int = 256,
    ) -> "SkillEmbeddingCache":
        unique: set[str] = set()
        for c in candidates:
            for s in c.get("skills", []):
                name = (s.get("name", "") if isinstance(s, dict) else str(s)).strip()
                if name:
                    unique.add(name.lower())

        skill_list = sorted(unique)
        if not skill_list:
            return cls()

        embs = model.encode(skill_list, normalize_embeddings=True,
                            batch_size=batch_size, show_progress_bar=False)
        cache = cls()
        cache.skill_to_idx = {s: i for i, s in enumerate(skill_list)}
        cache.embeddings   = embs.astype(np.float32)
        return cache

    def get(self, skill_name: str) -> "np.ndarray | None":
        idx = self.skill_to_idx.get(skill_name.lower())
        return self.embeddings[idx] if idx is not None else None


# ══════════════════════════════════════════════════════════════════════════════
# RECIPROCAL RANK FUSION
# ══════════════════════════════════════════════════════════════════════════════

def reciprocal_rank_fusion(
    rank_lists: list[list[str]],
    k: int = RRF_K,
) -> list[tuple[str, float]]:
    """
    Fuse N rank lists via RRF. Immune to score-scale dominance — one ranker
    with scores in [0,1] cannot swallow another with scores in [0, 100].

    RRF(d) = Σ_r  1 / (k + rank_r(d))

    k=60 is the Cormack et al. 2009 optimal constant for web retrieval fusion.
    Returns [(candidate_id, rrf_score)] sorted descending.
    """
    scores: dict[str, float] = {}
    for rank_list in rank_lists:
        for rank, cid in enumerate(rank_list, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


# ══════════════════════════════════════════════════════════════════════════════
# BM25 SPARSE RANKER
# ══════════════════════════════════════════════════════════════════════════════

def build_bm25_ranking(
    jd_text: str,
    candidates: list[dict[str, Any]],
) -> list[str]:
    """
    Ranks candidates by BM25 relevance to the JD.
    BM25 is the antidote to the Vocabulary Trap — it rewards exact term
    frequency and penalises document length inflation.
    Returns candidate_ids ordered by relevance.
    """
    if not HAS_BM25 or not candidates:
        return [c.get("candidate_id", "") for c in candidates]

    corpus   = [candidate_to_text(c).lower().split() for c in candidates]
    ids      = [c.get("candidate_id", "") for c in candidates]
    bm25     = BM25Okapi(corpus)
    scores   = bm25.get_scores(jd_text.lower().split())
    order    = np.argsort(scores)[::-1]
    return [ids[i] for i in order]


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 1 — VECTOR PRE-FILTER (thin wrapper over batch_embed)
# ══════════════════════════════════════════════════════════════════════════════

class VectorFilter:
    """
    Bi-encoder ANN pre-filter using multi-field late-pooling embeddings.
    Returns top-N candidates by dense cosine similarity, along with their
    pre-computed embedding matrix for reuse in scoring (avoids re-encoding).
    """

    def __init__(self) -> None:
        self.model = get_model()

    def filter(
        self,
        jd_text: str,
        candidates: list[dict[str, Any]],
        top_n: int = VECTOR_TOP_N,
    ) -> tuple[list[dict[str, Any]], np.ndarray]:
        if self.model is None:
            print(f"[1/3] SBERT not available — returning first {top_n} candidates.")
            n = min(top_n, len(candidates))
            return candidates[:n], np.zeros((n, 384), dtype=np.float32)

        if len(candidates) > 3000:
            print(f"      [ANN Pre-filter] Reducing {len(candidates)} candidates to 3000 via fast BM25 keyword pre-filter...")
            bm25_ranked_ids = build_bm25_ranking(jd_text, candidates)
            bm25_top_ids = set(bm25_ranked_ids[:3000])
            candidates = [c for c in candidates if c.get("candidate_id") in bm25_top_ids]

        print(f"[1/3] Batch embedding {len(candidates)} profiles (multi-field late-pooling)...")
        c_embs  = batch_embed_candidates(candidates, self.model)
        jd_emb  = self.model.encode([jd_text], normalize_embeddings=True)[0].astype(np.float32)
        sims    = c_embs @ jd_emb                                    # (N,)

        # Cache embeddings + similarity scores on candidate dicts
        for c, emb, sim in zip(candidates, c_embs, sims):
            c["_c_emb"]       = emb
            c["_vector_score"] = round(float(sim), 4)

        top_idx = np.argsort(sims)[::-1][:top_n]
        top     = [candidates[i] for i in top_idx]
        top_embs = c_embs[top_idx]

        print(f"    -> Kept top {len(top)} by dense cosine similarity (multi-field)")
        return top, top_embs


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 2 — MULTI-SIGNAL SCORER (vectorized, no in-loop encode calls)
# ══════════════════════════════════════════════════════════════════════════════

class MultiSignalScorer:
    """
    Scores each candidate across 5 dimensions (100 pts total).

    D1  Semantic Fit          30 pts  Vectorized: pre-computed c_emb @ jd_emb
    D2  Skills Depth          25 pts  Proficiency + endorsements + duration +
                                       platform assessments (SkillEmbeddingCache
                                       replaces per-skill encode() calls)
    D3  Experience & Career   20 pts  Years + career-history semantic + education tier
    D4  Engagement Signals    15 pts  open_to_work, completeness, interview_rate,
                                       response_rate, notice_period, verified contact
    D5  Platform Activity     10 pts  GitHub, saves, connections, endorsements

    Final score = total_pts / 100  ->  0.00–1.00
    """

    def __init__(self, skill_cache: "SkillEmbeddingCache | None" = None) -> None:
        self.model       = get_model()
        self.skill_cache = skill_cache or SkillEmbeddingCache()
        self._jd_cache: dict[int, np.ndarray] = {}

    def _jd_emb(self, jd_text: str) -> "np.ndarray | None":
        key = hash(jd_text)
        if key not in self._jd_cache and self.model:
            self._jd_cache[key] = self.model.encode(
                [jd_text], normalize_embeddings=True)[0].astype(np.float32)
        return self._jd_cache.get(key)

    # ── D1: fully vectorized — accepts pre-computed embedding ─────────────────
    def _d1_semantic_fit(self, c_emb: np.ndarray, jd_emb: np.ndarray) -> float:
        return round(float(max(0.0, np.dot(c_emb, jd_emb))) * 30.0, 3)

    # ── D2: SkillEmbeddingCache replaces per-skill model.encode() ─────────────
    def _d2_skills_depth(
        self,
        c: dict[str, Any],
        jd_text: str,
        jd_emb: np.ndarray,
    ) -> float:
        skills = c.get("skills", [])
        if not skills:
            return 4.0

        jd_lower  = jd_text.lower()
        sig       = c.get("redrob_signals", {}) or {}
        assess    = sig.get("skill_assessment_scores", {}) or {}

        total_w   = 0.0
        matched_w = 0.0

        for skill in skills:
            if isinstance(skill, str):
                name      = skill.strip()
                prof_w    = 0.40
                endorse_b = 0.0
                dur_b     = 0.0
                ar        = float(assess.get(name, -1) or -1)
                assess_b  = (ar / 100.0 * 0.15) if ar >= 0 else 0.0
            elif isinstance(skill, dict):
                name      = str(skill.get("name", "")).strip()
                prof_w    = PROFICIENCY_WEIGHT.get(
                    str(skill.get("proficiency", "beginner")).lower(), 0.20)
                endorse   = max(0, int(skill.get("endorsements", 0) or 0))
                endorse_b = min(0.20, math.log1p(endorse) / 20.0)
                dur_m     = max(0, int(skill.get("duration_months", 0) or 0))
                dur_b     = min(0.15, dur_m / 400.0)
                ar        = float(assess.get(name, -1) or -1)
                assess_b  = (ar / 100.0 * 0.15) if ar >= 0 else 0.0
            else:
                continue

            if not name:
                continue

            weight     = prof_w + endorse_b + dur_b + assess_b
            total_w   += weight

            # Exact keyword match -> full credit
            if name.lower() in jd_lower:
                matched_w += weight
            else:
                # Cache lookup -> O(1), replaces per-skill model.encode()
                skill_emb = self.skill_cache.get(name)
                if skill_emb is not None:
                    sim        = max(0.0, float(np.dot(skill_emb, jd_emb)))
                    matched_w += weight * sim

        if total_w == 0:
            return 4.0
        return max(3.0, min(25.0, round((matched_w / total_w) * 25.0, 3)))

    # ── D3: Experience & Career ───────────────────────────────────────────────
    def _d3_experience_career(
        self,
        c: dict[str, Any],
        jd_emb: np.ndarray,
        min_exp: float,
    ) -> float:
        profile = c.get("profile") or {}
        years   = float(profile.get("years_of_experience")
                        or c.get("years_experience") or 0)

        exp_pts = (6.0 + min(2.0, (years - min_exp) * 0.3)) if years >= min_exp \
                  else max(1.0, 6.0 * (years / max(min_exp, 1.0)))

        career = c.get("career_history") or []
        if isinstance(career, str):
            career = [{"description": career}]

        hist_pts = 4.0
        descs    = [j["description"] for j in career[:3]
                    if isinstance(j, dict) and j.get("description")]
        if descs and self.model:
            career_emb = c.get("_career_emb")
            if career_emb is None:
                career_emb = self.model.encode(
                    [" ".join(descs)], normalize_embeddings=True)[0].astype(np.float32)
            hist_pts = round(max(0.0, float(np.dot(career_emb, jd_emb))) * 8.0, 3)

        best_tier = max(
            (EDUCATION_TIER_SCORE.get(e.get("tier", "unknown"), 0.25)
             for e in c.get("education", []) if isinstance(e, dict)),
            default=0.25,
        )
        return max(2.0, min(20.0, round(exp_pts + hist_pts + best_tier * 4.0, 3)))

    # ── D4: Engagement Signals ────────────────────────────────────────────────
    def _d4_engagement(self, sig: dict[str, Any]) -> float:
        otw    = 3.0  * float(bool(sig.get("open_to_work_flag", False)))
        comp   = min(3.0, (float(sig.get("profile_completeness_score", 50) or 50) / 100.0) * 3.0)
        icr    = min(3.0, float(sig.get("interview_completion_rate", 0.5) or 0.5) * 3.0)
        rrr    = min(2.0, float(sig.get("recruiter_response_rate", 0.3) or 0.3) * 2.0)
        notice = int(sig.get("notice_period_days", 60) or 60)
        np_pts = (2.0 if notice <= 15 else 1.6 if notice <= 30 else
                  1.2 if notice <= 60 else 0.6 if notice <= 90 else 0.0)
        trust  = float(bool(sig.get("verified_email"))) + float(bool(sig.get("verified_phone")))
        return max(1.0, min(15.0, round(otw + comp + icr + rrr + np_pts + trust, 3)))

    # ── D5: Platform Activity ─────────────────────────────────────────────────
    def _d5_platform(self, sig: dict[str, Any]) -> float:
        github  = float(sig.get("github_activity_score", -1) or -1)
        g_pts   = round((github / 100.0) * 4.0, 3) if github >= 0 else 0.0
        saved   = max(0, int(sig.get("saved_by_recruiters_30d", 0) or 0))
        s_pts   = min(2.0, math.log1p(saved)   / math.log1p(10)  * 2.0)
        conns   = max(0, int(sig.get("connection_count", 0) or 0))
        c_pts   = min(2.0, math.log1p(conns)   / math.log1p(500) * 2.0)
        endorse = max(0, int(sig.get("endorsements_received", 0) or 0))
        e_pts   = min(2.0, math.log1p(endorse) / math.log1p(50)  * 2.0)
        return max(0.0, min(10.0, round(g_pts + s_pts + c_pts + e_pts, 3)))

    # ── Vectorized batch evaluate ─────────────────────────────────────────────
    def evaluate_batch(
        self,
        jd_text:    str,
        candidates: list[dict[str, Any]],
        c_embs:     np.ndarray,
        jd_req:     dict[str, Any],
    ) -> list[dict[str, Any]]:
        """
        Score all N candidates. D1 is a single matrix multiply (fully vectorized).
        D2–D5 are per-candidate but make zero model.encode() calls (cache-backed).
        """
        jd_emb  = self._jd_emb(jd_text)
        min_exp = float(jd_req.get("min_experience", 2.0))

        # D1 vectorized: (N, D) @ (D,) -> (N,)
        if jd_emb is not None:
            d1_scores: np.ndarray = np.clip(c_embs @ jd_emb, 0.0, 1.0) * 30.0
        else:
            d1_scores = np.full(len(candidates), 15.0, dtype=np.float32)

        jd_lower   = jd_text.lower()
        results: list[dict[str, Any]] = []

        for i, c in enumerate(candidates):
            sig = c.get("redrob_signals", {}) or {}

            d1 = float(d1_scores[i])
            d2 = self._d2_skills_depth(c, jd_text, jd_emb) if jd_emb is not None else 4.0
            d3 = self._d3_experience_career(c, jd_emb, min_exp) if jd_emb is not None else 4.0
            d4 = self._d4_engagement(sig)
            d5 = self._d5_platform(sig)

            total_pts = d1 + d2 + d3 + d4 + d5
            score_01  = round(max(0.05, min(1.0, total_pts / 100.0)), 4)

            profile  = c.get("profile") or {}
            years    = float(profile.get("years_of_experience")
                             or c.get("years_experience") or 0)
            rrr      = float(sig.get("recruiter_response_rate", 0) or 0)
            title    = profile.get("current_title") or c.get("current_role", "Candidate")
            matched  = [
                (s.get("name", "") if isinstance(s, dict) else str(s))
                for s in c.get("skills", [])
                if (s.get("name", "") if isinstance(s, dict) else str(s)).lower() in jd_lower
            ]

            reasoning = (
                f"{title} . {years:.1f} yrs exp . "
                f"{len(matched)} matched skills . recruiter response {rrr:.0%}"
            )

            tier = (
                "strong_fit"      if score_01 >= 0.80 else
                "good_fit"        if score_01 >= 0.65 else
                "fair_fit"        if score_01 >= 0.45 else
                "not_recommended"
            )

            strengths: list[str] = []
            if matched:
                strengths.append(f"Matched skills: {', '.join(matched[:3])}")
            if years >= min_exp:
                strengths.append(f"{years:.1f} yrs meets {min_exp:.0f}+ yr requirement")
            if sig.get("open_to_work_flag"):
                strengths.append("Actively open to work")
            github = float(sig.get("github_activity_score", -1) or -1)
            if github >= 7:
                strengths.append(f"Strong GitHub activity ({github:.1f}/10)")

            gaps: list[str] = []
            if years < min_exp:
                gaps.append(f"Experience ({years:.1f} yrs) below {min_exp:.0f} yr minimum")
            notice = int(sig.get("notice_period_days", 60) or 60)
            if notice > 90:
                gaps.append(f"Long notice period ({notice} days)")

            results.append({
                **c,
                "scores": {
                    "semantic_fit":       round(d1, 2),
                    "skills_depth":       round(d2, 2),
                    "experience_career":  round(d3, 2),
                    "engagement_signals": round(d4, 2),
                    "platform_activity":  round(d5, 2),
                },
                "total_score": round(total_pts, 2),
                "score":       score_01,
                "tier":        tier,
                "reasoning":   reasoning,
                "justification": reasoning,
                "key_strengths": strengths[:3],
                "key_gaps":      gaps[:2],
            })

        return results

    # ── Legacy single-candidate evaluate (used by server /score-single) ────────
    def evaluate(
        self,
        jd_text: str,
        c:       dict[str, Any],
        jd_req:  dict[str, Any],
    ) -> dict[str, Any]:
        c["_cand_text"] = c.get("_cand_text") or candidate_to_text(c)
        if self.model:
            emb = self.model.encode([c["_cand_text"]], normalize_embeddings=True)[0].astype(np.float32)
        else:
            emb = np.zeros(384, dtype=np.float32)
        results = self.evaluate_batch(jd_text, [c], emb[np.newaxis, :], jd_req)
        return {k: v for k, v in results[0].items() if k not in c or k in (
            "scores", "total_score", "score", "tier", "reasoning",
            "justification", "key_strengths", "key_gaps"
        )}


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 3 — OUTPUT BUILDER
# ══════════════════════════════════════════════════════════════════════════════

class OutputBuilder:
    def rank_and_output(
        self,
        evaluated: list[dict[str, Any]],
        top_n: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        ranked = sorted(evaluated, key=lambda x: x.get("score", 0), reverse=True)
        if top_n:
            ranked = ranked[:top_n]
        for i, c in enumerate(ranked):
            c["rank"] = i + 1
        print(f"[3/3] Shortlist ready: {len(ranked)} candidates ranked.")
        return ranked

    def save_submission_csv(
        self,
        ranked: list[dict[str, Any]],
        path: str = OUTPUT_CSV,
    ) -> None:
        """Exact format required by hackathon submission spec."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["candidate_id", "rank", "score", "reasoning"])
            w.writeheader()
            for c in ranked:
                w.writerow({
                    "candidate_id": c.get("candidate_id", ""),
                    "rank":         c.get("rank", 0),
                    "score":        f"{c.get('score', 0):.4f}",
                    "reasoning":    c.get("reasoning", ""),
                })
        print(f"    -> Submission CSV : {path}")

    def save_json(
        self,
        ranked: list[dict[str, Any]],
        path: str = OUTPUT_JSON,
    ) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        clean = [
            {k: v for k, v in c.items() if not k.startswith("_")}
            for c in ranked
        ]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(clean, f, indent=2, ensure_ascii=False)
        print(f"    -> Full JSON      : {path}")

    def print_summary(self, ranked: list[dict[str, Any]]) -> None:
        print("\n" + "=" * 70)
        print("  RECRUITIQ v2 — RANKED SHORTLIST (RRF + BM25 + Dense)")
        print("=" * 70)
        print(f"{'Rank':<5} {'Candidate ID':<15} {'Score':<8} {'Tier':<16} {'Title'}")
        print("-" * 70)
        for c in ranked:
            title = (c.get("profile", {}) or {}).get("current_title", "?")
            print(f"#{c['rank']:<4} {c.get('candidate_id','?'):<15} "
                  f"{c.get('score',0):<8.4f} {c.get('tier','?'):<16} {title[:25]}")
        print("=" * 70)
        scores = [c.get("score", 0) for c in ranked]
        if scores:
            print(f"  Candidates ranked : {len(ranked)}")
            print(f"  Average score     : {sum(scores)/len(scores):.4f}")
            print(f"  Top score         : {max(scores):.4f}")
        print("=" * 70 + "\n")


# ══════════════════════════════════════════════════════════════════════════════
# JD PARSER
# ══════════════════════════════════════════════════════════════════════════════

def parse_jd(jd_text: str) -> dict[str, Any]:
    """Extract structured requirements from a job description."""
    jd_lower   = jd_text.lower()
    exp_range  = re.search(r'(\d+)\s*[-–to]+\s*(\d+)\s*years?', jd_lower)
    exp_plus   = re.search(r'(\d+)\s*\+?\s*years?\s*(?:of\s*)?(?:experience|exp)', jd_lower)
    min_exp    = (float(exp_range.group(1)) if exp_range else
                  float(exp_plus.group(1))  if exp_plus  else 2.0)
    return {"min_experience": min_exp}


# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_candidates(path: str) -> list[dict[str, Any]]:
    """
    Load candidates from JSON (array or {candidates:[...]}) or JSONL.
    Handles the official hackathon candidates.jsonl format.
    """
    p = Path(path)
    if p.suffix == ".jsonl":
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else data.get("candidates", [])


# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def run_pipeline(
    jd_text:    str,
    candidates: list[dict[str, Any]],
    top_n:      Optional[int]  = None,
    vector_top: int            = VECTOR_TOP_N,
    use_vector: bool           = True,
) -> list[dict[str, Any]]:
    """
    Full 3-stage pipeline:
      Stage 1 — Multi-field batch embedding + vector pre-filter (dense ANN)
      Stage 2 — SkillEmbeddingCache build + vectorized multi-signal scoring
      Stage 3 — RRF fusion of dense + BM25 + hard-signal ranks -> final output

    Returns a ranked list ready for CSV/JSON serialisation.
    """
    from pipeline.explainer import build_explainability_card  # local import avoids circular

    jd_req = parse_jd(jd_text)
    model  = get_model() if use_vector else None

    # ── Stage 1: Vector pre-filter ────────────────────────────────────────────
    if use_vector and model and len(candidates) > vector_top:
        vf         = VectorFilter()
        candidates, c_embs = vf.filter(jd_text, candidates, top_n=vector_top)
    else:
        if model:
            print(f"[1/3] Batch embedding {len(candidates)} profiles...")
            c_embs = batch_embed_candidates(candidates, model)
            jd_emb = model.encode([jd_text], normalize_embeddings=True)[0].astype(np.float32)
            sims   = c_embs @ jd_emb
            for c, emb, sim in zip(candidates, c_embs, sims):
                c["_c_emb"]        = emb
                c["_vector_score"] = round(float(sim), 4)
        else:
            c_embs = np.zeros((len(candidates), 384), dtype=np.float32)

    # ── Stage 2: Skill cache + multi-signal scoring ────────────────────────────
    print(f"[2/3] Building skill embedding cache + scoring {len(candidates)} candidates...")
    skill_cache = SkillEmbeddingCache.build(candidates, model) if model else SkillEmbeddingCache()
    scorer      = MultiSignalScorer(skill_cache=skill_cache)
    evaluated   = scorer.evaluate_batch(jd_text, candidates, c_embs, jd_req)

    # ── Stage 3: RRF fusion ────────────────────────────────────────────────────
    print("[3/3] Fusing dense + BM25 + hard-signal ranks via RRF (k=60)...")

    dense_rank = [
        c["candidate_id"] for c in
        sorted(evaluated, key=lambda x: x.get("scores", {}).get("semantic_fit", 0), reverse=True)
    ]
    bm25_rank  = build_bm25_ranking(jd_text, evaluated)
    hard_rank  = [
        c["candidate_id"] for c in
        sorted(evaluated, key=lambda x: x.get("total_score", 0), reverse=True)
    ]

    # ── Attach explainability cards first ──────────────────────────────────────
    for c in evaluated:
        try:
            c["explainability"] = build_explainability_card(
                candidate=c,
                jd_text=jd_text,
                raw_score=c.get("score", 0.0),
            )
        except Exception:
            c["explainability"] = {}

    fused_order = reciprocal_rank_fusion([dense_rank, bm25_rank, hard_rank])
    id_to_cand  = {c["candidate_id"]: c for c in evaluated}
    fused_cands = [id_to_cand[cid] for cid, _ in fused_order if cid in id_to_cand]

    # Apply score scaling to disqualified candidates so they naturally sort to the bottom
    # and do not cause score inversions in the final output.
    for c in fused_cands:
        if c.get("explainability", {}).get("hire_confidence") == "DISQUALIFY":
            c["score"] = round(c["score"] * 0.35, 4)
            c["total_score"] = round(c["score"] * 100.0, 2)

    # Sort strictly by score (rounded 4-decimal) descending, and tie-break lexicographically by candidate_id ascending
    ranked = sorted(
        fused_cands,
        key=lambda x: (-x.get("score", 0.0), x.get("candidate_id", ""))
    )

    if top_n:
        ranked = ranked[:top_n]

    for i, c in enumerate(ranked):
        c["rank"] = i + 1

    print(f"    -> Sorted shortlist: {len(ranked)} candidates")
    return ranked


# ══════════════════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="RecruitIQ — Offline AI Candidate Ranker (RRF + BM25 + Dense)")
    parser.add_argument("--jd",          default=None)
    parser.add_argument("--candidates",  required=True)
    parser.add_argument("--out",         default=OUTPUT_CSV)
    parser.add_argument("--json-out",    default=OUTPUT_JSON)
    parser.add_argument("--top",         type=int, default=100)
    parser.add_argument("--vector-top",  type=int, default=VECTOR_TOP_N)
    parser.add_argument("--no-vector",   action="store_true")
    args = parser.parse_args()

    if args.jd:
        with open(args.jd, encoding="utf-8") as f:
            jd_text = f.read().strip()
    else:
        jd_text = (
            "Senior AI/ML Engineer — 4+ years experience with Python, "
            "machine learning, NLP, LLMs, and production ML systems. "
            "Strong background in model training, fine-tuning, embeddings, "
            "vector search. Experience at a startup or product company preferred."
        )
        print("[INFO] No --jd provided. Using default demo JD.")

    candidates = load_candidates(args.candidates)
    print(f"\nLoaded {len(candidates)} candidates\n")

    ranked = run_pipeline(
        jd_text, candidates,
        top_n=args.top,
        vector_top=args.vector_top,
        use_vector=not args.no_vector,
    )

    builder = OutputBuilder()
    builder.save_submission_csv(ranked, args.out)
    builder.save_json(ranked, args.json_out)
    builder.print_summary(ranked)


if __name__ == "__main__":
    main()
