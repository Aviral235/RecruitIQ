"""
RecruitIQ pipeline package

Exports the public API for both CLI and server use.

Modules:
  ranker   — Three-stage hybrid ranking pipeline:
               Stage 1: multi-field late-pooling bi-encoder + ANN pre-filter
               Stage 2: SkillEmbeddingCache + vectorized MultiSignalScorer
               Stage 3: Reciprocal Rank Fusion (dense + BM25 + hard-signal)

  explainer — Deterministic explainability engine:
               Zero LLM, zero hallucination.
               Produces structured audit cards with hire confidence,
               skill coverage, red flags, and assessment verification.
"""

from pipeline.ranker import (
    run_pipeline,
    load_candidates,
    parse_jd,
    candidate_to_text,
    batch_embed_candidates,
    reciprocal_rank_fusion,
    build_bm25_ranking,
    SkillEmbeddingCache,
    MultiSignalScorer,
    VectorFilter,
    OutputBuilder,
    EMBED_MODEL,
    HAS_SBERT,
    HAS_BM25,
    get_model,
)

from pipeline.explainer import (
    build_explainability_card,
    SKILL_TAXONOMY,
)

__all__ = [
    # ranker
    "run_pipeline",
    "load_candidates",
    "parse_jd",
    "candidate_to_text",
    "batch_embed_candidates",
    "reciprocal_rank_fusion",
    "build_bm25_ranking",
    "SkillEmbeddingCache",
    "MultiSignalScorer",
    "VectorFilter",
    "OutputBuilder",
    "EMBED_MODEL",
    "HAS_SBERT",
    "HAS_BM25",
    "get_model",
    # explainer
    "build_explainability_card",
    "SKILL_TAXONOMY",
]
