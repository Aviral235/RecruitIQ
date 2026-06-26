"""
rank.py — RecruitIQ v2 offline CLI entry point
Required by submission_metadata.yaml reproduce_command.

Pipeline (v2):
  Stage 1: Multi-field late-pooling bi-encoder embedding
            (headline/summary 30%, career history 45%, skills 25%)
            -> Dense ANN pre-filter (top 300 by cosine similarity)
  Stage 2: SkillEmbeddingCache build (one-time) +
            Vectorized MultiSignalScorer (5 dimensions, 100 pts)
            D1 Semantic Fit (30) | D2 Skills Depth (25) |
            D3 Experience+Career (20) | D4 Engagement (15) | D5 Platform (10)
  Stage 3: Reciprocal Rank Fusion (k=60) of:
            dense rank + BM25Okapi rank + hard-signal rank
  Output:  Ranked CSV + JSON + deterministic explainability card per candidate

Usage:
  python rank.py --candidates data/sample_candidates.json --out output/submission.csv
  python rank.py --candidates data/candidates.jsonl --out output/submission.csv --top 100 --jd data/job_description.txt
  python rank.py --candidates data/candidates.jsonl --no-vector   # BM25 + hard-signal only
"""

# Delegate entirely to the pipeline
from pipeline.ranker import main

if __name__ == "__main__":
    main()
