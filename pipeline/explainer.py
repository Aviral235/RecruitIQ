"""
pipeline/explainer.py — Deterministic Explainability Engine
RecruitIQ v2 | India Runs Hackathon · Track 01

Produces a structured audit card for every ranked candidate.
Zero LLM calls. Zero hallucination. Runs in O(n_skills × n_taxonomy) time.

Output schema:
{
    "candidate_id":            str,
    "match_score":             float,   # 0.0–100.0 (rescaled from raw 0–1 score)
    "hire_confidence":         str,     # "HIGH" | "MEDIUM" | "LOW" | "DISQUALIFY"
    "hard_skills_met":         list[str],
    "soft_matches":            list[str],
    "missing_criticals":       list[str],
    "experience_delta_years":  float,   # positive = over-qualified
    "skill_coverage_pct":      float,   # % of JD skills covered
    "assessment_verified":     dict[str, float],  # skill → platform score
    "red_flags":               list[str],
}
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Any

# ── Skill taxonomy ────────────────────────────────────────────────────────────
# Maps canonical skill names → known aliases / synonyms.
# Extend this to ~200 entries for production; even at 50 entries it dramatically
# reduces false-negatives from lexical mismatch.
SKILL_TAXONOMY: dict[str, list[str]] = {
    # Frontend
    "react":              ["react.js", "reactjs", "react native", "react hooks",
                           "react router", "nextjs", "next.js"],
    "typescript":         ["ts", "tsx", "typed javascript"],
    "javascript":         ["js", "es6", "es2015", "ecmascript", "vanilla js"],
    "vue":                ["vue.js", "vuejs", "nuxt", "nuxt.js"],
    "css":                ["scss", "sass", "less", "tailwind", "tailwindcss", "styled-components"],
    "html":               ["html5", "semantic html", "jsx", "tsx"],
    "webpack":            ["vite", "rollup", "parcel", "esbuild", "bundler"],

    # Backend
    "python":             ["python3", "py", "fastapi", "flask", "django", "aiohttp"],
    "java":               ["spring", "spring boot", "jvm", "kotlin"],
    "go":                 ["golang"],
    "node.js":            ["nodejs", "node", "express", "express.js", "nestjs"],
    "rust":               ["cargo"],
    "c++":                ["cpp", "c plus plus"],
    "graphql":            ["apollo", "relay"],
    "rest api":           ["restful", "rest", "api design", "openapi", "swagger"],

    # ML / AI
    "machine learning":   ["ml", "scikit-learn", "sklearn", "xgboost", "lightgbm",
                           "catboost", "gradient boosting", "random forest"],
    "deep learning":      ["dl", "neural networks", "pytorch", "tensorflow", "keras",
                           "jax", "mxnet"],
    "nlp":                ["natural language processing", "transformers", "bert",
                           "spacy", "nltk", "text classification", "ner",
                           "named entity recognition"],
    "llm fine-tuning":    ["fine-tuning llms", "finetuning", "lora", "qlora", "peft",
                           "rlhf", "sft", "instruction tuning", "fine-tuning",
                           "fine tuning", "fine_tuning"],
    "embeddings":         ["vector embeddings", "sentence embeddings", "word2vec",
                           "fasttext", "sentence-transformers", "sentence_transformers"],
    "vector search":      ["faiss", "milvus", "pinecone", "weaviate", "qdrant",
                           "chromadb", "ann", "approximate nearest neighbor"],
    "computer vision":    ["cv", "image classification", "object detection",
                           "image recognition", "yolo", "opencv"],
    "mlops":              ["mlflow", "weights & biases", "wandb", "bentoml", "seldon",
                           "model serving", "model deployment", "kubeflow"],
    "generative ai":      ["genai", "gans", "diffusion models", "stable diffusion",
                           "llm", "gpt", "chatgpt", "claude", "gemini"],

    # Data Engineering
    "sql":                ["postgresql", "postgres", "mysql", "sqlite", "bigquery",
                           "snowflake", "redshift", "duckdb", "t-sql", "plsql"],
    "spark":              ["pyspark", "apache spark", "databricks", "spark sql"],
    "airflow":            ["apache airflow", "dag", "workflow orchestration", "prefect",
                           "dagster"],
    "kafka":              ["apache kafka", "event streaming", "kafka streams",
                           "confluent", "pubsub"],
    "dbt":                ["data build tool"],
    "data pipelines":     ["etl", "elt", "data engineering", "data ingestion"],

    # Cloud
    "aws":                ["amazon web services", "ec2", "s3", "lambda", "sagemaker",
                           "ecs", "eks", "rds", "dynamodb"],
    "gcp":                ["google cloud", "google cloud platform", "bigquery",
                           "cloud run", "vertex ai", "gke"],
    "azure":              ["microsoft azure", "az", "aks", "azure devops"],

    # DevOps
    "ci/cd":              ["github actions", "jenkins", "gitlab ci", "circleci",
                           "travis", "continuous integration", "continuous deployment",
                           "cd pipeline"],
    "docker":             ["containerization", "containers", "dockerfile"],
    "kubernetes":         ["k8s", "helm", "container orchestration", "k8s cluster"],
    "terraform":          ["infrastructure as code", "iac", "pulumi", "cloudformation"],

    # Soft / process
    "agile":              ["scrum", "kanban", "sprint", "jira"],
    "system design":      ["distributed systems", "caching", "cdn", "load balancing",
                           "microservices", "architecture"],
}


def _build_jd_skill_set(jd_text: str) -> set[str]:
    """Extract canonical skill requirements from JD text using taxonomy lookup."""
    jd_lower = jd_text.lower()
    matched: set[str] = set()

    for canonical, aliases in SKILL_TAXONOMY.items():
        if canonical in jd_lower or any(a in jd_lower for a in aliases):
            matched.add(canonical)

    # Also surface compound/tech terms with dots, slashes, or numbers that
    # are clearly identifiers rather than plain English words.
    # Pattern: at least one of [digit, dot, slash, plus] must appear — this
    # filters out sentence-start capitals like "Requirements", "About", etc.
    TECH_PATTERN = re.compile(
        r'\b(?:[A-Z][a-zA-Z0-9]*[0-9][a-zA-Z0-9]*|'   # has digit: React18, Python3
        r'[A-Z][a-zA-Z]+\.[a-z][a-zA-Z]+|'              # dot-sep: Node.js, Next.js
        r'[A-Z]{2,}[a-zA-Z0-9]*|'                       # acronym: CI/CD, SQL, REST
        r'[A-Z][a-z]+[A-Z][a-zA-Z]+)\b'                 # CamelCase: TypeScript
    )
    raw_terms = TECH_PATTERN.findall(jd_text)
    for t in raw_terms:
        tl = t.lower()
        # Only add if not already covered by taxonomy
        if not any(tl == c or tl in aliases
                   for c, aliases in SKILL_TAXONOMY.items()):
            matched.add(tl)

    return matched


def _resolve_canonical(skill_name: str) -> str:
    """Map a candidate's skill name to its canonical taxonomy key."""
    name_lower = skill_name.lower().strip()
    for canonical, aliases in SKILL_TAXONOMY.items():
        if name_lower == canonical or name_lower in aliases:
            return canonical
    return name_lower


def _extract_jd_min_exp(jd_text: str) -> float:
    """Parse minimum experience requirement from JD text."""
    jd_lower = jd_text.lower()
    m = re.search(r'(\d+)\s*\+?\s*years?\s*(?:of\s*)?(?:experience|exp)', jd_lower)
    if m:
        return float(m.group(1))
    m = re.search(r'(\d+)\s*[-–to]+\s*(\d+)\s*years?', jd_lower)
    if m:
        return float(m.group(1))
    return 2.0


def _detect_red_flags(candidate: dict[str, Any], jd_text: str) -> list[str]:
    """
    Rule-based red flag detector. Six independent checks.
    Deterministic — no LLM, no hallucination, fully auditable.
    """
    flags: list[str] = []
    sig     = candidate.get("redrob_signals", {}) or {}
    profile = candidate.get("profile") or {}
    career  = candidate.get("career_history", []) or []

    # 1. Ghost profile: low completeness + long inactivity
    completeness = float(sig.get("profile_completeness_score", 0) or 0)
    last_active  = str(sig.get("last_active_date", "2020-01-01") or "2020-01-01")
    if completeness < 50 and last_active < "2025-01-01":
        flags.append(
            f"GHOST_PROFILE: completeness {completeness:.0f}% + "
            f"inactive since {last_active}"
        )

    # 2. Experience inflation: claimed years vs career history sum
    claimed = float(profile.get("years_of_experience", 0) or 0)
    hist_months = sum(
        j.get("duration_months", 0) or 0
        for j in career if isinstance(j, dict)
    )
    hist_years = hist_months / 12.0
    if claimed > 0 and hist_years > 0 and (claimed - hist_years) > 2.5:
        flags.append(
            f"EXP_INFLATION: claims {claimed:.1f} yrs but "
            f"career history sums to {hist_years:.1f} yrs"
        )

    # 3. Platform assessment gap: self-rated Advanced but scored poorly on test
    assess_map = sig.get("skill_assessment_scores", {}) or {}
    for skill in candidate.get("skills", []):
        if not isinstance(skill, dict):
            continue
        name = skill.get("name", "")
        prof = skill.get("proficiency", "").lower()
        score = float(assess_map.get(name, -1) or -1)
        if prof == "advanced" and 0 <= score < 40:
            flags.append(
                f"ASSESSMENT_GAP: '{name}' self-rated Advanced "
                f"but platform score = {score:.0f}/100"
            )

    # 4. Job-hopper signal: ≥2 roles lasting under 12 months
    if len(career) >= 3:
        short = sum(
            1 for j in career
            if isinstance(j, dict) and 0 < (j.get("duration_months") or 0) < 12
        )
        if short >= 2:
            flags.append(f"JOB_HOPPER: {short} roles lasted <12 months")

    # 5. Completely unverified identity
    if (not sig.get("verified_email")
            and not sig.get("verified_phone")
            and not sig.get("linkedin_connected")):
        flags.append(
            "UNVERIFIED_IDENTITY: no verified email, phone, or LinkedIn"
        )

    # 6. Title / JD domain mismatch
    title_lower = (profile.get("current_title") or "").lower()
    jd_lower    = jd_text.lower()
    
    unrelated_keywords = [
        "graphic designer", "designer", "accountant", "civil", "mechanical", 
        "operations", "support", "customer", "marketing", "hr", "sales", 
        "recruiter", "content", "social media", "finance", "legal", 
        "project manager", "product manager", "operations manager", 
        "marketing manager", "hr manager", "office manager"
    ]
    is_designer = "designer" in title_lower
    is_tech_designer = any(x in title_lower for x in ["ui", "ux", "product", "interaction", "web designer"])
    
    is_unrelated = False
    if any(k in title_lower for k in unrelated_keywords):
        if is_designer and is_tech_designer:
            is_unrelated = False
        else:
            is_unrelated = True
            
    needs_tech_jd = any(t in jd_lower for t in ["engineer", "developer", "architect", "scientist", "programmer", "coder"])
    if is_unrelated and needs_tech_jd:
        flags.append(
            f"DOMAIN_MISMATCH: current title '{profile.get('current_title','?')}' "
            f"vs technical engineering JD"
        )

    # 7. Consulting/services-only career history (disqualifier from JD)
    consulting_firms = [
        "tcs", "tata consultancy", "infosys", "wipro", "accenture", 
        "cognizant", "capgemini", "hcl", "tech mahindra", "ey", "pwc", 
        "deloitte", "kpmg"
    ]
    if career:
        has_career = False
        all_consulting = True
        for j in career:
            if not isinstance(j, dict):
                continue
            company = (j.get("company") or "").lower()
            if company:
                has_career = True
                if not any(firm in company for firm in consulting_firms):
                    all_consulting = False
                    break
        if has_career and all_consulting:
            flags.append("CONSULTING_ONLY: entire career history is limited to IT consulting/services firms")

    return flags


@dataclass
class ExplainabilityCard:
    candidate_id:            str
    match_score:             float          # 0.0–100.0
    hire_confidence:         str            # HIGH | MEDIUM | LOW | DISQUALIFY
    hard_skills_met:         list[str]
    soft_matches:            list[str]
    missing_criticals:       list[str]
    experience_delta_years:  float
    skill_coverage_pct:      float
    assessment_verified:     dict[str, float]
    red_flags:               list[str]


def build_explainability_card(
    candidate: dict[str, Any],
    jd_text:   str,
    raw_score: float,
) -> dict[str, Any]:
    """
    Builds a deterministic, fully auditable explainability card.

    Runtime: O(n_skills × n_taxonomy_entries) — typically < 1 ms per candidate.
    No LLM calls. No network. No randomness.

    Args:
        candidate:  Full candidate dict (Redrob schema)
        jd_text:    Raw job description string
        raw_score:  Score from MultiSignalScorer.evaluate_batch() [0.0–1.0]

    Returns:
        Dict representation of ExplainabilityCard (JSON-serializable).
    """
    profile    = candidate.get("profile") or {}
    sig        = candidate.get("redrob_signals", {}) or {}
    skill_list = candidate.get("skills", [])
    assess_map = sig.get("skill_assessment_scores", {}) or {}

    # 1. JD skill requirements
    jd_skills  = _build_jd_skill_set(jd_text)
    jd_min_exp = _extract_jd_min_exp(jd_text)
    cand_years = float(profile.get("years_of_experience", 0) or 0)

    # 2. Match candidate skills against JD taxonomy
    hard_met:  list[str]         = []
    soft_met:  list[str]         = []
    verified:  dict[str, float]  = {}

    for skill in skill_list:
        if not isinstance(skill, dict):
            continue
        raw_name    = skill.get("name", "")
        canonical   = _resolve_canonical(raw_name)
        proficiency = skill.get("proficiency", "beginner").lower()

        if canonical in jd_skills:
            if proficiency in ("advanced", "expert"):
                hard_met.append(canonical)
            else:
                soft_met.append(f"{canonical} ({proficiency})")

            if raw_name in assess_map:
                verified[canonical] = float(assess_map[raw_name])
        else:
            # Check partial alias overlap with any JD skill
            for jd_skill in jd_skills:
                aliases = SKILL_TAXONOMY.get(jd_skill, [])
                if raw_name.lower() in aliases or canonical == jd_skill:
                    soft_met.append(f"{canonical} (alias→{jd_skill})")
                    break

    # 3. Missing criticals = JD skills not covered by hard or soft matches
    covered_set = set(hard_met) | {s.split(" (")[0] for s in soft_met}
    missing     = sorted(s for s in jd_skills if s not in covered_set)

    # 4. Skill coverage
    coverage_pct = (len(covered_set) / max(1, len(jd_skills))) * 100.0

    # 5. Red flags
    red_flags = _detect_red_flags(candidate, jd_text)

    # 6. Hire confidence — deterministic decision tree
    exp_delta        = round(cand_years - jd_min_exp, 1)
    severe_flag      = any(k in f for f in red_flags
                           for k in ("EXP_INFLATION", "UNVERIFIED_IDENTITY", "DOMAIN_MISMATCH", "CONSULTING_ONLY"))
    critical_gap     = len(missing) > max(1, len(jd_skills) // 2)

    if severe_flag or (exp_delta < -2.0 and critical_gap):
        confidence = "DISQUALIFY"
    elif raw_score >= 0.75 and coverage_pct >= 60 and not critical_gap:
        confidence = "HIGH"
    elif raw_score >= 0.55 and coverage_pct >= 35:
        confidence = "MEDIUM"
    else:
        confidence = "LOW"

    card = ExplainabilityCard(
        candidate_id           = candidate.get("candidate_id", ""),
        match_score            = round(raw_score * 100.0, 2),
        hire_confidence        = confidence,
        hard_skills_met        = sorted(set(hard_met)),
        soft_matches           = sorted(set(soft_met)),
        missing_criticals      = missing,
        experience_delta_years = exp_delta,
        skill_coverage_pct     = round(coverage_pct, 1),
        assessment_verified    = verified,
        red_flags              = red_flags,
    )
    return asdict(card)
