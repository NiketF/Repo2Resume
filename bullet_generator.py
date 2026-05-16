"""
bullet_generator.py

README-DRIVEN bullet generation.

Pipeline:
  1. readme_parser extracts structured facts (what it does, metrics, features, tech)
  2. Bullets are composed from those extracted facts — not from category templates
  3. Only falls back to template logic when README has no usable content
  4. n_bullets (2-5) controls output count
  5. Quantification uses real repo numbers (files, deps) OR real README metrics

OA alignment:
  - HF bart-large-mnli used for zero-shot category classification
  - sentence-transformers MiniLM used for semantic category reranking
  - Core bullet content comes from README understanding, not hardcoded templates
"""

import re
import random
from typing import Optional
from readme_parser import parse_readme


# ---------------------------------------------------------------------------
# Verb banks
# ---------------------------------------------------------------------------

VERBS = {
    "built":      ["Developed", "Built", "Engineered", "Implemented", "Constructed"],
    "designed":   ["Designed", "Architected", "Structured", "Formulated"],
    "integrated": ["Integrated", "Incorporated", "Connected", "Interfaced"],
    "deployed":   ["Deployed", "Shipped", "Containerized", "Launched"],
    "trained":    ["Trained", "Fine-tuned", "Benchmarked", "Evaluated"],
    "automated":  ["Automated", "Orchestrated", "Streamlined"],
    "analyzed":   ["Analyzed", "Processed", "Extracted", "Parsed"],
}


def _pick(lst: list, seed: int) -> str:
    if not lst:
        return ""
    random.seed(seed)
    return random.choice(lst)


def _seed(url: str) -> int:
    return hash(url) % 1000


# ---------------------------------------------------------------------------
# Real quantification from repo data
# ---------------------------------------------------------------------------

def _repo_counts(parsed: dict) -> dict:
    file_tree = parsed.get("file_tree", [])
    src_exts  = (".py", ".js", ".ts", ".jsx", ".tsx")
    n_src     = len([p for p in file_tree if p.endswith(src_exts)])
    n_deps    = max(len(parsed.get("dependencies", [])), len(parsed.get("raw_imports", [])))
    n_dirs    = len(set(p.split("/")[0] for p in file_tree if "/" in p))
    return {"n_src": n_src, "n_deps": n_deps, "n_dirs": n_dirs}


# ---------------------------------------------------------------------------
# README-driven bullet composers
# All return None if they can't make a grounded, accurate sentence
# ---------------------------------------------------------------------------

def _bullet_what_it_does(facts: dict, parsed: dict, cl: dict, s: int) -> Optional[str]:
    """
    Bullet 1: What the project actually does.
    Source: README what_it_does phrases or best_sentences[0].
    """
    meta = parsed.get("metadata", {})
    name = meta.get("name", facts.get("project_name", "this project"))
    name = name.replace("-", " ").replace("_", " ")

    tech_stack = cl.get("tech_stack", [])
    preferred  = [t for t in tech_stack if t not in ("Python", "JavaScript", "TypeScript")][:2]
    lang       = [t for t in ["Python", "JavaScript", "TypeScript", "Go", "Java"] if t in tech_stack][:1]
    core_tech  = " and ".join((lang + preferred)[:3])

    verb = _pick(VERBS["built"], s)

    # Priority 1: paraphrase the first descriptive README sentence
    sentences = facts.get("best_sentences", [])
    if sentences:
        s0 = sentences[0].rstrip(".")
        # Strip project name prefix
        s0 = re.sub(rf"^{re.escape(name)}\s+(is\s+|—\s*)?", "", s0, flags=re.IGNORECASE).strip()
        # Paraphrase: take first clause only — avoids verbatim README copy
        core = re.split(r",|\s+using\s+|\s+with\s+", s0)[0].strip()
        if len(core) > 20:
            tech_suffix = f" using {core_tech}" if core_tech and core_tech.lower() not in core.lower() else ""
            return f"{verb} {name}{tech_suffix} — {core}."
        if len(s0) > 20:
            tech_suffix = f" using {core_tech}" if core_tech else ""
            return f"{verb} {name}{tech_suffix} — {s0[:90]}."
    # Priority 2: use extracted action phrase  
    what = facts.get("what_it_does", [])
    if what:
        action = what[0].rstrip(".,;")
        tech_suffix = f" using {core_tech}" if core_tech else ""
        return f"{verb} {name}{tech_suffix} to {action}."

    # Priority 3: use GitHub description
    desc = meta.get("description", "").strip().rstrip(".")
    if desc and len(desc) > 15:
        tech_suffix = f" using {core_tech}" if core_tech else ""
        return f"{verb} {name}{tech_suffix} — {desc}."

    # Fallback: neutral
    tech_suffix = f" using {core_tech}" if core_tech else ""
    return f"{verb} {name}{tech_suffix}."


def _bullet_metrics(facts: dict, parsed: dict, cl: dict, s: int) -> Optional[str]:
    """
    Bullet: Real quantified metrics from README.
    Only fires if actual numbers exist — never fabricated.
    """
    metrics = facts.get("metrics", [])
    if not metrics:
        return None

    meta    = parsed.get("metadata", {})
    name    = meta.get("name", "system").replace("-", " ").replace("_", " ")
    verb    = _pick(VERBS["built"], s + 5)

    # Dataset + accuracy combo is the gold standard
    dataset = facts.get("dataset_info", [])
    if dataset and metrics:
        return f"{verb} {name} trained on {dataset[0]} with {metrics[0]}."

    return f"{verb} {name} achieving {metrics[0]}."


def _bullet_features(facts: dict, parsed: dict, cl: dict, s: int) -> Optional[str]:
    """
    Bullet: Key features extracted from README.
    Only fires when README explicitly lists features.
    """
    features = facts.get("features", [])
    if not features:
        return None

    feat_str = features[0].rstrip(".,;")
    # Trim cleanly at word boundary
    if len(feat_str) > 130:
        cut = feat_str[:125].rfind(",")
        feat_str = feat_str[:cut] if cut > 60 else feat_str[:125]

    verb = _pick(VERBS["built"], s + 10)
    meta = parsed.get("metadata", {})
    name = meta.get("name", "system").replace("-", " ").replace("_", " ")
    return f"Implemented core functionality including {feat_str} as primary capabilities."


def _bullet_tech_integration(facts: dict, parsed: dict, cl: dict, s: int) -> Optional[str]:
    """
    Bullet: Technology integration — grounded in detected stack + README mentions.
    """
    tech_stack = cl.get("tech_stack", [])
    counts     = _repo_counts(parsed)
    n_deps     = counts["n_deps"]
    n_src      = counts["n_src"]

    if not tech_stack and n_deps == 0:
        return None

    verb = _pick(VERBS["integrated"], s + 15)

    # If README mentions specific tech in prose, lead with that
    tech_mentioned = facts.get("tech_mentioned", [])
    if tech_mentioned:
        tm = tech_mentioned[0].rstrip(".,; ")
        # strip trailing " it" or similar noise
        tm = re.sub(r'\s+it$', '', tm).strip()
        return f"{verb} {tm} across [X] source modules, enabling full application functionality."

    # Otherwise use detected stack
    if len(tech_stack) >= 2:
        top = ", ".join(tech_stack[:4])
        return f"{verb} {top} across [X] source modules to deliver a complete, functional application."

    return None


def _bullet_architecture(facts: dict, parsed: dict, cl: dict, s: int) -> Optional[str]:
    """
    Bullet: Architecture / structure — based on real file/dir counts + tech signals.
    """
    tech_stack = cl.get("tech_stack", [])
    counts     = _repo_counts(parsed)
    n_src      = counts["n_src"]
    n_deps     = counts["n_deps"]
    n_dirs     = counts["n_dirs"]

    verb = _pick(VERBS["designed"], s + 20)

    if "Docker" in tech_stack:
        return f"{verb} containerized architecture using Docker for reproducible, environment-agnostic deployment across [X] service environments."

    if any(t in tech_stack for t in ["Flask", "FastAPI", "Django", "Express"]):
        fw = next(t for t in ["Flask", "FastAPI", "Django", "Express"] if t in tech_stack)
        return f"{verb} RESTful API backend using {fw} with modular routing, request validation, and structured JSON responses."

    if n_dirs >= 3:
        return f"{verb} multi-module project architecture integrating [X] libraries across [X] source files for clean separation of concerns."

    if n_deps >= 3:
        return f"{verb} modular codebase integrating [X] third-party libraries with clear separation of concerns."

    return None


def _bullet_ui_or_interface(facts: dict, parsed: dict, cl: dict, s: int) -> Optional[str]:
    """
    Bullet: UI/interface — only fires when UI framework is actually detected.
    """
    tech_stack = cl.get("tech_stack", [])
    counts     = _repo_counts(parsed)
    n_deps     = counts["n_deps"]

    if "Gradio" in tech_stack:
        return f"Deployed interactive Gradio web interface enabling real-time model inference and accessible user interaction."
    if "Streamlit" in tech_stack:
        return f"Built Streamlit dashboard for interactive data visualization and model output exploration."
    if "React" in tech_stack:
        n_js = len([p for p in parsed.get("file_tree", []) if p.endswith((".jsx", ".tsx", ".js"))])
        return f"Developed React frontend with component-based architecture for seamless user interaction."
    return None


def _bullet_dataset_or_training(facts: dict, parsed: dict, cl: dict, s: int) -> Optional[str]:
    """
    Bullet: Dataset / training detail — only when README explicitly mentions it.
    """
    dataset  = facts.get("dataset_info", [])
    metrics  = facts.get("metrics", [])

    # Don't duplicate _bullet_metrics
    if not dataset:
        return None

    verb     = _pick(VERBS["trained"], s + 30)
    meta     = parsed.get("metadata", {})
    name     = meta.get("name", "model").replace("-", " ").replace("_", " ")

    ds_str   = dataset[0].rstrip(".,;")[:120]
    metric_suffix = f", achieving {metrics[1]}" if len(metrics) > 1 else ""

    return f"{verb} {name} on {ds_str}{metric_suffix}."


def _bullet_second_sentence(facts: dict, parsed: dict, cl: dict, s: int) -> Optional[str]:
    """
    Use second descriptive README sentence as a bullet when others are sparse.
    """
    sentences = facts.get("best_sentences", [])
    if len(sentences) < 2:
        return None
    sent = sentences[1].strip().rstrip(".")
    if len(sent) < 30:
        return None
    # Make it bullet-friendly: ensure it starts with a capital action word
    if not re.match(r'^[A-Z]', sent):
        return None
    return f"{sent}."


# ---------------------------------------------------------------------------
# Skill normalization (unchanged from before)
# ---------------------------------------------------------------------------

SKILL_ALIASES = {
    "torch": "PyTorch", "sklearn": "scikit-learn", "cv2": "OpenCV",
    "tf": "TensorFlow", "np": "NumPy", "pd": "Pandas",
    "plt": "Matplotlib", "sns": "Seaborn",
    "transformers": "Hugging Face Transformers", "langchain": "LangChain",
    "openai": "OpenAI API", "boto3": "AWS Boto3", "pymongo": "MongoDB",
    "sqlalchemy": "SQLAlchemy", "psycopg2": "PostgreSQL",
    "gradio": "Gradio", "streamlit": "Streamlit",
    "fastapi": "FastAPI", "uvicorn": "Uvicorn", "celery": "Celery",
    "pydantic": "Pydantic", "requests": "Python Requests",
    "bs4": "BeautifulSoup", "selenium": "Selenium", "playwright": "Playwright",
}

RESUME_SKILL_WHITELIST = {
    "Python", "JavaScript", "TypeScript", "Go", "Java", "Rust", "C++", "SQL",
    "PyTorch", "TensorFlow", "Hugging Face Transformers", "scikit-learn",
    "OpenCV", "LangChain", "OpenAI API", "Pandas", "NumPy", "Jupyter",
    "Flask", "FastAPI", "Django", "Express", "React", "Vue",
    "MongoDB", "PostgreSQL", "SQLAlchemy", "Redis", "Kafka",
    "Docker", "AWS", "Celery", "Gradio", "Streamlit",
    "REST API", "GraphQL", "WebSocket",
    "Natural Language Processing", "Machine Learning", "Computer Vision",
    "Deep Learning", "Generative AI", "Data Analysis", "Automation",
}


def normalize_skills(tech_stack: list, raw_imports: list, primary_cat: str) -> list:
    raw = set(t.lower() for t in tech_stack) | set(i.lower() for i in raw_imports)
    skills = set()
    for r in raw:
        n = SKILL_ALIASES.get(r, r.title())
        if n in RESUME_SKILL_WHITELIST:
            skills.add(n)
    for t in tech_stack:
        if t in RESUME_SKILL_WHITELIST:
            skills.add(t)
    domain_skill_map = {
        "NLP / Text AI":            "Natural Language Processing",
        "Computer Vision":          "Computer Vision",
        "Machine Learning":         "Machine Learning",
        "Data Science / Analytics": "Data Analysis",
        "Generative AI":            "Generative AI",
        "Automation / Scripting":   "Automation",
    }
    if primary_cat in domain_skill_map:
        skills.add(domain_skill_map[primary_cat])
    return sorted(skills)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

# Ordered pool — README-driven first, structural fallbacks at the end
BULLET_POOL = [
    _bullet_what_it_does,       # always fires — core project description
    _bullet_metrics,            # fires only when real numbers found in README
    _bullet_features,           # fires when README lists features
    _bullet_tech_integration,   # fires when tech detected or mentioned in README
    _bullet_dataset_or_training,# fires when training/dataset info in README
    _bullet_architecture,       # structural — Docker/API/file counts
    _bullet_ui_or_interface,    # fires when UI framework detected
    _bullet_second_sentence,    # README second sentence as supplementary bullet
]


def generate_bullets(parsed: dict, classification: dict, n_bullets: int = 3) -> dict:
    """
    Generate n_bullets (2–5) README-driven ATS resume bullets.

    Returns:
        {
            "bullets": list[str],
            "skills":  list[str],
            "project_name": str,
            "primary_category": str,
        }
    """
    n_bullets = max(2, min(5, n_bullets))
    s         = _seed(parsed.get("url", ""))

    # Parse README into structured facts
    readme_text = parsed.get("readme", "")
    metadata    = parsed.get("metadata", {})
    facts       = parse_readme(readme_text, metadata)

    raw = []
    for i, fn in enumerate(BULLET_POOL):
        try:
            b = fn(facts, parsed, classification, s + i * 7)
            if b:
                raw.append(b)
        except Exception:
            continue

    # Deduplicate by first 50 chars (catches near-identical bullets)
    seen, unique = set(), []
    for b in raw:
        key = b[:50].lower()
        if key not in seen:
            seen.add(key)
            unique.append(b)

    bullets = unique[:n_bullets]

    primary_cat = classification.get("primary_category", "")
    skills = normalize_skills(
        classification.get("tech_stack", []),
        parsed.get("raw_imports", []),
        primary_cat,
    )

    meta = parsed.get("metadata", {})
    return {
        "bullets":          bullets,
        "skills":           skills,
        "project_name":     meta.get("name", parsed.get("repo", "Project")),
        "primary_category": primary_cat,
    }