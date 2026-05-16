from transformers import pipeline
from typing import Optional
import re

# ==========================================================
# LOAD MODELS ONLY ONCE (GLOBAL)
# ==========================================================

try:
    ZERO_SHOT_CLASSIFIER = pipeline(
        "zero-shot-classification",
        model="facebook/bart-large-mnli",
        device=-1
    )
except Exception:
    ZERO_SHOT_CLASSIFIER = None


# ==========================================================
# TECH DETECTION (Evidence-based)
# ==========================================================

TECH_SIGNALS = {
    "Python": {
        "extensions": [".py"],
        "imports": ["flask", "django", "fastapi", "streamlit"],
        "deps": ["python"]
    },

    "JavaScript": {
        "extensions": [".js"],
        "imports": ["react", "express"],
        "deps": ["node", "npm"]
    },

    "Go": {
        "extensions": [".go"],
        "files": ["go.mod"],
        "imports": ["gin", "fiber"]
    },

    "AWS": {
        "imports": ["boto3"],
        "deps": ["awscli"]
    },

    "Streamlit": {
        "imports": ["streamlit"],
        "deps": ["streamlit"]
    },

    "Gradio": {
        "imports": ["gradio"],
        "deps": ["gradio"]
    },

    "Flask": {
        "imports": ["flask"],
        "deps": ["flask"]
    },

    "Docker": {
        "files": ["dockerfile", "docker-compose.yml"]
    },

    "REST API": {
        "keywords": ["api", "endpoint", "rest"]
    }
}


def detect_tech_stack(parsed):

    score_map = {}

    files = [f.lower() for f in parsed.get("file_tree", [])]
    imports = [i.lower() for i in parsed.get("raw_imports", [])]
    deps = [d.lower() for d in parsed.get("dependencies", [])]
    readme = parsed.get("readme", "").lower()

    for tech, signals in TECH_SIGNALS.items():

        score = 0

        # file extensions
        for ext in signals.get("extensions", []):
            if any(f.endswith(ext) for f in files):
                score += 4

        # exact files
        for file_name in signals.get("files", []):
            if file_name.lower() in files:
                score += 5

        # imports
        for imp in signals.get("imports", []):
            if imp.lower() in imports:
                score += 5

        # dependencies
        for dep in signals.get("deps", []):
            if dep.lower() in deps:
                score += 4

        # README mention (weak evidence)
        for kw in signals.get("keywords", []):
            if kw.lower() in readme:
                score += 1

        if score >= 4:
            score_map[tech] = score

    return sorted(score_map.keys(), key=lambda x: score_map[x], reverse=True)


# ==========================================================
# FAST KEYWORD CATEGORY
# ==========================================================

CATEGORY_KEYWORDS = {
    "Generative AI": [
        "llm", "gpt", "prompt",
        "generation", "ai content",
        "ebook", "openai"
    ],

    "NLP / Text AI": [
        "nlp", "sentiment",
        "transformer", "bert",
        "tokenizer"
    ],

    "Computer Vision": [
        "opencv", "yolo",
        "cnn", "image"
    ],

    "Web Application": [
        "streamlit", "gradio",
        "flask", "react",
        "frontend"
    ],

    "Automation / Scripting": [
        "automation",
        "workflow",
        "script"
    ]
}


def keyword_classify(text):

    text = text.lower()

    scores = {}

    for category, keywords in CATEGORY_KEYWORDS.items():

        score = sum(
            1 for kw in keywords
            if kw in text
        )

        if score:
            scores[category] = score

    if not scores:
        return None, 0

    best = max(scores, key=scores.get)

    confidence = (
        scores[best] /
        len(CATEGORY_KEYWORDS[best])
    )

    return best, confidence


# ==========================================================
# HF FALLBACK ONLY IF NEEDED
# ==========================================================

ZERO_SHOT_LABELS = [
    "Generative AI",
    "NLP / Text AI",
    "Computer Vision",
    "Web Application",
    "Automation / Scripting",
]


def classify_repository(parsed):

    tech_stack = detect_tech_stack(parsed)

    text = f"""
    {parsed.get("readme", "")[:800]}
    {' '.join(parsed.get("dependencies", []))}
    {' '.join(parsed.get("raw_imports", []))}
    """

    # FAST PATH
    keyword_result, conf = keyword_classify(text)

    if conf >= 0.45:
        return {
            "primary_category": keyword_result,
            "secondary_category": None,
            "tech_stack": tech_stack,
            "confidence": "high",
            "method": "keyword_fast"
        }

    # HF FALLBACK
    if ZERO_SHOT_CLASSIFIER:

        result = ZERO_SHOT_CLASSIFIER(
            text[:512],
            candidate_labels=ZERO_SHOT_LABELS
        )

        best = result["labels"][0]
        score = result["scores"][0]

        return {
            "primary_category": best,
            "secondary_category": None,
            "tech_stack": tech_stack,
            "confidence": (
                "high"
                if score > 0.7
                else "medium"
            ),
            "method": "hf_fallback"
        }

    return {
        "primary_category":
            keyword_result or "General Software",
        "secondary_category": None,     
        "tech_stack": tech_stack,
        "confidence": "medium",
        "method": "keyword"
    }