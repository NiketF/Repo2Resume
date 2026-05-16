"""
readme_parser.py
Extracts structured facts from README text to ground bullet generation.
"""

import re


# ---------------------------------------------------------------------------
# Text utilities
# ---------------------------------------------------------------------------

def _sentences(text: str) -> list:
    raw = re.split(r'(?<=[.!?])\s+', text.replace('\n', ' '))
    return [s.strip() for s in raw if len(s.strip()) > 20]


def _clean(text: str) -> str:
    """Strip markdown, links, badges, emojis."""
    text = re.sub(r'!\[.*?\]\(.*?\)', '', text)
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
    text = re.sub(r'`{1,3}[^`]*`{1,3}', '', text)
    text = re.sub(r'#{1,6}\s*', '', text)
    text = re.sub(r'\*{1,2}([^*]+)\*{1,2}', r'\1', text)
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)   # emojis / non-ASCII
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def _extract(patterns: list, text: str, limit: int = 3) -> list:
    found = []
    for pat in patterns:
        for m in re.finditer(pat, text, re.IGNORECASE):
            match = m.group(1).strip().rstrip('.,;:')
            if match and len(match) > 10 and match not in found:
                found.append(match)
                if len(found) >= limit:
                    return found
    return found


# ---------------------------------------------------------------------------
# Extraction patterns
# ---------------------------------------------------------------------------

WHAT_IT_DOES_PATTERNS = [
    r'(?:this project|this tool|this app|it|[\w\s-]+)\s+(?:allows|enables|lets|helps|provides|generates|analyzes|classifies|detects|predicts|automates|builds|creates|processes|converts|transforms|extracts|monitors|tracks|manages)\s+([^.!?]{15,100})',
    r'(?:designed|built|created|developed)\s+to\s+([^.!?]{15,100})',
    r'(?:a tool|an app|a system|a platform|a pipeline|an api)\s+(?:that|which|for)\s+([^.!?]{15,100})',
    r'(?:used for|useful for|purpose is to|goal is to)\s+([^.!?]{15,100})',
]

METRIC_PATTERNS = [
    r'(\d+(?:\.\d+)?%)\s+(?:accuracy|precision|recall|f1|improvement|reduction|increase|faster)',
    r'(?:accuracy|precision|recall|f1)[:\s]+(?:of\s+)?(\d+(?:\.\d+)?%)',
    r'(?:trained|fine-tuned)\s+on\s+([\d,]+(?:k|K|M)?\s+(?:samples|examples|records|rows|documents|images|reviews|clauses))',
    r'(?:dataset|corpus)\s+of\s+([\d,]+(?:k|K|M)?\s+(?:samples|examples|records|rows|documents|images|reviews|clauses))',
    r'(\d+(?:\.\d+)?\s*(?:ms|seconds?|hours?|minutes?))\s+(?:per|inference|latency)',
    r'reduces?\s+(?:\w+\s+){0,3}by\s+(\d+(?:\.\d+)?%)',
    r'achieving\s+([\d.]+%)\s+(?:accuracy|f1|precision)',
]

FEATURE_PATTERNS = [
    r'features?\s+(?:include[s:]?|:)\s*([^.!?\n]{20,150})',
    r'(?:key\s+)?(?:features?|capabilities|functions?):\s*([^.!?\n]{20,150})',
    r'(?:supports?|includes?|provides?)\s+([^.!?]{20,100})',
]

TECH_MENTION_PATTERNS = [
    r'(?:using|built with|powered by|based on|leverages?)\s+((?:[\w\-\.\+]+(?:\s*,\s*|\s+and\s+))*[\w\-\.\+]+)',
]

DATASET_PATTERNS = [
    r'(?:trained|fine-tuned|evaluated)\s+on\s+([^.!?]{10,80})',
    r'(?:dataset)(?:\s+of)?\s*:?\s*([^.!?]{10,80})',
]

SKIP_PATTERNS = re.compile(
    r'\b(?:install|pip|npm|run|clone|git |cd |python |node |usage|prerequisite|requirement|license|contribut|todo|getting started|table of content)\b',
    re.IGNORECASE
)


# ---------------------------------------------------------------------------
# Main parser
# ---------------------------------------------------------------------------

def parse_readme(readme_text: str, metadata: dict = None) -> dict:
    metadata = metadata or {}
    clean    = _clean(readme_text)

    name = metadata.get("name", "")
    if not name:
        h1 = re.search(r'^#\s+(.+)', readme_text, re.MULTILINE)
        name = _clean(h1.group(1)).strip() if h1 else ""

    what_it_does   = _extract(WHAT_IT_DOES_PATTERNS, clean)
    metrics        = _extract(METRIC_PATTERNS, clean, limit=5)
    features       = _extract(FEATURE_PATTERNS, clean, limit=4)
    tech_mentioned = _extract(TECH_MENTION_PATTERNS, clean, limit=5)
    dataset_info   = _extract(DATASET_PATTERNS, clean, limit=2)

    all_sentences = _sentences(clean)
    best_sentences = []
    for s in all_sentences[:20]:
        if not SKIP_PATTERNS.search(s) and len(s) > 30:
            best_sentences.append(s)
            if len(best_sentences) >= 4:
                break

    return {
        "project_name":   name,
        "what_it_does":   what_it_does,
        "metrics":        metrics,
        "features":       features,
        "tech_mentioned": tech_mentioned,
        "dataset_info":   dataset_info,
        "best_sentences": best_sentences,
        "has_metrics":    len(metrics) > 0,
    }