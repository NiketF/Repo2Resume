"""
repo_parser.py
Fetches and extracts meaningful content from a public GitHub repository.
Includes fallback code analysis when README is absent.
"""

import requests
import base64
import re
import ast
from urllib.parse import urlparse


GITHUB_API = "https://api.github.com"

PRIORITY_FILES = [
    "README.md", "readme.md", "README.rst", "readme.rst",
    "requirements.txt", "requirements-dev.txt",
    "package.json", "pyproject.toml", "setup.py", "setup.cfg",
    "Pipfile", "go.mod", "pom.xml", "build.gradle",
    "Dockerfile", "docker-compose.yml",
    "main.py", "app.py", "index.py", "server.py",
    "main.js", "index.js", "app.js",
]


def parse_github_url(url: str) -> tuple[str, str]:
    url = url.strip().rstrip("/")
    if not url.startswith("http"):
        url = "https://" + url
    parsed = urlparse(url)
    parts = parsed.path.strip("/").split("/")
    if len(parts) < 2:
        raise ValueError(f"Invalid GitHub URL: {url}")
    return parts[0], parts[1]


def fetch_repo_metadata(owner: str, repo: str, token: str = None) -> dict:
    headers = {"Accept": "application/vnd.github.v3+json"}
    if token:
        headers["Authorization"] = f"token {token}"
    resp = requests.get(f"{GITHUB_API}/repos/{owner}/{repo}", headers=headers, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    return {
        "name": data.get("name", ""),
        "description": data.get("description", "") or "",
        "language": data.get("language", "") or "",
        "topics": data.get("topics", []),
        "stars": data.get("stargazers_count", 0),
        "forks": data.get("forks_count", 0),
    }


def fetch_file_tree(owner: str, repo: str, token: str = None) -> list[str]:
    headers = {"Accept": "application/vnd.github.v3+json"}
    if token:
        headers["Authorization"] = f"token {token}"
    resp = requests.get(
        f"{GITHUB_API}/repos/{owner}/{repo}/git/trees/HEAD?recursive=1",
        headers=headers, timeout=10
    )
    if resp.status_code != 200:
        return []
    data = resp.json()
    return [item["path"] for item in data.get("tree", []) if item["type"] == "blob"]


def fetch_file_content(owner: str, repo: str, path: str, token: str = None) -> str:
    headers = {"Accept": "application/vnd.github.v3+json"}
    if token:
        headers["Authorization"] = f"token {token}"
    resp = requests.get(
        f"{GITHUB_API}/repos/{owner}/{repo}/contents/{path}",
        headers=headers, timeout=10
    )
    if resp.status_code != 200:
        return ""
    data = resp.json()
    if data.get("encoding") == "base64":
        try:
            return base64.b64decode(data["content"]).decode("utf-8", errors="ignore")
        except Exception:
            return ""
    return ""


def extract_imports_from_python(content: str) -> list[str]:
    imports = set()
    for line in content.splitlines():
        line = line.strip()
        m = re.match(r"^import\s+([\w]+)", line)
        if m:
            imports.add(m.group(1))
        m = re.match(r"^from\s+([\w]+)", line)
        if m:
            imports.add(m.group(1))
    return list(imports)


def extract_imports_from_js(content: str) -> list[str]:
    imports = set()
    for line in content.splitlines():
        m = re.search(r"""(?:require|from)\s+['"](@?[\w\-]+)""", line)
        if m:
            pkg = m.group(1)
            if not pkg.startswith("."):
                imports.add(pkg)
    return list(imports)


# ---------------------------------------------------------------------------
# Code-based fallback analysis
# ---------------------------------------------------------------------------

def _extract_docstrings_from_python(content: str) -> list[str]:
    """Pull module, class, and function docstrings via AST."""
    docstrings = []
    try:
        tree = ast.parse(content)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                doc = ast.get_docstring(node)
                if doc and len(doc) > 20:
                    docstrings.append(doc.strip())
    except SyntaxError:
        matches = re.findall(r'"""(.*?)"""', content, re.DOTALL)
        docstrings = [m.strip() for m in matches if len(m.strip()) > 20]
    return docstrings[:5]


def _extract_function_names(content: str) -> list[str]:
    """Extract public function/class names as readable words."""
    names = []
    try:
        tree = ast.parse(content)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if not node.name.startswith("_"):
                    names.append(node.name.replace("_", " "))
    except SyntaxError:
        matches = re.findall(r"^def ([a-zA-Z][a-zA-Z0-9_]+)\(", content, re.MULTILINE)
        names = [m.replace("_", " ") for m in matches if not m.startswith("_")]
    return names[:15]


def _infer_purpose_from_code(
    file_contents: dict,
    file_tree: list,
    metadata: dict,
) -> str:
    """
    Build a synthetic description from code when README is absent.
    Combines: repo description, topics, docstrings, function names,
    directory structure, and entry-point filename signals.
    """
    parts = []

    desc = metadata.get("description", "")
    if desc:
        parts.append(desc)

    topics = metadata.get("topics", [])
    if topics:
        parts.append("Topics: " + ", ".join(topics))

    all_docstrings = []
    all_function_names = []

    for path, content in file_contents.items():
        if path.endswith(".py"):
            all_docstrings.extend(_extract_docstrings_from_python(content))
            all_function_names.extend(_extract_function_names(content))
        elif path.endswith((".js", ".ts", ".jsx", ".tsx")):
            comments = re.findall(r"/\*\*(.*?)\*/", content, re.DOTALL)
            for c in comments[:3]:
                clean = re.sub(r"\s*\*\s*", " ", c).strip()
                if len(clean) > 20:
                    all_docstrings.append(clean)

    if all_docstrings:
        parts.append("Code documentation: " + " | ".join(all_docstrings[:6]))
    if all_function_names:
        parts.append("Key functions: " + ", ".join(set(all_function_names[:12])))

    dirs = list(set(p.split("/")[0] for p in file_tree if "/" in p))
    if dirs:
        parts.append("Project modules: " + ", ".join(dirs[:8]))

    # Entry-point filename → purpose signals
    ENTRY_SIGNALS = {
        "train.py": "model training", "predict.py": "model inference",
        "scraper.py": "web scraping", "crawler.py": "web crawling",
        "api.py": "REST API", "server.py": "server application",
        "bot.py": "bot/automation", "pipeline.py": "data pipeline",
        "evaluate.py": "model evaluation", "preprocess.py": "data preprocessing",
        "dataset.py": "dataset handling", "model.py": "ML model definition",
        "cli.py": "command-line interface", "inference.py": "model inference",
    }
    found_signals = []
    for f in file_tree:
        fname = f.split("/")[-1].lower()
        if fname in ENTRY_SIGNALS:
            found_signals.append(ENTRY_SIGNALS[fname])
    if found_signals:
        parts.append("Detected components: " + ", ".join(set(found_signals)))

    return "\n".join(parts) if parts else ""


def parse_repository(url: str, token: str = None) -> dict:
    """
    Main entry point. Fetches repo data and falls back to code analysis
    if README is absent or too short.
    """
    owner, repo = parse_github_url(url)

    result = {
        "owner": owner,
        "repo": repo,
        "url": url,
        "metadata": {},
        "file_tree": [],
        "readme": "",
        "readme_source": "none",  # "readme_file" | "code_analysis" | "none"
        "dependencies": [],
        "raw_imports": [],
        "key_files_content": {},
        "code_insights": {},
        "errors": [],
    }

    try:
        result["metadata"] = fetch_repo_metadata(owner, repo, token)
    except Exception as e:
        result["errors"].append(f"Metadata fetch failed: {e}")

    try:
        result["file_tree"] = fetch_file_tree(owner, repo, token)
    except Exception as e:
        result["errors"].append(f"File tree fetch failed: {e}")

    file_tree = result["file_tree"]

    fetched_priority = set()
    for priority_name in PRIORITY_FILES:
        matches = [p for p in file_tree if p.lower().endswith("/" + priority_name.lower()) or p.lower() == priority_name.lower()]
        target = matches[0] if matches else None
        if target and target not in fetched_priority:
            content = fetch_file_content(owner, repo, target, token)
            if content:
                result["key_files_content"][target] = content
                fetched_priority.add(target)

    for key in result["key_files_content"]:
        if "readme" in key.lower():
            result["readme"] = result["key_files_content"][key]
            result["readme_source"] = "readme_file"
            break

    deps = []
    for key, content in result["key_files_content"].items():
        fname = key.lower().split("/")[-1]
        if fname == "requirements.txt":
            for line in content.splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    pkg = re.split(r"[>=<!~]", line)[0].strip()
                    if pkg:
                        deps.append(pkg)
        elif fname == "package.json":
            import json
            try:
                pkg_data = json.loads(content)
                for section in ["dependencies", "devDependencies"]:
                    deps.extend(pkg_data.get(section, {}).keys())
            except Exception:
                pass
        elif fname in ("pyproject.toml", "setup.py", "pipfile"):
            for line in content.splitlines():
                m = re.search(r"""["']([\w\-]+)["']""", line)
                if m:
                    deps.append(m.group(1))
    result["dependencies"] = list(set(deps))

    raw_imports = []
    source_extensions = (".py", ".js", ".ts", ".jsx", ".tsx")
    source_files = [p for p in file_tree if any(p.endswith(ext) for ext in source_extensions)][:5]
    source_contents = {}
    for path in source_files:
        content = fetch_file_content(owner, repo, path, token)
        if content:
            source_contents[path] = content
            if path.endswith(".py"):
                raw_imports.extend(extract_imports_from_python(content))
            else:
                raw_imports.extend(extract_imports_from_js(content))
    result["raw_imports"] = list(set(raw_imports))

    # --- FALLBACK: no/weak README → analyze source code ---
    readme_is_weak = len(result["readme"].strip()) < 100
    if readme_is_weak:
        extra_sources = [
            p for p in file_tree
            if any(p.endswith(ext) for ext in source_extensions) and p not in source_contents
        ][:3]
        for path in extra_sources:
            content = fetch_file_content(owner, repo, path, token)
            if content:
                source_contents[path] = content

        for path, content in result["key_files_content"].items():
            if any(path.endswith(ext) for ext in source_extensions):
                source_contents[path] = content

        synthetic = _infer_purpose_from_code(source_contents, file_tree, result["metadata"])
        if synthetic:
            result["readme"] = synthetic
            result["readme_source"] = "code_analysis"
            result["code_insights"] = {
                "files_analyzed": list(source_contents.keys()),
                "synthetic": True,
            }
        result["errors"].append(
            "⚠️ No README found — used code analysis fallback for project understanding."
        )

    return result


if __name__ == "__main__":
    import json, sys
    url = sys.argv[1] if len(sys.argv) > 1 else "https://github.com/huggingface/transformers"
    data = parse_repository(url)
    print(json.dumps(data, indent=2, default=str))