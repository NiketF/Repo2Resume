"""
app.py — Repo2Resume Gradio UI
"""

import gradio as gr
import json
import time

from repo_parser import parse_repository
from classifier import classify_repository
from bullet_generator import generate_bullets


CSS = """
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=Inter:wght@400;500;600&display=swap');

*, *::before, *::after { box-sizing: border-box; }

body, .gradio-container {
    background: #0d1117 !important;
    font-family: 'Inter', sans-serif !important;
}

label span, .label-wrap span {
    color: #8b949e !important;
    font-size: 11px !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
    font-family: 'IBM Plex Mono', monospace !important;
}

input, textarea {
    background: #161b22 !important;
    color: #e6edf3 !important;
    border: 1px solid #30363d !important;
    border-radius: 6px !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 13px !important;
}
input:focus, textarea:focus {
    border-color: #58a6ff !important;
    box-shadow: 0 0 0 3px rgba(88,166,255,0.1) !important;
}

.bullets-output textarea {
    background: #0d1117 !important;
    color: #e6edf3 !important;
    border: 1px solid #238636 !important;
    border-radius: 6px !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 13px !important;
    line-height: 1.8 !important;
    min-height: 220px !important;
}

.skills-output textarea {
    background: #161b22 !important;
    color: #58a6ff !important;
    border: 1px solid #21262d !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 12px !important;
}

.log-box textarea {
    background: #0d1117 !important;
    color: #484f58 !important;
    border: 1px solid #21262d !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 11px !important;
}

input[type=range] { accent-color: #238636 !important; }

button.primary {
    background: #238636 !important;
    color: #fff !important;
    border: none !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    padding: 10px 28px !important;
    transition: background 0.15s !important;
}
button.primary:hover { background: #2ea043 !important; }
button.secondary {
    background: #21262d !important;
    color: #8b949e !important;
    border: 1px solid #30363d !important;
    border-radius: 6px !important;
}
"""


def process_repo(github_url: str, n_bullets: int) -> tuple:
    if not github_url or not github_url.strip():
        return ("❌ Please enter a GitHub repository URL.", "", "", "")

    github_url = github_url.strip()
    n_bullets  = int(n_bullets)
    log        = []

    try:
        log.append("📡 Fetching repository...")
        t0     = time.time()
        parsed = parse_repository(github_url)
        log.append(f"✅ Fetched in {time.time()-t0:.1f}s · files: {len(parsed.get('file_tree',[]))} · deps: {len(parsed.get('dependencies',[]))}")

        src = parsed.get("readme_source", "none")
        log.append({
            "readme_file":   "📄 README found and parsed",
            "code_analysis": "⚠️  No README — using code analysis fallback",
            "none":          "⚠️  No README and no source files found",
        }.get(src, ""))

        log.append("🔍 Classifying project...")
        t1 = time.time()
        cl = classify_repository(parsed)
        log.append(f"✅ {cl.get('primary_category','?')} [{cl.get('confidence','?')}] · {time.time()-t1:.1f}s")

        log.append(f"✍️  Generating {n_bullets} bullets from README...")
        result  = generate_bullets(parsed, cl, n_bullets=n_bullets)
        bullets = result.get("bullets", [])
        log.append(f"✅ {len(bullets)} bullets generated")

        bullets_text = "\n\n".join(f"• {b}" for b in bullets)
        skills_text  = "  ·  ".join(result.get("skills", []))

        return (
            "\n".join(log),
            bullets_text,
            skills_text,
            json.dumps({
                "project":  result.get("project_name"),
                "category": cl.get("primary_category"),
                "bullets":  bullets,
                "skills":   result.get("skills"),
                "readme_source": src,
            }, indent=2),
        )

    except ValueError as e:
        return (f"❌ {e}", "", "", "")
    except Exception as e:
        import traceback
        return (f"❌ {e}\n\n{traceback.format_exc()}", "", "", "")


def build_ui():
    with gr.Blocks(title="Repo2Resume", css=CSS,
                   theme=gr.themes.Base(primary_hue="blue", neutral_hue="slate")) as demo:

        gr.Markdown("# 🛠️ Repo2Resume\n**Paste a GitHub URL → Get ATS resume bullets**")

        url_input = gr.Textbox(
            label="GitHub Repository URL",
            placeholder="https://github.com/username/repository",
            lines=1,
        )

        with gr.Row():
            bullet_slider = gr.Slider(label="Number of bullets", minimum=2, maximum=5, value=3, step=1)
            run_btn   = gr.Button("⚡ Generate", variant="primary")
            clear_btn = gr.Button("Clear", variant="secondary")

        gr.Markdown("---")

        bullets_box = gr.Textbox(
            label="📝 Resume Bullets — copy directly into your resume",
            lines=12, interactive=True,
            elem_classes=["bullets-output"],
        )

        skills_box = gr.Textbox(
            label="💡 Suggested Skills",
            lines=2, interactive=False,
            elem_classes=["skills-output"],
        )

        with gr.Accordion("Pipeline Log", open=False):
            log_box = gr.Textbox(label="", lines=6, interactive=False,
                                 show_label=False, elem_classes=["log-box"])

        with gr.Accordion("Raw JSON", open=False):
            raw_box = gr.Code(language="json", lines=12)

        run_btn.click(
            fn=process_repo,
            inputs=[url_input, bullet_slider],
            outputs=[log_box, bullets_box, skills_box, raw_box],
        )
        clear_btn.click(
            fn=lambda: ("", "", "", "", ""),
            inputs=[],
            outputs=[url_input, log_box, bullets_box, skills_box, raw_box],
        )

        gr.Markdown("<small>README-driven · Evidence-backed · No hallucinated metrics · Hugging Face + GitHub API</small>")

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch(server_name="127.0.0.1", server_port=7860, show_error=True)