# Repo2Resume

## AI-Powered GitHub Repository → ATS Resume Bullet Generator

---

## What the project does

Repo2Resume is an AI-powered tool that converts **public GitHub repositories into ATS-friendly resume bullet points**.

Users provide a **public GitHub repository URL**, and the system extracts repository information using **README content, repository metadata, dependencies, imports, and lightweight source-code signals** to generate recruiter-friendly project descriptions suitable for resumes.

The project also allows users to choose the number of resume bullet points to generate (2–5).

If repository documentation is weak or unavailable, the system performs lightweight code-based fallback analysis to infer project purpose.

---

## Why I chose this idea

Many students and freshers struggle to write professional and ATS-friendly resume bullet points for technical projects.

Although projects are often uploaded to GitHub with README documentation, converting technical implementations into strong recruiter-friendly resume descriptions remains difficult.

I chose this idea to solve a practical real-world problem by helping candidates generate structured resume content directly from repositories they already maintain.

---

## Which Hugging Face model or library I used

### Libraries Used

- `transformers`
- `sentence-transformers`

### Models Used

#### `facebook/bart-large-mnli`

Used for **zero-shot classification** of repositories into project categories such as:

- Web Application
- NLP / Text AI
- Automation / Scripting
- Computer Vision
- Generative AI

This helps improve contextual understanding of repositories before bullet generation. :contentReference[oaicite:1]{index=1}

#### `sentence-transformers/all-MiniLM-L6-v2`

Used for lightweight semantic understanding and contextual extraction from repository content during ATS bullet generation. :contentReference[oaicite:2]{index=2}

---

## How to install dependencies

Clone the repository:

```bash
git clone https://github.com/your-username/Repo2Resume.git
cd Repo2Resume
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### requirements.txt

```txt
transformers
sentence-transformers
torch
requests
gradio
```

---

## How to run the project

Run the project using:

```bash
python app.py
```

The application launches locally using **Gradio UI**.

Paste a public GitHub repository URL and select the number of bullet points to generate.

---

## Example input/output

### Input

```txt
https://github.com/KratwishSagdeo/mini-project
```

### Output

```txt
• Implemented mini project using Python — AutoTest AI Intelligent E2E Web Testing Platform. AutoTest AI is an AI-powered web testing platform that automatically generates and executes end-to-end (E2E) test cases for websites.

• Connected Playwright and related source modules, enabling browser automation and web testing workflows.

• Structured modular codebase integrating multiple third-party libraries with separation of concerns for maintainability and functionality.
```

---

## Assumptions

- Repository is public and accessible.
- Repository contains sufficient README or source-code signals for project understanding.
- GitHub API access is available.

---

## Limitations

- Current implementation performs **lightweight repository understanding** and does not deeply analyze full repository semantics.
- Generated output may occasionally resemble README phrasing with ATS-oriented restructuring.
- Accuracy depends on repository documentation quality.
- Source-code analysis is lightweight and used mainly as a fallback when README content is insufficient.

---

## Future Improvements

- Deep repository-wide source-code understanding
- Better architecture and dependency analysis
- Fine-tuned ATS resume bullet generation
- Improved contextual reasoning using larger semantic models
- Multiple output styles (Recruiter-focused, Technical, Impact-based)
- Better understanding of project workflows and implementation logic

## Demo

![Demo](assets/demo.png)