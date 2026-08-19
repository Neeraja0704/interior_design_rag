# AI-Powered Interior Design Assistant Using RAG

A lightweight Retrieval-Augmented Generation (RAG) web application for interior-design questions.

## Project structure

```text
interior_design_rag/
├── app.py
├── requirements.txt
├── knowledge_base/
│   └── interior_design.txt
└── templates/
    └── index.html
```

## How it works

1. The user asks an interior-design question.
2. The application searches the local interior-design knowledge base.
3. Relevant topic chunks are retrieved.
4. If `GEMINI_API_KEY` is configured, the retrieved context is sent to Gemini for answer generation.
5. If no API key is configured, the app still works using a retrieval-based fallback answer.

## Run locally

```bash
pip install -r requirements.txt
python app.py
```

Open:

`http://127.0.0.1:5000`

## Optional Gemini integration

Set the environment variable:

`GEMINI_API_KEY=your_key_here`

Never put the API key directly in `app.py` or upload it to GitHub.

## Render

Build command:

```bash
pip install -r requirements.txt
```

Start command:

```bash
gunicorn app:app
```

Optional environment variable:

`GEMINI_API_KEY`

The application also reads Render's `PORT` environment variable automatically.
