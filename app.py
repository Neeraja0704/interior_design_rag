import os
import re
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# -----------------------------
# Simple RAG: lightweight local retrieval
# -----------------------------
KNOWLEDGE_FILE = os.path.join(
    os.path.dirname(__file__), "knowledge_base", "interior_design.txt"
)

def load_knowledge():
    with open(KNOWLEDGE_FILE, "r", encoding="utf-8") as f:
        text = f.read()

    # Split the knowledge base into topic chunks.
    chunks = re.split(r"\n(?=## )", text)
    return [c.strip() for c in chunks if c.strip()]

KNOWLEDGE_CHUNKS = load_knowledge()

STOP_WORDS = {
    "the", "and", "for", "with", "what", "which", "how", "are", "is",
    "can", "you", "suggest", "give", "some", "about", "from", "that",
    "this", "into", "have", "has", "my", "your", "room", "please",
    "suitable", "good", "best", "want", "need", "ideas"
}

def tokenize(text):
    return {
        w for w in re.findall(r"[a-zA-Z0-9]+", text.lower())
        if len(w) > 2 and w not in STOP_WORDS
    }

def retrieve(query, top_k=4):
    query_words = tokenize(query)
    scored = []

    for chunk in KNOWLEDGE_CHUNKS:
        chunk_words = tokenize(chunk)
        overlap = len(query_words & chunk_words)

        # Small bonus when important query terms appear in the chunk title.
        title = chunk.splitlines()[0].lower() if chunk.splitlines() else ""
        title_bonus = sum(1 for word in query_words if word in title)

        score = overlap + (title_bonus * 1.5)
        if score > 0:
            scored.append((score, chunk))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [chunk for _, chunk in scored[:top_k]]

def fallback_answer(question, contexts):
    if not contexts:
        return (
            "I could not find enough relevant information in the interior-design "
            "knowledge base. Try including the room type, room size, style, "
            "lighting condition, or budget."
        )

    # A useful RAG response even when no external LLM API key is configured.
    context_text = "\n\n".join(contexts)
    return (
        "Based on the retrieved interior-design knowledge:\n\n"
        f"{context_text}\n\n"
        "For a more personalized recommendation, include details such as room "
        "dimensions, natural-light availability, preferred style, and budget."
    )

def generate_with_gemini(question, contexts):
    """Optional LLM generation using Google's Gemini API.

    If GEMINI_API_KEY is not configured, the application automatically falls
    back to a retrieval-only answer, so the Render deployment can still run.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        context = "\n\n".join(contexts)

        prompt = f"""
You are an AI Interior Design Assistant.

Answer the user's question using the retrieved knowledge below as your
primary source. Give practical, easy-to-understand recommendations.
Do not invent specific facts that are not supported by the context.
If important information is missing, clearly state what assumption you made
or ask the user for the missing detail.

Retrieved knowledge:
{context}

User question:
{question}

Provide a concise but useful answer with:
1. Recommendation
2. Reason
3. Practical tips
"""

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )
        return response.text
    except Exception as exc:
        print("Gemini generation failed:", exc)
        return None

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/api/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True) or {}
    question = str(data.get("question", "")).strip()

    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    contexts = retrieve(question, top_k=4)

    answer = generate_with_gemini(question, contexts)
    if not answer:
        answer = fallback_answer(question, contexts)

    sources = [c.splitlines()[0].replace("## ", "").strip()
               for c in contexts]

    return jsonify({
        "question": question,
        "answer": answer,
        "sources": sources,
        "retrieved_chunks": len(contexts)
    })

@app.route("/health")
def health():
    return jsonify({"status": "ok"})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
