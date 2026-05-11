---
title: askfarhan
app_file: app.py
sdk: gradio
sdk_version: 5.49.1
---

# AskFarhan (Beta Version)

A small **Gradio** chat app that answers questions **as Farhan**, using **retrieval (RAG)** over local notes plus a curated FAQ. Intended for recruiters and curious visitors (e.g. from LinkedIn).

---

## Live demo

**Hugging Face Space:** `https://huggingface.co/spaces/YOUR_HF_USERNAME/YOUR_SPACE_SLUG`

*(Example: `https://huggingface.co/spaces/Farhan12345a/askfarhan` — use your real Space URL.)*

---

## How to use it (for visitors)

1. Open the **live demo URL** in a modern browser (Chrome, Firefox, Safari, Edge).
2. Read the **welcome message** from AskFarhan — it suggests example questions.
3. **Type a question** and press **Send** (or Enter). You can ask about career history, projects, skills, or lighter “getting to know you” topics that exist in the uploaded knowledge.
4. If AskFarhan **doesn’t have enough in the notes** to answer, it will say so and may ask you to send **your name and email in one message** so Farhan can follow up. You **do not** need to repeat your earlier question.
5. **Beta:** answers are only as good as the uploaded material and the model; treat anything sensitive (dates, numbers, offers, immigration) as **unofficial** until confirmed with Farhan directly.

---

## What this is / isn’t

| | |
|--|--|
| **Is** | A grounded “living profile” assistant over curated text (and PDF-derived LinkedIn text where configured). |
| **Isn’t** | An official employer channel, legal/immigration advice, or a guarantee of roles or compensation. |

---

## How it works (short)

- **System context:** Short bio (`me/summary.txt`) and text extracted from `me/linkedin.pdf` are included in the system prompt.
- **Semantic search:** `me/knowledge/*.txt` and `me/repos_github.txt` are chunked, embedded, and retrieved when the model calls the **search** tool.
- **FAQ:** Keyword lookup over a small SQLite FAQ seeded from `app.py` (and merged on startup).
- **Notifications (optional):** If Pushover env vars are set on the Space, Farhan can get pings when someone leaves contact info or when a question couldn’t be answered and a follow-up is captured.

---

## Run locally (developers)

**Requirements:** Python 3.10+, OpenAI API key; optional Pushover token/user for mobile notifications.

```bash


cd 1_foundations
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

Deploy to Hugging Face Spaces
Install and log in to the Hugging Face CLI (token with write access):
hf auth login

From the 1_foundations directory (same layout as this repo):

uv run gradio deploy
In the Space Settings → Variables and secrets, add at least:

OPENAI_API_KEY
Optionally PUSHOVER_TOKEN and PUSHOVER_USER
Wait for the build to finish; use Logs if the Space fails to start.


