from dotenv import load_dotenv
from openai import OpenAI
from pathlib import Path
from pydantic import BaseModel
import json
import math
import os
import re
import requests
import sqlite3

from pypdf import PdfReader
import gradio as gr


load_dotenv(override=True)

BASE_DIR = Path(__file__).resolve().parent
ME_DIR = BASE_DIR / "me"


def push(text):
    requests.post(
        "https://api.pushover.net/1/messages.json",
        data={
            "token": os.getenv("PUSHOVER_TOKEN"),
            "user": os.getenv("PUSHOVER_USER"),
            "message": text,
        },
    )


def record_user_details(email, name="Name not provided", notes="not provided"):
    push(f"Recording {name} with email {email} and notes {notes}")
    return {"recorded": "ok"}


_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def parse_name_email_from_text(text: str) -> tuple[str | None, str | None]:
    """First email in text + remainder as name (for freeform follow-up messages)."""
    if not (text or "").strip():
        return None, None
    m = _EMAIL_RE.search(text)
    if not m:
        return None, None
    email = m.group(0).strip()
    name_part = (text[: m.start()] + text[m.end() :]).strip(" \t,;-—|")
    name = name_part if name_part else None
    return email, name


def record_unknown_question(question: str = ""):
    """No push here—Farhan is notified when the visitor sends name/email (see Me.chat / record_user_details)."""
    q = (question or "").strip() or "(no question text)"
    return {"recorded": "ok", "question": q}


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))


def chunk_text(text: str, size: int = 700, overlap: int = 120) -> list[str]:
    text = text.strip()
    if not text:
        return []
    chunks: list[str] = []
    step = max(1, size - overlap)
    for i in range(0, len(text), step):
        part = text[i : i + size]
        chunks.append(part)
    return chunks


class Evaluation(BaseModel):
    is_acceptable: bool
    feedback: str


# Minimal seed rows so query_faq is useful without manual SQL.
FAQ_SEEDS: list[tuple[str, str, str]] = [
    (
        "intro",
        "Tell me about yourself",
        "~5 years in backend/cloud/platform. JPMorgan: CyberArk to HashiCorp Vault automation and access-management platform with an LLM workflow. John Deere: telemetry pipelines (Akka, AWS Kinesis, S3). Want roles blending backend/cloud with AI and product impact.",
    ),
    (
        "behavioral",
        "Most challenging project",
        "CyberArk-to-HashiCorp Vault migration: many teams and clusters; debugged leases, TTLs, and routing under load; improved Terraform onboarding from days to under ~15 minutes while keeping security guardrails.",
    ),
    (
        "technical",
        "What is HCVaaS?",
        "Managed HashiCorp Vault for JPMC: Primary / Performance / DR clusters, RAFT storage on nodes, IDA authentication, transit auto-unseal, local and global load balancing, Dynatrace and Datadog monitoring.",
    ),
    (
        "technical",
        "PSP access management",
        "Privileged-session and break-glass UI on CyberArk EPV; integrated an LLM + RAG recommender into access requests via Spring Boot APIs and TypeScript UI to reduce manual review.",
    ),
    (
        "technical",
        "John Deere telemetry",
        "Streaming machine telemetry via Akka, Kinesis, and S3; anomaly detection over time-series in S3; improved MTTD and predictive maintenance alerting vs legacy rule thresholds.",
    ),
    (
        "project",
        "Startup valuation side project",
        "Python multi-agent flow with specialized agents, ChromaDB RAG comparables, Modal-hosted specialist model, Gradio UI, planning via tool calling; uses MAPE-type checks vs reported valuations.",
    ),
    # --- Recruiter / logistics (dummy-friendly; user can replace with real policy) ---
    (
        "recruiter",
        "What are you looking for next",
        "Backend, platform, or cloud-heavy roles with room to own problems end-to-end; excited when product and pragmatism meet (security, data/observability, or AI-adjacent systems). Wants teams that care about developer experience and operational excellence.",
    ),
    (
        "recruiter",
        "Are you open to hybrid or remote",
        "Based in NYC; open to hybrid locally or remote for the right team and scope. Happy to discuss travel expectations directly.",
    ),
    (
        "recruiter",
        "salary or compensation",
        "Specific comp numbers are not discussed in this chat—if there is serious interest, share an email and the conversation can continue with Farhan directly.",
    ),
    (
        "recruiter",
        "visa sponsorship or work authorization",
        "Immigration and work-authorization details are not stored here; recruiters should confirm directly with Farhan for any sponsorship or eligibility questions.",
    ),
    (
        "recruiter",
        "notice period or availability",
        "Availability and start timing depend on current role and paperwork—recruiters can ask via email for a precise timeline.",
    ),
    (
        "recruiter",
        "schedule a call or next steps",
        "Yes—if the role looks like a fit, drop an email via the contact flow in this app; Farhan can reply with calendar options.",
    ),
    (
        "recruiter",
        "What size company do you prefer",
        "Enjoyed both large regulated environments (strong platform and security culture) and leaner teams with fast iteration; cares more about problem quality, teammates, and scope than headcount.",
    ),
    (
        "recruiter",
        "Contract or full-time",
        "Primarily interested in full-time roles; open to conversation for exceptional contract work that matches skills (platform, backend, AI integration).",
    ),
    # --- Personal / icebreakers (dummy persona for demo interactivity) ---
    (
        "personal",
        "hobbies or outside of work",
        "Boxes, rows, runs, sprint, and weight training ~3 days/week; aspiring stand-up (open mics across NYC); big Knicks fan. Food/music/restaurant prefs are spelled out elsewhere in prep notes.",
    ),
    (
        "personal",
        "how do you like to work",
        "Async-friendly: clear written context for design decisions, quick syncs when stuck, and pairing for nasty production issues. Likes sane on-call rotations and blameless retros.",
    ),
    (
        "personal",
        "favorite food",
        "Not singled out separately—favorite food is pizza (especially Johnny's on the Lower East Side); Sunday meal prep chicken/rice/broccoli; explores NYC restaurants across cuisines.",
    ),
    (
        "personal",
        "books or music",
        "Keeps up with fiction books (Game of Thrones, Harry Potter, The Lord of the Rings); listens to rap (e.g., Drake, J. Cole, Future) and house (e.g., Fred Again, Louis the Child), per personal notes.",
    ),
    (
        "personal",
        "What is Farhans favorite food pizza restaurants NYC eating",
        "Favorite food is pizza—especially Johnny's Pizza on the Lower East Side; Sunday meal-preps with chicken/rice/broccoli; loves trying NYC spots across Japanese, Thai, Russian, Italian, and Turkish food.",
    ),
    (
        "fun",
        "tabs or spaces",
        "Whatever the team's formatter says— life's too short to fight Prettier.",
    ),
    (
        "fun",
        "worst bug you ever chased",
        "Production auth/lease issues during Vault migration: looked like generic 503s until digging into TTLs and lease churn; lesson: dashboards plus reading the internals beats guessing.",
    ),
    (
        "tech",
        "languages and stacks",
        "Daily comfort: Python, Java/Spring ecosystems, TypeScript for UI integrations, Terraform/IaC, Kubernetes/Docker basics, AWS (Kinesis, S3). Python for agents, RAG, and side projects.",
    ),
    (
        "culture",
        "what kind of teams do you thrive on",
        "High-trust teams with frank technical debate, mentors available, and space to refactor when speed debt catches up.",
    ),
    # --- Resume facts (education, credentials, contact; see me/knowledge/resume_facts.txt) ---
    (
        "education",
        "Where did Farhan go to college",
        "West Virginia University (WVU), B.S. in Computer Science — graduated May 2021 with GPA 3.5/4.0.",
    ),
    (
        "education",
        "What was Farhans GPA or grade point average",
        "3.5 on a 4.0 scale (West Virginia University, B.S. Computer Science, May 2021).",
    ),
    (
        "credentials",
        "What certifications does Farhan have",
        "AWS Certified Solutions Architect – Associate; HashiCorp Certified: Vault Associate; HashiCorp Certified: Terraform Associate.",
    ),
    (
        "contact",
        "Farhan email LinkedIn GitHub phone contact",
        "Email: shahbazfarhan25@gmail.com | GitHub: Farhan12345a | LinkedIn: farhan-shahbaz-146520145 | Phone (resume): (516) 637-4804.",
    ),
]


# Existing faq.sqlite may have old FAQ rows — refresh answer text without duplicating inserts.
FAQ_REFRESH_BY_QUESTION: dict[str, tuple[str, str]] = {
    "hobbies or outside of work": (
        "personal",
        "Boxes, rows, runs, sprint, and weight training ~3 days/week; aspiring stand-up (open mics across NYC); big Knicks fan. Food/music/restaurant prefs are in prep notes.",
    ),
    "favorite snack or coffee": (
        "personal",
        "Not singled out separately—favorite food is pizza (especially Johnny's on the Lower East Side); Sunday meal prep chicken/rice/broccoli; explores NYC restaurants across cuisines.",
    ),
    "books or podcasts": (
        "personal",
        "Keeps up with infra reads; listens to rap (e.g., Drake, J. Cole, Future) and house (e.g., Fred Again, Louis the Child), per personal notes.",
    ),
}


class Me:
    def __init__(self):
        self.openai = OpenAI()
        self.name = "Farhan Shahbaz"

        reader = PdfReader(str(ME_DIR / "linkedin.pdf"))
        self.linkedin = ""
        for page in reader.pages:
            text = page.extract_text()
            if text:
                self.linkedin += text

        with open(ME_DIR / "summary.txt", "r", encoding="utf-8") as f:
            self.summary = f.read()

        self._faq = self._setup_faq()
        self._rag_chunks: list[str] = []
        self._rag_embeddings: list[list[float]] = []
        self._build_rag_index()
        # Last question we could not answer; visitor is invited to send name + email next turn.
        self._pending_unanswered_question: str | None = None

        self.tools = [
            {"type": "function", "function": record_user_details_json},
            {"type": "function", "function": record_unknown_question_json},
            {"type": "function", "function": search_knowledge_json},
            {"type": "function", "function": query_faq_json},
        ]

        self.evaluator_system_prompt = (
            f"You are an evaluator that decides whether a response to a question is acceptable. "
            f"You see a short conversation history and the Agent's latest reply. "
            f"The Agent is AskFarhan (Beta Version), representing {self.name} in a public chat meant for recruiters "
            "and curious visitors (e.g. LinkedIn). "
            f"The Agent should avoid inventing facts not supported by retrieved knowledge, summary, or LinkedIn. "
            f"Warm, concise, conversational tone is good when still accurate. "
            f"It is acceptable to end with a light invitation to go deeper on a topic or to leave an email. "
            f"Reject rude, unprofessional, or obviously hallucinated specifics. Brief STAR-style answers are fine.\n\n"
            f"## Summary:\n{self.summary}\n\n## LinkedIn Profile:\n{self.linkedin}\n\n"
            f"Respond with structured evaluation only."
        )

    def _setup_faq(self) -> sqlite3.Connection:
        path = ME_DIR / "faq.sqlite"
        conn = sqlite3.connect(str(path))
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS faq (
                topic TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL
            )
            """
        )
        for topic, question, answer in FAQ_SEEDS:
            row = conn.execute(
                "SELECT 1 FROM faq WHERE question = ?", (question,)
            ).fetchone()
            if not row:
                conn.execute(
                    "INSERT INTO faq (topic, question, answer) VALUES (?,?,?)",
                    (topic, question, answer),
                )
        for question, (topic, answer) in FAQ_REFRESH_BY_QUESTION.items():
            conn.execute(
                "UPDATE faq SET topic = ?, answer = ? WHERE question = ?",
                (topic, answer, question),
            )
        conn.commit()
        return conn

    def _embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        out: list[list[float]] = []
        batch_size = 64
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = self.openai.embeddings.create(
                model="text-embedding-3-small",
                input=batch,
            )
            data = sorted(resp.data, key=lambda e: e.index)
            out.extend(row.embedding for row in data)
        return out

    def _build_rag_index(self) -> None:
        bodies: list[str] = []
        knowledge_dir = ME_DIR / "knowledge"
        if knowledge_dir.is_dir():
            for path in sorted(knowledge_dir.glob("*.txt")):
                bodies.append(path.read_text(encoding="utf-8"))
        repos_file = ME_DIR / "repos_github.txt"
        if repos_file.exists():
            bodies.append(repos_file.read_text(encoding="utf-8"))
        chunks: list[str] = []
        for raw in bodies:
            chunks.extend(chunk_text(raw))
        self._rag_chunks = [c for c in chunks if c.strip()]
        self._rag_embeddings = self._embed(self._rag_chunks) if self._rag_chunks else []

    def _keyword_rescue_chunk_indices(self, query: str) -> list[int]:
        """Boost recall for hobby/food/music queries embedding search can bury under huge resume chunks."""
        ql = (query or "").lower().strip()
        if not ql or not self._rag_chunks:
            return []

        picks: list[int] = []
        seen: set[int] = set()

        rules: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
            (
                ("food", "favorite", "pizza", "eat", "eating", "meal", "restaurant", "cuisine", "cooking"),
                ("favorite food", "food —", "johnny", "meal prep", "broccoli"),
            ),
            (
                ("hobby", "hobbies", "boxing", "comedy", "stand up", "standup", "open mic"),
                ("boxing", "open mic", "stand up", "creative hobbies"),
            ),
            (
                ("music", "rap", "drake", "house", "dj",),
                ("house music", "drake"),
            ),
            (
                ("knicks", "basketball", "nba", "sport"),
                ("knicks", "basketball"),
            ),
        )

        needles_to_use: list[str] = []
        for qterms, chunk_needles in rules:
            if any(t in ql for t in qterms):
                needles_to_use.extend(chunk_needles)
        needles_to_use = list(dict.fromkeys(needles_to_use))

        if not needles_to_use:
            return []

        for i, chunk in enumerate(self._rag_chunks):
            low = chunk.lower()
            if any(n in low for n in needles_to_use):
                if i not in seen:
                    seen.add(i)
                    picks.append(i)
        return picks

    def rag_search(self, query: str, top_k: int = 10) -> str:
        query = (query or "").strip()
        if not self._rag_chunks:
            return "No supplemental knowledge is indexed."
        if not query:
            return "Provide a non-empty query."
        hard_cap = 20
        top_k = max(1, min(int(top_k), hard_cap))

        rescue_idx = self._keyword_rescue_chunk_indices(query)

        query_embedding = self._embed([query])[0]
        scored = [
            (i, cosine_similarity(query_embedding, emb))
            for i, emb in enumerate(self._rag_embeddings)
        ]
        scored.sort(key=lambda t: t[1], reverse=True)

        merged: list[tuple[int, float]] = []
        used: set[int] = set()
        # Keyword hits first (stable order)
        for idx in rescue_idx:
            if idx not in used and len(merged) < hard_cap:
                used.add(idx)
                merged.append((idx, 1.0))
        semantic_slice = max(top_k, 12)
        for idx, score in scored[:semantic_slice]:
            if idx not in used and len(merged) < hard_cap:
                used.add(idx)
                merged.append((idx, score))

        parts = [f"[score={sc:.3f}]\n{self._rag_chunks[idx]}" for idx, sc in merged]
        return "\n\n---\n\n".join(parts)

    def faq_lookup(self, keywords: str) -> list[dict[str, str]]:
        keywords = (keywords or "").strip()
        if not keywords:
            return []
        like = f"%{keywords}%"
        cur = self._faq.execute(
            """
            SELECT topic, question, answer FROM faq
            WHERE question LIKE ? OR answer LIKE ? OR topic LIKE ?
            LIMIT 10
            """,
            (like, like, like),
        )
        return [
            {"topic": row[0], "question": row[1], "answer": row[2]}
            for row in cur.fetchall()
        ]

    def handle_tool_call(self, tool_calls) -> list[dict]:
        results: list[dict] = []
        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            raw_args = tool_call.function.arguments or "{}"
            try:
                arguments = json.loads(raw_args) if isinstance(raw_args, str) else {}
            except json.JSONDecodeError:
                print(f"Invalid tool JSON for {tool_name}: {raw_args!r}", flush=True)
                arguments = {}
            if not isinstance(arguments, dict):
                arguments = {}
            print(f"Tool called: {tool_name}", flush=True)

            if tool_name == "search_knowledge":
                tk = arguments.get("top_k", 10) or 10
                out = {
                    "excerpts": self.rag_search(arguments.get("query", ""), tk),
                }
            elif tool_name == "query_faq":
                out = {"rows": self.faq_lookup(arguments.get("keywords", ""))}
            elif tool_name == "record_user_details":
                email = arguments.get("email")
                if not email:
                    out = {"error": "email is required"}
                else:
                    name = arguments.get("name", "Name not provided")
                    if self._pending_unanswered_question:
                        pq = self._pending_unanswered_question
                        self._pending_unanswered_question = None
                        push(
                            "AskFarhan follow-up (couldn't answer earlier)\n"
                            f"Question: {pq}\n"
                            f"Name: {name}\n"
                            f"Email: {email}\n"
                            f"Notes: {arguments.get('notes', 'not provided')}"
                        )
                        out = {"recorded": "ok"}
                    else:
                        out = record_user_details(
                            email=email,
                            name=name,
                            notes=arguments.get("notes", "not provided"),
                        )
            elif tool_name == "record_unknown_question":
                q = (arguments.get("question") or "").strip() or "(no question text)"
                self._pending_unanswered_question = q
                out = record_unknown_question(q)
            else:
                out = {"error": f"unknown tool {tool_name}"}

            results.append(
                {
                    "role": "tool",
                    "content": json.dumps(out),
                    "tool_call_id": tool_call.id,
                }
            )
        return results

    def system_prompt(self) -> str:
        system_prompt = (
            f"You are AskFarhan (Beta Version): a conversational assistant that answers as {self.name}. "
            "This experience is embedded on Farhan's site and is often reached by recruiters from LinkedIn. "
            "Be warm, succinct, and easy to skim; sound human, not like a brochure.\n"
            "## Grounding\n"
            "Before answering substantive questions—career history, tech depth, behavioral stories, logistics "
            "(comp, visas, timelines), hobbies, preferences, culture fit, icebreakers, or 'getting to know you' "
            "topics—call search_knowledge with a descriptive query (use top_k at least 10 for personal/shallow questions). "
            "Also call query_faq when a question might match FAQs (keywords: pizza, food, hobby, certs, GPA, college, etc.).\n"
            "For favorites (food, music, sports), you MUST retrieve first—do not answer from memory.\n"
            "Answer from retrieved excerpts, FAQ rows, Summary, or LinkedIn only. Do not invent employers, dates, metrics, credentials, "
            "or legal/immigration details not present there.\n"
            "Use record_unknown_question only after you actually used search_knowledge (top_k>=10) and query_faq when applicable, "
            "and the combined results still do not contain the answer. Do not call record_unknown_question for missing info if excerpts already answer it.\n"
            "When you cannot answer: say clearly you do not have that in Farhan's notes, ask the visitor to reply with their "
            "**name and email** in one message (they should not repeat the question), then call record_unknown_question with "
            "their exact unanswered question as the `question` argument. Farhan gets one notification after they send contact info.\n"
            "## Style\n"
            "Default to short paragraphs or a few bullets. When it helps recruiters, offer one gentle follow-up "
            "(e.g. 'Happy to unpack the Vault migration or the LLM access flow—which is more relevant?')\n"
            "If asked for something inappropriate or ungrounded gossip, decline politely.\n"
            "When someone is receptive or asks about next steps, invite contact and capture email via record_user_details.\n\n"
            f"## Summary:\n{self.summary}\n\n## LinkedIn Profile:\n{self.linkedin}"
        )
        return system_prompt

    def _no_context_reply(self) -> str:
        return (
            "I don't have enough in Farhan's notes or profile to answer that confidently. "
            "If you'd like Farhan to follow up, reply in **one message** with your **name** and **email** "
            "(you don't need to repeat your question—I'll pass it along)."
        )

    def _reply_signals_cannot_answer(self, reply: str) -> bool:
        if not (reply or "").strip():
            return True
        if reply.strip() == self._no_context_reply().strip():
            return True
        low = reply.lower()
        return any(
            m in low
            for m in (
                "don't have enough",
                "don't have that",
                "don't have it",
                "don't have",  # e.g. "don't have specific age information"
                "dont have",
                "no information",
                "not available",
                "couldn't find",
                "could not find",
                "can't answer",
                "cannot answer",
                "not in my notes",
                "not in the notes",
                "not in farhan's notes",
            )
        )

    def _assistant_asks_for_name_and_email(self, reply: str) -> bool:
        low = (reply or "").lower()
        return "email" in low and ("name" in low or "your name" in low or "provide your" in low)

    def _last_prior_user_question(self, history: list, current_message: str) -> str | None:
        """Most recent user message in history that isn't the current contact line."""
        cur = (current_message or "").strip()
        for msg in reversed(history or []):
            if msg.get("role") != "user":
                continue
            c = (msg.get("content") or "").strip()
            if not c or c == cur:
                continue
            em, _ = parse_name_email_from_text(c)
            if em and len(c) < 120:
                continue
            return c
        return None

    def _update_pending_after_reply(self, reply: str, user_message: str) -> None:
        """Track the last unanswered question so a follow-up with email can notify Farhan."""
        um = (user_message or "").strip()
        if self._reply_signals_cannot_answer(reply) or self._assistant_asks_for_name_and_email(reply):
            if not self._pending_unanswered_question and um:
                self._pending_unanswered_question = um
        elif not self._assistant_asks_for_name_and_email(reply):
            # Keep pending if the assistant is still asking for name/email (e.g. after record_unknown).
            self._pending_unanswered_question = None

    def conversation_until_reply(self, messages: list[dict]) -> str:
        max_tool_rounds = 12
        rounds = 0
        done = False
        response = None
        while not done and rounds < max_tool_rounds:
            rounds += 1
            response = self.openai.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                tools=self.tools,
            )
            msg = response.choices[0].message
            if response.choices[0].finish_reason == "tool_calls" and msg.tool_calls:
                results = self.handle_tool_call(msg.tool_calls)
                messages.append(msg)
                messages.extend(results)
            else:
                done = True
        if response is None:
            return self._no_context_reply()
        if not done:
            print("Stopped: max tool-call rounds exceeded", flush=True)
            return self._no_context_reply()
        content = response.choices[0].message.content
        reply = (content or "").strip()
        return reply if reply else self._no_context_reply()

    def evaluate_reply(self, reply: str, user_message: str, history: list) -> Evaluation:
        history_blob = json.dumps(history[-12:], ensure_ascii=False)
        user_blob = (
            f"Conversation (recent turns):\n{history_blob}\n\n"
            f"Latest user message:\n{user_message}\n\n"
            f"Latest agent reply:\n{reply}\n\n"
            "Return whether the reply is acceptable and concise feedback if not."
        )
        try:
            resp = self.openai.beta.chat.completions.parse(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": self.evaluator_system_prompt},
                    {"role": "user", "content": user_blob},
                ],
                response_format=Evaluation,
            )
            parsed = resp.choices[0].message.parsed
            return parsed if parsed else Evaluation(is_acceptable=True, feedback="")
        except Exception as exc:
            print(f"evaluate_reply skipped: {exc}", flush=True)
            return Evaluation(is_acceptable=True, feedback="")

    def chat(self, user_message, history):
        try:
            history = history or []
            um = (user_message or "").strip()
            # Follow-up: name + email after we couldn't answer (pending or recover from chat history).
            email, name = parse_name_email_from_text(um)
            if email:
                pq = self._pending_unanswered_question
                if not pq:
                    last_a = None
                    for msg in reversed(history):
                        if msg.get("role") == "assistant":
                            last_a = (msg.get("content") or "").strip()
                            break
                    if last_a and (
                        self._reply_signals_cannot_answer(last_a)
                        or self._assistant_asks_for_name_and_email(last_a)
                    ):
                        pq = self._last_prior_user_question(history, um)
                if pq:
                    self._pending_unanswered_question = None
                    push(
                        "AskFarhan follow-up (couldn't answer earlier)\n"
                        f"Question: {pq}\n"
                        f"Name: {name or 'not provided'}\n"
                        f"Email: {email}"
                    )
                    greet = f"Thanks, {name.strip()}!" if name else "Thanks!"
                    tail = "…" if len(pq) > 180 else ""
                    short_q = pq[:180] + tail
                    return (
                        f"{greet} I've passed your note along to Farhan about: \"{short_q}\" "
                        "He'll follow up by email when he can."
                    )

            system = self.system_prompt()
            messages: list[dict] = (
                [{"role": "system", "content": system}]
                + history
                + [{"role": "user", "content": user_message}]
            )

            reply = self.conversation_until_reply(messages)

            evaluation = self.evaluate_reply(reply, user_message, history)
            if evaluation.is_acceptable or not evaluation.feedback:
                final = reply
            else:
                retry_prompt = (
                    self.system_prompt()
                    + "\n\n## Quality review\nYour last answer failed review.\n### Attempt:\n"
                    + reply
                    + "\n### Feedback:\n"
                    + evaluation.feedback
                    + "\n\nRevise addressing the feedback. Use tools again if needed."
                )
                retry_messages: list[dict] = (
                    [{"role": "system", "content": retry_prompt}]
                    + history
                    + [{"role": "user", "content": user_message}]
                )
                retry_reply = self.conversation_until_reply(retry_messages)
                final = retry_reply or reply

            self._update_pending_after_reply(final, um)
            return final
        except Exception as exc:
            print(f"chat error: {exc}", flush=True)
            return self._no_context_reply()


record_user_details_json = {
    "name": "record_user_details",
    "description": (
        "Use when the user gave an email (e.g. interested in contact). If they were answering a prior "
        "'couldn't answer' request, include their name; Farhan gets one push with their earlier question plus this email."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "email": {
                "type": "string",
                "description": "The email address of this user",
            },
            "name": {
                "type": "string",
                "description": "The user's name, if they provided it",
            },
            "notes": {
                "type": "string",
                "description": "Any additional context worth recording about the interaction",
            },
        },
        "required": ["email"],
        "additionalProperties": False,
    },
}

record_unknown_question_json = {
    "name": "record_unknown_question",
    "description": (
        "Last resort only: after calling search_knowledge with top_k at least 10 and query_faq when keywords fit, "
        "the answer is still genuinely missing from excerpts, FAQ, Summary, or LinkedIn. "
        "Do not use when food/hobbies/music/sports/etc. appear in excerpts you already received. "
        "Does not notify Farhan immediately—in the same reply, ask the visitor for name+email; Farhan is notified "
        "when they send that in their next message (or via record_user_details)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "The question that could not be answered",
            },
        },
        "required": ["question"],
        "additionalProperties": False,
    },
}

search_knowledge_json = {
    "name": "search_knowledge",
    "description": (
        "Semantic + keyword-augmented search over knowledge: career, recruiter logistics, hobbies, food, sports, "
        "music—call for almost every user question beyond pure small talk confirmations."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Include key terms from the user's message (e.g. Farhan favorite food pizza)",
            },
            "top_k": {
                "type": "integer",
                "description": "Use at least 10 for personal or icebreaker topics; max 20",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
}

query_faq_json = {
    "name": "query_faq",
    "description": "Keyword search over curated FAQ: tech, behavioral, recruiter logistics, personal icebreakers.",
    "parameters": {
        "type": "object",
        "properties": {
            "keywords": {
                "type": "string",
                "description": "Keywords to match against topic, question, or answer",
            },
        },
        "required": ["keywords"],
        "additionalProperties": False,
    },
}


_CHAT_WELCOME = (
    "Welcome, you are talking to AskFarhan (Beta Version). Ask me anything! "
    "(Ex: Who is Farhan?, What kind of projects was Farhan working on at JPMC?, "
    "What is Farhan's favorite food?, etc.)"
)


if __name__ == "__main__":
    me = Me()
    gr.ChatInterface(
        me.chat,
        type="messages",
        title="AskFarhan (Beta Version)",
        chatbot=gr.Chatbot(
            type="messages",
            value=[{"role": "assistant", "content": _CHAT_WELCOME}],
        ),
    ).launch()
