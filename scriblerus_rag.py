"""LangGraph RAG over the existing Postgres MiniLM vectors.

Retrieve uses Sense search (FLOAT[] in Postgres). Ollama is only for
structured analysis + cited synthesis. Chroma is not required.
"""

from __future__ import annotations

import os
import uuid
from typing import Any, Optional, TypedDict

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

# LangSmith no-ops unless these are set; never required to run.
os.environ.setdefault("LANGCHAIN_TRACING_V2", os.environ.get("LANGCHAIN_TRACING_V2", "false"))
os.environ.setdefault("LANGCHAIN_PROJECT", os.environ.get("LANGCHAIN_PROJECT", "scriblerbot"))

OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_BASE = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")


class LiteraryDevice(BaseModel):
    name: str = Field(description="Device name, e.g. zeugma, mock-heroic, bathos")
    evidence: str = Field(description="Short phrase from a retrieved passage")


class ThemeExtraction(BaseModel):
    themes: list[str] = Field(default_factory=list, description="1–5 themes")
    motifs: list[str] = Field(default_factory=list, description="Recurring images or names")
    devices: list[LiteraryDevice] = Field(default_factory=list)
    question_focus: str = Field(default="", description="What the question is asking for")


class AskState(TypedDict):
    question: str
    history: str
    passages: list[dict[str, Any]]
    analysis: dict[str, Any]
    answer: str


_vectorstore = None
_graph = None
_checkpointer = None


def chroma_ready() -> bool:
    from pathlib import Path
    chroma_dir = Path(os.environ.get("CHROMA_DIR", "chroma_db"))
    return chroma_dir.exists() and any(chroma_dir.iterdir())


def ollama_ready() -> tuple[bool, str]:
    try:
        import httpx

        r = httpx.get(f"{OLLAMA_BASE}/api/tags", timeout=2.0)
        r.raise_for_status()
        names = [m.get("name", "") for m in r.json().get("models", [])]
        if any(OLLAMA_MODEL in n or n.startswith(OLLAMA_MODEL) for n in names):
            return True, OLLAMA_MODEL
        return False, f"Ollama is up but {OLLAMA_MODEL} is not pulled. Try: ollama pull {OLLAMA_MODEL}"
    except Exception:
        return False, "Ollama is not running. Install from https://ollama.com and run: ollama serve"


def retrieve_passages(question: str, limit: int = 8) -> list[dict[str, Any]]:
    """Same MiniLM + Postgres path as Sense search."""
    from database import SessionLocal
    import scriblerus_search

    db = SessionLocal()
    try:
        hits = scriblerus_search.search_literature(
            db,
            query=question,
            limit=limit,
        )
        passages = []
        for hit in hits:
            passages.append({
                "table": hit.get("table"),
                "id": hit.get("id"),
                "source": hit.get("source"),
                "category": hit.get("category"),
                "text": hit.get("match_text") or hit.get("text") or "",
                "similarity": hit.get("similarity") or 0.0,
            })
        return passages
    finally:
        db.close()


def get_vectorstore():
    """Optional Chroma store — unused by Ask retrieve."""
    global _vectorstore
    if _vectorstore is None:
        from ingest_chroma import CHROMA_DIR, COLLECTION, EMBED_MODEL
        from langchain_chroma import Chroma
        from langchain_huggingface import HuggingFaceEmbeddings

        if not chroma_ready():
            raise RuntimeError("Chroma index missing. Run: python ingest_chroma.py")
        _vectorstore = Chroma(
            persist_directory=str(CHROMA_DIR),
            embedding_function=HuggingFaceEmbeddings(model_name=EMBED_MODEL),
            collection_name=COLLECTION,
        )
    return _vectorstore


def _llm():
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE,
        temperature=0.2,
    )


def _format_passages(passages: list[dict[str, Any]]) -> str:
    blocks = []
    for i, p in enumerate(passages, 1):
        src = p.get("source") or "unknown"
        cat = p.get("category") or ""
        text = (p.get("text") or "").strip()
        blocks.append(f"[{i}] ({src} · {cat})\n{text}")
    return "\n\n".join(blocks) if blocks else "(no passages)"


def retrieve_node(state: AskState) -> dict:
    question = (state.get("question") or "").strip()
    passages = retrieve_passages(question, limit=8)
    return {"passages": passages}


def analyze_node(state: AskState) -> dict:
    llm = _llm()
    structured = llm.with_structured_output(ThemeExtraction)
    passages = _format_passages(state.get("passages") or [])
    prompt = (
        "You are a Scriblerus Club scholar (Pope, Swift, Arbuthnot, Gay).\n"
        "From the retrieved passages only, extract themes, motifs, and devices.\n"
        "If the passages do not support a claim, leave that list empty.\n\n"
        f"Question: {state['question']}\n\nPassages:\n{passages}"
    )
    try:
        extracted = structured.invoke(prompt)
        analysis = extracted.model_dump() if hasattr(extracted, "model_dump") else dict(extracted)
    except Exception:
        analysis = ThemeExtraction(
            question_focus=state["question"][:200],
        ).model_dump()
    return {"analysis": analysis}


def synthesize_node(state: AskState) -> dict:
    llm = _llm()
    passages = _format_passages(state.get("passages") or [])
    analysis = state.get("analysis") or {}
    history = state.get("history") or ""
    prompt = (
        "Answer the question using only the retrieved passages. "
        "Cite them as [1], [2], … matching the passage numbers. "
        "If the passages are insufficient, say so. "
        "Do not invent quotations.\n\n"
        f"Prior thread:\n{history or '(none)'}\n\n"
        f"Question: {state['question']}\n\n"
        f"Structured notes: {analysis}\n\n"
        f"Passages:\n{passages}"
    )
    msg = llm.invoke(prompt)
    answer = msg.content if hasattr(msg, "content") else str(msg)
    if isinstance(answer, list):
        answer = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in answer
        )
    return {"answer": str(answer).strip()}


def build_graph():
    global _graph, _checkpointer
    if _graph is not None:
        return _graph
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import END, StateGraph

    _checkpointer = MemorySaver()
    graph = StateGraph(AskState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("analyze", analyze_node)
    graph.add_node("synthesize", synthesize_node)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "analyze")
    graph.add_edge("analyze", "synthesize")
    graph.add_edge("synthesize", END)
    _graph = graph.compile(checkpointer=_checkpointer)
    print("** WHAT IS IT THIS GRAPH? ", graph)
    return _graph


_thread_history: dict[str, list[tuple[str, str]]] = {}


def _history_text(thread_id: str, limit: int = 4) -> str:
    turns = _thread_history.get(thread_id) or []
    if not turns:
        return ""
    return "\n".join(f"Q: {q}\nA: {a}" for q, a in turns[-limit:])


def ask(
    question: str,
    thread_id: Optional[str] = None,
) -> dict[str, Any]:
    ok, detail = ollama_ready()
    if not ok:
        raise RuntimeError(detail)

    thread_id = thread_id or str(uuid.uuid4())
    graph = build_graph()
    result = graph.invoke(
        {
            "question": question.strip(),
            "history": _history_text(thread_id),
            "passages": [],
            "analysis": {},
            "answer": "",
        },
        config={"configurable": {"thread_id": thread_id}},
    )
    answer = result.get("answer") or ""
    _thread_history.setdefault(thread_id, []).append((question.strip(), answer[:1500]))
    citations = []
    for i, p in enumerate(result.get("passages") or []):
        citations.append({
            "id": p.get("id") or i,
            "table": p.get("table"),
            "source": p.get("source"),
            "category": p.get("category"),
            "text": p.get("text") or "",
            "similarity": p.get("similarity") or 0.0,
        })
    return {
        "thread_id": thread_id,
        "answer": answer,
        "analysis": result.get("analysis") or {},
        "citations": citations,
    }


def status() -> dict[str, Any]:
    ollama_ok, ollama_detail = ollama_ready()
    coverage = {"ready": False, "embedded": 0, "rows": 0, "tables": []}
    try:
        from database import SessionLocal
        import scriblerus_search

        db = SessionLocal()
        try:
            coverage = scriblerus_search.embedding_coverage(db)
        finally:
            db.close()
    except Exception as e:
        coverage["error"] = str(e)
    print("** DO WE GET COVERAGE? ", coverage)
    return {
        "postgres_vectors": coverage,
        "chroma": chroma_ready(),
        "ollama": ollama_ok,
        "ollama_detail": ollama_detail,
        "model": OLLAMA_MODEL,
        "langsmith": os.environ.get("LANGCHAIN_TRACING_V2", "false").lower() == "true",
    }
