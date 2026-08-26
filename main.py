import datetime

import json

from fastapi import FastAPI, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
import models, schemas
from database import engine, get_db
from pydantic import BaseModel
from dotenv import load_dotenv
load_dotenv() # this must run first
import requests
import os
import time

from contextlib import asynccontextmanager

models.Base.metadata.create_all(bind=engine)  # no-op since tables already exist


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Do not warm MiniLM here — it holds ~1GB+ RSS. Sense search lazy-loads via ml.load_model().
    yield


app = FastAPI(lifespan=lifespan)

HF_TOKEN = os.environ.get("HF_TOKEN")

class PromptRequest(BaseModel):
    prompt: str

from fastapi.middleware.cors import CORSMiddleware

class UserOut(BaseModel):
    id: int
    name: str
    class Config:
        from_attributes = True

class PostsOut(BaseModel):
    id: int
    author_id: int
    text: str
    created_at: datetime.datetime

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/generate")
def generate(req: PromptRequest):
    print("what is req? ", req)
    print("TOKEN LOADED:", HF_TOKEN[:8] if HF_TOKEN else "MISSING TOKEN!")
    # placeholder call — swap in your actual HF endpoint
    response = requests.post(
        "https://router.huggingface.co/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {HF_TOKEN}",
            "Content-Type": "application/json",
        },
        json={
            "messages": [
                {"role": "user", "content": req.prompt}
            ],
            "model": "openai/gpt-oss-120b:fastest",
            "stream": False
        },
    )
    response.raise_for_status()
    return {"result": response.json()}

@app.get("/users", response_model=list[UserOut])
def get_users(db: Session = Depends(get_db)):
    users = db.query(models.User).all()
    return users

@app.get("/posts", response_model=list[PostsOut])
def get_posts(db: Session = Depends(get_db)):
    posts = db.query(models.Post).all()
    return posts

@app.post("/users", status_code=201, response_model=UserOut)
def create_user(payload: schemas.UserCreate, db: Session = Depends(get_db)):
    user = models.User(**payload.dict())
    db.add(user)
    db.commit()
    db.refresh(user)
    return user

@app.post("/posts", status_code=201, response_model=PostsOut)
def create_post(payload: schemas.PostCreate, db: Session = Depends(get_db)):
    import ml
    # optional but good practice: make sure the author actually exists
    author = db.query(models.User).filter(models.User.id == payload.author_id).first()
    if not author:
        raise HTTPException(status_code=404, detail="Author not found")
    post = models.Post(**payload.dict())
    db.add(post)
    db.commit()
    db.refresh(post)
    ml.invalidate(post.id)
    return post


@app.post("/posts/{post_id}/similar")
def find_similar(post_id: int, db: Session = Depends(get_db)):
    import ml
    start = time.perf_counter()
    posts = db.query(models.Post).all()

    embeddings = ml.get_all_cached(posts)

    elapsed = time.perf_counter() - start
    print(f"embedding step took {elapsed:.4f}s")

    target_idx = next((i for i, p in enumerate(posts) if p.id == post_id), None)

    if target_idx is None:
        raise HTTPException(status_code=404, detail="Post Not Found!")
    ranked_idx = ml.cosine_sim_ranked(embeddings[target_idx], embeddings)
    top_matches = [posts[i] for i in ranked_idx.tolist() if i != target_idx][:5]
    return [{"id": p.id, "text": p.text, "score": p.score} for p in top_matches]

@app.patch("/users/{user_id}")
def update_user(user_id: int, payload: schemas.UserUpdate, db: Session = Depends(get_db)):
    user = db.query(models.User).filter(models.User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    for field, value in payload.dict(exclude_unset=True).items():
        setattr(user, field, value)
    db.commit()
    db.refresh(user)
    print("CONSOLE LOG WHAT IS USER? ", user)
    return user

@app.patch("/posts/{post_id}")
def update_post(post_id: int, payload: schemas.PostUpdate, db: Session = Depends(get_db)):
    post = db.query(models.Post).filter(models.Post.id == post_id).first()
    if not post:
        raise HTTPException(status_code=404, detail="Post not found")
    for field, value in payload.dict(exclude_unset=True).items():
        setattr(post, field, value)
    db.commit()
    db.refresh(post)
    return post

@app.get("/health")
def health():
    return {"status": "ok"}


# ============================================================================
# Scriblerus Literature Search Endpoints
# ============================================================================

import scriblerus_search

class ScriblerusSearchRequest(BaseModel):
    query: str
    sources: list[str] | None = None
    categories: list[str] | None = None
    works: list[str] | None = None
    limit: int = 20
    include_vectors: bool = False
    relation: str = "similar"  # similar | opposite | orthogonal
    max_syllables: int | None = None


@app.post("/scriblerus/search")
def search_scriblerus(
    req: ScriblerusSearchRequest,
    db: Session = Depends(get_db)
):
    """
    Semantic search across all scraped 18th century literature.
    
    Example request:
    {
        "query": "satire on modern poetry",
        "sources": ["dunciad", "peri_bathous"],
        "limit": 10
    }
    
    Returns ranked results with similarity scores and metadata.
    """
    results = scriblerus_search.search_literature(
        db=db,
        query=req.query,
        sources=req.sources,
        categories=req.categories,
        works=req.works,
        limit=req.limit,
        include_vectors=req.include_vectors,
        relation=req.relation,
        max_syllables=req.max_syllables,
    )
    return {
        "query": req.query,
        "results": results,
        "count": len(results)
    }


@app.get("/scriblerus/sources")
def list_scriblerus_sources(db: Session = Depends(get_db)):
    """
    List all available sources (works) with row counts and categories.
    
    Useful for discovering what's in the corpus before searching.
    """
    sources = scriblerus_search.list_sources(db)
    return {
        "sources": sources,
        "total_sources": len(sources)
    }


@app.get("/scriblerus/{source}")
def get_scriblerus_source(
    source: str,
    category: str | None = None,
    limit: int = 100,
    db: Session = Depends(get_db)
):
    """
    Retrieve all entries from a specific source, optionally filtered by category.
    
    Examples:
    - GET /scriblerus/gulliver
    - GET /scriblerus/gulliver?category=part_1&limit=50
    """
    results = scriblerus_search.get_by_source_category(
        db=db,
        source=source,
        category=category,
        limit=limit
    )
    return {
        "source": source,
        "category": category,
        "results": results,
        "count": len(results)
    }


@app.post("/scriblerus/cache/clear")
def clear_scriblerus_cache():
    """
    Clear the embedding cache. Call this after re-running scrapers
    to ensure search uses fresh embeddings.
    """
    scriblerus_search.clear_cache()
    return {"status": "cache cleared"}


class SoundSearchRequest(BaseModel):
    query: str
    sources: list[str] | None = None
    categories: list[str] | None = None
    works: list[str] | None = None
    limit: int = 20
    relation: str = "similar"  # similar | opposite | orthogonal
    meter_filter: str | None = None  # 'iambic', 'trochaic', 'anapestic', 'dactylic'
    min_syllables: int | None = None
    max_syllables: int | None = None
    from_line: bool = False
    exclude_table: str | None = None
    exclude_id: int | None = None


@app.post("/scriblerus/search-by-sound")
def search_by_sound(
    req: SoundSearchRequest,
    db: Session = Depends(get_db)
):
    """
    Search for lines with similar phonetic/prosodic patterns.

    Ranks by a composite phonetic score (stress contour, phoneme inventory,
    onset/alliteration cascades, vowels, rhyme, syllable proximity) — not
    raw cosine on the stored 155-d prosody blob.
    """
    import scriblerus_sound
    return scriblerus_sound.run_sound_search(db, req)


class AskRequest(BaseModel):
    question: str
    thread_id: str | None = None
    sense_query: str | None = None
    sound_query: str | None = None
    sources: list[str] | None = None
    works: list[str] | None = None
    relation: str = "similar"
    min_syllables: int | None = None
    max_syllables: int | None = None
    limit: int = 12


@app.get("/scriblerus/ask/status")
def ask_status(db: Session = Depends(get_db)):
    """Postgres MiniLM coverage, research-graph health, optional Ollama."""
    coverage = scriblerus_search.embedding_coverage(db)
    import research_graph
    payload = {
        "postgres_vectors": coverage,
        **research_graph.status(),
    }
    try:
        import scriblerus_rag
        rag = scriblerus_rag.status()
        payload["chroma"] = rag.get("chroma")
        payload["ollama_detail"] = rag.get("ollama_detail")
    except Exception:
        pass
    payload["postgres_vectors"] = coverage
    return payload


@app.post("/scriblerus/ask/retrieve")
def ask_retrieve(req: AskRequest, db: Session = Depends(get_db)):
    """
    Agent 3 retrieve only — Postgres Sense (+ Sound if sound_query is set).
    No Ollama, no Chroma, no Wikimedia.
    """
    import research_graph
    sense_q = (req.sense_query or req.question or "").strip()
    sound_q = (req.sound_query or "").strip()
    if not sense_q and not sound_q:
        raise HTTPException(status_code=400, detail="question or sense_query or sound_query is required")
    sense_hits, sound_hits = research_graph.corpus_search({
        "sense_query": sense_q,
        "sound_query": sound_q,
        "sources": req.sources or [],
        "works": req.works or [],
        "relation": req.relation,
        "min_syllables": req.min_syllables,
        "max_syllables": req.max_syllables,
        "target_n": req.limit or 8,
    })
    results = list(sense_hits) + list(sound_hits)
    return {
        "query": sense_q or sound_q,
        "results": results,
        "sense_hits": sense_hits,
        "sound_hits": sound_hits,
        "count": len(results),
        "backend": "postgres-minilm+sound",
    }


class ContextRequest(BaseModel):
    question: str | None = None
    table: str | None = None
    id: int
    source: str | None = None
    category: str | None = None
    text: str | None = None
    match_text: str | None = None
    full_text: str | None = None


@app.post("/scriblerus/context")
def line_context(req: ContextRequest):
    """Circle out a couplet-window and return one situating note."""
    import research_graph
    hit = req.model_dump()
    payload = research_graph.situate_hit(hit, ask=req.question or "")
    if isinstance(payload, str):
        return {"context": payload}
    return payload


def _sse(obj: dict) -> str:
    return f"data: {json.dumps(obj, default=str)}\n\n"


@app.post("/scriblerus/ask")
def ask_corpus(req: AskRequest, request: Request):
    """
    Sense retrieve over Postgres MiniLM, then heuristic sign-off.
    Send Accept: text/event-stream to get preview phrases as the graph runs,
    then a type=done snapshot. Without that header, one JSON snapshot.
    """
    import research_graph
    if not (req.question or "").strip():
        raise HTTPException(status_code=400, detail="question is required")
    payload = req.model_dump()
    accept = (request.headers.get("accept") or "").lower()
    if "text/event-stream" in accept:
        def gen():
            for ev in research_graph.iter_research(req.thread_id, payload):
                yield _sse(ev)
        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    return research_graph.step_research(req.thread_id, payload)