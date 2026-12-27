import datetime
import json
from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from fastapi import FastAPI, Depends, HTTPException, Request, UploadFile, File, Form
from typing import Literal, Optional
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
    # Pin the Sense encoder, the archive matrix, and the period caches before
    # the first Ask. A cold load on the request path is what stalls search.
    from database import SessionLocal
    import ml
    import scriblerus_search
    from training import dnb_aliases, period_vocab

    started = time.perf_counter()
    try:
        ml.load_model()
    except Exception as exc:
        print(f"[lifespan] Sense encoder warm failed: {exc}")
    if os.environ.get("SCRIBLER_WARM_SENSE_ROWS", "1") != "0":
        db = SessionLocal()
        try:
            scriblerus_search.warm_sense_cache(db)
        except Exception as exc:
            print(f"[lifespan] Sense row cache warm failed: {exc}")
        finally:
            db.close()
    try:
        period_vocab.ensure_cached(download=False)
        period_vocab._get_ecco()
        period_vocab._get_eebo()
    except Exception as exc:
        print(f"[lifespan] ECCO cache warm failed: {exc}")
    try:
        # Stem attestation used to build this set on the first Contrary Ask.
        import research_graph

        research_graph._hf_word_lexicon()
    except Exception as exc:
        print(f"[lifespan] word lexicon warm failed: {exc}")
    try:
        # First Contrary Ask otherwise pays the WordNet corpus load.
        research_graph._wn_ask_content_synonym_band("order")
    except Exception as exc:
        print(f"[lifespan] WordNet warm failed: {exc}")
    try:
        dnb_aliases.ensure_cached(download=False)
        dnb_aliases._load_index()
    except Exception as exc:
        print(f"[lifespan] DNB cache warm failed: {exc}")
    print(f"[lifespan] search caches ready in {int((time.perf_counter() - started) * 1000)} ms")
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
    target_vec = embeddings[target_idx]
    scores = ml.cosine_similarity(
        target_vec.unsqueeze(0), embeddings
    ).detach().cpu().tolist()
    top_matches: list[tuple[models.Post, float]] = []
    ranked_indices = ranked_idx.detach().cpu().tolist()
    for raw_index in ranked_indices:
        index = int(raw_index)
        if index == target_idx:
            continue
        top_matches.append((posts[index], float(scores[index])))
        if len(top_matches) >= 5:
            break
    return [
        {"id": post.id, "text": post.text, "score": score}
        for post, score in top_matches
    ]

@app.patch("/users/{user_id}")
def update_user(user_id: int, payload: schemas.UserUpdate, db: Session = Depends(get_db)):
    user = db.query(models.User).filter(models.User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    for field, value in payload.dict(exclude_unset=True).items():
        setattr(user, field, value)
    db.commit()
    db.refresh(user)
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
    """API liveness + research-sidecar Ollama (Motif poles / widen forks)."""
    try:
        from scriblerus_rag import ollama_ready

        ollama_ok, ollama_detail = ollama_ready()
    except Exception:
        ollama_ok, ollama_detail = False, "Ollama status unavailable"
    return {
        "status": "ok",
        "ollama": ollama_ok,
        "ollama_detail": ollama_detail,
        "research": (
            "MiniLM+Postgres Spine; Ollama invents Motif poles / period forks "
            "(not Matches)."
        ),
    }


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
    # Sense · same from a Sound line: drop the seed + don't lexical-lock a verse dump.
    exclude_table: str | None = None
    exclude_id: int | None = None
    name_lock: bool | None = None
    lexical_strict: bool | None = None
    drop_near_query: bool = False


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
    try:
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
            exclude_table=req.exclude_table,
            exclude_id=req.exclude_id,
            drop_near_query=req.drop_near_query,
            name_lock=req.name_lock if req.name_lock is not None else True,
            lexical_strict=req.lexical_strict,
        )
        return {
            "query": req.query,
            "results": results,
            "count": len(results)
        }
    except Exception as e:
        import traceback
        print(f"ERROR in search_scriblerus: {e}")
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))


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
    # Focus line inside a couplet hop. Query may carry the displayed verse cell.
    seed_line: str | None = None
    # Explicit verse window from a card drag. When non-empty, hop scoring uses
    # these exact lines instead of the silent seed / 5-line couplet clip.
    seed_lines: list[str] | None = None
    # Verse→verse stays the default Ridge path. Cross-genre hops set these.
    seed_is_verse: bool = True
    target_genre: Literal["verse", "prose"] = "verse"
    tape_floor: float = 0.25
    stress_tol: float = 0.25
    # Cold Sound Search defaults to thorough (score every eligible line).
    # Sense-card follow-ups send thorough=false to keep the 2,500 shortlist.
    # Explore-from-line ignores this and stays on the hop shortlist.
    thorough: bool | None = None
    exclude_table: str | None = None
    exclude_id: int | None = None
    exclude_source: str | None = None
    # Optional Mix-bar override; otherwise active training round weights are used.
    # Explore-from-line ignores auto Mix-bar weights unless this is set.
    sound_weights: dict[str, float] | None = None
    # Optional channel-level ranker override. When omitted, both Sound search
    # and Explore-from-line load active_round.json → sound_ranker, then fall
    # back to builtin Defaults if that pointer is absent.
    sound_ranker: dict | None = None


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
    limit: int | None = None
    # Tune popout. None keeps 0.40, −0.14, Motif foils 3, and no result cap.
    similar_min: float | None = None
    contrary_max: float | None = None
    # Contrary Motif-foil target (default `_CONTRARY_POLE_MIN` = 3).
    contrary_pole_min: int | None = None
    result_limit: int | None = None
    # Session-only Contrary steering. Not stored as gold.
    contrary_ignore: list[str] | None = None
    # Foils the reader kicked out for this Ask. Whole-phrase, hard filter.
    contrary_banned: list[str] | None = None
    # Browser tab id. Lets live Keep/Drop reach this run (see live_steering).
    hitl_window: str | None = None
    run_id: int | None = None
    # With contrary_poles: also propose replacements for the empty slots.
    contrary_fill: bool | None = None
    contrary_caps: dict[str, int] | None = None
    # Poles already on this rendering. Searched as-is; not a new invent.
    contrary_poles: list[str] | None = None
    # Reader-selected corpus anchor index (0..2) for Contrary re-invent.
    contrary_anchor_index: int | None = None


class MotifSuggestRequest(BaseModel):
    ask: str = ""
    glances: list[str] = []
    limit: int = 4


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


class SenseSmokeRequest(BaseModel):
    probes: list[str] | None = None
    self_n: int = 6
    skip_probes: bool = False


@app.post("/scriblerus/ask/smoke")
def ask_sense_smoke(req: SenseSmokeRequest, db: Session = Depends(get_db)):
    """
    Sense vector health: embedding coverage, live↔stored cosine,
    optional motif probes + long-Ask. Same as `python -m training.eval_sense`.
    """
    from training import eval_sense

    try:
        return eval_sense.run_sense_smoke(
            db,
            probes=req.probes,
            self_n=max(2, min(req.self_n or 6, 16)),
            skip_probes=bool(req.skip_probes),
        )
    except Exception as e:
        raise HTTPException(500, f"Sense smoke failed: {e}") from e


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


def _json_safe(value):
    """Replace NaN/Inf so SSE payloads stay JSON.parse-able in the browser.

    Python json.dumps(allow_nan=True) emits bare NaN tokens; that kills the
    Ask stream mid-partial and the desk shows “Search stream cut” with 0 Matches
    even when the graph finished with held lines.
    """
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):  # NaN / Inf
            return None
        return value
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _sse(obj: dict) -> str:
    return f"data: {json.dumps(_json_safe(obj), default=str, allow_nan=False)}\n\n"


class EchoLensRequest(BaseModel):
    seed_text: str
    ask: str = ""
    neighbors: list[dict] = []
    # similar · opposite (contrary) · orthogonal (non-echo) · irony
    axes: list[str] | None = None


class SoundSenseBridgeRequest(BaseModel):
    ask: str
    hits: list[dict] = []
    relation: str = "orthogonal"
    sound_min: float | None = None


@app.post("/scriblerus/echo-lens")
def echo_lens(req: EchoLensRequest):
    """
    After a Sound fan-out: score hops on similar / contrary / orthogonal bands
    (Sense-to-Ask cosine × Sound score). Non-echo = strong Sound without Sense re-entry.
    """
    from training import dual_space
    return dual_space.score_echo_fanout(
        seed_text=req.seed_text or "",
        ask=req.ask or "",
        neighbors=req.neighbors or [],
        axes=req.axes,
    )


@app.post("/scriblerus/sound-sense-bridges")
def sound_sense_bridges(req: SoundSenseBridgeRequest):
    """
    Among orthogonal/contrary Sense hits, keep those whose Sound still locks
    to the Ask motif — thing / not-thing in nearly the same cadence.
    """
    from training import dual_space

    return dual_space.score_sound_sense_bridges(
        ask=req.ask or "",
        hits=req.hits or [],
        relation=req.relation or "orthogonal",
        sound_min=req.sound_min if req.sound_min is not None else 0.42,
    )


class TrainTestRequest(BaseModel):
    query: str | None = None


class TrainWeightsRequest(BaseModel):
    rhyme: float = 40
    internal_rhyme: float = 25
    partial_phone: float = 20
    meter: float = 15


@app.post("/scriblerus/train/weights")
def train_set_weights(req: TrainWeightsRequest):
    """
    Update active_round Sound blend from Calibrate Sound sliders.
    Explore sound / Echo pick up the new mix on the next search.
    """
    from training import round as train_round
    import json as _json
    from pathlib import Path

    active = train_round.load_active_round()
    if not active:
        raise HTTPException(400, "No active round — run a training ingest first.")
    w = {
        "rhyme": int(req.rhyme),
        "internal_rhyme": int(req.internal_rhyme),
        "partial_phone": int(req.partial_phone),
        "meter": int(req.meter),
    }
    total = sum(w.values()) or 1
    w = {k: int(round(100 * v / total)) for k, v in w.items()}
    feel = (
        "Explore sound / Echo / Sound bridges use this blend "
        f"(rhyme {w['rhyme']}, internal {w['internal_rhyme']}, "
        f"partial {w['partial_phone']}, meter {w['meter']}). "
        "Updated from Calibrate Sound. Plain Sense Ask is still MiniLM."
    )
    active["sound_weights"] = w
    active["how_searches_feel"] = feel
    train_round.ACTIVE_PATH.write_text(_json.dumps(active, indent=2), encoding="utf-8")
    out_dir = active.get("out_dir")
    if out_dir:
        try:
            (Path(out_dir) / "sound_weights.json").write_text(
                _json.dumps(w, indent=2), encoding="utf-8"
            )
        except Exception:
            pass
    return {
        "ok": True,
        "sound_weights": w,
        "round_id": active.get("round_id"),
        "how_searches_feel": feel,
    }


@app.get("/scriblerus/train/status")
def train_status():
    """Active prosody calibration round (after Calibrate Sound ingest)."""
    from training import round as train_round

    active = train_round.load_active_round()
    if not active:
        return {"active": False, "message": "No round yet — upload corpus.jsonl in Calibrate Sound."}
    return {"active": True, **active}


@app.post("/scriblerus/train/ingest")
async def train_ingest(request: Request, file: UploadFile = File(...)):
    """
    Feed ScansionDesk JSONL into a training round.
    Runs annotate_prosody (when available) + pipeline build + Sound weight calibrate.
    Writes training/out/active_round.json — Explore sound / Echo / bridges use these weights.

    Send Accept: text/event-stream for live step events (save → annotate → pairs → calibrate → done).
    """
    from training import round as train_round

    name = file.filename or "corpus.jsonl"
    if not name.lower().endswith(".jsonl") and not name.lower().endswith(".json"):
        raise HTTPException(400, "Upload a .jsonl from Create Dataset (Download corpus.jsonl).")
    raw = await file.read()
    if not raw.strip():
        raise HTTPException(400, "Empty file.")
    accept = ""
    if request is not None:
        accept = (request.headers.get("accept") or "").lower()
    if "text/event-stream" in accept:
        def gen():
            try:
                for ev in train_round.iter_ingest_round(jsonl_bytes=raw, filename=name):
                    yield _sse(ev)
            except Exception as e:
                yield _sse({"type": "error", "preview": f"Training failed: {e}", "error": str(e)})
        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    try:
        return train_round.ingest_round(jsonl_bytes=raw, filename=name)
    except Exception as e:
        raise HTTPException(500, f"Ingest failed: {e}") from e


@app.post("/scriblerus/train/test")
def train_test(req: TrainTestRequest, db: Session = Depends(get_db)):
    """
    Smoke-test Sound retrieve with a line from the active round
    (same endpoint Explore sound uses). Optional query overrides the seed.
    """
    from training import round as train_round
    import scriblerus_sound

    prep = train_round.prepare_smoke_test(query_text=req.query)
    if not prep.get("ok"):
        raise HTTPException(400, prep.get("error") or "Test not ready.")

    sound_req = SoundSearchRequest(query=prep["seed"], limit=8)
    result = scriblerus_sound.run_sound_search(db, sound_req)
    hits = []
    if isinstance(result, dict):
        hits = result.get("results") or result.get("matches") or result.get("hits") or []
    preview = []
    for h in (hits or [])[:6]:
        if isinstance(h, dict):
            preview.append(
                {
                    "text": h.get("match_text") or h.get("text") or h.get("full_text"),
                    "score": h.get("similarity") or h.get("score"),
                    "work_title": h.get("work_title"),
                }
            )
    return {
        **prep,
        "hit_count": len(hits) if isinstance(hits, list) else 0,
        "hits": preview,
        "sound_weights_applied": result.get("sound_weights") if isinstance(result, dict) else None,
        "sound_weights_source": result.get("sound_weights_source") if isinstance(result, dict) else None,
        "script": "training.round.prepare_smoke_test → scriblerus_sound.run_sound_search (active_round weights)",
    }


@app.get("/scriblerus/train/rounds")
def train_rounds():
    """Persisted calibration rounds (newest first). Does not change the active slot."""
    from training import registry as train_registry

    return {"ok": True, "rounds": train_registry.list_rounds()}


@app.post("/scriblerus/train/activate")
def train_activate(req: dict):
    """Point Sound weights at an earlier ingested round."""
    from training import registry as train_registry

    rid = str((req or {}).get("round_id") or "").strip()
    if not rid:
        raise HTTPException(400, "round_id required")
    try:
        meta = train_registry.activate_round(rid)
    except ValueError as e:
        raise HTTPException(404, str(e)) from e
    return {"ok": True, "active": True, **meta}


@app.get("/scriblerus/train/compare")
def train_compare_rounds(a: str, b: str):
    """A/B two ingested rounds on shared seed lines (paired bootstrap)."""
    from training import registry as train_registry

    try:
        return {"ok": True, **train_registry.compare_rounds(a, b)}
    except ValueError as e:
        raise HTTPException(404, str(e)) from e


@app.post("/scriblerus/train/compare-exports")
async def train_compare_exports(
    file_a: UploadFile = File(...),
    file_b: UploadFile = File(...),
):
    """
    Compare two ScansionDesk JSONL exports (two experts or two passes).
    Writes nothing — agreement + inventories only.
    """
    from training import registry as train_registry

    raw_a, raw_b = await file_a.read(), await file_b.read()
    if not raw_a.strip() or not raw_b.strip():
        raise HTTPException(400, "Both files must be non-empty JSONL.")
    return train_registry.compare_exports(
        raw_a,
        raw_b,
        name_a=file_a.filename or "a.jsonl",
        name_b=file_b.filename or "b.jsonl",
    )


@app.post("/scriblerus/train/inspect")
async def train_inspect(file: UploadFile = File(...)):
    """
    Read a ScansionDesk JSONL and say what jobs it can support.
    Writes nothing — no active_round, no Research weight change.
    """
    from training import inspect as train_inspect

    name = file.filename or "corpus.jsonl"
    raw = await file.read()
    if not raw.strip():
        raise HTTPException(400, "Empty file.")
    recs, bad = train_inspect.parse_jsonl_bytes(raw)
    report = train_inspect.inspect_records(recs, bad_lines=bad)
    report["source_filename"] = name
    return report


@app.post("/scriblerus/train/rhyme-kinds")
async def train_rhyme_kinds(
    file: UploadFile = File(...),
    high_only: bool = False,
):
    """
    Write a new JSONL with dictionary rhyme types on plain end-rhyme marks.
    Does not overwrite the upload and does not change the active round.
    """
    from pathlib import Path

    from training.inspect import parse_jsonl_bytes
    from training.rhyme_kinds import apply_to_records, records_to_jsonl

    name = file.filename or "corpus.jsonl"
    raw = await file.read()
    if not raw.strip():
        raise HTTPException(400, "Empty file.")
    recs, _bad = parse_jsonl_bytes(raw)
    new_recs, summary = apply_to_records(recs, high_only=high_only)
    stem = Path(name).stem or "corpus"
    return {
        "ok": True,
        "persisted": False,
        "summary": summary,
        "filename": f"{stem}.rhyme-names.jsonl",
        "jsonl": records_to_jsonl(new_recs),
    }


@app.post("/scriblerus/train/dry-run")
async def train_dry_run(file: UploadFile = File(...)):
    """
    In-memory tests on an upload: inventory, syntax-vs-Sound, optional Sound@k.
    Does not write active_round or change live search.
    """
    from training import inspect as train_inspect

    name = file.filename or "corpus.jsonl"
    raw = await file.read()
    if not raw.strip():
        raise HTTPException(400, "Empty file.")
    try:
        return train_inspect.dry_run(raw, filename=name)
    except Exception as e:
        raise HTTPException(500, f"Dry-run failed: {e}") from e


@app.post("/scriblerus/sense/pad-eval")
async def sense_pad_eval(
    file: Optional[UploadFile] = File(None),
    use_baseline: bool = Form(False),
    skip_embed: bool = Form(False),
    test_ratio: float = Form(0.2),
    seed: int = Form(42),
):
    """
    Hermetic Sense@k on a Sense pad JSONL (measure only).

    Upload sense_pad.jsonl, or set use_baseline=true to score the repo team
    baseline. Does not write Research floors, MiniLM weights, or Save-mix.
    """
    from pathlib import Path

    from training.eval_sense_pad import (
        DEFAULT_PAD,
        load_sense_pad,
        load_sense_pad_text,
        run_hermetic_sense_k,
    )

    source = "upload"
    rows: list = []
    if use_baseline or file is None or not (file.filename or "").strip():
        public = (
            Path(__file__).resolve().parents[1]
            / "scribler-bot"
            / "public"
            / "sense_pad.jsonl"
        )
        path = DEFAULT_PAD if DEFAULT_PAD.is_file() else public
        if not path.is_file():
            raise HTTPException(
                400,
                "No team baseline pad found. Upload a sense_pad.jsonl from Create Data → Sense pad.",
            )
        rows = load_sense_pad(path)
        source = f"baseline:{path.name}"
    else:
        raw = await file.read()
        if not raw.strip():
            raise HTTPException(400, "Empty file.")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as e:
            raise HTTPException(400, f"File must be UTF-8 JSONL ({e})") from e
        rows = load_sense_pad_text(text)
        source = file.filename or "sense_pad.jsonl"

    if not rows:
        raise HTTPException(
            400,
            "No Similar/Contrary sense_gold rows in that file.",
        )

    try:
        report = run_hermetic_sense_k(
            rows,
            test_ratio=float(test_ratio),
            seed=int(seed),
            skip_embed=bool(skip_embed),
        )
    except Exception as e:
        raise HTTPException(500, f"Sense@k failed: {e}") from e

    report["source"] = source
    report["persisted"] = False
    report["changes_research"] = False
    report["judge"] = (
        "How to read this: the embedding model is shown each Ask and must rank "
        "your marked Similar passage near the top of the pad. Contrary is judged "
        "by whether marked-Similar passages score higher than marked-Contrary ones. "
        "Nothing here changes Research."
    )
    return report


class SoundSenseRun(BaseModel):
    test: str = "rhyme"


@app.post("/scriblerus/figures/sound-sense")
def figures_sound_sense(req: SoundSenseRun | None = None):
    """
    Verse-only sound and sense tests. Does not change Search.

    ``rhyme`` is the short comparison a reader can finish in one sitting.
    ``seed`` is the long mid-line battery. Neither scores the reserved fifth.
    """
    from database import SessionLocal
    from training.rhyme_pair_sense import iter_rhyme_tests, iter_seed_test
    from training.sound_sense_hypothesis import _RUN_LOCK

    which = (req.test if req else "rhyme").strip().lower()
    if which not in {"rhyme", "seed", "couplet", "bar"}:
        which = "rhyme"

    def gen():
        if not _RUN_LOCK.acquire(blocking=False):
            yield _sse({"type": "error", "error": "A run is already in progress."})
            yield _sse({"type": "done"})
            return
        db = SessionLocal()
        try:
            if which == "couplet":
                from training.couplet_pair_sense import iter_couplet_tests

                stream = iter_couplet_tests(db)
            elif which == "bar":
                from training.couplet_bar_sweep import iter_bar_sweep

                stream = iter_bar_sweep(db)
            elif which == "seed":
                stream = iter_seed_test(db)
            else:
                stream = iter_rhyme_tests(db)
            for ev in stream:
                yield _sse(ev)
        except Exception as exc:
            yield _sse({"type": "error", "error": str(exc)[:240]})
            yield _sse({"type": "done"})
        finally:
            db.close()
            _RUN_LOCK.release()

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/scriblerus/train/eval")
def train_eval():
    """
    Sound IR holdout + Sense×Sound cross-check for the active round.

    Sound@k: MRR, MAP, Recall@k, nDCG@k under defaults / Chicago prior / calibrated.
    Cross: Sense@k on Sound gold (separability); optional Sense-gold fusion lift
    when sense_pairs.jsonl has Ask↔line rows.
    """
    from training import round as train_round
    import json as _json
    from pathlib import Path

    active = train_round.load_active_round()
    if not active:
        return {"ok": False, "message": "No active round — run Calibrate Sound ingest first."}

    def _load(key: str, filename: str):
        report = active.get(key)
        if report:
            return report
        out_dir = active.get("out_dir")
        if out_dir:
            p = Path(out_dir) / filename
            if p.exists():
                return _json.loads(p.read_text(encoding="utf-8"))
        return None

    sound = _load("eval_sound", "eval_sound.json")
    cross = _load("eval_cross", "eval_cross.json")
    if not sound and not cross:
        return {
            "ok": False,
            "message": "No eval yet — re-run ingest (needs ≥1 Sound link in JSONL).",
            "round_id": active.get("round_id"),
        }
    return {
        "ok": True,
        "round_id": active.get("round_id"),
        "split": active.get("split"),
        "sound_weights": active.get("sound_weights"),
        "eval": sound,
        "cross": cross,
        "judge": (
            "Primary pool: same_poem (fair couplet). Also report corpus-wide. "
            "Headline: MRR + Recall@1/@3/@5; Recall@10 kept for false-positive audit. "
            "MRR and Recall@k both use the ranked list — MRR cares where the first "
            "gold sits; Recall@k cares how much gold is inside the window. "
            "Sense strata + Chicago expected/rare rhyme classes are diagnostic slices. "
            "Cross: Sense MRR on Sound gold should stay low if channels are separate."
        ),
    }


@app.post("/scriblerus/motifs/suggest")
def motifs_suggest(req: MotifSuggestRequest):
    """
    Optional Ollama HUD: motif chips from Not-followed glances.
    Never persists labels — research helper only.
    """
    import research_graph
    return research_graph.suggest_motifs_from_glances(
        ask=req.ask or "",
        glances=req.glances or [],
        limit=req.limit or 4,
    )


class SenseFeedbackRequest(BaseModel):
    """Dismiss (negative), keep as Sense gold (positive), or rank preference."""

    label: str = "negative"  # negative | positive | rank_too_high | rank_too_low
    ask: str | None = None
    table: str | None = None
    id: int | None = None
    source: str | None = None
    work_title: str | None = None
    text: str | None = None
    similarity: float | None = None
    channel: str | None = "sense"
    rank: int | None = None
    list_size: int | None = None
    neighbor_table: str | None = None
    neighbor_id: int | None = None
    neighbor_text: str | None = None
    neighbor_rank: int | None = None
    mode: str | None = "local"  # local | user | public — store tag for exploration
    corpus: str | None = "primary"  # primary | external
    author: str | None = None
    work: str | None = None
    relation: str | None = "similar"


@app.post("/scriblerus/feedback/sense")
def sense_feedback(req: SenseFeedbackRequest):
    """
    User feedback on a Sense match: dismiss, keep as gold, or rank prefs.
    Append-only JSONL — app layer now; DB/cache later. Does not retrain MiniLM.
    """
    from training import sense_feedback as fb

    if req.id is None and not (req.text or "").strip():
        raise HTTPException(400, "Need hit id or text to record feedback.")
    try:
        return fb.record_sense_feedback(req.model_dump())
    except Exception as e:
        raise HTTPException(500, f"Feedback failed: {e}") from e


class ContraryHitlEvent(BaseModel):
    """One human steering action on a Contrary foil. Contrary only."""

    action: str  # lock_in | kick_out | zero_held_fallback | propose | final_retrieve | annotate
    ask: str
    relation: str | None = "opposite"
    event_id: str | None = None  # client-chosen id so a retried post is not logged twice
    ref_event_id: str | None = None  # annotate: the event this reason belongs to
    thread_id: str | None = None
    window_id: str | None = None
    proposal_id: str | None = None
    slot_index: int | None = None
    foils_target: int | None = None
    held_count: int | None = None
    concept: str | None = None
    contrast_axis: str | None = None
    rationale: str | None = None
    cues: list[str] | None = None
    source: str | None = None
    via: str | None = None
    period_from: str | None = None
    banned_foils_snapshot: list[str] | None = None
    locked_foils_snapshot: list[str] | None = None
    reason: str | None = None
    reason_tags: list[str] | None = None
    pipeline: str | None = None
    decide_ms: int | None = None
    paths: list[dict] | None = None


@app.post("/scriblerus/feedback/contrary")
def contrary_hitl_event(req: ContraryHitlEvent):
    """Append one Lock In / Kick Out / annotate event to the Contrary HITL log."""
    from training import hitl_contrary as hitl

    try:
        return hitl.record_event(req.model_dump())
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except Exception as e:
        raise HTTPException(500, f"HITL log failed: {e}") from e


class ContrarySteer(BaseModel):
    """Full Keep/Drop snapshot for one window + Ask. Replaces the last one."""

    window_id: str
    ask: str
    banned: list[str] | None = None
    locked: list[str] | None = None
    run_id: int | None = None
    cancel: bool = False


@app.post("/scriblerus/steer/contrary")
def contrary_live_steer(req: ContrarySteer):
    """Live view for a search that is already running. Contrary only."""
    import live_steering

    snap = live_steering.set_steer(req.window_id, req.ask, req.banned, req.locked)
    if req.cancel and req.run_id:
        next_id = live_steering.cancel_run(req.window_id, req.run_id)
        return {**snap, "run_id": next_id}
    return snap


@app.get("/scriblerus/feedback/contrary")
def contrary_hitl_stats():
    """Counts of logged Contrary steering events. Not read by search."""
    from training import hitl_contrary as hitl

    return hitl.event_stats()


@app.post("/scriblerus/feedback/sense/export-pairs")
def sense_feedback_export_pairs(corpus: str | None = None):
    """Write training/out/sense_pairs.jsonl from Keep / Not a match feedback."""
    from training import sense_feedback as fb

    try:
        return fb.export_sense_pairs(corpus=corpus)
    except Exception as e:
        raise HTTPException(500, f"Export failed: {e}") from e


@app.get("/scriblerus/feedback/sense")
def sense_feedback_stats(
    view: str | None = None,
    ask: str | None = None,
    mode: str | None = None,
):
    """
    Sense feedback aggregates.
    view=chart → chart-ready series for Figures / tuning exploration.
    Default → compact counts.
    """
    from training import sense_feedback as fb

    if (view or "").strip().lower() == "chart":
        return fb.feedback_chart(ask=ask, mode=mode)
    return fb.feedback_stats()


@app.post("/scriblerus/ask")
def ask_corpus(req: AskRequest, request: Request):
    """
    Sense retrieve over Postgres MiniLM, then heuristic sign-off.
    Send Accept: text/event-stream for live progress (preview/motive/scope),
    partial citations as lines are approved, then a type=done snapshot.
    Without that header, one JSON snapshot.
    """
    import research_graph
    if not (req.question or "").strip():
        raise HTTPException(status_code=400, detail="question is required")
    payload = req.model_dump()
    accept = (request.headers.get("accept") or "").lower()
    route_started = time.perf_counter()
    relation = str(payload.get("relation") or "similar")
    if "text/event-stream" in accept:
        def gen():
            try:
                for ev in research_graph.iter_research(req.thread_id, payload):
                    yield _sse(ev)
            except Exception as exc:
                research_graph._search_trace(
                    "api.cut",
                    error=type(exc).__name__,
                    detail=exc,
                )
                yield _sse(
                    {
                        "type": "done",
                        "phase": "error",
                        "error": str(exc)[:100],
                        "preview": "Search stream cut",
                    }
                )
            finally:
                if relation.lower() == "similar":
                    print(
                        f"[timing] route=/scriblerus/ask relation=similar "
                        f"ms={int((time.perf_counter() - route_started) * 1000)}",
                        flush=True,
                    )
        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    try:
        snap = research_graph.step_research(req.thread_id, payload)
        if relation.lower() == "similar":
            print(
                f"[timing] route=/scriblerus/ask relation=similar "
                f"ms={int((time.perf_counter() - route_started) * 1000)}",
                flush=True,
            )
        return snap
    except Exception as e:
        import traceback
        print(f"ERROR in ask_corpus: {e}")
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))


class ProsodyReviewSubmit(BaseModel):
    seed_id: str
    judgments: list[dict]


@app.get("/api/prosody-review/next")
def prosody_review_next():
    """Next unreviewed seed in the 50-seed Scriblerian batch, then the rest.

    Skips non-verse structural lines (speaker headings / cast / argument
    headers) so Batch 1 stays 50 valid verse seeds.
    """
    from training.prosody_review_store import (
        confirmed_seed_ids,
        load_queue,
        next_review,
    )

    try:
        queue = load_queue()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return next_review(queue, confirmed_seed_ids())


@app.post("/api/prosody-review/submit")
def prosody_review_submit(req: ProsodyReviewSubmit):
    """Append one seed's judgments. Scores are copied from the queue."""
    from training.prosody_review_store import (
        append_judgments,
        confirmed_seed_ids,
        judgment_rows,
        load_queue,
        verse_only_seed,
    )

    try:
        queue = load_queue()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    seed_id = str(req.seed_id or "")
    if seed_id in confirmed_seed_ids():
        raise HTTPException(status_code=409, detail="seed already confirmed")
    seed = next(
        (row for row in queue.get("seeds") or [] if str(row.get("seed_id") or "") == seed_id),
        None,
    )
    if seed is None:
        raise HTTPException(status_code=404, detail="seed is not in the review queue")
    cleaned = verse_only_seed(seed)
    if cleaned is None:
        raise HTTPException(
            status_code=400,
            detail="seed is a non-verse structural line and cannot be graded",
        )
    try:
        rows = judgment_rows(cleaned, req.judgments)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    append_judgments(rows)
    done = confirmed_seed_ids()
    # Batch progress target stays the 50-seed verse calibration set.
    from training.prosody_review_store import calibration_batch_ids, verse_only_queue

    batch_n = len(calibration_batch_ids(verse_only_queue(queue).get("seeds") or []))
    return {"ok": True, "completed": len(done), "total": batch_n or len(queue.get("seeds") or [])}