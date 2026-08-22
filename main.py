import datetime

from fastapi import FastAPI, Depends, HTTPException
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
    import literary_works
    import prosody_analyzer
    from sqlalchemy import text as sql_text

    query_analysis = prosody_analyzer.analyze_prosody(req.query, include_phoneme_sequence=False)
    # Default: keep candidates near the query's length. Meter stays in the scorer.
    q_syl = int(query_analysis.get('syllable_count') or 0)
    max_syllables = req.max_syllables if req.max_syllables is not None else (q_syl + 2 if q_syl else None)
    min_syllables = req.min_syllables if req.min_syllables is not None else (
        max(1, q_syl - 2) if q_syl >= 4 else None
    )
    candidate_pool = max(req.limit * 10, 200)
    # Hard cap scoring work — full-corpus phonetic re-analysis overheats 8GB machines.
    MAX_SCORE = 2500

    # Verse first; prose tables are larger and usually less useful for sound.
    tables = [
        ('poem_nodes', 'line'),
        ('play_nodes', 'line'),
        ('short_general_nodes', 'text'),
        ('chapter_prose_nodes', 'text'),
    ]

    scored_results = []
    seen_keys = set()
    BATCH = 512
    scored_count = 0

    def _score_candidate(text_content, row_map, table_name):
        phonetic = prosody_analyzer.windowed_phonetic_similarity(
            query_analysis,
            text_content,
            candidate_stress_notation=row_map.get('stress_notation') if hasattr(row_map, 'get') else row_map['stress_notation'],
            candidate_syllables=row_map.get('syllable_count') if hasattr(row_map, 'get') else row_map['syllable_count'],
            candidate_meter=row_map.get('meter') if hasattr(row_map, 'get') else row_map['meter'],
        )
        lexical = scriblerus_search.lexical_match_score(req.query, text_content)
        name_echo = prosody_analyzer.name_echo_score(req.query, text_content)
        score = scriblerus_search.blend_sound_score(phonetic, lexical, name_echo)
        return score, phonetic, lexical, name_echo

    named_query = scriblerus_search.query_has_distinctive_names(req.query)

    # Always include rows that literally contain the query's names (Ebn-Hai Paw-Waw, etc.)
    for hit in scriblerus_search.fetch_lexical_hits(
        db, req.query, req.sources, req.works, req.categories
    ):
        score, phonetic, lexical, name_echo = _score_candidate(hit['text'], hit, hit['table'])
        if lexical < 0.5 and name_echo < 0.55:
            continue
        key = (hit['table'], hit['id'])
        if key in seen_keys:
            continue
        seen_keys.add(key)
        scored_count += 1
        scored_results.append({
            'table': hit['table'],
            'id': hit['id'],
            'source': hit['source'],
            'category': hit['category'],
            'text': hit['text'],
            'similarity': score,
            'meter': hit.get('meter'),
            'syllable_count': hit.get('syllable_count'),
            'stress_notation': hit['stress_notation'],
            '_phonetic': phonetic,
            '_lexical': lexical,
            '_name_echo': name_echo,
        })

    for table_name, text_field in tables:
        if scored_count >= MAX_SCORE:
            break

        filters = [f"{text_field} IS NOT NULL"]
        params: dict = {}

        scope_clause, scope_params = literary_works.build_scope_filter(req.sources, req.works)
        if scope_clause:
            filters.append(scope_clause)
            params.update(scope_params)
        elif req.categories:
            filters.append("category = ANY(:categories)")
            params["categories"] = req.categories
        if req.meter_filter:
            filters.append("meter = :meter")
            params["meter"] = req.meter_filter
        if min_syllables:
            filters.append("(syllable_count IS NULL OR syllable_count >= :min_syl)")
            params["min_syl"] = min_syllables
        if max_syllables:
            filters.append("(syllable_count IS NULL OR syllable_count <= :max_syl)")
            params["max_syl"] = max_syllables

        where_clause = " AND ".join(filters)
        offset = 0

        while scored_count < MAX_SCORE:
            batch_params = {**params, "lim": BATCH, "off": offset}
            query_sql = f"""
                SELECT id, source, category, {text_field} AS text,
                       meter, syllable_count, stress_notation
                FROM {table_name}
                WHERE {where_clause}
                ORDER BY id
                LIMIT :lim OFFSET :off
            """
            rows = db.execute(sql_text(query_sql), batch_params).fetchall()
            if not rows:
                break

            for row in rows:
                if scored_count >= MAX_SCORE:
                    break
                row_map = row._mapping
                category = row_map['category'] or ""
                if scriblerus_search.is_excluded_sense_category(category):
                    continue

                text_content = scriblerus_search.clean_display_text(row_map['text'] or "")
                if not scriblerus_search.is_searchable_sound_text(text_content):
                    continue

                key = (table_name, row_map['id'])
                if key in seen_keys:
                    continue
                score, phonetic, lexical, name_echo = _score_candidate(text_content, row_map, table_name)
                if phonetic < 0.55 and lexical < 0.5 and name_echo < 0.55:
                    continue
                seen_keys.add(key)
                scored_count += 1
                scored_results.append({
                    'table': table_name,
                    'id': row_map['id'],
                    'source': row_map['source'],
                    'category': row_map['category'],
                    'text': text_content,
                    'similarity': score,
                    'meter': row_map['meter'],
                    'syllable_count': row_map['syllable_count'],
                    'stress_notation': row_map['stress_notation'],
                    '_phonetic': phonetic,
                    '_lexical': lexical,
                    '_name_echo': name_echo,
                })

            offset += len(rows)
            if len(rows) < BATCH:
                break

        if len(scored_results) > candidate_pool * 4:
            scored_results = scriblerus_search.rank_by_relation(
                scored_results, (req.relation or "similar").lower(), candidate_pool * 2
            )

    total_candidates = len(scored_results)
    relation = (req.relation or "similar").lower()
    has_name_hits = any((r.get("_lexical") or 0) >= 0.5 for r in scored_results)
    scored_results = [
        r for r in scored_results
        if scriblerus_search.sound_hit_is_relevant(
            r.get("_phonetic") or 0,
            r.get("_lexical") or 0,
            name_echo=r.get("_name_echo") or 0,
            named_query=named_query,
            has_name_hits=has_name_hits,
        )
    ]
    ranked = scriblerus_search.rank_by_relation(scored_results, relation, candidate_pool)
    # Keep name mentions and name-echoes; trim only generic phonetic tails.
    if ranked and relation == "similar":
        name_or_echo = [
            r for r in ranked
            if (r.get("_lexical") or 0) >= 0.5 or (r.get("_name_echo") or 0) >= 0.55
        ]
        others = [r for r in ranked if r not in name_or_echo]
        if others:
            best_other = others[0].get("similarity", 0) or 0
            floor = max(0.55, best_other - 0.12)
            others = [r for r in others if (r.get("similarity") or 0) >= floor]
        ranked = name_or_echo + others
        ranked.sort(key=lambda x: x.get("similarity", 0), reverse=True)
    for r in ranked:
        r.pop("_phonetic", None)
        r.pop("_lexical", None)
        r.pop("_name_echo", None)
    clustered = scriblerus_search.cluster_overlapping_results(
        scriblerus_search.dedupe_results(ranked)
    )
    final_results = scriblerus_search.enrich_results_with_sentence_context(
        db, clustered[:req.limit]
    )
    
    return {
        "query": req.query,
        "query_prosody": {
            "meter": query_analysis['meter'],
            "syllables": query_analysis['syllable_count'],
            "stress": query_analysis['stress_notation'],
        },
        "results": final_results,
        "count": len(final_results),
        "total_candidates": total_candidates
    }