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
import ml

models.Base.metadata.create_all(bind=engine)  # no-op since tables already exist


@asynccontextmanager
async def lifespan(app: FastAPI):
    ml.load_model()   # warms the model into memory before serving any requests
    yield


app = FastAPI(lifespan=lifespan)

HF_TOKEN = os.environ.get("HF_TOKEN")

class PromptRequest(BaseModel):
    prompt: str

from fastapi.middleware.cors import CORSMiddleware

from sentence_transformers import SentenceTransformer
import torch

model = SentenceTransformer("all-MiniLM-L6-v2")  # loads once at startup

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
    allow_origins=["http://localhost:3000"],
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
    limit: int = 20
    include_vectors: bool = False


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
        limit=req.limit,
        include_vectors=req.include_vectors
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
    limit: int = 20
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
    
    Uses 155-dim phonetic vectors encoding:
    - Stress patterns (iambic, trochaic, etc.)
    - Vowel distribution (assonance)
    - Full phoneme sequences
    - Alliteration scores
    
    Example request:
    {
        "query": "To err is human, to forgive divine",
        "meter_filter": "iambic",
        "min_syllables": 8,
        "max_syllables": 12,
        "limit": 10
    }
    
    Returns lines that *sound similar* to the query, ranked by phonetic similarity.
    """
    import prosody_analyzer
    import torch
    import torch.nn.functional as F
    
    # Compute query prosody vector
    query_analysis = prosody_analyzer.analyze_prosody(req.query, include_phoneme_sequence=True)
    query_vector = torch.tensor(query_analysis['prosody_vector'], dtype=torch.float32)
    
    # Build SQL to get all rows with prosody vectors
    from sqlalchemy import text, union_all, select, literal_column
    from db import (
        PoemNodeRow, PlayNodeRow, ShortGeneralNodeRow, 
        ChapterProseNodeRow, engine
    )
    
    # Union across all tables with prosody vectors
    tables = [
        (PoemNodeRow, 'line'),
        (PlayNodeRow, 'line'),
        (ShortGeneralNodeRow, 'text'),
        (ChapterProseNodeRow, 'text'),
    ]
    
    all_results = []
    
    for table_class, text_field in tables:
        query_obj = db.query(
            table_class.id,
            table_class.source,
            table_class.category,
            getattr(table_class, text_field).label('text'),
            table_class.prosody_vector,
            table_class.meter,
            table_class.syllable_count,
            table_class.stress_notation
        ).filter(
            table_class.prosody_vector.isnot(None)
        )
        
        # Apply filters
        if req.sources:
            query_obj = query_obj.filter(table_class.source.in_(req.sources))
        if req.categories:
            query_obj = query_obj.filter(table_class.category.in_(req.categories))
        if req.meter_filter:
            query_obj = query_obj.filter(table_class.meter == req.meter_filter)
        if req.min_syllables:
            query_obj = query_obj.filter(table_class.syllable_count >= req.min_syllables)
        if req.max_syllables:
            query_obj = query_obj.filter(table_class.syllable_count <= req.max_syllables)
        
        all_results.extend(query_obj.all())
    
    # Compute phonetic similarity for each result
    scored_results = []
    for row in all_results:
        if row.prosody_vector and len(row.prosody_vector) > 0:
            row_vector = torch.tensor(row.prosody_vector, dtype=torch.float32)
            
            # Cosine similarity
            similarity = F.cosine_similarity(
                query_vector.unsqueeze(0),
                row_vector.unsqueeze(0)
            ).item()
            
            scored_results.append({
                'id': row.id,
                'source': row.source,
                'category': row.category,
                'text': row.text,
                'similarity': float(similarity),
                'meter': row.meter,
                'syllable_count': row.syllable_count,
                'stress_notation': row.stress_notation,
            })
    
    # Sort by similarity
    scored_results.sort(key=lambda x: x['similarity'], reverse=True)
    
    return {
        "query": req.query,
        "query_prosody": {
            "meter": query_analysis['meter'],
            "syllables": query_analysis['syllable_count'],
            "stress": query_analysis['stress_notation'],
        },
        "results": scored_results[:req.limit],
        "count": len(scored_results[:req.limit]),
        "total_candidates": len(scored_results)
    }