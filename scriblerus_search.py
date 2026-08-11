"""
Search API for Scriblerus literature corpus.

Provides semantic search across all scraped 18th century texts with:
- Full-text search across all tables
- Semantic similarity via embeddings
- Category and source filtering
- Raw vector access for advanced analysis
"""

from sqlalchemy import text
from sqlalchemy.orm import Session
import torch
from sentence_transformers import SentenceTransformer
from typing import List, Optional, Dict, Any
import json

# Use the same model as posts for consistency
_model: SentenceTransformer | None = None
_embedding_cache: dict[str, torch.Tensor] = {}


def load_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def embed_text(text: str) -> torch.Tensor:
    """Generate embedding for a text string."""
    model = load_model()
    with torch.no_grad():
        return model.encode([text], convert_to_tensor=True)[0]


def get_cached_embedding(cache_key: str, text: str) -> torch.Tensor:
    """Get or compute embedding with caching."""
    if cache_key not in _embedding_cache:
        _embedding_cache[cache_key] = embed_text(text)
    return _embedding_cache[cache_key]


def clear_cache():
    """Clear embedding cache (useful after data changes)."""
    _embedding_cache.clear()


def extract_text_from_row(row_dict: Dict) -> str:
    """Extract searchable text from a database row."""
    # Try common text fields
    for field in ['line', 'text', 'data']:
        if field in row_dict and row_dict[field]:
            val = row_dict[field]
            if isinstance(val, str):
                return val
            elif isinstance(val, dict):
                # For JSONB fields, extract text content
                if 'text' in val:
                    return val['text'] if isinstance(val['text'], str) else str(val['text'])
                return json.dumps(val)
    return ""


def search_literature(
    db: Session,
    query: str,
    sources: Optional[List[str]] = None,
    categories: Optional[List[str]] = None,
    limit: int = 20,
    include_vectors: bool = False
) -> List[Dict[str, Any]]:
    """
    Semantic search across all Scriblerus literature tables.
    
    Args:
        db: Database session
        query: Search query text
        sources: Optional list of source names to filter (e.g., ['gulliver', 'dunciad'])
        categories: Optional list of categories to filter
        limit: Maximum number of results
        include_vectors: Whether to include raw embedding vectors in results
    
    Returns:
        List of search results with similarity scores, sorted by relevance
    """
    # Get query embedding
    query_embedding = embed_text(query)
    
    # Union query across all tables
    tables = [
        'poem_nodes',
        'poem_annotation_nodes',
        'play_nodes',
        'general_nodes',
        'short_general_nodes',
        'chapter_prose_nodes',
        'misc_rows'
    ]
    
    results = []
    
    for table in tables:
        # Build filter clauses
        filters = []
        if sources:
            source_list = "', '".join(sources)
            filters.append(f"source IN ('{source_list}')")
        if categories:
            cat_list = "', '".join(categories)
            filters.append(f"category IN ('{cat_list}')")
        
        where_clause = " AND ".join(filters) if filters else "1=1"
        
        # Fetch rows from this table
        query_sql = f"""
            SELECT *
            FROM {table}
            WHERE {where_clause}
            LIMIT 1000
        """
        
        rows = db.execute(text(query_sql)).fetchall()
        
        for row in rows:
            row_dict = dict(row._mapping)
            text_content = extract_text_from_row(row_dict)
            
            if not text_content:
                continue
            
            # Compute embedding and similarity
            cache_key = f"{table}:{row_dict['id']}"
            row_embedding = get_cached_embedding(cache_key, text_content)
            similarity = torch.nn.functional.cosine_similarity(
                query_embedding.unsqueeze(0),
                row_embedding.unsqueeze(0)
            ).item()
            
            result = {
                'table': table,
                'id': row_dict['id'],
                'source': row_dict['source'],
                'category': row_dict['category'],
                'text': text_content[:500],  # Truncate for display
                'full_text': text_content,
                'similarity': float(similarity),
                'metadata': {
                    k: v for k, v in row_dict.items()
                    if k not in ['id', 'source', 'category', 'text', 'line', 'data', 'inserted_at']
                }
            }
            
            if include_vectors:
                result['embedding'] = row_embedding.tolist()
            
            results.append(result)
    
    # Sort by similarity and return top results
    results.sort(key=lambda x: x['similarity'], reverse=True)
    return results[:limit]


def get_by_source_category(
    db: Session,
    source: str,
    category: Optional[str] = None,
    limit: int = 100
) -> List[Dict[str, Any]]:
    """
    Retrieve all entries from a specific source and optionally category.
    Useful for browsing or exporting specific works.
    """
    tables = [
        'poem_nodes',
        'poem_annotation_nodes',
        'play_nodes',
        'general_nodes',
        'short_general_nodes',
        'chapter_prose_nodes',
        'misc_rows'
    ]
    
    results = []
    
    for table in tables:
        cat_filter = f"AND category = '{category}'" if category else ""
        query_sql = f"""
            SELECT *
            FROM {table}
            WHERE source = '{source}' {cat_filter}
            ORDER BY id
            LIMIT {limit}
        """
        
        rows = db.execute(text(query_sql)).fetchall()
        
        for row in rows:
            row_dict = dict(row._mapping)
            results.append({
                'table': table,
                **row_dict
            })
    
    return results


def list_sources(db: Session) -> List[Dict[str, Any]]:
    """List all available sources with their row counts."""
    tables = [
        'poem_nodes',
        'poem_annotation_nodes',
        'play_nodes',
        'general_nodes',
        'short_general_nodes',
        'chapter_prose_nodes',
        'misc_rows'
    ]
    
    sources = {}
    
    for table in tables:
        query_sql = f"""
            SELECT source, category, COUNT(*) as count
            FROM {table}
            GROUP BY source, category
        """
        rows = db.execute(text(query_sql)).fetchall()
        
        for row in rows:
            source_name = row.source
            if source_name not in sources:
                sources[source_name] = {
                    'name': source_name,
                    'total_rows': 0,
                    'categories': {}
                }
            
            sources[source_name]['total_rows'] += row.count
            sources[source_name]['categories'][row.category] = row.count
    
    return list(sources.values())
