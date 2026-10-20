from sentence_transformers import SentenceTransformer
import torch

# Cap BLAS/torch threads — on 8GB Macs, default thread storms heat + thrash swap.
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

_model: SentenceTransformer | None = None
_embedding_cache: dict[int, torch.Tensor] = {}
_MAX_EMBEDDING_CACHE = 512

def load_model():
    global _model
    if _model is None:
        # CPU only. MPS copy on 8GB Apple Silicon has segfaulted the API
        # worker twice; uvicorn --reload then holds :8000 with no worker.
        _model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    return _model

def embed(texts: list[str]) -> torch.Tensor:
    model = load_model()
    with torch.no_grad():
        return model.encode(texts, convert_to_tensor=True, show_progress_bar=False)

def get_or_embed(post_id: int, text: str) -> torch.Tensor:
    if post_id not in _embedding_cache:
        if len(_embedding_cache) >= _MAX_EMBEDDING_CACHE:
            _embedding_cache.pop(next(iter(_embedding_cache)))
        _embedding_cache[post_id] = embed([text])[0].detach().cpu()
    return _embedding_cache[post_id]

def get_all_cached(posts: list) -> torch.Tensor:
    vecs = [get_or_embed(p.id, p.text) for p in posts]
    return torch.stack(vecs)

def invalidate(post_id: int):
    _embedding_cache.pop(post_id, None)

def cosine_sim_ranked(target_vec: torch.Tensor, all_vecs: torch.Tensor) -> torch.Tensor:
    sims = torch.nn.functional.cosine_similarity(target_vec.unsqueeze(0), all_vecs)
    return sims.argsort(descending=True)
