import json
import os
from pathlib import Path

# Disable tqdm's default progress bar behavior to avoid broken pipe errors in non-interactive contexts
os.environ["TQDM_DISABLE"] = "1"

from sentence_transformers import SentenceTransformer
import torch

# The one place the embedder is named. Stored vectors must come from the same model.
# To go back to MiniLM: `python reembed.py rollback`, then run with
# SCRIBLER_EMBED_MODEL=all-MiniLM-L6-v2 (or change this default).
LEGACY_MODEL = "all-MiniLM-L6-v2"
DEFAULT_MODEL = "thenlper/gte-small"
MODEL_NAME = os.environ.get("SCRIBLER_EMBED_MODEL", DEFAULT_MODEL)

# Weights downloaded for this project live in ./.hf_cache (not the user-wide cache).
_REPO_ROOT = Path(__file__).resolve().parents[1]
_LOCAL_HUB = _REPO_ROOT / ".hf_cache" / "hub"


def _cache_folder(name: str) -> str | None:
    org, _, short = name.rpartition("/")
    folder = _LOCAL_HUB / f"models--{org or 'sentence-transformers'}--{short}"
    return str(_LOCAL_HUB) if folder.exists() else None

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
        import time

        started = time.perf_counter()
        # CPU only. MPS copy on 8GB Apple Silicon has segfaulted the API
        # worker twice; uvicorn --reload then holds :8000 with no worker.
        # .float(): some checkpoints (gte-small) are stored in float16, which is slow and
        # numerically different on CPU.
        # Prefer the project .hf_cache and never phone HuggingFace when the
        # snapshot is already on disk — proxy 403 / hub retries made Similar
        # Motif inject sit for minutes before scoring a single batch.
        cache = _cache_folder(MODEL_NAME)
        local_only = bool(cache) or os.environ.get("HF_HUB_OFFLINE", "").strip() in {
            "1",
            "true",
            "yes",
        }
        if local_only:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        kwargs: dict = {"device": "cpu", "cache_folder": cache}
        if local_only:
            kwargs["local_files_only"] = True
        _model = SentenceTransformer(MODEL_NAME, **kwargs).float()
        print(
            f"[timing] load_model ms={int((time.perf_counter() - started) * 1000)}",
            flush=True,
        )
    return _model

CALIBRATION_FILE = _REPO_ROOT / "embed_calibration.json"
NEXT_CALIBRATION_FILE = _REPO_ROOT / "embed_calibration.next.json"
_calibration: dict | None = None
_calibration_loaded = False


def calibration() -> dict | None:
    """How this model's cosines are mapped onto the scale the app's cutoffs were written for.

    Two kinds, written by reembed.py:
      score  - cos' = scale * cos + shift, applied where cosines are taken (cosine_similarity).
               Vectors are stored raw. The straight-line map keeps every ranking.
      vector - (older) centre and append one dimension; vectors carry the shift.
    None for MiniLM, whose cosines are what the cutoffs were written against.
    """
    global _calibration, _calibration_loaded
    if not _calibration_loaded:
        _calibration_loaded = True
        try:
            data = json.loads(CALIBRATION_FILE.read_text(encoding="utf-8"))
            if data.get("model") == MODEL_NAME:
                if data.get("kind") == "score":
                    _calibration = {
                        "kind": "score",
                        "scale": float(data["scale"]),
                        "shift": float(data["shift"]),
                    }
                else:
                    _calibration = {
                        "kind": "vector",
                        "mean": torch.tensor(data["mean"], dtype=torch.float32),
                        "offset": float(data["offset"]),
                    }
        except (OSError, ValueError, KeyError):
            _calibration = None
        if _calibration is None and MODEL_NAME != LEGACY_MODEL:
            print(
                f"[ml] WARNING: {MODEL_NAME} has no embed_calibration.json; "
                "cosine cutoffs written for MiniLM will not mean the same thing."
            )
    return _calibration


def calibrate(vecs: torch.Tensor, cal: dict | None = None) -> torch.Tensor:
    """Vector-kind calibration: cos'(x, y) = (1 - t) * cos(centred x, centred y) + t.

    Centre on the archive mean, make unit length, scale by sqrt(1 - t) and append
    sqrt(t) as one extra dimension (385 dims for a 384-dim model).
    """
    cal = cal or calibration()
    if cal is None or cal.get("kind") != "vector":
        return vecs
    x = vecs.to(torch.float32) - cal["mean"]
    x = torch.nn.functional.normalize(x, dim=-1)
    t = cal["offset"]
    extra = torch.full((x.shape[0], 1), t ** 0.5, dtype=x.dtype)
    return torch.cat([x * (1.0 - t) ** 0.5, extra], dim=-1)


def score_map(x):
    """Map raw cosines (tensor or float) onto the cutoffs' scale. Identity unless score-kind."""
    cal = calibration()
    if cal is None or cal.get("kind") != "score":
        return x
    return x * cal["scale"] + cal["shift"]


def cosine_similarity(a: torch.Tensor, b: torch.Tensor, dim: int = 1) -> torch.Tensor:
    """F.cosine_similarity, then the score map. Use this wherever a cutoff is applied."""
    return score_map(torch.nn.functional.cosine_similarity(a, b, dim=dim))


def cosine_matrix(q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Rows of q against rows of p, [N, K], on the cutoffs' scale."""
    q = torch.nn.functional.normalize(q, dim=1)
    p = torch.nn.functional.normalize(p, dim=1)
    return score_map(q @ p.T)


def embed(texts: list[str]) -> torch.Tensor:
    model = load_model()
    with torch.no_grad():
        raw = model.encode(texts, convert_to_tensor=True, show_progress_bar=False)
        cal = calibration()
        if cal is not None and cal.get("kind") == "vector":
            return calibrate(raw.detach().cpu(), cal)
        return raw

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
