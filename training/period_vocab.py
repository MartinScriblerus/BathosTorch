"""Period vocabulary evidence from croqaz/vintage-words (ECCO / EEBO freqs).

Club Sense retrieve stays Postgres MiniLM. This module only ranks *widen probes*:
does a modern neighbor appear in 18c print? ECCO is primary (Pope/Swift era);
EEBO is a secondary boost for earlier trajectory — not a separate live search.

Cache lives under ``data/period_vocab/`` (gitignored). Fetch once::

    python -m training.period_vocab
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = REPO_ROOT / "data" / "period_vocab"
HF_REPO = "croqaz/vintage-words"
ECCO_REL = "words-v2/words-ECCO.json"
EEBO_REL = "words-v2/words-EEBO.json"

# Default floor: a form must show up at least this often in ECCO to count as
# period-attested bait (filters OCR crumbs / one-offs).
DEFAULT_MIN_COUNT = 5

_ecco: dict[str, int] | None = None
_eebo: dict[str, int] | None = None
# Test harness: inject tiny dicts without touching disk / HF.
_ecco_override: dict[str, int] | None = None
_eebo_override: dict[str, int] | None = None


def _norm(word: str) -> str:
    return re.sub(r"[^a-z]", "", (word or "").lower())


def set_freq_dicts(
    ecco: dict[str, int] | None = None,
    eebo: dict[str, int] | None = None,
) -> None:
    """Unit-test override. Pass None to clear and reload from cache."""
    global _ecco, _eebo, _ecco_override, _eebo_override
    _ecco_override = dict(ecco) if ecco is not None else None
    _eebo_override = dict(eebo) if eebo is not None else None
    _ecco = None
    _eebo = None


def reset_cache() -> None:
    """Drop in-memory caches (and test overrides)."""
    global _ecco, _eebo, _ecco_override, _eebo_override
    _ecco = None
    _eebo = None
    _ecco_override = None
    _eebo_override = None


def _load_json(path: Path) -> dict[str, int]:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        return {}
    out: dict[str, int] = {}
    for k, v in raw.items():
        key = _norm(str(k))
        if not key:
            continue
        try:
            n = int(v)
        except (TypeError, ValueError):
            continue
        if n > 0:
            out[key] = n
    return out


def fetch_period_vocab(*, force: bool = False) -> Path:
    """Download ECCO (+ EEBO) word freqs into ``data/period_vocab/``.

    Requires network + ``huggingface_hub``. Safe to re-run; skips existing
    files unless ``force``.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise RuntimeError(
            "huggingface_hub is required to fetch vintage-words; "
            "pip install huggingface_hub"
        ) from e

    for rel in (ECCO_REL, EEBO_REL):
        dest = CACHE_DIR / rel
        if dest.is_file() and not force:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        path = hf_hub_download(
            HF_REPO,
            rel,
            repo_type="dataset",
            local_dir=str(CACHE_DIR),
        )
        print(f"period_vocab: cached {rel} → {path}")
    return CACHE_DIR


def ensure_cached(*, download: bool = False) -> bool:
    """True when ECCO freqs are available locally (optionally fetch)."""
    ecco_path = CACHE_DIR / ECCO_REL
    if ecco_path.is_file():
        return True
    if not download:
        return False
    try:
        fetch_period_vocab()
    except Exception as e:
        print(f"period_vocab: fetch failed ({e})")
        return False
    return ecco_path.is_file()


def _get_ecco() -> dict[str, int]:
    global _ecco
    if _ecco_override is not None:
        return _ecco_override
    if _ecco is None:
        _ecco = _load_json(CACHE_DIR / ECCO_REL)
    return _ecco


def _get_eebo() -> dict[str, int]:
    global _eebo
    if _eebo_override is not None:
        return _eebo_override
    if _eebo is None:
        _eebo = _load_json(CACHE_DIR / EEBO_REL)
    return _eebo


def ecco_freq(word: str) -> int:
    """ECCO token count for ``word`` (0 if unknown / cache missing)."""
    return int(_get_ecco().get(_norm(word), 0))


def eebo_freq(word: str) -> int:
    """EEBO token count for ``word`` (secondary attestation only)."""
    return int(_get_eebo().get(_norm(word), 0))


def attested(word: str, *, min_count: int = DEFAULT_MIN_COUNT) -> bool:
    """True when ECCO shows the form at least ``min_count`` times."""
    return ecco_freq(word) >= max(1, int(min_count))


def _neighbor_pairs(
    modern_neighbors: list[Any],
) -> list[tuple[str, float]]:
    """Normalize list[str] or list[{word, mini_sim}] / list[(word, sim)]."""
    pairs: list[tuple[str, float]] = []
    for item in modern_neighbors or []:
        if isinstance(item, str):
            w = item.strip()
            if w:
                pairs.append((w, 0.0))
            continue
        if isinstance(item, (tuple, list)) and len(item) >= 1:
            w = str(item[0]).strip()
            sim = float(item[1]) if len(item) > 1 else 0.0
            if w:
                pairs.append((w, sim))
            continue
        if isinstance(item, dict):
            w = str(item.get("word") or item.get("text") or "").strip()
            sim = float(item.get("mini_sim") or item.get("similarity") or 0.0)
            if w:
                pairs.append((w, sim))
    return pairs


def rank_period_candidates(
    modern_neighbors: list[Any],
    *,
    min_count: int = DEFAULT_MIN_COUNT,
    limit: int = 8,
    require_attested: bool = True,
) -> list[dict[str, Any]]:
    """Rank MiniLM neighbors by ECCO attestation, then EEBO boost, then sim.

    Returns ``[{word, ecco_n, eebo_n, mini_sim}, ...]``. When
    ``require_attested`` is True (default), unattested forms are dropped —
    they stay available via the separate ``semantic_neighbor`` widen path.
    """
    scored: list[dict[str, Any]] = []
    seen: set[str] = set()
    for word, sim in _neighbor_pairs(modern_neighbors):
        key = _norm(word)
        if not key or key in seen:
            continue
        seen.add(key)
        ecco_n = ecco_freq(word)
        eebo_n = eebo_freq(word)
        if require_attested and ecco_n < max(1, int(min_count)):
            continue
        scored.append(
            {
                "word": word.strip(),
                "ecco_n": ecco_n,
                "eebo_n": eebo_n,
                "mini_sim": round(float(sim), 4),
            }
        )
    scored.sort(
        key=lambda r: (
            1 if r["ecco_n"] >= max(1, int(min_count)) else 0,
            int(r["ecco_n"]),
            int(r["eebo_n"]),
            float(r["mini_sim"]),
        ),
        reverse=True,
    )
    return scored[: max(0, int(limit))]


def main() -> None:
    path = fetch_period_vocab()
    n_ecco = len(_load_json(path / ECCO_REL))
    n_eebo = len(_load_json(path / EEBO_REL))
    print(f"period_vocab ready under {path} (ECCO {n_ecco} forms, EEBO {n_eebo})")


if __name__ == "__main__":
    main()
