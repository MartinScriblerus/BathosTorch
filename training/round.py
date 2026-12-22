"""
Training round: ScansionDesk JSONL → annotate → pairs → Sound weights.

Called from CLI or POST /scriblerus/train/ingest (Calibrate Sound UI upload).
Supports optional on_progress / iter_ingest_round for live SSE desks.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from training.pipeline import run_build

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "training" / "data"
OUT_DIR = ROOT / "training" / "out"
ACTIVE_PATH = OUT_DIR / "active_round.json"

ProgressFn = Callable[[dict[str, Any]], None]


def _slug(name: str) -> str:
    base = Path(name).stem or "corpus"
    clean = re.sub(r"[^a-zA-Z0-9_-]+", "-", base).strip("-").lower()
    return (clean or "corpus")[:64]


def _emit(on_progress: Optional[ProgressFn], **payload: Any) -> dict[str, Any]:
    ev = {"type": "step", **payload}
    if on_progress:
        try:
            on_progress(ev)
        except Exception:
            pass
    return ev


def _pct(v: Any) -> str:
    try:
        return f"{round(float(v) * 100)}%"
    except (TypeError, ValueError):
        return "—"


def annotate_jsonl(src: Path, dest: Path) -> dict[str, Any]:
    """
    Add computed_phonemes via annotate_prosody when CMU/g2p are available.
    On import failure, copy through unchanged so pair-build still runs.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        import annotate_prosody

        annotate_prosody.main(str(src), str(dest))
        return {"annotated": True, "path": str(dest), "note": "CMU/g2p phones added"}
    except Exception as e:
        dest.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        return {
            "annotated": False,
            "path": str(dest),
            "note": f"annotate skipped ({e!s}); pairs still built from hand links",
        }


def calibrate_sound_weights(sound_pairs: list[dict[str, Any]]) -> dict[str, int]:
    """
    Tiny local "fit": blend weights from positive pair feature counts.
    Not a neural fine-tune — enough that Explore sound / prefs reflect this round.
    """
    counts = {"rhyme": 0, "internal_rhyme": 0, "partial_phone": 0, "meter": 0}
    for p in sound_pairs:
        if p.get("pair_type") != "positive":
            continue
        feat = str(p.get("feature") or "")
        if feat in counts:
            counts[feat] += 1
    total = sum(counts.values()) or 1
    raw = {k: max(8, int(round(100 * v / total))) for k, v in counts.items()}
    s = sum(raw.values()) or 1
    return {k: int(round(100 * v / s)) for k, v in raw.items()}


def _enrich_pairs_with_poem_id(
    sound_pairs: list[dict[str, Any]], annotated_path: Path
) -> list[dict[str, Any]]:
    """Attach poem_id from annotated line records onto pair sides when missing."""
    lines: dict[str, dict[str, Any]] = {}
    for r in _read_jsonl(annotated_path):
        if r.get("record_type") != "line":
            continue
        lid = str(r.get("id") or "")
        if lid:
            lines[lid] = r
    out: list[dict[str, Any]] = []
    for p in sound_pairs:
        p = dict(p)
        for side in ("a", "b"):
            row = dict(p.get(side) or {})
            lid = str(row.get("id") or "")
            src = lines.get(lid) or {}
            if not row.get("poem_id") and src.get("poem_id"):
                row["poem_id"] = src.get("poem_id")
            if not row.get("text") and src.get("text"):
                row["text"] = src.get("text")
            if not row.get("meter") and src.get("meter"):
                row["meter"] = src.get("meter")
            if not row.get("kind"):
                row["kind"] = "verse"
            # Prefer fuller line text from annotate file
            if src.get("text"):
                row["text"] = src.get("text")
            if src.get("stress_notation"):
                row["stress_notation"] = src.get("stress_notation")
            if src.get("syllable_count") is not None:
                row["syllable_count"] = src.get("syllable_count")
            if src.get("feet"):
                row["feet"] = src.get("feet")
            p[side] = row
        if not p.get("poem_id"):
            p["poem_id"] = (
                (p.get("a") or {}).get("poem_id")
                or (p.get("b") or {}).get("poem_id")
                or "unknown"
            )
        out.append(p)
    return out


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            try:
                rows.append(json.loads(raw))
            except json.JSONDecodeError:
                continue
    return rows


def smoke_test_lines(annotated_path: Path, limit: int = 3) -> list[dict[str, Any]]:
    """Sample lines from this round for UI test / upcoming Search feel."""
    out: list[dict[str, Any]] = []
    for r in _read_jsonl(annotated_path):
        if r.get("record_type") != "line":
            continue
        text = str(r.get("text") or "").strip()
        if not text:
            continue
        out.append(
            {
                "id": r.get("id"),
                "text": text,
                "poem_id": r.get("poem_id"),
                "meter": r.get("meter"),
            }
        )
        if len(out) >= limit:
            break
    return out


def _count_raw_records(raw_path: Path) -> dict[str, int]:
    lines = links = other = 0
    for r in _read_jsonl(raw_path):
        rt = r.get("record_type")
        if rt == "line":
            lines += 1
        elif rt == "link":
            links += 1
        else:
            other += 1
    return {"lines": lines, "links": links, "other": other, "total": lines + links + other}


def ingest_round(
    *,
    jsonl_bytes: bytes,
    filename: str = "corpus.jsonl",
    round_id: str | None = None,
    on_progress: Optional[ProgressFn] = None,
) -> dict[str, Any]:
    """
    Full feed path used by Calibrate Sound UI:
      upload → training/data/<round>/raw.jsonl
            → annotated.jsonl
            → training/out/<round>/ (pairs + weights)
            → training/out/active_round.json
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    rid = round_id or f"{_slug(filename)}-{stamp}"
    data_dir = DATA_DIR / rid
    out_dir = OUT_DIR / rid
    data_dir.mkdir(parents=True, exist_ok=True)

    _emit(
        on_progress,
        step="save",
        phase="save",
        preview="Saving your JSONL upload…",
        detail=f"{filename} → {rid}",
        pct=5,
    )

    from training.desk_jsonl import heal_desk_jsonl_bytes

    healed_bytes, heal_stats = heal_desk_jsonl_bytes(jsonl_bytes)
    raw_path = data_dir / "raw.jsonl"
    raw_path.write_bytes(healed_bytes)
    counts = _count_raw_records(raw_path)
    heal_note = ""
    if heal_stats.get("links_lifted_0based") or heal_stats.get("ids_rewritten"):
        heal_note = (
            f" · healed {heal_stats.get('links_lifted_0based', 0)} 0-based link(s), "
            f"rewrote {heal_stats.get('ids_rewritten', 0)} id(s)"
        )
    _emit(
        on_progress,
        step="saved",
        phase="save",
        preview=(
            f"Saved {counts['total']} records "
            f"({counts['lines']} lines, {counts['links']} links){heal_note}"
        ),
        counts=counts,
        heal=heal_stats,
        pct=15,
    )

    annotated_path = data_dir / "annotated.jsonl"
    _emit(
        on_progress,
        step="annotate",
        phase="annotate",
        preview="Annotating phones (CMU / g2p)…",
        detail="This teaches Sound what each line sounds like.",
        pct=25,
    )
    ann = annotate_jsonl(raw_path, annotated_path)
    _emit(
        on_progress,
        step="annotated",
        phase="annotate",
        preview=("Phones annotated" if ann.get("annotated") else "Annotate skipped — using hand links"),
        detail=ann.get("note") or "",
        annotate=ann,
        pct=45,
    )

    _emit(
        on_progress,
        step="pairs",
        phase="pairs",
        preview="Building Sound pairs from your links…",
        detail="Positive / negative pairs become the recipe for Sound ranking.",
        pct=55,
    )
    summary = run_build(annotated_path, out_dir)
    sound_pairs = _enrich_pairs_with_poem_id(
        _read_jsonl(out_dir / "sound_pairs.jsonl"), annotated_path
    )
    # Rewrite enriched pairs for eval reproducibility
    from training.pipeline import write_jsonl

    write_jsonl(out_dir / "sound_pairs.jsonl", sound_pairs)
    pos = sum(1 for p in sound_pairs if p.get("pair_type") == "positive")
    _emit(
        on_progress,
        step="paired",
        phase="pairs",
        preview=f"Built {len(sound_pairs)} pairs ({pos} positive)",
        build=summary,
        positive_sound_pairs=pos,
        pct=70,
    )

    from training.chicago_rhyme import load_chicago_prior
    from training.eval_sound import positives_for_sound_mix, run_eval_from_sound_pairs

    chicago = load_chicago_prior(author="pope", limit=400)
    chicago_pairs = chicago.get("pairs") or []
    rhyme_prior = chicago.get("rhyme_prior") or {}

    positives = [p for p in sound_pairs if p.get("pair_type") == "positive"]
    mix_pairs, mix_poems, quiz_only = positives_for_sound_mix(positives)
    calibrate_src = mix_pairs or positives
    test_pos = [
        p for p in positives if (p.get("poem_id") or "") in set(quiz_only)
    ] or positives

    samples = smoke_test_lines(annotated_path)
    scansion_eval: dict[str, Any] = {}
    scansion_prior: dict[str, Any] | None = None
    try:
        from training.scansion import evaluate_scansion

        recs = _read_jsonl(annotated_path)
        scansion_eval = evaluate_scansion(recs)
        scansion_prior = scansion_eval.get("prior")
        if scansion_prior:
            (out_dir / "scansion_prior.json").write_text(
                json.dumps(scansion_prior, indent=2), encoding="utf-8"
            )
        (out_dir / "eval_scansion.json").write_text(
            json.dumps(scansion_eval, indent=2), encoding="utf-8"
        )
    except Exception as e:
        scansion_eval = {"available": False, "error": str(e)}

    _emit(
        on_progress,
        step="calibrate",
        phase="calibrate",
        preview="Fitting the Sound ranker…",
        detail=(
            f"Mix from {', '.join(mix_poems) or 'all poems'} · "
            f"{len(calibrate_src)} pairs · "
            f"rhyme classes {len(rhyme_prior.get('class_rarity') or {})}"
        ),
        pct=80,
    )
    weights = calibrate_sound_weights(calibrate_src)
    ranker = None
    try:
        from training.sound_ranker import display_weights, fit_sound_ranker

        ranker = fit_sound_ranker(calibrate_src, scansion_prior=scansion_prior)
        if ranker:
            weights = display_weights(ranker)
            (out_dir / "sound_ranker.json").write_text(
                json.dumps(ranker, indent=2), encoding="utf-8"
            )
    except Exception:
        ranker = None
    (out_dir / "sound_weights.json").write_text(
        json.dumps(weights, indent=2), encoding="utf-8"
    )
    _emit(
        on_progress,
        step="calibrated",
        phase="calibrate",
        preview=(
            (
                "Sound ranker fitted — "
                if ranker
                else "Count mix (too few pairs to fit) — "
            )
            + f"rhyme {weights.get('rhyme')} · "
            f"internal {weights.get('internal_rhyme')} · "
            f"partial {weights.get('partial_phone')} · meter {weights.get('meter')}"
        ),
        sound_weights=weights,
        pct=88,
    )

    _emit(
        on_progress,
        step="eval",
        phase="calibrate",
        preview="Quizzing each poem…",
        pct=92,
    )
    eval_report: dict[str, Any] = {}
    cross_report: dict[str, Any] = {}
    try:
        eval_report = run_eval_from_sound_pairs(
            sound_pairs,
            calibrated_weights=weights,
            test_ratio=0.2,
            seed=42,
            chicago_prior_pairs=chicago_pairs,
            rhyme_prior=rhyme_prior if rhyme_prior.get("ok") else None,
            sound_ranker=ranker,
            corpus_lines=_read_jsonl(annotated_path),
            scansion_prior=scansion_prior,
            leave_one_out=True,
        )
        (out_dir / "eval_sound.json").write_text(
            json.dumps(eval_report, indent=2), encoding="utf-8"
        )
        rows = eval_report.get("by_poem") or []
        primary = (eval_report.get("split") or {}).get("primary_poem") or ""
        primary_row = next((r for r in rows if r.get("poem_id") == primary), rows[0] if rows else {})
        chime_pct = primary_row.get("chime_beats_nonrhyme")
        hidden = int(primary_row.get("n_hidden_partner_ids") or 0)
        _emit(
            on_progress,
            step="evaluated",
            phase="calibrate",
            preview=(
                f"Quiz done — {primary.replace('_', ' ') or 'mix poem'}: "
                + (
                    f"chime beat a mute line {_pct(chime_pct)}"
                    if chime_pct is not None
                    else "no mute-line comparison"
                )
                + (f" · {hidden} marked partners off-page" if hidden else "")
            ),
            eval_headline=eval_report.get("headline"),
            pct=94,
        )
    except Exception as e:
        eval_report = {"ok": False, "error": str(e)}
        _emit(
            on_progress,
            step="eval_failed",
            phase="calibrate",
            preview=f"Quiz skipped ({e})",
            pct=94,
        )

    sense_path = out_dir / "sense_pairs.jsonl"
    sense_pairs = _read_jsonl(sense_path) if sense_path.exists() else []
    sense_pairs = [
        p
        for p in sense_pairs
        if (p.get("motif") or p.get("ask") or p.get("line_text"))
    ]
    if not sense_pairs:
        cross_report = {
            "ok": True,
            "skipped": True,
            "reason": "no sense pairs in this round",
        }
        _emit(
            on_progress,
            step="cross_skipped",
            phase="calibrate",
            preview="No Sense pairs — skipping that check.",
            pct=98,
        )
    else:
        _emit(
            on_progress,
            step="cross",
            phase="calibrate",
            preview="Checking whether Sense ranking finds the Sound partners…",
            pct=96,
        )
        try:
            from training.eval_cross import run_cross_eval

            cross_report = run_cross_eval(
                sound_pairs,
                calibrated_weights=weights,
                sense_pairs=sense_pairs,
                test_sound_pairs=test_pos or None,
            )
            (out_dir / "eval_cross.json").write_text(
                json.dumps(cross_report, indent=2), encoding="utf-8"
            )
            h = cross_report.get("headline") or {}
            _emit(
                on_progress,
                step="crossed",
                phase="calibrate",
                preview=(
                    "Sense check done — "
                    f"{'channels look separate' if h.get('channels_look_separate') else 'Sense and Sound overlap more than usual'}"
                ),
                cross_headline=h,
                pct=98,
            )
        except Exception as e:
            cross_report = {"ok": False, "error": str(e)}
            _emit(
                on_progress,
                step="cross_failed",
                phase="calibrate",
                preview=f"Sense check skipped ({e})",
                pct=98,
            )

    # scansion_eval / scansion_prior already fit before the ranker.

    active: dict[str, Any] = {
        "round_id": rid,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_filename": filename,
        "raw_path": str(raw_path),
        "annotated_path": str(annotated_path),
        "out_dir": str(out_dir),
        "annotate": ann,
        "build": summary,
        "sound_weights": weights,
        "sound_ranker": ranker,
        "rhyme_prior": rhyme_prior if rhyme_prior.get("ok") else None,
        "split": {
            "policy": (eval_report.get("split") or {}).get("policy") or "per_poem",
            "n_train": len(calibrate_src),
            "mix_from": mix_poems,
            "quiz_only": quiz_only,
            "primary_poem": (eval_report.get("split") or {}).get("primary_poem"),
            "chicago_prior": len(chicago_pairs),
            "chicago_note": chicago.get("note"),
            "rhyme_classes": len(rhyme_prior.get("class_rarity") or {}),
        },
        "eval_sound": eval_report,
        "eval_cross": cross_report,
        "eval_scansion": scansion_eval,
        "scansion_prior": scansion_prior,
        "how_searches_feel": (
            "This round's mix is "
            f"rhyme {weights.get('rhyme')}, internal {weights.get('internal_rhyme')}, "
            f"partial {weights.get('partial_phone')}, meter {weights.get('meter')}. "
            "Counted from a Sound ranker fit to marked partners "
            "(end-rhyme poems / Pope and his circle). "
            "Line scansion starts from the marked meter, then keeps a word-level "
            "variation only where the desk marked that foot. Shared inversions "
            "can then score in Research Sound. "
            "Sense Ask is still MiniLM. "
            "The quiz scores each poem separately."
        ),
        "test_seed_lines": samples,
        "positive_sound_pairs": pos,
        "input_counts": counts,
    }
    ACTIVE_PATH.write_text(json.dumps(active, indent=2), encoding="utf-8")
    (out_dir / "round_meta.json").write_text(json.dumps(active, indent=2), encoding="utf-8")
    try:
        from training.scansion import _active_scansion_prior

        _active_scansion_prior.cache_clear()
    except Exception:
        pass
    _emit(
        on_progress,
        step="done",
        phase="done",
        preview="Sound ranker active in Research Sound — Sense Ask is still MiniLM",
        pct=100,
        round_id=rid,
        sound_weights=weights,
        positive_sound_pairs=pos,
        eval_headline=eval_report.get("headline") if isinstance(eval_report, dict) else None,
    )
    return active


def iter_ingest_round(
    *,
    jsonl_bytes: bytes,
    filename: str = "corpus.jsonl",
    round_id: str | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield step events live, then a final type=done snapshot (for SSE)."""
    import queue
    import threading

    q: queue.Queue[dict[str, Any] | None] = queue.Queue()

    def on_progress(ev: dict[str, Any]) -> None:
        q.put(ev)

    def worker() -> None:
        try:
            active = ingest_round(
                jsonl_bytes=jsonl_bytes,
                filename=filename,
                round_id=round_id,
                on_progress=on_progress,
            )
            q.put({"type": "done", **active})
        except Exception as e:
            q.put({"type": "error", "preview": f"Training failed: {e}", "error": str(e)})
        finally:
            q.put(None)

    threading.Thread(target=worker, daemon=True).start()
    while True:
        item = q.get()
        if item is None:
            break
        yield item


def load_active_round() -> dict[str, Any] | None:
    if not ACTIVE_PATH.exists():
        return None
    try:
        return json.loads(ACTIVE_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


_ACTIVE_ROUND_CACHE: dict[str, tuple[tuple[int, int], dict[str, Any] | None]] = {}


def load_active_round_cached() -> dict[str, Any] | None:
    """Shared parse of active_round.json, re-read when its mtime or size changes.

    Read-only: every caller gets the same dict. Use ``load_active_round`` to edit.
    """
    path = ACTIVE_PATH
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    stamp = (st.st_mtime_ns, st.st_size)
    key = str(path)
    hit = _ACTIVE_ROUND_CACHE.get(key)
    if hit is not None and hit[0] == stamp:
        return hit[1]
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except json.JSONDecodeError:
        parsed = None
    _ACTIVE_ROUND_CACHE[key] = (stamp, parsed)
    return parsed


def prepare_smoke_test(*, query_text: str | None = None) -> dict[str, Any]:
    """
    Resolve seed line + weights for a Sound smoke test.
    The FastAPI layer runs scriblerus_sound.run_sound_search with DB.
    """
    active = load_active_round()
    if not active:
        return {"ok": False, "error": "No active round — upload a corpus.jsonl first."}

    seed = (query_text or "").strip()
    if not seed:
        samples = active.get("test_seed_lines") or []
        if not samples:
            return {"ok": False, "error": "Active round has no line samples to test."}
        seed = str(samples[0].get("text") or "")

    return {
        "ok": True,
        "round_id": active.get("round_id"),
        "seed": seed,
        "sound_weights": active.get("sound_weights"),
        "feel": active.get("how_searches_feel"),
        "positive_sound_pairs": active.get("positive_sound_pairs"),
        "endpoint": "POST /scriblerus/search-by-sound (same path Explore sound uses)",
    }
