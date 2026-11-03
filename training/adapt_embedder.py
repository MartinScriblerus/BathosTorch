"""
Adapt a small embedding model to 18th-century prose and verse. No labels used.

Source text: ECCO-TCP (Vintage-LLM/ECCO on Hugging Face): 3,101 hand-keyed
eighteenth-century books, CC0, about 108 million words.

Method: unsupervised SimCSE. Each passage is encoded twice with dropout on and
the model is pushed to match each passage to itself against the rest of the
batch. Passages are not paired with their neighbours, so the model is never told
that adjacent lines belong together. That matters for the couplet test: pairing
neighbouring lines would make couplet partners similar by construction.

Held out of the training text, because they are the exam:
  - every text by the Scriblerus Club authors and Addison and Steele, and every
    Homer or Pope-titled text (the pad and the six desk poems come from them);
  - any passage sharing an 8-word run with a Sense pad passage or Ask.
Not excluded, because the archive is not in this repo: other works the couplet
archive may hold. The reserved families were never read here.

  python -m training.adapt_embedder build  --n 60000
  python -m training.adapt_embedder train  --base BAAI/bge-small-en-v1.5 --steps 1500
  python -m training.compare_embedders --models training/out/adapted/<name>

Status: tried once (300 steps, lr 2e-5, batch 16) on gte-small. The loss collapsed to 0.0001
and the Sense pad MRR fell from 0.451 to 0.103, so that recipe damages the model. Do not
use its output. ml.py is not changed.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional, Sequence

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO / ".hf_cache"
PASSAGES = CACHE / "ecco_passages.jsonl"
DATASET = "Vintage-LLM/ECCO"
SHARDS = ("data/part-0000.parquet", "data/part-0001.parquet", "data/part-0002.parquet")

EXCLUDED_AUTHORS = (
    "pope",
    "swift",
    "gay, john",
    "addison",
    "steele",
    "arbuthnot",
    "parnell",
    "homer",
)
EXCLUDED_TITLES = (
    "dunciad",
    "essay on man",
    "essay on criticism",
    "rape of the lock",
    "iliad",
    "odyssey",
    "gulliver",
    "peri bathous",
    "shepherd's week",
    "tale of a tub",
)
NGRAM = 8
MIN_WORDS, MAX_WORDS = 20, 80


def excluded(author: str, title: str) -> bool:
    a, t = (author or "").lower(), (title or "").lower()
    return any(k in a for k in EXCLUDED_AUTHORS) or any(k in t for k in EXCLUDED_TITLES)


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


def ngrams(words: Sequence[str], n: int = NGRAM) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def pad_ngrams(pad_path: Path) -> set[tuple[str, ...]]:
    """Every 8-word run in a pad passage or Ask."""
    out: set[tuple[str, ...]] = set()
    for line in pad_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for key in ("line_text", "ask"):
            out |= ngrams(_words(str(row.get(key) or "")))
    return out


def passages_from_text(text: str) -> Iterator[str]:
    """Paragraph-sized passages, 20-80 words, from one ECCO markdown text."""
    body = text
    if body.startswith("---"):
        end = body.find("\n---", 3)
        body = body[end + 4 :] if end != -1 else body
    for block in re.split(r"\n\s*\n", body):
        block = block.strip()
        if not block or block.startswith("#") or "[" in block or "<" in block:
            continue
        flat = re.sub(r"\s+", " ", block)
        sentences = re.split(r"(?<=[.;:!?]) ", flat)
        chunk: list[str] = []
        count = 0
        for sent in sentences:
            n = len(sent.split())
            if chunk and count + n > MAX_WORDS:
                if count >= MIN_WORDS:
                    yield " ".join(chunk)
                chunk, count = [], 0
            chunk.append(sent)
            count += n
        if count >= MIN_WORDS and count <= MAX_WORDS + 20:
            yield " ".join(chunk)


def clean_enough(passage: str) -> bool:
    letters = sum(c.isalpha() for c in passage)
    return letters / max(1, len(passage)) > 0.75


def build(n: int, pad: Path, seed: int = 20261020) -> dict[str, Any]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    banned = pad_ngrams(pad)
    rng = random.Random(seed)
    # Reservoir sample so memory stays small however many passages exist.
    keep: list[dict[str, Any]] = []
    seen = 0
    skipped_texts = 0
    skipped_overlap = 0
    n_texts = 0
    for shard in SHARDS:
        path = hf_hub_download(DATASET, shard, repo_type="dataset", cache_dir=str(CACHE))
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            table = pf.read_row_group(rg, columns=["title", "author", "year", "text"])
            for row in table.to_pylist():
                if excluded(row["author"] or "", row["title"] or ""):
                    skipped_texts += 1
                    continue
                n_texts += 1
                for p in passages_from_text(row["text"] or ""):
                    if not clean_enough(p):
                        continue
                    if banned & ngrams(_words(p)):
                        skipped_overlap += 1
                        continue
                    seen += 1
                    item = {"text": p, "year": row["year"], "title": (row["title"] or "")[:80]}
                    if len(keep) < n:
                        keep.append(item)
                    else:
                        j = rng.randrange(seen)
                        if j < n:
                            keep[j] = item
    rng.shuffle(keep)
    PASSAGES.parent.mkdir(parents=True, exist_ok=True)
    with PASSAGES.open("w", encoding="utf-8") as f:
        for item in keep:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    return {
        "texts_used": n_texts,
        "texts_excluded_by_author_or_title": skipped_texts,
        "passages_available": seen,
        "passages_dropped_for_pad_overlap": skipped_overlap,
        "passages_written": len(keep),
        "path": str(PASSAGES),
    }


def train(
    base: str,
    *,
    steps: int,
    batch: int,
    lr: float,
    max_len: int,
    out: Path,
    seed: int = 7,
    log_every: int = 5,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from sentence_transformers import SentenceTransformer

    torch.manual_seed(seed)
    # Without this the CPU backward pass ran about five times slower on this Mac.
    torch.set_flush_denormal(True)
    texts = [json.loads(l)["text"] for l in PASSAGES.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(texts) < batch:
        raise SystemExit("Run `build` first: not enough passages.")
    # gte-small's checkpoint is float16. In half precision the first AdamW step turns
    # every weight into NaN (its eps underflows) and the CPU math runs ~15x slower.
    model = SentenceTransformer(base, device="cpu").float()
    model.max_seq_length = max_len
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, 1.0 - s / steps)
    )
    model.train()
    rng = random.Random(seed)
    order = list(range(len(texts)))
    rng.shuffle(order)
    losses: list[float] = []
    skipped = 0
    for step in range(steps):
        idx = [order[(step * batch + i) % len(order)] for i in range(batch)]
        feats = model.tokenize([texts[i] for i in idx])
        a = model(dict(feats))["sentence_embedding"]
        b = model(dict(feats))["sentence_embedding"]  # second pass, different dropout
        sim = F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T * 20.0
        loss = F.cross_entropy(sim, torch.arange(batch))
        if not torch.isfinite(loss):
            # Do not backpropagate a bad batch: one NaN update ruins every weight for good.
            skipped += 1
            print(f"step {step + 1}: loss {float(loss.detach())}, batch skipped", flush=True)
            opt.zero_grad()
            sched.step()
            continue
        opt.zero_grad()
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gnorm):
            skipped += 1
            print(f"step {step + 1}: gradient norm {float(gnorm)}, update skipped", flush=True)
            opt.zero_grad()
            sched.step()
            continue
        opt.step()
        sched.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 100 == 0 and step + 1 < steps:
            # A checkpoint, so an interrupted run is not lost. Last one wins.
            if all(bool(torch.isfinite(p).all()) for p in model.parameters()):
                model.eval()
                model.save(str(out))
                model.train()
                print(f"checkpoint saved at step {step + 1}", flush=True)
            else:
                raise SystemExit(f"weights are not finite at step {step + 1}; nothing saved")
        if (step + 1) % log_every == 0:
            recent = losses[-log_every:]
            mean = sum(recent) / len(recent) if recent else float("nan")
            print(f"step {step + 1}/{steps} loss {mean:.4f} skipped {skipped}", flush=True)
    if not all(bool(torch.isfinite(p).all()) for p in model.parameters()):
        raise SystemExit("weights are not finite; nothing saved")
    model.eval()
    out.mkdir(parents=True, exist_ok=True)
    model.save(str(out))
    info = {"base": base, "steps": steps, "batch": batch, "lr": lr, "passages": len(texts), "skipped_steps": skipped, "final_loss": round(sum(losses[-log_every:]) / max(1, len(losses[-log_every:])), 4)}
    (out / "adapt_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--n", type=int, default=60000)
    b.add_argument("--pad", default=str(REPO / "sense_pad.jsonl"))
    t = sub.add_parser("train")
    t.add_argument("--base", default="sentence-transformers/all-MiniLM-L6-v2")
    t.add_argument("--steps", type=int, default=1500)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=2e-5)
    t.add_argument("--max-len", type=int, default=96)
    t.add_argument("--out", default="")
    args = ap.parse_args(argv)
    if args.cmd == "build":
        print(json.dumps(build(args.n, Path(args.pad)), indent=2))
    else:
        name = args.base.split("/")[-1] + "-ecco"
        out = Path(args.out) if args.out else REPO / "training" / "out" / "adapted" / name
        print(json.dumps(train(args.base, steps=args.steps, batch=args.batch, lr=args.lr, max_len=args.max_len, out=out), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
