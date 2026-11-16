"""Sense IR figures — HTML charts for Sense pad / pipeline eval only.

Does **not** write or mutate Sound eval outputs (`training/eval_sound.py`).
Writes under ``training/out/sense_ir/<run>/figures.html``.
"""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

OUT_ROOT = Path("training/out/sense_ir")

_COLORS = {
    "similar": "#2a7f8f",
    "opposite": "#b5532f",
    "hermetic": "#3d5a40",
    "retrieval": "#2a7f8f",
    "full": "#5c4a7a",
}
_LABEL = {
    "similar": "Similar",
    "opposite": "Contrary",
    "hermetic": "Hermetic Sense SLM",
    "retrieval": "Retrieval",
    "full": "Full Research",
}


def _bars(title: str, series: Mapping[str, Mapping[str, float]]) -> str:
    if not series:
        return f"<p><em>{html.escape(title)} — no series</em></p>"
    cats = list(next(iter(series.values())).keys())
    if not cats:
        return ""
    w, row_h, left = 680, 20, 120
    h = 50 + len(cats) * (row_h * len(series) + 10)
    plot = w - left - 50
    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" '
        f'aria-label="{html.escape(title)}">',
        f'<text x="0" y="16" font-size="13" font-weight="600">'
        f"{html.escape(title)}</text>",
    ]
    y = 34
    for cat in cats:
        parts.append(
            f'<text x="0" y="{y + 12}" font-size="11">{html.escape(cat)}</text>'
        )
        x0 = left
        for name, vals in series.items():
            v = float(vals.get(cat, 0.0) or 0.0)
            bw = max(0.0, min(1.0, v)) * plot
            color = _COLORS.get(name, "#555")
            parts.append(
                f'<rect x="{x0}" y="{y}" width="{bw:.1f}" height="{row_h - 4}" '
                f'fill="{color}" opacity="0.85"/>'
            )
            parts.append(
                f'<text x="{x0 + bw + 4:.1f}" y="{y + 12}" font-size="10">'
                f"{v:.3f}</text>"
            )
            y += row_h
        y += 8
    legend = "   ".join(
        f'<tspan fill="{_COLORS.get(n, "#555")}">■ {_LABEL.get(n, n)}</tspan>'
        for n in series
    )
    parts.append(
        f'<text x="{left}" y="{h - 8}" font-size="11">{legend}</text></svg>'
    )
    return "".join(parts)


def _curve(
    title: str,
    curves: Mapping[str, Mapping[str, float]],
    *,
    ks: Sequence[int] = (1, 2, 3, 5, 10, 20),
) -> str:
    if not curves:
        return ""
    w, h, left, top, ph = 680, 220, 50, 28, 140
    plot_w = w - left - 40
    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" '
        f'aria-label="{html.escape(title)}">',
        f'<text x="0" y="16" font-size="13" font-weight="600">'
        f"{html.escape(title)}</text>",
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + ph}" '
        f'stroke="#ccc"/>',
        f'<line x1="{left}" y1="{top + ph}" x2="{left + plot_w}" '
        f'y2="{top + ph}" stroke="#ccc"/>',
    ]
    n = max(2, len(ks))
    for name, curve in curves.items():
        pts = []
        for i, k in enumerate(ks):
            v = float(curve.get(str(k), curve.get(k, 0.0)) or 0.0)
            x = left + i * plot_w / (n - 1)
            y = top + ph - max(0.0, min(1.0, v)) * ph
            pts.append(f"{x:.1f},{y:.1f}")
        color = _COLORS.get(name, "#555")
        parts.append(
            f'<polyline points="{" ".join(pts)}" fill="none" '
            f'stroke="{color}" stroke-width="2.5"/>'
        )
    tick = "".join(
        f'<text x="{left + i * plot_w / (n - 1):.1f}" y="{top + ph + 14}" '
        f'font-size="10" text-anchor="middle">{k}</text>'
        for i, k in enumerate(ks)
    )
    parts.append(tick)
    legend = "   ".join(
        f'<tspan fill="{_COLORS.get(n, "#555")}">■ {_LABEL.get(n, n)}</tspan>'
        for n in curves
    )
    parts.append(
        f'<text x="{left}" y="{h - 10}" font-size="11">{legend}</text></svg>'
    )
    return "".join(parts)


def _metric_table(
    blocks: Mapping[str, Mapping[str, Any]],
    cols: Sequence[str],
) -> str:
    head = "".join(f"<th>{html.escape(c)}</th>" for c in ("Condition", *cols))
    rows = []
    for name, block in blocks.items():
        metrics = block.get("metrics") or {}
        ci = block.get("ci95") or {}
        cells = []
        for c in cols:
            v = metrics.get(c)
            if v is None:
                cells.append("<td><em>blocked</em></td>")
                continue
            rng = ci.get(c)
            tip = (
                f" <small>({rng[0]:.2f}–{rng[1]:.2f})</small>"
                if rng
                else ""
            )
            cells.append(f"<td>{float(v):.3f}{tip}</td>")
        rows.append(
            f"<tr><td>{html.escape(_LABEL.get(name, name))}</td>"
            f"{''.join(cells)}</tr>"
        )
    return (
        f"<table><tr>{head}</tr>{''.join(rows)}</table>"
    )


def render_sense_ir_figures(
    *,
    title: str,
    embedder_note: str,
    meta: Mapping[str, Any],
    blocks: Mapping[str, Mapping[str, Any]],
    ndcg_gate: Mapping[str, Any],
    recall_curves: Optional[Mapping[str, Mapping[str, float]]] = None,
    miss_notes: Optional[Sequence[str]] = None,
) -> str:
    """Self-contained Sense IR HTML (not Sound)."""
    cols = ["Hit@5", "Hit@10", "MRR", "MAP", "Recall@5", "Recall@10", "Precision@10"]
    if ndcg_gate.get("ndcg_status") == "ok":
        cols = list(cols) + ["nDCG@5", "nDCG@10"]

    head_series = {
        name: {
            k: float((block.get("metrics") or {}).get(k) or 0.0)
            for k in ("Hit@5", "Hit@10", "MRR", "MAP")
            if (block.get("metrics") or {}).get(k) is not None
        }
        for name, block in blocks.items()
    }
    # Drop empty series
    head_series = {k: v for k, v in head_series.items() if v}

    ndcg_series = {}
    if ndcg_gate.get("ndcg_status") == "ok":
        ndcg_series = {
            name: {
                k: float((block.get("metrics") or {}).get(k) or 0.0)
                for k in ("nDCG@5", "nDCG@10")
                if (block.get("metrics") or {}).get(k) is not None
            }
            for name, block in blocks.items()
        }
        ndcg_series = {k: v for k, v in ndcg_series.items() if v}

    gate_html = (
        f"<p><strong>nDCG:</strong> {html.escape(str(ndcg_gate.get('note') or ''))}</p>"
    )
    charts = [_bars("Sense IR headlines (1.0 is perfect)", head_series)]
    if recall_curves:
        charts.append(_curve("Recall@k", recall_curves))
    if ndcg_series:
        charts.append(_bars("Graded nDCG (Motif-fit ranks)", ndcg_series))
    elif ndcg_gate.get("ndcg_status") != "ok":
        charts.append(
            "<p><em>nDCG charts omitted — Motif-fit ranks not on the pad yet.</em></p>"
        )

    misses = "".join(f"<p>{html.escape(m)}</p>" for m in (miss_notes or []))
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""<!doctype html><meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
body{{font:14px/1.5 "Iowan Old Style",Palatino,Georgia,serif;max-width:800px;
margin:2rem auto;padding:0 1rem;color:#1a1a1a;background:#f7f4ef}}
h1{{font-size:1.45rem;font-weight:600}}
table{{border-collapse:collapse;width:100%;margin:1rem 0}}
td,th{{border-bottom:1px solid #d4cfc4;padding:6px 8px;text-align:left}}
small{{color:#666}}code{{font-size:0.9em}}svg{{margin:1rem 0;background:#fff;
border:1px solid #e5e0d6;border-radius:4px;padding:8px}}
.note{{background:#efeae0;padding:0.75rem 1rem;border-radius:4px}}
</style>
<h1>{html.escape(title)}</h1>
<p class="note">{html.escape(embedder_note)}</p>
<p>Generated {html.escape(stamp)}. Run
<code>{html.escape(str(meta.get("run", "")))}</code> · pad
<code>{html.escape(str(meta.get("pad", "")))}</code>.</p>
{gate_html}
<p><small>Precision@k is a <em>floor</em>: only marked pad passages count as
relevant. Unmarked good hits lower Precision. Sound IR is a separate instrument
and is not shown here.</small></p>
{_metric_table(blocks, cols)}
{''.join(charts)}
{misses}
"""


def write_sense_ir_run(
    run_name: str,
    *,
    title: str,
    embedder_note: str,
    meta: Mapping[str, Any],
    blocks: Mapping[str, Mapping[str, Any]],
    ndcg_gate: Mapping[str, Any],
    recall_curves: Optional[Mapping[str, Mapping[str, float]]] = None,
    miss_notes: Optional[Sequence[str]] = None,
    summary_extra: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Write ``figures.html`` + ``summary.json`` under ``training/out/sense_ir/<run>``."""
    run_dir = OUT_ROOT / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    html_body = render_sense_ir_figures(
        title=title,
        embedder_note=embedder_note,
        meta=meta,
        blocks=blocks,
        ndcg_gate=ndcg_gate,
        recall_curves=recall_curves,
        miss_notes=miss_notes,
    )
    (run_dir / "figures.html").write_text(html_body, encoding="utf-8")
    payload = {
        "meta": dict(meta),
        "ndcg_gate": dict(ndcg_gate),
        "blocks": {k: dict(v) for k, v in blocks.items()},
        "recall_curves": recall_curves or {},
        **(dict(summary_extra or {})),
    }
    (run_dir / "summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return run_dir
