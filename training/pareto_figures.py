#!/usr/bin/env python3
from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs" / "figures"
RUNS = {
    "Baseline": REPO
    / "training/out/pipeline_eval/contrary_ablation_r1_baseline/summary.json",
    "Bi-Encoder": REPO
    / "training/out/pipeline_eval/contrary_ablation_r2_fullpool/summary.json",
    "Cross-Encoder": REPO
    / "training/out/pipeline_eval/contrary_ablation_r3_ce_offline/summary.json",
    "gpt-4o": REPO / "training/out/eval/pareto_openai-gpt-4o.json",
    "Claude Opus 4.5": REPO
    / "training/out/eval/pareto_anthropic-claude-opus-4.5.json",
}
COLORS = ("#334155", "#0f766e", "#b45309", "#2563eb", "#7c3aed")
WIDTH = 1200
# Publication padding equivalent to pad_inches=0.25 at this canvas size.
PAD = 28


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path} does not contain a JSON object")
    return value


def esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def text_width(text: str, size: int, weight: str = "400") -> float:
    scale = 0.62 if weight in {"600", "700"} else 0.56
    return max(8.0, len(text) * size * scale)


def svg_text(
    x: float,
    y: float,
    text: str,
    *,
    size: int = 14,
    anchor: str = "start",
    weight: str = "400",
    fill: str = "#1e293b",
) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" '
        f'text-anchor="{anchor}" font-family="Arial, Helvetica, sans-serif" '
        f'font-weight="{weight}" fill="{fill}">{esc(text)}</text>'
    )


def line(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    stroke: str = "#cbd5e1",
    width: float = 1,
    dash: str | None = None,
) -> str:
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{stroke}" stroke-width="{width}"{dash_attr}/>'
    )


def polyline(
    points: Sequence[tuple[float, float]],
    *,
    stroke: str,
    width: float = 1.5,
    dash: str | None = None,
) -> str:
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return (
        f'<polyline points="{coords}" fill="none" stroke="{stroke}" '
        f'stroke-width="{width}"{dash_attr}/>'
    )


def rect(
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    fill: str,
    radius: float = 0,
    stroke: str | None = None,
) -> str:
    stroke_attr = f' stroke="{stroke}" stroke-width="1"' if stroke else ""
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" '
        f'height="{height:.1f}" rx="{radius:.1f}" fill="{fill}"{stroke_attr}/>'
    )


def circle(
    x: float,
    y: float,
    radius: float,
    *,
    fill: str,
    stroke: str,
    hollow: bool = False,
) -> str:
    actual_fill = "#ffffff" if hollow else fill
    return (
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius:.1f}" '
        f'fill="{actual_fill}" fill-opacity="{0.9 if not hollow else 1}" '
        f'stroke="{stroke}" stroke-width="2"/>'
    )


def finish_svg(body: Sequence[str], *, height: int, title: str, desc: str) -> str:
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" '
            f'height="{height}" viewBox="0 0 {WIDTH} {height}" '
            'role="img">',
            f"<title>{esc(title)}</title>",
            f"<desc>{esc(desc)}</desc>",
            rect(0, 0, WIDTH, height, fill="#ffffff"),
            *body,
            "</svg>",
        ]
    )


def load_runs() -> dict[str, dict[str, Any]]:
    data = {name: load_json(path) for name, path in RUNS.items()}
    for name, summary in data.items():
        expected = 4.0 if name == "gpt-4o" else 3.8
        if summary.get("opposite", {}).get("mean_returned") != expected:
            raise ValueError(f"{name}: expected mean_returned={expected}")
    if data["Baseline"]["opposite"]["queries"] != 26:
        raise ValueError("baseline does not contain 26 queries")
    return data


def parameter_millions(summary: Mapping[str, Any], name: str) -> float | None:
    if name == "Baseline":
        return 33.36
    if name == "Bi-Encoder":
        return 66.72
    if name == "Cross-Encoder":
        return 89.42
    value = (summary.get("pareto_meta") or {}).get("params_m")
    return float(value) if isinstance(value, (int, float)) else None


def net_latency_ms(name: str, summary: Mapping[str, Any]) -> float:
    if name == "Baseline":
        return 1.0
    if name == "Bi-Encoder":
        return 12.0
    if name == "Cross-Encoder":
        return 28.0
    latency = float((summary.get("pareto_meta") or {})["mean_latency_ms"])
    return max(1.0, latency - 1500.0)


def _pareto_label(
    name: str,
    text: str,
    x: float,
    y: float,
    radius: float,
    *,
    left: float,
    right: float,
    panel_top: float,
    metric: str,
) -> tuple[float, float, str]:
    """Place a point label inward from axes and clear of large bubbles."""
    size = 11
    width = text_width(text, size, "600")
    above = y - radius - 10
    below = y + radius + 18
    if name == "Cross-Encoder":
        # Large 89.4M bubble: keep the label above the top edge.
        label_y = y - radius - 12
        if label_y - size < panel_top + 2:
            label_y = panel_top + size + 2
    elif name in {"Bi-Encoder", "gpt-4o"}:
        label_y = below
    else:
        label_y = above

    if name == "Baseline" or (x - width / 2) < left + 10:
        # Keep Hit@1 Baseline off the 0.18 gridline by sitting beside the bubble.
        if metric == "Hit@1":
            label_y = y + 4
        return x + radius + 8, label_y, "start"
    if name.startswith("Claude") or (x + width / 2) > right - 10:
        return x - radius - 8, label_y, "end"
    return x, label_y, "middle"


def pareto_figure(data: Mapping[str, Mapping[str, Any]]) -> str:
    names = list(RUNS)
    left, right, top, height = 118, 1128, 128, 292
    headroom = 40
    panel_gap = 132
    panel2_y = top + height + panel_gap
    svg: list[str] = [
        svg_text(PAD + 27, 46, "Contrary reranker Pareto frontier", size=26, weight="700"),
        svg_text(
            PAD + 27,
            72,
            "Frozen 26-query / 98-candidate pool; API pacing removed (-1500 ms)",
            size=14,
            fill="#475569",
        ),
    ]
    x_ticks = (1, 10, 100, 1000, 10000)

    def x_pos(ms: float) -> float:
        low, high = math.log10(1), math.log10(10000)
        return left + (math.log10(ms) - low) / (high - low) * (right - left)

    for panel_index, (metric, max_value) in enumerate(
        (("MRR", 0.42), ("Hit@1", 0.36))
    ):
        y0 = top if panel_index == 0 else panel2_y
        data_top = y0 + headroom
        data_height = height - headroom
        svg.append(svg_text(left, y0 - 28, metric, size=18, weight="700"))
        svg.append(line(left, y0, left, y0 + height, stroke="#94a3b8", width=1.25))
        svg.append(
            line(left, y0 + height, right, y0 + height, stroke="#94a3b8", width=1.25)
        )
        for grid_value in (0.0, max_value / 2, max_value):
            y = y0 + height - grid_value / max_value * data_height
            svg.append(line(left, y, right, y))
            svg.append(
                svg_text(
                    left - 14,
                    y + 4,
                    f"{grid_value:.2f}",
                    size=12,
                    anchor="end",
                    fill="#64748b",
                )
            )
        for tick in x_ticks:
            x = x_pos(float(tick))
            svg.append(line(x, y0, x, y0 + height, stroke="#e2e8f0"))
            svg.append(
                svg_text(
                    x,
                    y0 + height + 22,
                    f"{tick} ms" if tick >= 1 else "<1 ms",
                    size=12,
                    anchor="middle",
                    fill="#64748b",
                )
            )

        frontier: list[tuple[float, float]] = []
        markers: list[tuple[str, float, float, float, str, str]] = []
        for index, name in enumerate(names):
            summary = data[name]
            latency = net_latency_ms(name, summary)
            value = float(summary["opposite"]["metrics"][metric])
            params = parameter_millions(summary, name)
            x = x_pos(latency)
            y = y0 + height - value / max_value * data_height
            radius = 8 if params is None else 7 + min(10, math.sqrt(params) * 0.9)
            suffix = (
                f" {params:.1f}M"
                if params is not None
                else " footprint n/a"
            )
            label = f"{name}: {latency:.0f}ms, {value:.4f},{suffix}"
            if name in {"Baseline", "Bi-Encoder", "Cross-Encoder"}:
                frontier.append((x, y))
            markers.append((name, x, y, radius, label, COLORS[index]))

        if len(frontier) >= 2:
            svg.append(
                polyline(
                    frontier,
                    stroke="#94a3b8",
                    width=1.6,
                    dash="6 5",
                )
            )
        for index, (name, x, y, radius, label, color) in enumerate(markers):
            params = parameter_millions(data[name], name)
            svg.append(
                circle(
                    x,
                    y,
                    radius,
                    fill=color,
                    stroke=color,
                    hollow=params is None,
                )
            )
            lx, ly, anchor = _pareto_label(
                name,
                label,
                x,
                y,
                radius,
                left=left,
                right=right,
                panel_top=y0,
                metric=metric,
            )
            svg.append(
                svg_text(
                    lx,
                    ly,
                    label,
                    size=11,
                    anchor=anchor,
                    weight="600",
                    fill=color,
                )
            )
        svg.append(
            svg_text(
                (left + right) / 2,
                y0 + height + 50,
                "Net rerank latency (log scale, ms)",
                size=14,
                anchor="middle",
                weight="600",
            )
        )

    footnote_y = panel2_y + height + 86
    svg.append(
        svg_text(
            PAD + 27,
            footnote_y,
            "Bubble area: cumulative local model parameters; open markers: API footprint not disclosed.",
            size=12,
            fill="#475569",
        )
    )
    svg.append(
        svg_text(
            PAD + 27,
            footnote_y + 22,
            "Baseline rerank latency is shown at 1 ms to represent no post-graph reranker on a log axis.",
            size=12,
            fill="#475569",
        )
    )
    canvas_height = int(footnote_y + 22 + PAD + 8)
    return finish_svg(
        svg,
        height=canvas_height,
        title="Contrary reranker Pareto frontier",
        desc="MRR and Hit at 1 versus net rerank latency and model parameter footprint.",
    )


def slice_figure(data: Mapping[str, Mapping[str, Any]]) -> str:
    slices = ("satiric", "monosemous", "polysemous", "anachronism")
    names = list(RUNS)
    left, right, top, panel_height = 118, 1148, 132, 308
    headroom = 28
    panel_stride = panel_height + 128
    svg: list[str] = [
        svg_text(PAD + 27, 46, "Contrary diagnostic slices", size=26, weight="700"),
        svg_text(
            PAD + 27,
            72,
            "Five reranking configurations on the same 26-query frozen pool",
            size=14,
            fill="#475569",
        ),
    ]
    group_width = (right - left) / len(slices)
    bar_width = 24

    for panel, metric in enumerate(("MRR", "Hit@1")):
        y0 = top + panel * panel_stride
        max_value = 0.52
        data_top = y0 + headroom
        data_height = panel_height - headroom
        svg.append(svg_text(left, y0 - 26, metric, size=18, weight="700"))
        svg.append(line(left, y0, left, y0 + panel_height, stroke="#94a3b8", width=1.25))
        svg.append(
            line(
                left,
                y0 + panel_height,
                right,
                y0 + panel_height,
                stroke="#94a3b8",
                width=1.25,
            )
        )
        for grid in (0.0, 0.25, 0.5):
            y = y0 + panel_height - grid / max_value * data_height
            svg.append(line(left, y, right, y))
            svg.append(
                svg_text(
                    left - 14,
                    y + 4,
                    f"{grid:.2f}",
                    size=12,
                    anchor="end",
                    fill="#64748b",
                )
            )
        for group_index, slice_name in enumerate(slices):
            center = left + group_index * group_width + group_width / 2
            total_width = len(names) * bar_width
            x_start = center - total_width / 2
            for index, name in enumerate(names):
                value = float(
                    data[name]["annotation_slices"][slice_name]["metrics"][metric]
                )
                x = x_start + index * bar_width
                bar_height = value / max_value * data_height
                bar_top = y0 + panel_height - bar_height
                svg.append(
                    rect(
                        x,
                        bar_top,
                        bar_width - 4,
                        bar_height,
                        fill=COLORS[index],
                    )
                )
                svg.append(
                    svg_text(
                        x + (bar_width - 4) / 2,
                        bar_top - 8,
                        f"{value:.2f}",
                        size=9,
                        anchor="middle",
                        fill=COLORS[index],
                    )
                )
            svg.append(
                svg_text(
                    center,
                    y0 + panel_height + 26,
                    slice_name,
                    size=13,
                    anchor="middle",
                    weight="600",
                )
            )

    legend_y = top + panel_stride + panel_height + 62
    legend_span = 220
    legend_left = (WIDTH - legend_span * (len(names) - 1) - 150) / 2
    for index, name in enumerate(names):
        x = legend_left + index * legend_span
        svg.append(rect(x, legend_y, 16, 16, fill=COLORS[index]))
        svg.append(svg_text(x + 24, legend_y + 13, name, size=12))
    footnote_y = legend_y + 42
    svg.append(
        svg_text(
            PAD + 27,
            footnote_y,
            "gpt-4o uses its saved n=23 non-empty query denominator; other rows use n=26.",
            size=12,
            fill="#475569",
        )
    )
    canvas_height = int(footnote_y + PAD + 8)
    return finish_svg(
        svg,
        height=canvas_height,
        title="Contrary diagnostic slice breakdown",
        desc="Grouped MRR and Hit at 1 by satiric, monosemous, polysemous, and anachronism slices.",
    )


def progression_figure(data: Mapping[str, Mapping[str, Any]]) -> str:
    names = ("Baseline", "Bi-Encoder", "Cross-Encoder")
    metrics = ("MRR", "Hit@1", "nDCG@10")
    colors = ("#2563eb", "#b45309", "#7c3aed")
    left, right, top, height = 128, 1092, 128, 508
    headroom = 28
    max_value = 0.4
    data_top = top + headroom
    data_height = height - headroom
    svg: list[str] = [
        svg_text(
            PAD + 27,
            46,
            "Frozen-pool ablation progression",
            size=26,
            weight="700",
        ),
        svg_text(
            PAD + 27,
            72,
            "Only post-graph ordering changes; 98 candidates / 26 queries stay fixed",
            size=14,
            fill="#475569",
        ),
    ]
    svg.append(line(left, top, left, top + height, stroke="#94a3b8", width=1.25))
    svg.append(line(left, top + height, right, top + height, stroke="#94a3b8", width=1.25))
    for grid in (0.0, 0.1, 0.2, 0.3, 0.4):
        y = top + height - grid / max_value * data_height
        svg.append(line(left, y, right, y))
        svg.append(
            svg_text(
                left - 16,
                y + 4,
                f"{grid:.1f}",
                size=12,
                anchor="end",
                fill="#64748b",
            )
        )
    plot_left = left + 36
    plot_right = right - 52
    x_positions = [
        plot_left + index * (plot_right - plot_left) / (len(names) - 1)
        for index in range(len(names))
    ]
    for metric_index, metric in enumerate(metrics):
        points: list[tuple[float, float]] = []
        for index, name in enumerate(names):
            value = float(data[name]["opposite"]["metrics"][metric])
            x = x_positions[index]
            y = top + height - value / max_value * data_height
            points.append((x, y))
            svg.append(
                circle(
                    x,
                    y,
                    7,
                    fill=colors[metric_index],
                    stroke=colors[metric_index],
                )
            )
            label = f"{value:.4f}"
            # nDCG sits lowest; drop those labels so they clear Hit@1 markers.
            below = metric == "nDCG@10"
            label_y = y + 22 if below else y - 18
            if index == 0:
                anchor = "start"
                label_x = x + 12
            elif index == len(names) - 1:
                anchor = "end"
                label_x = x - 12
            else:
                anchor = "middle"
                label_x = x
            svg.append(
                svg_text(
                    label_x,
                    label_y,
                    label,
                    size=12,
                    anchor=anchor,
                    weight="600",
                    fill=colors[metric_index],
                )
            )
        svg.extend(
            line(
                points[index][0],
                points[index][1],
                points[index + 1][0],
                points[index + 1][1],
                stroke=colors[metric_index],
                width=4,
            )
            for index in range(len(points) - 1)
        )

    for x, name in zip(x_positions, names):
        svg.append(svg_text(x, top + height + 32, name, size=14, anchor="middle"))
    legend_y = top + height + 78
    legend_xs = (390, 610, 830)
    for index, metric in enumerate(metrics):
        x = legend_xs[index]
        svg.append(line(x, legend_y, x + 34, legend_y, stroke=colors[index], width=4))
        svg.append(
            svg_text(
                x + 42,
                legend_y + 5,
                metric,
                size=13,
                fill=colors[index],
                weight="600",
            )
        )
    note_y = legend_y + 52
    svg.append(
        svg_text(
            PAD + 27,
            note_y,
            "Row 1 -> Row 3: MRR +25.5%, Hit@1 +100.0%, nDCG@10 +16.5%.",
            size=15,
            weight="600",
        )
    )
    footnote_y = note_y + 30
    svg.append(
        svg_text(
            PAD + 27,
            footnote_y,
            "marked_found_anywhere=0.1452; mean_returned=3.8; zero-result queries=3; errors=0.",
            size=13,
            fill="#475569",
        )
    )
    canvas_height = int(footnote_y + PAD + 8)
    return finish_svg(
        svg,
        height=canvas_height,
        title="Frozen-pool Contrary ablation progression",
        desc="MRR, Hit at 1, and nDCG at 10 for baseline, bi-encoder, and cross-encoder rows.",
    )


def main() -> int:
    data = load_runs()
    OUT.mkdir(parents=True, exist_ok=True)
    figures = {
        "contrary_pareto_frontier.svg": pareto_figure(data),
        "contrary_diagnostic_slices.svg": slice_figure(data),
        "contrary_ablation_progression.svg": progression_figure(data),
    }
    for name, body in figures.items():
        (OUT / name).write_text(body, encoding="utf-8")
    print("\n".join(str(OUT / name) for name in figures))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
