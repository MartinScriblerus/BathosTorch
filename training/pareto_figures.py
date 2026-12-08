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
    "Claude Opus 5.5": REPO
    / "training/out/eval/pareto_anthropic-claude-opus-5.5.json",
}
COLORS = ("#334155", "#0f766e", "#b45309", "#2563eb", "#7c3aed")
WIDTH = 1200


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path} does not contain a JSON object")
    return value


def esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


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


def pareto_figure(data: Mapping[str, Mapping[str, Any]]) -> str:
    names = list(RUNS)
    left, right, top, height = 105, 1135, 90, 285
    panel_gap = 105
    panel2_y = top + height + panel_gap
    svg: list[str] = [
        svg_text(55, 45, "Contrary reranker Pareto frontier", size=26, weight="700"),
        svg_text(
            55,
            70,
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
        svg.append(svg_text(left, y0 - 30, metric, size=18, weight="700"))
        for grid_value in (0.0, max_value / 2, max_value):
            y = y0 + height - grid_value / max_value * height
            svg.append(line(left, y, right, y))
            svg.append(
                svg_text(
                    left - 15,
                    y + 5,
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
                    y0 + height + 24,
                    f"{tick} ms" if tick >= 1 else "<1 ms",
                    size=12,
                    anchor="middle",
                    fill="#64748b",
                )
            )
        for index, name in enumerate(names):
            summary = data[name]
            latency = net_latency_ms(name, summary)
            value = float(summary["opposite"]["metrics"][metric])
            params = parameter_millions(summary, name)
            x = x_pos(latency)
            y = y0 + height - value / max_value * height
            radius = 8 if params is None else 7 + min(10, math.sqrt(params) * 0.9)
            svg.append(
                circle(
                    x,
                    y,
                    radius,
                    fill=COLORS[index],
                    stroke=COLORS[index],
                    hollow=params is None,
                )
            )
            dy = -12 if index % 2 == 0 else 24
            suffix = (
                f" {params:.1f}M"
                if params is not None
                else " footprint n/a"
            )
            svg.append(
                svg_text(
                    x,
                    y + dy,
                    f"{name}: {latency:.0f}ms, {value:.4f},{suffix}",
                    size=11,
                    anchor="middle",
                    weight="600",
                    fill=COLORS[index],
                )
            )
        svg.append(
            svg_text(
                (left + right) / 2,
                y0 + height + 52,
                "Net rerank latency (log scale, ms)",
                size=14,
                anchor="middle",
                weight="600",
            )
        )

    svg.append(
        svg_text(
            55,
            panel2_y + height + 88,
            "Bubble area: cumulative local model parameters; open markers: API footprint not disclosed.",
            size=12,
            fill="#475569",
        )
    )
    svg.append(
        svg_text(
            55,
            panel2_y + height + 110,
            "Baseline rerank latency is shown at 1 ms to represent no post-graph reranker on a log axis.",
            size=12,
            fill="#475569",
        )
    )
    return finish_svg(
        svg,
        height=870,
        title="Contrary reranker Pareto frontier",
        desc="MRR and Hit at 1 versus net rerank latency and model parameter footprint.",
    )


def slice_figure(data: Mapping[str, Mapping[str, Any]]) -> str:
    slices = ("satiric", "monosemous", "polysemous", "anachronism")
    names = list(RUNS)
    left, right, top, panel_height = 105, 1150, 95, 300
    svg: list[str] = [
        svg_text(55, 45, "Contrary diagnostic slices", size=26, weight="700"),
        svg_text(
            55,
            70,
            "Five reranking configurations on the same 26-query frozen pool",
            size=14,
            fill="#475569",
        ),
    ]
    group_width = (right - left) / len(slices)
    bar_width = 24

    for panel, metric in enumerate(("MRR", "Hit@1")):
        y0 = top + panel * (panel_height + 115)
        max_value = 0.52
        svg.append(svg_text(left, y0 - 25, metric, size=18, weight="700"))
        for grid in (0.0, 0.25, 0.5):
            y = y0 + panel_height - grid / max_value * panel_height
            svg.append(line(left, y, right, y))
            svg.append(
                svg_text(
                    left - 12,
                    y + 5,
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
                bar_height = value / max_value * panel_height
                svg.append(
                    rect(
                        x,
                        y0 + panel_height - bar_height,
                        bar_width - 4,
                        bar_height,
                        fill=COLORS[index],
                    )
                )
                svg.append(
                    svg_text(
                        x + (bar_width - 4) / 2,
                        y0 + panel_height - bar_height - 7,
                        f"{value:.2f}",
                        size=9,
                        anchor="middle",
                        fill=COLORS[index],
                    )
                )
            svg.append(
                svg_text(
                    center,
                    y0 + panel_height + 24,
                    slice_name,
                    size=13,
                    anchor="middle",
                    weight="600",
                )
            )

    legend_y = 900
    for index, name in enumerate(names):
        x = 70 + index * 220
        svg.append(rect(x, legend_y, 16, 16, fill=COLORS[index]))
        svg.append(svg_text(x + 24, legend_y + 13, name, size=12))
    svg.append(
        svg_text(
            55,
            945,
            "gpt-4o uses its saved n=23 non-empty query denominator; other rows use n=26.",
            size=12,
            fill="#475569",
        )
    )
    return finish_svg(
        svg,
        height=980,
        title="Contrary diagnostic slice breakdown",
        desc="Grouped MRR and Hit at 1 by satiric, monosemous, polysemous, and anachronism slices.",
    )


def progression_figure(data: Mapping[str, Mapping[str, Any]]) -> str:
    names = ("Baseline", "Bi-Encoder", "Cross-Encoder")
    metrics = ("MRR", "Hit@1", "nDCG@10")
    colors = ("#2563eb", "#b45309", "#7c3aed")
    left, right, top, height = 115, 1110, 100, 500
    max_value = 0.4
    svg: list[str] = [
        svg_text(
            55,
            45,
            "Frozen-pool ablation progression",
            size=26,
            weight="700",
        ),
        svg_text(
            55,
            70,
            "Only post-graph ordering changes; 98 candidates / 26 queries stay fixed",
            size=14,
            fill="#475569",
        ),
    ]
    for grid in (0.0, 0.1, 0.2, 0.3, 0.4):
        y = top + height - grid / max_value * height
        svg.append(line(left, y, right, y))
        svg.append(
            svg_text(
                left - 18,
                y + 5,
                f"{grid:.1f}",
                size=12,
                anchor="end",
                fill="#64748b",
            )
        )
    x_positions = [
        left + index * (right - left) / (len(names) - 1)
        for index in range(len(names))
    ]
    for metric_index, metric in enumerate(metrics):
        points: list[tuple[float, float]] = []
        for index, name in enumerate(names):
            value = float(data[name]["opposite"]["metrics"][metric])
            x = x_positions[index]
            y = top + height - value / max_value * height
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
            svg.append(
                svg_text(
                    x,
                    y - 14,
                    f"{value:.4f}",
                    size=12,
                    anchor="middle",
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
        svg.append(svg_text(x, top + height + 30, name, size=14, anchor="middle"))
    for index, metric in enumerate(metrics):
        x = 390 + index * 220
        svg.append(line(x, 675, x + 34, 675, stroke=colors[index], width=4))
        svg.append(
            svg_text(
                x + 42,
                680,
                metric,
                size=13,
                fill=colors[index],
                weight="600",
            )
        )
    svg.append(
        svg_text(
            55,
            735,
            "Row 1 -> Row 3: MRR +25.5%, Hit@1 +100.0%, nDCG@10 +16.5%.",
            size=15,
            weight="600",
        )
    )
    svg.append(
        svg_text(
            55,
            765,
            "marked_found_anywhere=0.1452; mean_returned=3.8; zero-result queries=3; errors=0.",
            size=13,
            fill="#475569",
        )
    )
    return finish_svg(
        svg,
        height=800,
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
