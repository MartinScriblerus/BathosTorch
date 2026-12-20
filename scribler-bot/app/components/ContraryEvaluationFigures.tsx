"use client";

import { useState } from "react";

export type ContraryEvaluationFigureId =
    | "contrary-pareto"
    | "contrary-slices"
    | "contrary-progression";

type MetricPair = {
    mrr: number;
    hit1: number;
};

type ModelRow = MetricPair & {
    id: string;
    short: string;
    color: string;
    latency: number;
    paramsM: number | null;
    footprint: string;
};

type SliceMap = Record<
    "satiric" | "monosemous" | "polysemous" | "anachronism",
    MetricPair
>;

const MODELS: ModelRow[] = [
    {
        id: "baseline",
        short: "Baseline",
        color: "#94a3b8",
        latency: 1,
        paramsM: 33.36,
        footprint: "gte-small 33.36M",
        mrr: 0.2897,
        hit1: 0.1538,
    },
    {
        id: "bi-encoder",
        short: "Bi-Encoder",
        color: "#14b8a6",
        latency: 12,
        paramsM: 66.72,
        footprint: "two encoders 66.72M",
        mrr: 0.3122,
        hit1: 0.1923,
    },
    {
        id: "cross-encoder",
        short: "Cross-Encoder",
        color: "#f59e0b",
        latency: 28,
        paramsM: 89.42,
        footprint: "local stack 89.42M",
        mrr: 0.3635,
        hit1: 0.3077,
    },
    {
        id: "gpt-4o",
        short: "gpt-4o",
        color: "#60a5fa",
        latency: 715,
        paramsM: null,
        footprint: "API footprint undisclosed",
        mrr: 0.2891,
        hit1: 0.1739,
    },
    {
        id: "claude-opus",
        short: "Claude Opus 5.5",
        color: "#c084fc",
        latency: 3582,
        paramsM: null,
        footprint: "API footprint undisclosed",
        mrr: 0.3397,
        hit1: 0.2308,
    },
];

const SLICES: Record<string, SliceMap> = {
    baseline: {
        satiric: { mrr: 0.3452, hit1: 0.2143 },
        monosemous: { mrr: 0.4028, hit1: 0.25 },
        polysemous: { mrr: 0.22, hit1: 0.1 },
        anachronism: { mrr: 0.25, hit1: 0.125 },
    },
    "bi-encoder": {
        satiric: { mrr: 0.3119, hit1: 0.1429 },
        monosemous: { mrr: 0.3431, hit1: 0.1667 },
        polysemous: { mrr: 0.35, hit1: 0.3 },
        anachronism: { mrr: 0.25, hit1: 0.125 },
    },
    "cross-encoder": {
        satiric: { mrr: 0.419, hit1: 0.3571 },
        monosemous: { mrr: 0.4681, hit1: 0.4167 },
        polysemous: { mrr: 0.3333, hit1: 0.3 },
        anachronism: { mrr: 0.2292, hit1: 0.125 },
    },
    "gpt-4o": {
        satiric: { mrr: 0.2208, hit1: 0.0833 },
        monosemous: { mrr: 0.3288, hit1: 0.1818 },
        polysemous: { mrr: 0.3148, hit1: 0.2222 },
        anachronism: { mrr: 0.219, hit1: 0.1429 },
    },
    "claude-opus": {
        satiric: { mrr: 0.3214, hit1: 0.1429 },
        monosemous: { mrr: 0.4167, hit1: 0.25 },
        polysemous: { mrr: 0.2833, hit1: 0.2 },
        anachronism: { mrr: 0.3125, hit1: 0.25 },
    },
};

function logX(ms: number, left: number, width: number) {
    return left + ((Math.log10(ms) - Math.log10(1)) / 3.7) * width;
}

function FigureLegend({ modelRows = MODELS }: { modelRows?: ModelRow[] }) {
    return (
        <div className="contrary-eval-legend">
            {modelRows.map((model) => (
                <span key={model.id}>
                    <i style={{ background: model.color }} />
                    {model.short}
                </span>
            ))}
        </div>
    );
}

function ParetoFrontierFigure() {
    const [metric, setMetric] = useState<"mrr" | "hit1">("mrr");
    const max = metric === "mrr" ? 0.42 : 0.36;
    const left = 74;
    const top = 25;
    const width = 850;
    const height = 330;
    const ticks = [1, 10, 100, 1000, 5000];
    return (
        <div className="contrary-eval-figure">
            <div className="contrary-eval-toolbar" role="group" aria-label="Pareto metric">
                <button
                    type="button"
                    className={metric === "mrr" ? "active" : ""}
                    onClick={() => setMetric("mrr")}
                >
                    MRR
                </button>
                <button
                    type="button"
                    className={metric === "hit1" ? "active" : ""}
                    onClick={() => setMetric("hit1")}
                >
                    Hit@1
                </button>
            </div>
            <svg
                viewBox="0 0 980 430"
                role="img"
                aria-label={`${metric === "mrr" ? "MRR" : "Hit at 1"} versus net rerank latency`}
            >
                {[0, 0.25, 0.5, 0.75, 1].map((fraction) => {
                    const y = top + height - fraction * height;
                    return (
                        <g key={fraction}>
                            <line x1={left} y1={y} x2={left + width} y2={y} className="chart-grid" />
                            <text x={left - 12} y={y + 4} className="chart-axis" textAnchor="end">
                                {(fraction * max).toFixed(2)}
                            </text>
                        </g>
                    );
                })}
                {ticks.map((tick) => {
                    const x = logX(tick, left, width);
                    return (
                        <g key={tick}>
                            <line x1={x} y1={top} x2={x} y2={top + height} className="chart-grid chart-grid--vertical" />
                            <text x={x} y={top + height + 22} className="chart-axis" textAnchor="middle">
                                {tick >= 1000 ? `${tick / 1000}k` : tick} ms
                            </text>
                        </g>
                    );
                })}
                {MODELS.map((model) => {
                    const x = logX(model.latency, left, width);
                    const y = top + height - (model[metric] / max) * height;
                    const radius = model.paramsM === null
                        ? 8
                        : 6 + Math.min(11, Math.sqrt(model.paramsM));
                    return (
                        <g key={model.id}>
                            <circle
                                cx={x}
                                cy={y}
                                r={radius}
                                fill={model.paramsM === null ? "#0c1220" : model.color}
                                stroke={model.color}
                                strokeWidth="3"
                            >
                                <title>
                                    {model.short}: {model[metric].toFixed(4)} at {model.latency} ms; {model.footprint}
                                </title>
                            </circle>
                            <text
                                x={x}
                                y={y - radius - 8}
                                className="chart-point-label"
                                textAnchor="middle"
                                fill={model.color}
                            >
                                {model.short} {model[metric].toFixed(4)}
                            </text>
                        </g>
                    );
                })}
                <text x={left + width / 2} y={412} className="chart-axis-title" textAnchor="middle">
                    Net rerank latency (log scale, ms)
                </text>
                <text
                    x={18}
                    y={top + height / 2}
                    className="chart-axis-title"
                    textAnchor="middle"
                    transform={`rotate(-90 18 ${top + height / 2})`}
                >
                    {metric === "mrr" ? "MRR" : "Hit@1"}
                </text>
            </svg>
            <FigureLegend />
            <p className="contrary-eval-note">
                Solid bubble area reflects local parameter footprint; open bubbles mean the API footprint is undisclosed. LLM latency subtracts 1500 ms pacing.
            </p>
        </div>
    );
}

function DiagnosticSliceFigure() {
    const [metric, setMetric] = useState<"mrr" | "hit1">("mrr");
    const sliceNames = ["satiric", "monosemous", "polysemous", "anachronism"] as const;
    const left = 95;
    const top = 30;
    const width = 835;
    const height = 385;
    const groupWidth = width / sliceNames.length;
    const barWidth = 25;
    const max = 0.5;
    return (
        <div className="contrary-eval-figure">
            <div className="contrary-eval-toolbar" role="group" aria-label="Slice metric">
                <button
                    type="button"
                    className={metric === "mrr" ? "active" : ""}
                    onClick={() => setMetric("mrr")}
                >
                    MRR
                </button>
                <button
                    type="button"
                    className={metric === "hit1" ? "active" : ""}
                    onClick={() => setMetric("hit1")}
                >
                    Hit@1
                </button>
            </div>
            <svg
                viewBox="0 0 980 485"
                role="img"
                aria-label={`Diagnostic ${metric === "mrr" ? "MRR" : "Hit at 1"} slices`}
            >
                {[0, 0.25, 0.5].map((value) => {
                    const y = top + height - (value / max) * height;
                    return (
                        <g key={value}>
                            <line x1={left} y1={y} x2={left + width} y2={y} className="chart-grid" />
                            <text x={left - 12} y={y + 4} className="chart-axis" textAnchor="end">
                                {value.toFixed(2)}
                            </text>
                        </g>
                    );
                })}
                {sliceNames.map((slice, groupIndex) => {
                    const center = left + groupIndex * groupWidth + groupWidth / 2;
                    const start = center - (MODELS.length * barWidth) / 2;
                    return (
                        <g key={slice}>
                            {MODELS.map((model, modelIndex) => {
                                const value = SLICES[model.id][slice][metric];
                                const barHeight = (value / max) * height;
                                const x = start + modelIndex * barWidth;
                                return (
                                    <g key={model.id}>
                                        <rect
                                            x={x}
                                            y={top + height - barHeight}
                                            width={barWidth - 5}
                                            height={barHeight}
                                            fill={model.color}
                                        >
                                            <title>{model.short}, {slice}: {value.toFixed(4)}</title>
                                        </rect>
                                        <text
                                            x={x + (barWidth - 5) / 2}
                                            y={top + height - barHeight - 6}
                                            className="chart-bar-label"
                                            textAnchor="middle"
                                            fill={model.color}
                                        >
                                            {value.toFixed(2)}
                                        </text>
                                    </g>
                                );
                            })}
                            <text x={center} y={top + height + 28} className="chart-axis" textAnchor="middle">
                                {slice}
                            </text>
                        </g>
                    );
                })}
            </svg>
            <FigureLegend />
            <p className="contrary-eval-note">
                Cross-encoder Hit@1 reaches 35.7% on satiric cases. Claude Opus 5.5 is strongest on anachronism (MRR 0.3125). GPT-4o uses n=23.
            </p>
        </div>
    );
}

function ProgressionFigure() {
    const metrics = [
        { id: "mrr", label: "MRR", color: "#60a5fa" },
        { id: "hit1", label: "Hit@1", color: "#f59e0b" },
        { id: "ndcg10", label: "nDCG@10", color: "#c084fc" },
    ] as const;
    const values = {
        baseline: { mrr: 0.2897, hit1: 0.1538, ndcg10: 0.122 },
        "bi-encoder": { mrr: 0.3122, hit1: 0.1923, ndcg10: 0.1261 },
        "cross-encoder": { mrr: 0.3635, hit1: 0.3077, ndcg10: 0.1421 },
    };
    const names = ["baseline", "bi-encoder", "cross-encoder"] as const;
    const labels = ["Baseline", "Bi-Encoder", "Cross-Encoder"];
    const left = 110;
    const top = 35;
    const width = 800;
    const height = 355;
    const max = 0.4;
    const x = (index: number) => left + (index * width) / 2;
    const y = (value: number) => top + height - (value / max) * height;
    return (
        <div className="contrary-eval-figure">
            <svg
                viewBox="0 0 980 475"
                role="img"
                aria-label="Baseline to bi-encoder to cross-encoder ablation progression"
            >
                {[0, 0.1, 0.2, 0.3, 0.4].map((value) => (
                    <g key={value}>
                        <line
                            x1={left}
                            y1={y(value)}
                            x2={left + width}
                            y2={y(value)}
                            className="chart-grid"
                        />
                        <text x={left - 14} y={y(value) + 4} className="chart-axis" textAnchor="end">
                            {value.toFixed(1)}
                        </text>
                    </g>
                ))}
                {metrics.map((metric) => {
                    const points = names.map((name, index) => `${x(index)},${y(values[name][metric.id])}`).join(" ");
                    return (
                        <g key={metric.id}>
                            <polyline
                                points={points}
                                fill="none"
                                stroke={metric.color}
                                strokeWidth="4"
                                strokeLinecap="round"
                                strokeLinejoin="round"
                            />
                            {names.map((name, index) => (
                                <g key={name}>
                                    <circle
                                        cx={x(index)}
                                        cy={y(values[name][metric.id])}
                                        r="7"
                                        fill={metric.color}
                                    >
                                        <title>{metric.label}: {values[name][metric.id].toFixed(4)}</title>
                                    </circle>
                                    <text
                                        x={x(index)}
                                        y={y(values[name][metric.id]) - 13}
                                        className="chart-bar-label"
                                        textAnchor="middle"
                                        fill={metric.color}
                                    >
                                        {values[name][metric.id].toFixed(4)}
                                    </text>
                                </g>
                            ))}
                        </g>
                    );
                })}
                {labels.map((label, index) => (
                    <text key={label} x={x(index)} y={top + height + 30} className="chart-axis" textAnchor="middle">
                        {label}
                    </text>
                ))}
                {metrics.map((metric, index) => (
                    <g key={metric.id}>
                        <line
                            x1={330 + index * 190}
                            y1={445}
                            x2={365 + index * 190}
                            y2={445}
                            stroke={metric.color}
                            strokeWidth="4"
                        />
                        <text x={375 + index * 190} y={450} className="chart-axis" fill={metric.color}>
                            {metric.label}
                        </text>
                    </g>
                ))}
            </svg>
            <div className="contrary-eval-callout">
                <strong>Row 1 → Row 3:</strong> MRR +25.5%, Hit@1 +100.0%, nDCG@10 +16.5%.
            </div>
            <p className="contrary-eval-note">
                Exact pool parity: 98 passages, 26 queries, mean 3.8, 3 zero-result queries, 0 errors.
            </p>
        </div>
    );
}

export default function ContraryEvaluationFigure({
    figure,
}: {
    figure: ContraryEvaluationFigureId;
}) {
    if (figure === "contrary-pareto") return <ParetoFrontierFigure />;
    if (figure === "contrary-slices") return <DiagnosticSliceFigure />;
    return <ProgressionFigure />;
}
