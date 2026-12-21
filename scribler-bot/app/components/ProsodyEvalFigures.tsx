"use client";

/**
 * Ridge v4 prosody evaluation — Figures catalog.
 * Live visx charts from the locked matched-sample and LOPO numbers.
 */

import { Group } from "@visx/group";
import { Bar, LinePath } from "@visx/shape";
import { scaleBand, scaleLinear, scaleLog, scalePoint } from "@visx/scale";
import { AxisBottom, AxisLeft } from "@visx/axis";
import { GridRows } from "@visx/grid";
import ChartFrame from "../lab/ChartFrame";

const teal = "#1EB0B9";
const brass = "#4d6a9e";
const amber = "#c4a46a";
const mute = "rgba(232,236,244,0.55)";
const grid = "rgba(30,176,185,0.12)";
const font = "var(--font-inter), system-ui, sans-serif";

const MATCHED_SAMPLE = [
    { policy: "Defaults", rhymeIn: 0.8929, rhymeOut: 0.6028 },
    { policy: "Calibrated", rhymeIn: 0.8862, rhymeOut: 0.5604 },
    { policy: "Ridge v4", rhymeIn: 0.8819, rhymeOut: 0.4659 },
    { policy: "gpt-4o-mini", rhymeIn: 0.8615, rhymeOut: 0.8615 },
];

const FEATURE_WEIGHTS = [
    { key: "End rhyme", weight: 0.897677 },
    { key: "Caesura", weight: 0.358206 },
    { key: "Unique rhythm", weight: 0.207925 },
    { key: "Contour", weight: 0.123829 },
    { key: "Rare coverage", weight: 0.076959 },
    { key: "Onset", weight: 0.042025 },
    { key: "Phone bag", weight: 0.025564 },
    { key: "Repeat", weight: 0.021 },
    { key: "Enjambment", weight: 0.017951 },
    { key: "Consonance", weight: 0.013234 },
    { key: "Vowel", weight: 0.008848 },
    { key: "Demotions", weight: -0.033388 },
    { key: "Phone bigram", weight: -0.130228 },
];

/** Line counts from the desk Sound corpus. Shortest held-out poem first. */
const LOPO = [
    { poem: "Essay on Criticism", lines: 47, mrr: 0.7252, sound5: 0.5103 },
    { poem: "Swift Shower", lines: 63, mrr: 0.8207, sound5: 0.6175 },
    { poem: "Shepherd Prologue", lines: 96, mrr: 0.6092, sound5: 0.6389 },
    { poem: "Shepherd Monday", lines: 146, mrr: 0.625, sound5: 0.6848 },
    { poem: "Rape of the Lock", lines: 148, mrr: 0.6443, sound5: 0.5708 },
    { poem: "Arbuthnot", lines: 419, mrr: 0.4217, sound5: 0.3748 },
    { poem: "Addison", lines: 476, mrr: 0.3926, sound5: 0.4863 },
];

const TABLE_ROWS = [
    { policy: "Defaults", mrr: "0.893", sound5: "0.971", ndcg: "0.738", sec: "0.013" },
    { policy: "Calibrated", mrr: "0.886", sound5: "0.986", ndcg: "0.797", sec: "0.012" },
    { policy: "Ridge v4", mrr: "0.882", sound5: "0.979", ndcg: "0.800", sec: "0.014" },
    { policy: "gpt-4o-mini", mrr: "0.862", sound5: "1.000", ndcg: "0.841", sec: "1.251" },
];

const PARETO = [
    { policy: "Defaults", mrr: 0.8929, ms: 13, color: teal, labelDx: 78, labelDy: -16 },
    { policy: "Calibrated", mrr: 0.8862, ms: 12, color: brass, labelDx: 86, labelDy: 4 },
    { policy: "Ridge v4", mrr: 0.8819, ms: 14, color: "#7dd3c7", labelDx: 78, labelDy: 22 },
    { policy: "gpt-4o-mini", mrr: 0.8615, ms: 1251, color: amber, labelDx: 0, labelDy: -12 },
];

function tickProps() {
    return {
        fill: mute,
        fontSize: 10,
        fontFamily: font,
    };
}

function AblationChart({ width, height }: { width: number; height: number }) {
    const margin = { top: 28, right: 16, bottom: 42, left: 44 };
    const xMax = Math.max(0, width - margin.left - margin.right);
    const yMax = Math.max(0, height - margin.top - margin.bottom);
    const x = scaleBand({
        domain: MATCHED_SAMPLE.map((d) => d.policy),
        range: [0, xMax],
        padding: 0.28,
    });
    const inner = scaleBand({
        domain: ["rhymeIn", "rhymeOut"],
        range: [0, x.bandwidth()],
        padding: 0.12,
    });
    const y = scaleLinear({ domain: [0, 1], range: [yMax, 0] });

    return (
        <svg width={width} height={height} role="img" aria-label="Rhyme-in versus rhyme-out Sound ranking">
            <text x={margin.left} y={16} fill={mute} fontSize={10} fontFamily={font}>
                <tspan fill={teal}>Rhyme-in</tspan>
                {" · "}
                <tspan fill={amber}>Rhyme-out; gpt-4o-mini bar is the same rhyme-in score</tspan>
            </text>
            <Group left={margin.left} top={margin.top}>
                <GridRows scale={y} width={xMax} stroke={grid} numTicks={5} />
                {MATCHED_SAMPLE.map((row) => {
                    const left = x(row.policy) || 0;
                    return (
                        <Group key={row.policy}>
                            <Bar
                                x={left + (inner("rhymeIn") || 0)}
                                y={y(row.rhymeIn)}
                                width={inner.bandwidth()}
                                height={yMax - y(row.rhymeIn)}
                                fill={teal}
                            />
                            <Bar
                                x={left + (inner("rhymeOut") || 0)}
                                y={y(row.rhymeOut)}
                                width={inner.bandwidth()}
                                height={yMax - y(row.rhymeOut)}
                                fill={amber}
                            />
                        </Group>
                    );
                })}
                <AxisLeft
                    scale={y}
                    numTicks={5}
                    stroke={mute}
                    tickStroke={mute}
                    tickLabelProps={() => ({ ...tickProps(), textAnchor: "end", dx: -4, dy: 3 })}
                />
                <AxisBottom
                    top={yMax}
                    scale={x}
                    stroke={mute}
                    tickStroke={mute}
                    tickLabelProps={() => ({ ...tickProps(), textAnchor: "middle", dy: 4 })}
                />
            </Group>
        </svg>
    );
}

function WeightsChart({ width, height }: { width: number; height: number }) {
    const margin = { top: 12, right: 28, bottom: 36, left: 108 };
    const xMax = Math.max(0, width - margin.left - margin.right);
    const yMax = Math.max(0, height - margin.top - margin.bottom);
    const y = scaleBand({
        domain: FEATURE_WEIGHTS.map((d) => d.key),
        range: [0, yMax],
        padding: 0.22,
    });
    const x = scaleLinear({
        domain: [-0.2, 1],
        range: [0, xMax],
    });
    const zero = x(0);

    return (
        <svg width={width} height={height} role="img" aria-label="Ridge v4 feature weights">
            <Group left={margin.left} top={margin.top}>
                <line x1={zero} x2={zero} y1={0} y2={yMax} stroke={mute} />
                {FEATURE_WEIGHTS.map((row) => {
                    const top = y(row.key) || 0;
                    const x0 = Math.min(zero, x(row.weight));
                    return (
                        <Bar
                            key={row.key}
                            x={x0}
                            y={top}
                            width={Math.abs(x(row.weight) - zero)}
                            height={y.bandwidth()}
                            fill={row.weight < 0 ? "#c47878" : brass}
                        />
                    );
                })}
                <AxisLeft
                    scale={y}
                    stroke={mute}
                    tickStroke={mute}
                    tickLabelProps={() => ({ ...tickProps(), textAnchor: "end", dx: -4, dy: 3 })}
                />
                <AxisBottom
                    top={yMax}
                    scale={x}
                    numTicks={5}
                    stroke={mute}
                    tickStroke={mute}
                    tickLabelProps={() => ({ ...tickProps(), textAnchor: "middle", dy: 4 })}
                />
            </Group>
        </svg>
    );
}

function ParetoChart({ width, height }: { width: number; height: number }) {
    const margin = { top: 28, right: 24, bottom: 46, left: 48 };
    const xMax = Math.max(0, width - margin.left - margin.right);
    const yMax = Math.max(0, height - margin.top - margin.bottom);
    const x = scaleLog({
        domain: [8, 2000],
        range: [0, xMax],
    });
    const y = scaleLinear({ domain: [0.84, 0.91], range: [yMax, 0] });

    return (
        <svg width={width} height={height} role="img" aria-label="Sound MRR versus query latency">
            <text x={margin.left} y={16} fill={mute} fontSize={10} fontFamily={font}>
                Higher MRR and lower latency sit toward the upper left
            </text>
            <Group left={margin.left} top={margin.top}>
                <GridRows scale={y} width={xMax} stroke={grid} numTicks={4} />
                {PARETO.map((row) => {
                    const cx = x(row.ms);
                    const cy = y(row.mrr);
                    return (
                        <g key={row.policy}>
                            <circle cx={cx} cy={cy} r={6} fill={row.color} />
                            <text
                                x={cx + row.labelDx}
                                y={cy + row.labelDy}
                                fill={row.color}
                                fontSize={10}
                                fontFamily={font}
                                textAnchor={row.labelDx ? "start" : "middle"}
                            >
                                {row.policy} {row.mrr.toFixed(3)}
                            </text>
                        </g>
                    );
                })}
                <AxisLeft
                    scale={y}
                    numTicks={4}
                    stroke={mute}
                    tickStroke={mute}
                    tickLabelProps={() => ({ ...tickProps(), textAnchor: "end", dx: -4, dy: 3 })}
                />
                <AxisBottom
                    top={yMax}
                    scale={x}
                    tickValues={[10, 100, 1000]}
                    tickFormat={(value) => `${value} ms`}
                    stroke={mute}
                    tickStroke={mute}
                    tickLabelProps={() => ({ ...tickProps(), textAnchor: "middle", dy: 4 })}
                />
            </Group>
        </svg>
    );
}

function LopoChart({ width, height }: { width: number; height: number }) {
    const margin = { top: 28, right: 22, bottom: 112, left: 112 };
    const xMax = Math.max(0, width - margin.left - margin.right);
    const yMax = Math.max(0, height - margin.top - margin.bottom);
    const x = scalePoint({
        domain: LOPO.map((d) => d.poem),
        range: [0, xMax],
        padding: 0.4,
    });
    const y = scaleLinear({ domain: [0, 1], range: [yMax, 0] });

    return (
        <svg width={width} height={height} role="img" aria-label="Leave-one-poem-out Sound generalization">
            <text x={margin.left} y={16} fill={mute} fontSize={10} fontFamily={font}>
                <tspan fill={teal}>MRR</tspan>
                {" · "}
                <tspan fill={amber}>Sound@5</tspan>
            </text>
            <Group left={margin.left} top={margin.top}>
                <GridRows scale={y} width={xMax} stroke={grid} numTicks={5} />
                <LinePath
                    data={LOPO}
                    x={(d) => x(d.poem) || 0}
                    y={(d) => y(d.mrr)}
                    stroke={teal}
                    strokeWidth={2}
                />
                <LinePath
                    data={LOPO}
                    x={(d) => x(d.poem) || 0}
                    y={(d) => y(d.sound5)}
                    stroke={amber}
                    strokeWidth={2}
                />
                {LOPO.map((row) => (
                    <g key={row.poem}>
                        <circle cx={x(row.poem)} cy={y(row.mrr)} r={3.5} fill={teal} />
                        <circle cx={x(row.poem)} cy={y(row.sound5)} r={3.5} fill={amber} />
                    </g>
                ))}
                <AxisLeft
                    scale={y}
                    numTicks={5}
                    stroke={mute}
                    tickStroke={mute}
                    tickLabelProps={() => ({ ...tickProps(), textAnchor: "end", dx: -4, dy: 3 })}
                />
                <AxisBottom
                    top={yMax}
                    scale={x}
                    stroke={mute}
                    tickStroke={mute}
                    tickFormat={(value) => {
                        const row = LOPO.find((d) => d.poem === value);
                        return row ? `${row.lines} lines · ${row.poem}` : String(value);
                    }}
                    tickLabelProps={() => ({
                        ...tickProps(),
                        textAnchor: "end",
                        angle: -35,
                        dy: 2,
                        dx: -2,
                    })}
                />
            </Group>
        </svg>
    );
}

export default function ProsodyEvalFigures() {
    return (
        <div className="prosody-eval-figures">
            <div className="train-prosody-eval-table-wrap">
                <p className="train-prosody-eval-table-kicker">
                    gpt-4o-mini vs local Sound rankers
                </p>
                <table className="train-prosody-eval-table">
                    <thead>
                        <tr>
                            <th>Policy</th>
                            <th>MRR</th>
                            <th>Sound@5</th>
                            <th>nDCG@5</th>
                            <th>s/query</th>
                        </tr>
                    </thead>
                    <tbody>
                        {TABLE_ROWS.map((row) => (
                            <tr key={row.policy}>
                                <td>{row.policy}</td>
                                <td>{row.mrr}</td>
                                <td>{row.sound5}</td>
                                <td>{row.ndcg}</td>
                                <td>{row.sec}</td>
                            </tr>
                        ))}
                    </tbody>
                </table>
                <p className="train-prosody-eval-note">
                    Matched sample: n=140 queries, pool of 12. The LLM row is
                    openai/gpt-4o-mini via OpenRouter. Local rankers lead MRR and
                    are about 90× faster. gpt-4o-mini leads nDCG@5 on this small
                    pool. Full 7-poem leave-one-poem-out is the generalization
                    chart below.
                </p>
            </div>

            <figure className="train-prosody-eval-card">
                <ChartFrame height={280}>
                    {({ width, height }) => <ParetoChart width={width} height={height} />}
                </ChartFrame>
                <figcaption>
                    Pareto view of matched-sample MRR against query latency. Local
                    rankers sit upper-left of gpt-4o-mini.
                </figcaption>
            </figure>

            <figure className="train-prosody-eval-card">
                <ChartFrame height={280}>
                    {({ width, height }) => <AblationChart width={width} height={height} />}
                </ChartFrame>
                <figcaption>
                    Rhyme-in vs rhyme-out on the matched sample. The gpt-4o-mini
                    orange bar repeats its rhyme-in score.
                </figcaption>
            </figure>

            <figure className="train-prosody-eval-card">
                <ChartFrame height={340}>
                    {({ width, height }) => <WeightsChart width={width} height={height} />}
                </ChartFrame>
                <figcaption>Learned feature weights from the full 7-poem Ridge fit.</figcaption>
            </figure>

            <figure className="train-prosody-eval-card">
                <ChartFrame height={340}>
                    {({ width, height }) => <LopoChart width={width} height={height} />}
                </ChartFrame>
                <figcaption>
                    7-poem leave-one-poem-out generalization, rhyme-in. Poems run
                    left to right by sample length, shortest to longest. The two
                    longest held-out works, Arbuthnot and Addison, sit at the low
                    end of the MRR line.
                </figcaption>
            </figure>
        </div>
    );
}
