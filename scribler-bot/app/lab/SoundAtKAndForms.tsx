"use client";

import { Group } from "@visx/group";
import { LinePath, Bar } from "@visx/shape";
import { curveMonotoneX } from "@visx/curve";
import { scaleBand, scaleLinear, scaleOrdinal } from "@visx/scale";
import { AxisBottom, AxisLeft } from "@visx/axis";
import { GridRows } from "@visx/grid";
import { LegendOrdinal } from "@visx/legend";
import {
    RHYME_RARITY_MRR_EXEMPLAR,
    SENSE_STRATA_MRR_EXEMPLAR,
    SOUND_AT_K_EXEMPLAR,
} from "./data";
import ChartFrame from "./ChartFrame";

const ink = "#e8ecf4";
const brass = "#d4af6e";
const teal = "#3d9b8f";
const mist = "#8aa0c8";
const mute = "rgba(232,236,244,0.45)";

function SoundAtK({ width, height }: { width: number; height: number }) {
    const margin = { top: 8, right: 16, bottom: 44, left: 48 };
    const xMax = Math.max(0, width - margin.left - margin.right);
    const yMax = Math.max(0, height - margin.top - margin.bottom);
    const data = SOUND_AT_K_EXEMPLAR;

    const x = scaleLinear({ domain: [1, 10], range: [0, xMax] });
    const y = scaleLinear({ domain: [0, 1], range: [yMax, 0] });

    const series = [
        { key: "defaults" as const, color: mist, label: "CMU defaults" },
        { key: "chicagoPrior" as const, color: teal, label: "Chicago couplet prior" },
        { key: "calibrated" as const, color: brass, label: "Calibrated + rarity" },
    ];

    return (
        <div>
            <LegendOrdinal
                scale={scaleOrdinal({
                    domain: series.map((s) => s.label),
                    range: series.map((s) => s.color),
                })}
                direction="row"
                labelMargin="0 14px 0 0"
                shapeMargin="0 6px 0 0"
                style={{
                    display: "flex",
                    flexWrap: "wrap",
                    fontSize: 11,
                    color: ink,
                    fontFamily: "var(--font-inter), system-ui, sans-serif",
                    marginBottom: 8,
                    marginLeft: margin.left,
                }}
            />
            <svg width={width} height={height} role="img" aria-label="Sound recall at k exemplar">
                <Group left={margin.left} top={margin.top}>
                    <GridRows scale={y} width={xMax} stroke="rgba(212,175,110,0.1)" numTicks={5} />
                    {series.map((s) => (
                        <LinePath
                            key={s.key}
                            data={data}
                            x={(d) => x(d.k)}
                            y={(d) => y(d[s.key])}
                            curve={curveMonotoneX}
                            stroke={s.color}
                            strokeWidth={s.key === "calibrated" ? 2.5 : 2}
                            strokeDasharray={s.key === "defaults" ? "5 4" : undefined}
                        />
                    ))}
                    {series.map((s) =>
                        data.map((d) => (
                            <circle
                                key={`${s.key}-${d.k}`}
                                cx={x(d.k)}
                                cy={y(d[s.key])}
                                r={d.k <= 5 ? 4 : 3}
                                fill={s.color}
                            />
                        )),
                    )}
                    <AxisLeft
                        scale={y}
                        numTicks={5}
                        stroke={mute}
                        tickStroke={mute}
                        tickFormat={(v) => `${Math.round(Number(v) * 100)}%`}
                        tickLabelProps={() => ({
                            fill: mute,
                            fontSize: 10,
                            textAnchor: "end" as const,
                            dx: -4,
                            dy: 3,
                            fontFamily: "var(--font-inter), system-ui, sans-serif",
                        })}
                        label="Recall@k · same_poem pool"
                        labelOffset={34}
                        labelProps={{
                            fill: mute,
                            fontSize: 11,
                            textAnchor: "middle",
                            fontFamily: "var(--font-inter), system-ui, sans-serif",
                        }}
                    />
                    <AxisBottom
                        top={yMax}
                        scale={x}
                        tickValues={[1, 3, 5, 10]}
                        stroke={mute}
                        tickStroke={mute}
                        tickLabelProps={() => ({
                            fill: mute,
                            fontSize: 10,
                            textAnchor: "middle" as const,
                            dy: 4,
                            fontFamily: "var(--font-inter), system-ui, sans-serif",
                        })}
                        label="k (1/3/5 headline · 10 FP audit)"
                        labelOffset={28}
                        labelProps={{
                            fill: mute,
                            fontSize: 11,
                            textAnchor: "middle",
                            fontFamily: "var(--font-inter), system-ui, sans-serif",
                        }}
                    />
                </Group>
            </svg>
        </div>
    );
}

function StrataBars({
    width,
    height,
    data,
    label,
}: {
    width: number;
    height: number;
    data: { band: string; mrr: number }[];
    label: string;
}) {
    const margin = { top: 8, right: 8, bottom: 28, left: 36 };
    const xMax = Math.max(0, width - margin.left - margin.right);
    const yMax = Math.max(0, height - margin.top - margin.bottom);
    const x = scaleBand({
        domain: data.map((d) => d.band),
        range: [0, xMax],
        padding: 0.3,
    });
    const y = scaleLinear({ domain: [0, 1], range: [yMax, 0] });

    return (
        <svg width={width} height={height} role="img" aria-label={label}>
            <Group left={margin.left} top={margin.top}>
                {data.map((d, i) => (
                    <Bar
                        key={d.band}
                        x={x(d.band)}
                        y={y(d.mrr)}
                        width={x.bandwidth()}
                        height={yMax - y(d.mrr)}
                        fill={i === data.length - 1 ? brass : teal}
                        fillOpacity={0.85}
                        rx={2}
                    />
                ))}
                <AxisBottom
                    top={yMax}
                    scale={x}
                    stroke={mute}
                    tickStroke={mute}
                    tickLabelProps={() => ({
                        fill: mute,
                        fontSize: 10,
                        textAnchor: "middle" as const,
                        dy: 4,
                        fontFamily: "var(--font-inter), system-ui, sans-serif",
                    })}
                />
                <AxisLeft
                    scale={y}
                    numTicks={3}
                    stroke={mute}
                    tickStroke={mute}
                    tickFormat={(v) => Number(v).toFixed(1)}
                    tickLabelProps={() => ({
                        fill: mute,
                        fontSize: 9,
                        textAnchor: "end" as const,
                        dx: -3,
                        dy: 3,
                        fontFamily: "var(--font-inter), system-ui, sans-serif",
                    })}
                />
            </Group>
        </svg>
    );
}

export default function SoundAtKAndForms() {
    return (
        <div className="space-y-4">
            <ChartFrame height={240}>
                {({ width, height }) => <SoundAtK width={width} height={height} />}
            </ChartFrame>
            <div className="grid gap-3" style={{ gridTemplateColumns: "1fr 1fr" }}>
                <div>
                    <p
                        className="text-[0.68rem] mb-1 opacity-55"
                        style={{ fontFamily: "var(--font-inter), system-ui, sans-serif" }}
                    >
                        How often Sound finds a rhyme partner, by Sense relation
                    </p>
                    <ChartFrame height={120}>
                        {({ width, height }) => (
                            <StrataBars
                                width={width}
                                height={height}
                                data={SENSE_STRATA_MRR_EXEMPLAR}
                                label="Sense strata MRR"
                            />
                        )}
                    </ChartFrame>
                </div>
                <div>
                    <p
                        className="text-[0.68rem] mb-1 opacity-55"
                        style={{ fontFamily: "var(--font-inter), system-ui, sans-serif" }}
                    >
                        Common end-chimes vs rarer ones (Chicago classes)
                    </p>
                    <ChartFrame height={120}>
                        {({ width, height }) => (
                            <StrataBars
                                width={width}
                                height={height}
                                data={RHYME_RARITY_MRR_EXEMPLAR}
                                label="Rhyme rarity MRR"
                            />
                        )}
                    </ChartFrame>
                </div>
            </div>
        </div>
    );
}
