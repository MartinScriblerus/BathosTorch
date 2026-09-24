"use client";

import { Group } from "@visx/group";
import { Bar } from "@visx/shape";
import { scaleBand, scaleLinear } from "@visx/scale";
import { AxisBottom, AxisLeft } from "@visx/axis";
import { COUPLET_PRESSURE } from "./data";
import ChartFrame from "./ChartFrame";

const ink = "#e8ecf4";
const brass = "#d4af6e";
const teal = "#3d9b8f";
const mute = "rgba(232,236,244,0.45)";

function Chart({ width, height }: { width: number; height: number }) {
    const margin = { top: 16, right: 24, bottom: 40, left: 88 };
    const xMax = Math.max(0, width - margin.left - margin.right);
    const yMax = Math.max(0, height - margin.top - margin.bottom);
    const data = [...COUPLET_PRESSURE].sort((a, b) => b.aaRate - a.aaRate);

    const y = scaleBand({
        domain: data.map((d) => d.label),
        range: [0, yMax],
        padding: 0.28,
    });
    const x = scaleLinear({ domain: [0, 1], range: [0, xMax], nice: true });

    return (
        <svg width={width} height={height} role="img" aria-label="Couplet pressure by author">
            <Group left={margin.left} top={margin.top}>
                {[0.25, 0.5, 0.75, 1].map((t) => (
                    <line
                        key={t}
                        x1={x(t)}
                        x2={x(t)}
                        y1={0}
                        y2={yMax}
                        stroke="rgba(212,175,110,0.12)"
                    />
                ))}
                {data.map((d) => {
                    const augustan = d.era === "Augustan";
                    return (
                        <Group key={d.author}>
                            <Bar
                                x={0}
                                y={y(d.label)}
                                width={x(d.aaRate)}
                                height={y.bandwidth()}
                                fill={augustan ? brass : teal}
                                fillOpacity={augustan ? 0.92 : 0.55}
                                rx={2}
                            />
                            <text
                                x={x(d.aaRate) + 8}
                                y={(y(d.label) ?? 0) + y.bandwidth() / 2}
                                dy="0.35em"
                                fill={ink}
                                fontSize={11}
                                fontFamily="var(--font-inter), system-ui, sans-serif"
                            >
                                {(d.aaRate * 100).toFixed(0)}% · {d.stanzas} stanzas
                            </text>
                        </Group>
                    );
                })}
                <AxisLeft
                    scale={y}
                    stroke={mute}
                    tickStroke={mute}
                    tickLabelProps={() => ({
                        fill: ink,
                        fontSize: 12,
                        textAnchor: "end" as const,
                        dx: -4,
                        dy: 3,
                        fontFamily: "var(--font-garamond), Garamond, serif",
                    })}
                />
                <AxisBottom
                    top={yMax}
                    scale={x}
                    numTicks={5}
                    stroke={mute}
                    tickStroke={mute}
                    tickFormat={(v) => `${Math.round(Number(v) * 100)}%`}
                    tickLabelProps={() => ({
                        fill: mute,
                        fontSize: 10,
                        textAnchor: "middle" as const,
                        dy: 4,
                        fontFamily: "var(--font-inter), system-ui, sans-serif",
                    })}
                    label="Adjacent couplet density (AA / BB / …)"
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
    );
}

export default function CoupletPressureChart({ height = 280 }: { height?: number }) {
    return (
        <ChartFrame height={height}>
            {({ width, height: h }) => <Chart width={width} height={h} />}
        </ChartFrame>
    );
}
