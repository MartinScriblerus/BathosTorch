"use client";

import { Group } from "@visx/group";
import { Bar } from "@visx/shape";
import { scaleBand, scaleLinear } from "@visx/scale";
import { AxisBottom, AxisLeft } from "@visx/axis";
import {
    CROSS_CHANNEL_EXEMPLAR,
    EXPECTED_RHYME_CLASSES,
    RARE_RHYME_SAMPLES,
} from "./data";
import ChartFrame from "./ChartFrame";

const ink = "#e8ecf4";
const brass = "#233b74";
const teal = "#1EB0B9";
const mist = "#8aa0c8";
const mute = "rgba(232,236,244,0.45)";

function ExpectedClasses({ width, height }: { width: number; height: number }) {
    const margin = { top: 8, right: 16, bottom: 36, left: 120 };
    const xMax = Math.max(0, width - margin.left - margin.right);
    const yMax = Math.max(0, height - margin.top - margin.bottom);
    const data = EXPECTED_RHYME_CLASSES;
    const y = scaleBand({
        domain: data.map((d) => d.klass),
        range: [0, yMax],
        padding: 0.28,
    });
    const x = scaleLinear({
        domain: [0, Math.max(...data.map((d) => d.n))],
        range: [0, xMax],
        nice: true,
    });

    return (
        <svg width={width} height={height} role="img" aria-label="Expected rhyme classes">
            <Group left={margin.left} top={margin.top}>
                {data.map((d) => (
                    <Group key={d.klass}>
                        <Bar
                            x={0}
                            y={y(d.klass)}
                            width={x(d.n)}
                            height={y.bandwidth()}
                            fill={brass}
                            fillOpacity={0.85}
                        />
                        <text
                            x={x(d.n) + 6}
                            y={(y(d.klass) || 0) + y.bandwidth() / 2}
                            dy="0.35em"
                            fill={ink}
                            fontSize={10}
                            opacity={0.7}
                            fontFamily="var(--font-inter), system-ui, sans-serif"
                        >
                            {d.n}
                        </text>
                    </Group>
                ))}
                <AxisLeft
                    scale={y}
                    stroke={mute}
                    tickStroke={mute}
                    tickLabelProps={() => ({
                        fill: mute,
                        fontSize: 10,
                        textAnchor: "end" as const,
                        dx: -4,
                        dy: 3,
                        fontFamily: "var(--font-inter), system-ui, sans-serif",
                    })}
                />
                <AxisBottom
                    top={yMax}
                    scale={x}
                    numTicks={4}
                    stroke={mute}
                    tickStroke={mute}
                    tickLabelProps={() => ({
                        fill: mute,
                        fontSize: 10,
                        textAnchor: "middle" as const,
                        dy: 4,
                        fontFamily: "var(--font-inter), system-ui, sans-serif",
                    })}
                    label="Class size (Pope gold · illustrative)"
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

function CrossChannel({ width, height }: { width: number; height: number }) {
    const margin = { top: 28, right: 16, bottom: 40, left: 48 };
    const xMax = Math.max(0, width - margin.left - margin.right);
    const yMax = Math.max(0, height - margin.top - margin.bottom);
    const data = CROSS_CHANNEL_EXEMPLAR;
    const x = scaleBand({
        domain: data.map((d) => d.pool),
        range: [0, xMax],
        padding: 0.35,
    });
    const y = scaleLinear({ domain: [0, 1], range: [yMax, 0] });
    const inner = scaleBand({
        domain: ["sense", "sound"],
        range: [0, x.bandwidth()],
        padding: 0.15,
    });

    return (
        <svg width={width} height={height} role="img" aria-label="Sense versus Sound on Sound gold">
            <text
                x={margin.left}
                y={16}
                fill={mute}
                fontSize={10}
                fontFamily="var(--font-inter), system-ui, sans-serif"
            >
                <tspan fill={mist}>Sense@3</tspan>
                {" · "}
                <tspan fill={teal}>Sound@3</tspan>
                {" on Sound gold — channels stay separate"}
            </text>
            <Group left={margin.left} top={margin.top}>
                {data.map((d) => (
                    <Group key={d.pool} left={x(d.pool)}>
                        <Bar
                            x={inner("sense")}
                            y={y(d.senseAt3)}
                            width={inner.bandwidth()}
                            height={yMax - y(d.senseAt3)}
                            fill={mist}
                        />
                        <Bar
                            x={inner("sound")}
                            y={y(d.soundAt3)}
                            width={inner.bandwidth()}
                            height={yMax - y(d.soundAt3)}
                            fill={teal}
                        />
                    </Group>
                ))}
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
                />
                <AxisBottom
                    top={yMax}
                    scale={x}
                    stroke={mute}
                    tickStroke={mute}
                    tickLabelProps={() => ({
                        fill: mute,
                        fontSize: 9,
                        textAnchor: "middle" as const,
                        dy: 4,
                        fontFamily: "var(--font-inter), system-ui, sans-serif",
                    })}
                />
            </Group>
        </svg>
    );
}

export default function RhymeAndCrossCharts() {
    return (
        <div className="space-y-4">
            <div>
                <p
                    className="text-[0.68rem] mb-1 opacity-55"
                    style={{ fontFamily: "var(--font-inter), system-ui, sans-serif" }}
                >
                    Expected rhyme classes (soft prior) · rare samples:{" "}
                    {RARE_RHYME_SAMPLES.map(([a, b]) => `${a}/${b}`).join(", ")}
                </p>
                <ChartFrame height={200}>
                    {({ width, height }) => <ExpectedClasses width={width} height={height} />}
                </ChartFrame>
            </div>
            <ChartFrame height={200}>
                {({ width, height }) => <CrossChannel width={width} height={height} />}
            </ChartFrame>
        </div>
    );
}
