"use client";

import { Group } from "@visx/group";
import { AreaClosed, LinePath, Bar } from "@visx/shape";
import { curveMonotoneX } from "@visx/curve";
import { scaleBand, scaleLinear } from "@visx/scale";
import { AxisBottom, AxisLeft } from "@visx/axis";
import { GridRows } from "@visx/grid";
import { POPE_SCHEME_LENGTHS, POPE_TOP_SCHEMES } from "./data";
import ChartFrame from "./ChartFrame";

const ink = "#e8ecf4";
const brass = "#d4af6e";
const mute = "rgba(232,236,244,0.45)";

function Chart({ width, height }: { width: number; height: number }) {
    const margin = { top: 20, right: 16, bottom: 44, left: 44 };
    const xMax = Math.max(0, width - margin.left - margin.right);
    const yMax = Math.max(0, height - margin.top - margin.bottom);
    const data = POPE_SCHEME_LENGTHS;
    const maxY = Math.max(...data.map((d) => d.stanzas));

    const x = scaleBand({
        domain: data.map((d) => String(d.length)),
        range: [0, xMax],
        padding: 0.2,
    });
    const y = scaleLinear({ domain: [0, maxY * 1.1], range: [yMax, 0], nice: true });

    return (
        <svg width={width} height={height} role="img" aria-label="Pope scheme lengths">
            <defs>
                <linearGradient id="popeSpineFill" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor={brass} stopOpacity={0.55} />
                    <stop offset="100%" stopColor={brass} stopOpacity={0.05} />
                </linearGradient>
            </defs>
            <Group left={margin.left} top={margin.top}>
                <GridRows
                    scale={y}
                    width={xMax}
                    stroke="rgba(212,175,110,0.1)"
                    numTicks={4}
                />
                <AreaClosed
                    data={data}
                    x={(d) => (x(String(d.length)) ?? 0) + x.bandwidth() / 2}
                    y={(d) => y(d.stanzas)}
                    yScale={y}
                    curve={curveMonotoneX}
                    fill="url(#popeSpineFill)"
                />
                <LinePath
                    data={data}
                    x={(d) => (x(String(d.length)) ?? 0) + x.bandwidth() / 2}
                    y={(d) => y(d.stanzas)}
                    curve={curveMonotoneX}
                    stroke={brass}
                    strokeWidth={2}
                />
                {data.map((d) => (
                    <Bar
                        key={d.length}
                        x={x(String(d.length))}
                        y={y(d.stanzas)}
                        width={x.bandwidth()}
                        height={yMax - y(d.stanzas)}
                        fill={brass}
                        fillOpacity={0.2}
                    />
                ))}
                <AxisLeft
                    scale={y}
                    numTicks={4}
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
                    label="Stanzas"
                    labelOffset={28}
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
                    stroke={mute}
                    tickStroke={mute}
                    tickLabelProps={() => ({
                        fill: mute,
                        fontSize: 10,
                        textAnchor: "middle" as const,
                        dy: 4,
                        fontFamily: "var(--font-inter), system-ui, sans-serif",
                    })}
                    label="End-words per gold stanza (Pope)"
                    labelOffset={32}
                    labelProps={{
                        fill: mute,
                        fontSize: 11,
                        textAnchor: "middle",
                        fontFamily: "var(--font-inter), system-ui, sans-serif",
                    }}
                />
            </Group>
            <text
                x={margin.left}
                y={14}
                fill={ink}
                fontSize={11}
                fontFamily="var(--font-inter), system-ui, sans-serif"
                opacity={0.7}
            >
                Dominant schemes:{" "}
                {POPE_TOP_SCHEMES.slice(0, 3)
                    .map((s) => `${s.scheme} (${s.count})`)
                    .join(" · ")}
            </text>
        </svg>
    );
}

export default function PopeSpineChart({ height = 280 }: { height?: number }) {
    return (
        <ChartFrame height={height}>
            {({ width, height: h }) => <Chart width={width} height={h} />}
        </ChartFrame>
    );
}
