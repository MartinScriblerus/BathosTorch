"use client";

/**
 * Sense preference / assessment charts — fed from persistent feedback store
 * (JSONL now; same API shape for DB/cache user|public modes later).
 */

import { useEffect, useState } from "react";
import { Group } from "@visx/group";
import { Bar, LinePath } from "@visx/shape";
import { scaleBand, scaleLinear } from "@visx/scale";
import { AxisBottom, AxisLeft } from "@visx/axis";
import { curveMonotoneX } from "@visx/curve";
import { GET } from "../constants";
import { fetchData } from "../utils/utils";
import ChartFrame from "./ChartFrame";

const ink = "#e8ecf4";
const teal = "#1EB0B9";
const amber = "#4d6a9e";
const rose = "#c47878";
const sky = "#6b9ec4";
const mute = "rgba(232,236,244,0.45)";

export type FeedbackChartPayload = {
    ok?: boolean;
    n?: number;
    asks?: number;
    store?: string;
    mode?: string;
    note?: string;
    by_label?: { label: string; display: string; n: number }[];
    dismissed_sim_bins?: { label: string; n: number }[];
    works_dismissed?: { label: string; full?: string; n: number }[];
    rank_pressure?: { rank: number; too_high: number; too_low: number; n: number }[];
    cumulative?: {
        i: number;
        n: number;
        neg: number;
        rank_up: number;
        rank_down: number;
        ts?: string | null;
    }[];
    summary?: {
        negative?: number;
        rank_too_high?: number;
        rank_too_low?: number;
        mean_dismissed_sim?: number | null;
    };
};

function HBars({
    width,
    height,
    rows,
    color = teal,
    xLabel = "Count",
}: {
    width: number;
    height: number;
    rows: { label: string; n: number }[];
    color?: string;
    xLabel?: string;
}) {
    const margin = { top: 8, right: 28, bottom: 36, left: 108 };
    const xMax = Math.max(0, width - margin.left - margin.right);
    const yMax = Math.max(0, height - margin.top - margin.bottom);
    const y = scaleBand({
        domain: rows.map((r) => r.label),
        range: [0, yMax],
        padding: 0.28,
    });
    const x = scaleLinear({
        domain: [0, Math.max(1, ...rows.map((r) => r.n))],
        range: [0, xMax],
        nice: true,
    });

    return (
        <svg width={width} height={height} role="img">
            <Group left={margin.left} top={margin.top}>
                {rows.map((r) => (
                    <Group key={r.label}>
                        <Bar
                            x={0}
                            y={y(r.label)}
                            width={x(r.n)}
                            height={y.bandwidth()}
                            fill={color}
                            fillOpacity={0.85}
                        />
                        <text
                            x={x(r.n) + 6}
                            y={(y(r.label) || 0) + y.bandwidth() / 2}
                            dy="0.35em"
                            fill={ink}
                            fontSize={10}
                            fontFamily="var(--font-inter), system-ui, sans-serif"
                            opacity={0.75}
                        >
                            {r.n}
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
                    label={xLabel}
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

function VBars({
    width,
    height,
    bins,
    color = amber,
}: {
    width: number;
    height: number;
    bins: { label: string; n: number }[];
    color?: string;
}) {
    const margin = { top: 8, right: 12, bottom: 40, left: 36 };
    const xMax = Math.max(0, width - margin.left - margin.right);
    const yMax = Math.max(0, height - margin.top - margin.bottom);
    const x = scaleBand({
        domain: bins.map((b) => b.label),
        range: [0, xMax],
        padding: 0.2,
    });
    const y = scaleLinear({
        domain: [0, Math.max(1, ...bins.map((b) => b.n))],
        range: [yMax, 0],
        nice: true,
    });

    return (
        <svg width={width} height={height} role="img" aria-label="Similarity of dismissed">
            <Group left={margin.left} top={margin.top}>
                {bins.map((b) => (
                    <Bar
                        key={b.label}
                        x={x(b.label)}
                        y={y(b.n)}
                        width={x.bandwidth()}
                        height={yMax - y(b.n)}
                        fill={color}
                        fillOpacity={0.8}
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
                    label="MiniLM cosine (dismissed)"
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

function CumulativeLines({
    width,
    height,
    points,
}: {
    width: number;
    height: number;
    points: FeedbackChartPayload["cumulative"];
}) {
    const pts = points || [];
    const margin = { top: 12, right: 16, bottom: 36, left: 36 };
    const xMax = Math.max(0, width - margin.left - margin.right);
    const yMax = Math.max(0, height - margin.top - margin.bottom);
    const maxN = Math.max(1, ...pts.map((p) => p.n));
    const x = scaleLinear({
        domain: [1, Math.max(1, ...pts.map((p) => p.i))],
        range: [0, xMax],
    });
    const y = scaleLinear({
        domain: [0, maxN],
        range: [yMax, 0],
        nice: true,
    });

    return (
        <svg width={width} height={height} role="img" aria-label="Cumulative feedback">
            <Group left={margin.left} top={margin.top}>
                <LinePath
                    data={pts}
                    x={(d) => x(d.i)}
                    y={(d) => y(d.n)}
                    stroke={ink}
                    strokeWidth={1.5}
                    strokeOpacity={0.55}
                    curve={curveMonotoneX}
                />
                <LinePath
                    data={pts}
                    x={(d) => x(d.i)}
                    y={(d) => y(d.neg)}
                    stroke={rose}
                    strokeWidth={2}
                    curve={curveMonotoneX}
                />
                <LinePath
                    data={pts}
                    x={(d) => x(d.i)}
                    y={(d) => y(d.rank_up + d.rank_down)}
                    stroke={sky}
                    strokeWidth={2}
                    curve={curveMonotoneX}
                />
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
                />
                <AxisBottom
                    top={yMax}
                    scale={x}
                    numTicks={5}
                    stroke={mute}
                    tickStroke={mute}
                    tickLabelProps={() => ({
                        fill: mute,
                        fontSize: 10,
                        textAnchor: "middle" as const,
                        dy: 4,
                        fontFamily: "var(--font-inter), system-ui, sans-serif",
                    })}
                    label="Feedback events (store order)"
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

function RankPressure({
    width,
    height,
    rows,
}: {
    width: number;
    height: number;
    rows: { rank: number; too_high: number; too_low: number }[];
}) {
    const margin = { top: 8, right: 12, bottom: 40, left: 36 };
    const xMax = Math.max(0, width - margin.left - margin.right);
    const yMax = Math.max(0, height - margin.top - margin.bottom);
    const x = scaleBand({
        domain: rows.map((r) => `#${r.rank}`),
        range: [0, xMax],
        padding: 0.25,
    });
    const y = scaleLinear({
        domain: [
            0,
            Math.max(1, ...rows.map((r) => Math.max(r.too_high, r.too_low))),
        ],
        range: [yMax, 0],
        nice: true,
    });
    const bw = x.bandwidth();

    return (
        <svg width={width} height={height} role="img" aria-label="Rank pressure">
            <Group left={margin.left} top={margin.top}>
                {rows.map((r) => {
                    const key = `#${r.rank}`;
                    const cx = x(key) || 0;
                    return (
                        <Group key={key}>
                            <Bar
                                x={cx}
                                y={y(r.too_high)}
                                width={bw / 2 - 1}
                                height={yMax - y(r.too_high)}
                                fill={rose}
                                fillOpacity={0.85}
                            />
                            <Bar
                                x={cx + bw / 2 + 1}
                                y={y(r.too_low)}
                                width={bw / 2 - 1}
                                height={yMax - y(r.too_low)}
                                fill={sky}
                                fillOpacity={0.85}
                            />
                        </Group>
                    );
                })}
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
                    label="Position · ↓ too high · ↑ should be higher"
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

export default function FeedbackPrefsChart({
    ask,
    mode = "all",
    refreshKey = 0,
    scopeNote,
}: {
    /** Optional: filter store rows to this Ask. */
    ask?: string;
    /** local | public | all — DB will honor later; JSONL tags mode. */
    mode?: string;
    /** Bump after Not a match / ↑↓ so the figure refetches. */
    refreshKey?: number;
    scopeNote?: string;
}) {
    const [data, setData] = useState<FeedbackChartPayload | null>(null);
    const [error, setError] = useState("");
    const [loading, setLoading] = useState(true);

    useEffect(() => {
        let cancelled = false;
        (async () => {
            setLoading(true);
            setError("");
            try {
                const params: Record<string, string> = { view: "chart", mode };
                if (ask?.trim()) params.ask = ask.trim();
                const res = (await fetchData(
                    "scriblerus/feedback/sense",
                    GET,
                    params
                )) as FeedbackChartPayload;
                if (!cancelled) setData(res);
            } catch (e: any) {
                if (!cancelled) {
                    setError(e?.message || "Could not load feedback store.");
                    setData(null);
                }
            } finally {
                if (!cancelled) setLoading(false);
            }
        })();
        return () => {
            cancelled = true;
        };
    }, [ask, mode, refreshKey]);

    if (loading) {
        return (
            <p className="lab-panel-body" style={{ margin: 0, opacity: 0.6 }}>
                Loading preference store…
            </p>
        );
    }
    if (error) {
        return (
            <p className="lab-panel-body" style={{ margin: 0, color: "#c47878" }}>
                {error}
            </p>
        );
    }
    if (!data?.n) {
        return (
            <p className="lab-panel-body" style={{ margin: 0 }}>
                No feedback yet. Mark <em>Not a match</em> or nudge ↑↓ on Matches —
                those rows land in the preference store and appear here for tuning /
                exploration.
            </p>
        );
    }

    const labels = (data.by_label || []).map((r) => ({
        label: r.display || r.label,
        n: r.n,
    }));
    const works = (data.works_dismissed || []).map((r) => ({
        label: r.label,
        n: r.n,
    }));
    const mean = data.summary?.mean_dismissed_sim;

    return (
        <div className="space-y-3">
            <p className="lab-panel-body" style={{ marginBottom: 0 }}>
                {data.n} assessment{data.n === 1 ? "" : "s"}
                {data.asks ? ` · ${data.asks} Ask${data.asks === 1 ? "" : "s"}` : ""}
                {mean != null ? ` · mean dismissed Sense ${mean}` : ""}
                {data.store ? ` · store ${data.store}` : ""}
            </p>
            <p
                className="lab-panel-body"
                style={{ marginTop: 0, opacity: 0.7, fontSize: "0.78rem" }}
            >
                {scopeNote ||
                    data.note ||
                    "From your Not a match / rank prefs — same payload later for user or public exploration."}
            </p>

            <div className="grid gap-3" style={{ gridTemplateColumns: "1fr 1fr" }}>
                <div>
                    <p className="lab-kicker" style={{ marginBottom: "0.35rem" }}>
                        What you marked
                    </p>
                    <ChartFrame height={160}>
                        {({ width, height }) => (
                            <HBars
                                width={width}
                                height={height}
                                rows={labels}
                                color={teal}
                            />
                        )}
                    </ChartFrame>
                </div>
                <div>
                    <p className="lab-kicker" style={{ marginBottom: "0.35rem" }}>
                        Sense score when dismissed
                    </p>
                    <ChartFrame height={160}>
                        {({ width, height }) => (
                            <VBars
                                width={width}
                                height={height}
                                bins={data.dismissed_sim_bins || []}
                                color={amber}
                            />
                        )}
                    </ChartFrame>
                </div>
            </div>

            {(data.cumulative?.length || 0) > 1 ? (
                <div>
                    <p className="lab-kicker" style={{ marginBottom: "0.35rem" }}>
                        Running tally ·{" "}
                        <span style={{ color: rose }}>dismiss</span> ·{" "}
                        <span style={{ color: sky }}>rank prefs</span>
                    </p>
                    <ChartFrame height={150}>
                        {({ width, height }) => (
                            <CumulativeLines
                                width={width}
                                height={height}
                                points={data.cumulative}
                            />
                        )}
                    </ChartFrame>
                </div>
            ) : null}

            {(data.rank_pressure?.length || 0) > 0 ? (
                <div>
                    <p className="lab-kicker" style={{ marginBottom: "0.35rem" }}>
                        Where ranks get pushed
                    </p>
                    <ChartFrame height={150}>
                        {({ width, height }) => (
                            <RankPressure
                                width={width}
                                height={height}
                                rows={data.rank_pressure || []}
                            />
                        )}
                    </ChartFrame>
                </div>
            ) : null}

            {works.length > 0 ? (
                <div>
                    <p className="lab-kicker" style={{ marginBottom: "0.35rem" }}>
                        Works most often dismissed
                    </p>
                    <ChartFrame height={Math.min(220, 36 + works.length * 26)}>
                        {({ width, height }) => (
                            <HBars
                                width={width}
                                height={height}
                                rows={works}
                                color={rose}
                                xLabel="Dismissals"
                            />
                        )}
                    </ChartFrame>
                </div>
            ) : null}
        </div>
    );
}
