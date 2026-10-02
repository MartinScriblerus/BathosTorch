"use client";

/**
 * Paths the research graph opened but did not hold — visual debug for
 * Not followed / tried queries / decision forks. Live Ask data only.
 */

import { useMemo } from "react";
import { Group } from "@visx/group";
import { Bar, LinePath } from "@visx/shape";
import { scaleBand, scaleLinear, scalePoint } from "@visx/scale";
import { AxisBottom, AxisLeft } from "@visx/axis";
import { curveMonotoneX } from "@visx/curve";
import type { SearchDecision, SearchGlance, SearchHit } from "../constants";
import ChartFrame from "./ChartFrame";

const ink = "#e8ecf4";
const teal = "#1EB0B9";
const amber = "#4d6a9e";
const rose = "#c47878";
/** Fork chart: obvious green / red so the two lines read without a lab legend. */
const forkKept = "#3d9a6a";
const forkAside = "#c45c5c";
const mute = "rgba(232,236,244,0.45)";

function workOf(g: SearchGlance): string {
    return (g.work || "Untitled").trim() || "Untitled";
}

function AsideSimBars({
    width,
    height,
    rows,
}: {
    width: number;
    height: number;
    rows: { label: string; sim: number; work: string }[];
}) {
    const margin = { top: 8, right: 48, bottom: 36, left: 12 };
    const xMax = Math.max(0, width - margin.left - margin.right);
    const yMax = Math.max(0, height - margin.top - margin.bottom);
    const y = scaleBand({
        domain: rows.map((r) => r.label),
        range: [0, yMax],
        padding: 0.22,
    });
    const x = scaleLinear({
        domain: [0, 1],
        range: [0, xMax],
    });

    return (
        <svg width={width} height={height} role="img" aria-label="Aside Sense scores">
            <Group left={margin.left} top={margin.top}>
                {rows.map((r) => (
                    <Group key={r.label}>
                        <Bar
                            x={0}
                            y={y(r.label)}
                            width={x(Math.min(1, Math.max(0, r.sim)))}
                            height={y.bandwidth()}
                            fill={amber}
                            fillOpacity={0.8}
                        />
                        <text
                            x={x(Math.min(1, Math.max(0, r.sim))) + 4}
                            y={(y(r.label) || 0) + y.bandwidth() / 2}
                            dy="0.35em"
                            fill={ink}
                            fontSize={9}
                            fontFamily="var(--font-inter), system-ui, sans-serif"
                            opacity={0.8}
                        >
                            {r.sim.toFixed(2)}
                        </text>
                    </Group>
                ))}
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
                    label="MiniLM cosine (retrieved, not held)"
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

function WorksAsideBars({
    width,
    height,
    rows,
}: {
    width: number;
    height: number;
    rows: { label: string; n: number }[];
}) {
    const margin = { top: 8, right: 24, bottom: 36, left: 100 };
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
        <svg width={width} height={height} role="img" aria-label="Aside by work">
            <Group left={margin.left} top={margin.top}>
                {rows.map((r) => (
                    <Group key={r.label}>
                        <Bar
                            x={0}
                            y={y(r.label)}
                            width={x(r.n)}
                            height={y.bandwidth()}
                            fill={rose}
                            fillOpacity={0.8}
                        />
                        <text
                            x={x(r.n) + 6}
                            y={(y(r.label) || 0) + y.bandwidth() / 2}
                            dy="0.35em"
                            fill={ink}
                            fontSize={10}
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
                    label="Not followed"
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

function TrailForkChart({
    width,
    height,
    trail,
}: {
    width: number;
    height: number;
    trail: SearchDecision[];
}) {
    const margin = { top: 22, right: 16, bottom: 40, left: 40 };
    const xMax = Math.max(0, width - margin.left - margin.right);
    const yMax = Math.max(0, height - margin.top - margin.bottom);
    const x = scalePoint({
        domain: trail.map((_, i) => String(i + 1)),
        range: [0, xMax],
        padding: 0.4,
    });
    const maxAside = Math.max(1, ...trail.map((t) => Number(t.aside_n) || 0));
    const maxHeld = Math.max(1, ...trail.map((t) => Number(t.held_n) || 0));
    const y = scaleLinear({
        domain: [0, Math.max(maxAside, maxHeld)],
        range: [yMax, 0],
        nice: true,
    });

    return (
        <svg
            width={width}
            height={height}
            role="img"
            aria-label="At each auto step: green = lines kept as Matches, red = lines left in Not followed"
        >
            <Group left={margin.left} top={margin.top}>
                <LinePath
                    data={trail}
                    x={(_, i) => x(String(i + 1)) || 0}
                    y={(d) => y(Number(d.held_n) || 0)}
                    stroke={forkKept}
                    strokeWidth={2}
                    curve={curveMonotoneX}
                />
                <LinePath
                    data={trail}
                    x={(_, i) => x(String(i + 1)) || 0}
                    y={(d) => y(Number(d.aside_n) || 0)}
                    stroke={forkAside}
                    strokeWidth={2}
                    curve={curveMonotoneX}
                />
                {trail.map((d, i) => (
                    <circle
                        key={`${d.i}-${i}`}
                        cx={x(String(i + 1)) || 0}
                        cy={y(Number(d.aside_n) || 0)}
                        r={3.5}
                        fill={forkAside}
                    />
                ))}
                <circle cx={0} cy={-6} r={3} fill={forkKept} />
                <text
                    x={8}
                    y={-6}
                    dy="0.35em"
                    fill={mute}
                    fontSize={9}
                    fontFamily="var(--font-inter), system-ui, sans-serif"
                >
                    Green = kept as Matches
                </text>
                <circle cx={128} cy={-6} r={3} fill={forkAside} />
                <text
                    x={136}
                    y={-6}
                    dy="0.35em"
                    fill={mute}
                    fontSize={9}
                    fontFamily="var(--font-inter), system-ui, sans-serif"
                >
                    Red = left in Not followed
                </text>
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
                    tickFormat={(v) => {
                        const i = Number(v) - 1;
                        const d = trail[i];
                        if (!d) return String(v);
                        const label = (d.decision || "").replace(/_/g, " ");
                        return label.length > 10 ? `${label.slice(0, 9)}…` : label;
                    }}
                    tickLabelProps={() => ({
                        fill: mute,
                        fontSize: 9,
                        textAnchor: "middle" as const,
                        dy: 4,
                        fontFamily: "var(--font-inter), system-ui, sans-serif",
                    })}
                    label="Each auto step · how many lines"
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

export default function PathsAsideCharts({
    unfollowed = [],
    held = [],
    trail = [],
    triedQueries = [],
    query = "",
    onTuneAsk,
    compact = false,
}: {
    unfollowed?: SearchGlance[];
    held?: SearchHit[];
    trail?: SearchDecision[];
    triedQueries?: string[];
    query?: string;
    onTuneAsk?: (text: string) => void;
    /** Desk inset: fork sparkline only when there is trail data. */
    compact?: boolean;
}) {
    const asideRows = useMemo(() => {
        return [...unfollowed]
            .map((g, i) => {
                const text = (g.text || "").trim();
                const short =
                    text.length > 42 ? `${text.slice(0, 40)}…` : text || `aside ${i + 1}`;
                return {
                    label: `${i + 1}. ${short}`,
                    full: text,
                    sim: Number(g.similarity) || 0,
                    work: workOf(g),
                };
            })
            .sort((a, b) => b.sim - a.sim)
            .slice(0, 12);
    }, [unfollowed]);

    const works = useMemo(() => {
        const counts = new Map<string, number>();
        for (const g of unfollowed) {
            const w = workOf(g);
            counts.set(w, (counts.get(w) || 0) + 1);
        }
        return [...counts.entries()]
            .map(([label, n]) => ({
                label: label.length > 22 ? `${label.slice(0, 20)}…` : label,
                n,
            }))
            .sort((a, b) => b.n - a.n)
            .slice(0, 8);
    }, [unfollowed]);

    /** Sense queries not already shown on the decision trail (avoid verse-seed double-listing). */
    const triedAlt = useMemo(() => {
        const sense = (query || "").trim().toLowerCase();
        const onTrail = new Set<string>();
        for (const s of trail) {
            for (const raw of [s.next_query, s.sense_query]) {
                const k = (raw || "").trim().toLowerCase();
                if (k) onTrail.add(k);
            }
        }
        return triedQueries.filter((q) => {
            const k = q.trim().toLowerCase();
            return k && k !== sense && !onTrail.has(k);
        });
    }, [triedQueries, query, trail]);

    if (!unfollowed.length && !trail.length && !triedAlt.length) {
        return null;
    }

    if (compact) {
        if (trail.length < 2) return null;
        return (
            <div className="ask-desk-paths">
                <p className="research-ui-label" style={{ marginBottom: "0.2rem" }}>
                    Auto search steps
                </p>
                <p
                    className="research-aside-hint"
                    style={{ margin: "0 0 0.35rem", fontSize: "0.68rem", opacity: 0.7 }}
                >
                    Each point is one automatic widen / bear-down. Green line = how many lines
                    stayed on Matches; red line = how many went to Not followed.
                </p>
                <ChartFrame height={120}>
                    {({ width, height }) => (
                        <TrailForkChart width={width} height={height} trail={trail} />
                    )}
                </ChartFrame>
            </div>
        );
    }

    return (
        <div className="space-y-3">
            <p className="lab-panel-body" style={{ marginBottom: 0 }}>
                {unfollowed.length} not followed
                {held.length ? ` · ${held.length} held` : ""}
                {trail.length ? ` · ${trail.length} decision fork${trail.length === 1 ? "" : "s"}` : ""}
                {query ? ` · Ask “${query}”` : ""}
            </p>
            <p
                className="lab-panel-body"
                style={{ marginTop: 0, opacity: 0.7, fontSize: "0.78rem" }}
            >
                Lines Sense scored but did not put on the Matches desk (same pool as Not
                followed). Click a line or a step query to load it into Ask.
            </p>

            {asideRows.length > 0 ? (
                <div>
                    <p className="lab-kicker" style={{ marginBottom: "0.35rem" }}>
                        Left aside — Sense score (top {asideRows.length})
                    </p>
                    <ChartFrame height={Math.min(320, 48 + asideRows.length * 22)}>
                        {({ width, height }) => (
                            <AsideSimBars width={width} height={height} rows={asideRows} />
                        )}
                    </ChartFrame>
                    <div className="paths-aside-scroll" aria-label="Aside lines">
                        <ul className="paths-aside-list">
                            {asideRows.map((r) => (
                                <li key={r.label}>
                                    <button
                                        type="button"
                                        className="paths-aside-row"
                                        onClick={() => onTuneAsk?.(r.full)}
                                        title="Load into Ask"
                                        disabled={!onTuneAsk || !r.full}
                                    >
                                        <span className="paths-aside-text">{r.full}</span>
                                        <span className="paths-aside-meta">
                                            {r.sim.toFixed(2)} · {r.work}
                                        </span>
                                    </button>
                                </li>
                            ))}
                        </ul>
                    </div>
                </div>
            ) : null}

            <div className="grid gap-3" style={{ gridTemplateColumns: "1fr 1fr" }}>
                {works.length > 0 ? (
                    <div>
                        <p className="lab-kicker" style={{ marginBottom: "0.35rem" }}>
                            How many asides per work
                        </p>
                        <ChartFrame height={Math.min(220, 40 + works.length * 26)}>
                            {({ width, height }) => (
                                <WorksAsideBars width={width} height={height} rows={works} />
                            )}
                        </ChartFrame>
                    </div>
                ) : (
                    <div />
                )}
                {trail.length > 1 ? (
                    <div>
                        <p className="lab-kicker" style={{ marginBottom: "0.35rem" }}>
                            Auto search steps
                        </p>
                        <p
                            className="lab-panel-body"
                            style={{ margin: "0 0 0.35rem", opacity: 0.7, fontSize: "0.72rem" }}
                        >
                            Green = kept as Matches · red = left in Not followed. One mark per
                            automatic step (widen / bear-down) — not a human choice.
                        </p>
                        <ChartFrame height={180}>
                            {({ width, height }) => (
                                <TrailForkChart width={width} height={height} trail={trail} />
                            )}
                        </ChartFrame>
                    </div>
                ) : null}
            </div>

            {trail.length > 0 ? (
                <div>
                    <p className="lab-kicker" style={{ marginBottom: "0.35rem" }}>
                        What the graph did (auto steps)
                    </p>
                    <div className="paths-aside-scroll paths-aside-scroll--trail">
                        <ol className="paths-aside-trail">
                            {trail.map((s, i) => (
                                <li key={`${s.i}-${s.decision}-${i}`}>
                                    <span className="paths-aside-trail-kind">
                                        {(s.decision || "").replace(/_/g, " ")}
                                    </span>
                                    {typeof s.aside_n === "number" ? (
                                        <span className="paths-aside-trail-n">
                                            {" "}
                                            · {s.aside_n} aside
                                        </span>
                                    ) : null}
                                    {typeof s.held_n === "number" ? (
                                        <span className="paths-aside-trail-n">
                                            {" "}
                                            · {s.held_n} held
                                        </span>
                                    ) : null}
                                    <p className="paths-aside-trail-why">{s.why}</p>
                                    {s.next_query || s.sense_query ? (
                                        <button
                                            type="button"
                                            className="paths-aside-chip"
                                            onClick={() =>
                                                onTuneAsk?.(
                                                    (s.next_query || s.sense_query || "").trim()
                                                )
                                            }
                                        >
                                            {(s.next_query || s.sense_query || "").trim()}
                                        </button>
                                    ) : null}
                                </li>
                            ))}
                        </ol>
                    </div>
                </div>
            ) : null}

            {triedAlt.length > 0 ? (
                <div>
                    <p className="lab-kicker" style={{ marginBottom: "0.35rem" }}>
                        Other Sense queries this run
                    </p>
                    <div
                        className="paths-aside-scroll paths-aside-scroll--chips"
                        aria-label="Other Sense queries"
                    >
                        <div className="paths-aside-chips">
                            {triedAlt.map((q) => (
                                <button
                                    key={q}
                                    type="button"
                                    className="paths-aside-chip"
                                    onClick={() => onTuneAsk?.(q)}
                                    title="Load into Ask"
                                >
                                    {q}
                                </button>
                            ))}
                        </div>
                    </div>
                </div>
            ) : null}
        </div>
    );
}
