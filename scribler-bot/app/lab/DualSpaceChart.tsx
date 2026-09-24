"use client";

import { useMemo, useState } from "react";
import { Group } from "@visx/group";
import { Bar, Circle, Line } from "@visx/shape";
import { scaleBand, scaleLinear } from "@visx/scale";
import { AxisBottom, AxisLeft } from "@visx/axis";
import type { SearchHit } from "../constants";
import { POPE_AA_SAMPLES } from "./data";
import ChartFrame from "./ChartFrame";

const ink = "#e8ecf4";
const rhyme = "#d4af6e";
const other = "#3d9b8f";
const mute = "rgba(232,236,244,0.55)";

type LivePt = {
    id: string;
    sense: number;
    sound: number | null;
    work: string;
    text: string;
    hasSound: boolean;
};

function liveRows(hits: SearchHit[]): LivePt[] {
    return hits.slice(0, 24).map((h, i) => {
        const sense = Math.min(1, Math.max(0, Number(h.similarity) || 0));
        const echoes = h.sound_echoes || [];
        const soundSim = echoes.reduce(
            (m, e) => Math.max(m, Number(e.similarity) || 0),
            0
        );
        const hasSound = echoes.length > 0 && soundSim > 0;
        const text = (h.match_text || h.text || "").trim().replace(/\s+/g, " ");
        return {
            id: `h${h.table ?? "t"}-${h.id}-${i}`,
            sense,
            sound: hasSound ? Math.min(1, soundSim) : null,
            work: (h.work_title || h.source || "—").trim(),
            text: text.slice(0, 140),
            hasSound,
        };
    });
}

/** Offline sketch for /lab only — never mixed into a live Ask. */
function SketchChart({ width, height }: { width: number; height: number }) {
    const margin = { top: 28, right: 16, bottom: 48, left: 52 };
    const xMax = Math.max(0, width - margin.left - margin.right);
    const yMax = Math.max(0, height - margin.top - margin.bottom);
    const x = scaleLinear({ domain: [0, 1], range: [0, xMax] });
    const y = scaleLinear({ domain: [0, 1], range: [yMax, 0] });
    let s = 7;
    const rand = () => {
        s = (s * 1103515245 + 12345) & 0x7fffffff;
        return s / 0x7fffffff;
    };
    const cloud = Array.from({ length: 36 }, (_, i) => ({
        id: `n${i}`,
        sense: 0.15 + rand() * 0.75,
        sound: 0.1 + rand() * 0.7,
    }));
    const pope = POPE_AA_SAMPLES.slice(0, 6).map(([a, b], i) => ({
        id: `g${i}`,
        sense: 0.22 + (i % 4) * 0.08 + rand() * 0.1,
        sound: 0.72 + rand() * 0.2,
        label: `${a} / ${b}`,
    }));

    return (
        <svg width={width} height={height} role="img" aria-label="Offline dual-nearness sketch">
            <Group left={margin.left} top={margin.top}>
                {cloud.map((p) => (
                    <Circle
                        key={p.id}
                        cx={x(p.sense)}
                        cy={y(p.sound)}
                        r={4}
                        fill={other}
                        fillOpacity={0.28}
                    />
                ))}
                {pope.map((p) => (
                    <Group key={p.id}>
                        <Circle
                            cx={x(p.sense)}
                            cy={y(p.sound)}
                            r={8}
                            fill={rhyme}
                            fillOpacity={0.95}
                            stroke="#0c1220"
                            strokeWidth={1}
                        />
                        <text
                            x={x(p.sense) + 10}
                            y={y(p.sound)}
                            dy="0.35em"
                            fill={ink}
                            fontSize={11}
                            fontFamily="var(--font-garamond), Garamond, serif"
                        >
                            {p.label}
                        </text>
                    </Group>
                ))}
                <AxisLeft
                    scale={y}
                    numTicks={4}
                    stroke={mute}
                    tickStroke={mute}
                    tickFormat={(v) => Number(v).toFixed(1)}
                    tickLabelProps={() => ({
                        fill: mute,
                        fontSize: 10,
                        textAnchor: "end" as const,
                        dx: -4,
                        dy: 3,
                        fontFamily: "var(--font-inter), system-ui, sans-serif",
                    })}
                    label="Sound →"
                    labelOffset={36}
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
                    numTicks={4}
                    stroke={mute}
                    tickStroke={mute}
                    tickFormat={(v) => Number(v).toFixed(1)}
                    tickLabelProps={() => ({
                        fill: mute,
                        fontSize: 10,
                        textAnchor: "middle" as const,
                        dy: 4,
                        fontFamily: "var(--font-inter), system-ui, sans-serif",
                    })}
                    label="Meaning →"
                    labelOffset={32}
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

/** Meaning nearness as bars — graph of this Ask’s matches (not a recap list). */
function SenseNearnessBars({
    width,
    height,
    rows,
    activeId,
    onSelect,
}: {
    width: number;
    height: number;
    rows: LivePt[];
    activeId: string | null;
    onSelect: (id: string) => void;
}) {
    const sorted = [...rows].sort((a, b) => b.sense - a.sense);
    const margin = { top: 8, right: 44, bottom: 36, left: 28 };
    const xMax = Math.max(0, width - margin.left - margin.right);
    const yMax = Math.max(0, height - margin.top - margin.bottom);
    const y = scaleBand({
        domain: sorted.map((r) => r.id),
        range: [0, yMax],
        padding: 0.22,
    });
    const x = scaleLinear({ domain: [0, 1], range: [0, xMax] });

    return (
        <svg
            width={width}
            height={height}
            role="img"
            aria-label="Meaning nearness of matched lines"
        >
            <Group left={margin.left} top={margin.top}>
                {sorted.map((r, i) => {
                    const active = r.id === activeId;
                    const barY = y(r.id) || 0;
                    return (
                        <Group
                            key={r.id}
                            style={{ cursor: "pointer" }}
                            onClick={() => onSelect(r.id)}
                        >
                            <Bar
                                x={0}
                                y={barY}
                                width={x(r.sense)}
                                height={y.bandwidth()}
                                fill={active ? rhyme : other}
                                fillOpacity={active ? 0.95 : 0.78}
                                stroke={active ? "#fff" : "transparent"}
                                strokeWidth={active ? 1.2 : 0}
                            />
                            <text
                                x={-4}
                                y={barY + y.bandwidth() / 2}
                                dy="0.35em"
                                textAnchor="end"
                                fill={mute}
                                fontSize={9}
                                fontFamily="var(--font-inter), system-ui, sans-serif"
                            >
                                {i + 1}
                            </text>
                            <text
                                x={x(r.sense) + 4}
                                y={barY + y.bandwidth() / 2}
                                dy="0.35em"
                                fill={ink}
                                fontSize={9}
                                fontFamily="var(--font-inter), system-ui, sans-serif"
                                opacity={0.85}
                            >
                                {r.sense.toFixed(2)}
                            </text>
                        </Group>
                    );
                })}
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
                    label="Meaning nearness (MiniLM cosine to Ask)"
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

function LiveScatter({
    width,
    height,
    rows,
    activeId,
    onSelect,
}: {
    width: number;
    height: number;
    rows: LivePt[];
    activeId: string | null;
    onSelect: (id: string) => void;
}) {
    const margin = { top: 20, right: 14, bottom: 44, left: 48 };
    const xMax = Math.max(0, width - margin.left - margin.right);
    const yMax = Math.max(0, height - margin.top - margin.bottom);
    const withSound = rows.filter((r) => r.hasSound && r.sound != null);
    const x = scaleLinear({ domain: [0, 1], range: [0, xMax] });
    const y = scaleLinear({ domain: [0, 1], range: [yMax, 0] });

    return (
        <svg
            width={width}
            height={height}
            role="img"
            aria-label="Matched lines: meaning nearness versus sound nearness"
        >
            <Group left={margin.left} top={margin.top}>
                <Line
                    from={{ x: x(0.55), y: 0 }}
                    to={{ x: x(0.55), y: yMax }}
                    stroke="rgba(255,255,255,0.12)"
                    strokeDasharray="4 4"
                />
                <Line
                    from={{ x: 0, y: y(0.55) }}
                    to={{ x: xMax, y: y(0.55) }}
                    stroke="rgba(255,255,255,0.12)"
                    strokeDasharray="4 4"
                />
                {withSound.map((p) => {
                    const active = p.id === activeId;
                    return (
                        <Circle
                            key={p.id}
                            cx={x(p.sense)}
                            cy={y(p.sound as number)}
                            r={active ? 11 : 9}
                            fill={rhyme}
                            fillOpacity={active ? 1 : 0.9}
                            stroke={active ? "#fff" : "#0c1220"}
                            strokeWidth={active ? 2 : 1.2}
                            style={{ cursor: "pointer" }}
                            onClick={() => onSelect(p.id)}
                        />
                    );
                })}
                <AxisLeft
                    scale={y}
                    numTicks={4}
                    stroke={mute}
                    tickStroke={mute}
                    tickFormat={(v) => Number(v).toFixed(1)}
                    tickLabelProps={() => ({
                        fill: mute,
                        fontSize: 10,
                        textAnchor: "end" as const,
                        dx: -4,
                        dy: 3,
                        fontFamily: "var(--font-inter), system-ui, sans-serif",
                    })}
                    label="Sound →"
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
                    numTicks={4}
                    stroke={mute}
                    tickStroke={mute}
                    tickFormat={(v) => Number(v).toFixed(1)}
                    tickLabelProps={() => ({
                        fill: mute,
                        fontSize: 10,
                        textAnchor: "middle" as const,
                        dy: 4,
                        fontFamily: "var(--font-inter), system-ui, sans-serif",
                    })}
                    label="Meaning (Sense) →"
                    labelOffset={30}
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

/**
 * Live Ask: meaning nearness as a graph (+ Sound scatter after Explore).
 * Offline sketch only when allowSketch and no hits (lab page).
 */
export default function DualSpaceChart({
    height = 360,
    liveHits = [],
    allowSketch = true,
    compact = false,
}: {
    height?: number;
    liveHits?: SearchHit[];
    /** False in Research figures — no offline Pope sketch mixed into an Ask. */
    allowSketch?: boolean;
    /** Desk inset: bars only, no duplicate match list. */
    compact?: boolean;
}) {
    const rows = useMemo(() => liveRows(liveHits), [liveHits]);
    const [activeId, setActiveId] = useState<string | null>(null);
    const sounded = rows.filter((r) => r.hasSound).length;
    const active =
        rows.find((r) => r.id === activeId) ||
        [...rows].sort((a, b) => b.sense - a.sense)[0] ||
        null;

    if (!rows.length) {
        if (!allowSketch) {
            return (
                <p className="lab-panel-body" style={{ margin: 0 }}>
                    No matches yet. Run Search, then reopen — every bar here is from this Ask.
                </p>
            );
        }
        return (
            <div>
                <p className="lab-panel-body" style={{ marginBottom: "0.5rem" }}>
                    Offline method sketch (Pope end-rhymes) — not a live Ask.
                </p>
                <ChartFrame height={height}>
                    {({ width, height: h }) => <SketchChart width={width} height={h} />}
                </ChartFrame>
            </div>
        );
    }

    const barH = compact
        ? Math.min(Math.max(88, 28 + Math.min(rows.length, 8) * 14), height)
        : Math.min(Math.max(120, 36 + rows.length * 18), Math.min(height, 280));
    const shown = compact ? [...rows].sort((a, b) => b.sense - a.sense).slice(0, 8) : rows;

    return (
        <div className={compact ? "dual-live dual-live--compact" : "dual-live"}>
            {!compact ? (
                <p className="lab-panel-body" style={{ margin: "0 0 0.55rem", fontSize: "0.78rem" }}>
                    {rows.length} match{rows.length === 1 ? "" : "es"} graphed by meaning nearness
                    {sounded
                        ? ` · ${sounded} also have Sound after Explore`
                        : " · run Explore sound on a card to add the ♪ scatter"}
                </p>
            ) : null}

            {!compact ? (
                <p className="lab-kicker" style={{ marginBottom: "0.35rem" }}>
                    Meaning nearness
                </p>
            ) : null}
            <ChartFrame height={barH}>
                {({ width, height: h }) => (
                    <SenseNearnessBars
                        width={width}
                        height={h}
                        rows={shown}
                        activeId={active?.id ?? null}
                        onSelect={setActiveId}
                    />
                )}
            </ChartFrame>

            {!compact && sounded > 0 ? (
                <>
                    <p className="lab-kicker" style={{ margin: "0.75rem 0 0.35rem" }}>
                        Meaning × Sound
                    </p>
                    <ChartFrame height={Math.min(height, 200)}>
                        {({ width, height: h }) => (
                            <LiveScatter
                                width={width}
                                height={h}
                                rows={rows}
                                activeId={active?.id ?? null}
                                onSelect={setActiveId}
                            />
                        )}
                    </ChartFrame>
                </>
            ) : null}
            {compact && sounded > 0 ? (
                <ChartFrame height={Math.min(140, height)}>
                    {({ width, height: h }) => (
                        <LiveScatter
                            width={width}
                            height={h}
                            rows={rows}
                            activeId={active?.id ?? null}
                            onSelect={setActiveId}
                        />
                    )}
                </ChartFrame>
            ) : null}

            {active && !compact ? (
                <p className="dual-live-focus" aria-live="polite">
                    <span className="dual-live-focus-scores">
                        S {active.sense.toFixed(2)}
                        {active.hasSound && active.sound != null
                            ? ` · ♪ ${active.sound.toFixed(2)}`
                            : ""}
                    </span>
                    <span className="dual-live-focus-text">{active.text || "—"}</span>
                    <span className="dual-live-focus-meta">{active.work}</span>
                </p>
            ) : null}
            {active && compact ? (
                <p className="dual-live-focus dual-live-focus--compact" aria-live="polite">
                    <span className="dual-live-focus-scores">S {active.sense.toFixed(2)}</span>
                    <span className="dual-live-focus-text">{active.text || "—"}</span>
                </p>
            ) : null}
        </div>
    );
}
