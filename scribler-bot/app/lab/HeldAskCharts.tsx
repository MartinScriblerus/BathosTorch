"use client";

import { useMemo } from "react";
import { Group } from "@visx/group";
import { Bar } from "@visx/shape";
import { scaleBand, scaleLinear } from "@visx/scale";
import { AxisBottom, AxisLeft } from "@visx/axis";
import type { SearchGlance, SearchHit } from "../constants";
import { lumpTitleForHit } from "../literaryWorks";
import ChartFrame from "./ChartFrame";

/** Ask cosine only — same number the Match card shows as ``Ask 0.xx``. */
function askScore(hit: { similarity?: number }): number {
    return Number(hit.similarity) || 0;
}

/** Sentence / concept score — same number the card shows as ``sentence 0.xx``. */
function sentenceScore(hit: {
    concept_similarity?: number;
    sentence_similarity?: number;
}): number | null {
    if (typeof hit.concept_similarity === "number") return hit.concept_similarity;
    if (typeof hit.sentence_similarity === "number") return hit.sentence_similarity;
    return null;
}

function binScores(
    scores: number[],
    edges: number[],
    labels: string[]
): { label: string; n: number }[] {
    const counts = labels.map((label) => ({ label, n: 0 }));
    for (const s of scores) {
        for (let i = 0; i < edges.length - 1; i++) {
            if (s >= edges[i] && s < edges[i + 1]) {
                counts[i].n += 1;
                break;
            }
        }
    }
    return counts;
}

const ink = "#e8ecf4";
const brass = "#233b74";
const teal = "#1EB0B9";
const amber = "#4d6a9e";
const mute = "rgba(232,236,244,0.45)";

function workLabel(hit: SearchHit): string {
    return lumpTitleForHit({
        source: hit.source,
        work_title: hit.work_title,
    });
}

function WorksBars({
    width,
    height,
    rows,
}: {
    width: number;
    height: number;
    /** id = full unique title; label = short axis tick (may collide if used as key). */
    rows: { id: string; label: string; n: number }[];
}) {
    const margin = { top: 8, right: 12, bottom: 36, left: 100 };
    const xMax = Math.max(0, width - margin.left - margin.right);
    const yMax = Math.max(0, height - margin.top - margin.bottom);
    const y = scaleBand({
        domain: rows.map((r) => r.id),
        range: [0, yMax],
        padding: 0.28,
    });
    const x = scaleLinear({
        domain: [0, Math.max(1, ...rows.map((r) => r.n))],
        range: [0, xMax],
        nice: true,
    });
    const labelOf = Object.fromEntries(rows.map((r) => [r.id, r.label]));

    return (
        <svg width={width} height={height} role="img" aria-label="Matched works">
            <Group left={margin.left} top={margin.top}>
                {rows.map((r) => (
                    <Group key={r.id}>
                        <Bar
                            x={0}
                            y={y(r.id)}
                            width={x(r.n)}
                            height={y.bandwidth()}
                            fill={teal}
                            fillOpacity={0.85}
                        />
                        <text
                            x={x(r.n) + 6}
                            y={(y(r.id) || 0) + y.bandwidth() / 2}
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
                    tickFormat={(id) => labelOf[String(id)] || String(id)}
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
                    label="Matches from each work (count)"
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

const TOP_K = 20;

function FloorStrip({
    scores,
    floor,
    higherIsBetter,
}: {
    scores: number[];
    floor: number;
    higherIsBetter: boolean;
}) {
    const width = 320;
    const height = 72;
    const padX = 4;
    const padY = 8;
    const n = scores.length;
    const gap = n > 1 ? 2 : 0;
    const barW = Math.max(2, (width - padX * 2 - gap * (n - 1)) / n);
    const lo = higherIsBetter ? 0 : -0.4;
    const hi = higherIsBetter ? 1 : 0.4;
    const yOf = (score: number) => {
        const t = (Math.max(lo, Math.min(hi, score)) - lo) / (hi - lo);
        return height - padY - t * (height - padY * 2);
    };
    const floorY = yOf(floor);
    return (
        <svg
            width={width}
            height={height}
            viewBox={`0 0 ${width} ${height}`}
            role="img"
            aria-label={
                higherIsBetter
                    ? `Highest ${n} Ask cosines. Floor ${floor.toFixed(2)}.`
                    : `Strongest ${n} contrary Ask cosines. Ceiling ${floor.toFixed(2)}.`
            }
        >
            <line
                x1={padX}
                x2={width - padX}
                y1={floorY}
                y2={floorY}
                stroke={teal}
                strokeWidth={1.25}
            />
            {scores.map((score, i) => {
                const kept = higherIsBetter ? score >= floor - 1e-9 : score <= floor + 1e-9;
                const y = yOf(score);
                const base = height - padY;
                const top = Math.min(y, base - 1);
                return (
                    <rect
                        key={`${i}-${score.toFixed(3)}`}
                        x={padX + i * (barW + gap)}
                        y={top}
                        width={barW}
                        height={Math.max(1, base - top)}
                        fill={kept ? teal : mute}
                    />
                );
            })}
        </svg>
    );
}

function SenseHist({
    width,
    height,
    bins,
    /** When false, skip the axis title (desk inset uses an HTML caption instead). */
    showAxisLabel = true,
    axisLabel = "Ask cosine to your Motif",
}: {
    width: number;
    height: number;
    bins: { label: string; n: number }[];
    showAxisLabel?: boolean;
    axisLabel?: string;
}) {
    const margin = {
        top: 8,
        right: 12,
        bottom: showAxisLabel ? 36 : 22,
        left: 40,
    };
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
        <svg width={width} height={height} role="img" aria-label="Sense similarity histogram">
            <Group left={margin.left} top={margin.top}>
                {bins.map((b) => (
                    <Bar
                        key={b.label}
                        x={x(b.label)}
                        y={y(b.n)}
                        width={x.bandwidth()}
                        height={yMax - y(b.n)}
                        fill={brass}
                        fillOpacity={0.9}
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
                    {...(showAxisLabel
                        ? {
                              label: axisLabel,
                              labelOffset: 28,
                              labelProps: {
                                  fill: mute,
                                  fontSize: 11,
                                  textAnchor: "middle" as const,
                                  fontFamily: "var(--font-inter), system-ui, sans-serif",
                              },
                          }
                        : {})}
                />
            </Group>
        </svg>
    );
}

function FollowedSplit({
    width,
    height,
    held,
    aside,
}: {
    width: number;
    height: number;
    held: number;
    aside: number;
}) {
    const margin = { top: 12, right: 16, bottom: 40, left: 16 };
    const innerW = Math.max(0, width - margin.left - margin.right);
    const barH = Math.max(18, height - margin.top - margin.bottom);
    const total = Math.max(1, held + aside);
    const heldW = (held / total) * innerW;
    const asideW = (aside / total) * innerW;
    // In-bar labels need ~70px; a 2-vs-48 split is ~4% wide — never paint
    // "matches 2" and "aside 48" on top of each other at the left edge.
    const labelMin = 72;
    const heldInBar = heldW >= labelMin;
    const asideInBar = asideW >= labelMin;

    return (
        <svg
            width={width}
            height={height}
            role="img"
            aria-label={`Matches ${held} versus not followed ${aside}`}
        >
            <Group left={margin.left} top={margin.top}>
                <Bar x={0} y={0} width={heldW} height={barH} fill={teal} />
                <Bar
                    x={heldW}
                    y={0}
                    width={asideW}
                    height={barH}
                    fill={amber}
                    fillOpacity={0.75}
                />
                {heldInBar ? (
                    <text
                        x={4}
                        y={barH / 2}
                        dy="0.35em"
                        fill="#0c1220"
                        fontSize={11}
                        fontFamily="var(--font-inter), system-ui, sans-serif"
                        fontWeight={600}
                    >
                        matches {held}
                    </text>
                ) : (
                    <text
                        x={0}
                        y={barH + 22}
                        textAnchor="start"
                        fill={teal}
                        fontSize={11}
                        fontFamily="var(--font-inter), system-ui, sans-serif"
                        fontWeight={600}
                    >
                        matches {held}
                    </text>
                )}
                {asideInBar ? (
                    <text
                        x={heldW + 4}
                        y={barH / 2}
                        dy="0.35em"
                        fill="#0c1220"
                        fontSize={11}
                        fontFamily="var(--font-inter), system-ui, sans-serif"
                        fontWeight={600}
                    >
                        aside {aside}
                    </text>
                ) : (
                    <text
                        x={innerW}
                        y={barH + 22}
                        textAnchor="end"
                        fill={amber}
                        fontSize={11}
                        fontFamily="var(--font-inter), system-ui, sans-serif"
                        fontWeight={600}
                    >
                        aside {aside}
                    </text>
                )}
                {heldInBar && asideInBar ? (
                    <text
                        x={innerW / 2}
                        y={barH + 22}
                        textAnchor="middle"
                        fill={mute}
                        fontSize={11}
                        fontFamily="var(--font-inter), system-ui, sans-serif"
                    >
                        Matches (kept) vs Not followed
                    </text>
                ) : null}
            </Group>
        </svg>
    );
}

export default function HeldAskCharts({
    hits,
    unfollowed = [],
    query = "",
    relation = "similar",
    compact = false,
    claimSim,
}: {
    hits: SearchHit[];
    unfollowed?: SearchGlance[];
    query?: string;
    relation?: "similar" | "opposite" | "orthogonal";
    /** Desk inset: charts only, no essay copy. */
    compact?: boolean;
    /** Contrary claim ceiling from retrieval (Ask-cosine ≤ this). */
    claimSim?: number;
}) {
    const works = useMemo(() => {
        const counts = new Map<string, number>();
        for (const h of hits) {
            const w = workLabel(h) || "Unknown";
            counts.set(w, (counts.get(w) || 0) + 1);
        }
        return [...counts.entries()]
            .map(([full, n]) => ({
                id: full,
                label: full.length > 22 ? `${full.slice(0, 20)}…` : full,
                n,
            }))
            .sort((a, b) => b.n - a.n)
            .slice(0, 8);
    }, [hits]);

    const { bins, histCaption, histAxis, sentenceBins, sentenceCaption } = useMemo(() => {
        const askScores = hits.map(askScore);
        const sentScores = hits
            .map(sentenceScore)
            .filter((s): s is number => s != null && Number.isFinite(s));
        if (relation === "opposite") {
            const edges = [-1.01, -0.3, -0.2, -0.1, 0, 0.1, 0.2, 1.01];
            const labels = [
                "≤−.3",
                "−.3–−.2",
                "−.2–−.1",
                "−.1–0",
                "0–.1",
                ".1–.2",
                ">.2",
            ];
            const ceiling =
                typeof claimSim === "number" && Number.isFinite(claimSim)
                    ? claimSim
                    : -0.14;
            const ceilingLabel = ceiling.toFixed(2);
            return {
                bins: binScores(askScores, edges, labels),
                histCaption: `Ask cosine for Matches — contrary keeps ≤ ${ceilingLabel}; lower is stronger opposition.`,
                histAxis: "Ask cosine (contrary: lower is better)",
                sentenceBins: null as { label: string; n: number }[] | null,
                sentenceCaption: "",
            };
        }
        if (relation === "orthogonal") {
            const edges = [-0.5, -0.2, -0.1, -0.05, 0.05, 0.1, 0.2, 0.5];
            const labels = [
                "<−.2",
                "−.2–−.1",
                "−.1–−.05",
                "±.05",
                ".05–.1",
                ".1–.2",
                ">.2",
            ];
            return {
                bins: binScores(askScores, edges, labels),
                histCaption:
                    "Ask cosine for Matches — neither aims near zero (not Similar, not Contrary).",
                histAxis: "Ask cosine (neither: near zero)",
                sentenceBins: null as { label: string; n: number }[] | null,
                sentenceCaption: "",
            };
        }
        const edges = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01];
        const labels = [".2–.3", ".3–.4", ".4–.5", ".5–.6", ".6–.7", ".7–.8", ".8+"];
        const floor =
            typeof claimSim === "number" && Number.isFinite(claimSim) ? claimSim : 0.4;
        return {
            bins: binScores(askScores, edges, labels),
            histCaption: `Ask — same Ask score as each card. Floor ${floor.toFixed(2)}.`,
            histAxis: "Ask cosine (similar: higher is better)",
            sentenceBins:
                sentScores.length >= 2
                    ? binScores(sentScores, edges, labels)
                    : null,
            sentenceCaption:
                sentScores.length >= 2
                    ? `Sentence — fuller Motif span (${sentScores.length} of ${hits.length} Matches). Not the Ask floor.`
                    : "",
        };
    }, [hits, relation, claimSim]);

    const ranked = useMemo(() => {
        if (relation === "orthogonal") return null;
        const higherIsBetter = relation !== "opposite";
        const floor =
            typeof claimSim === "number" && Number.isFinite(claimSim)
                ? claimSim
                : higherIsBetter
                  ? 0.4
                  : -0.14;
        const scores = [...hits, ...unfollowed]
            .map((h) => askScore(h))
            .filter((s) => Number.isFinite(s));
        scores.sort((a, b) => (higherIsBetter ? b - a : a - b));
        const top = scores.slice(0, TOP_K);
        if (top.length < 2) return null;
        const caption = higherIsBetter
            ? `Top ${top.length} Ask · teal ≥ ${floor.toFixed(2)}`
            : `Top ${top.length} contrary Ask · teal ≤ ${floor.toFixed(2)}`;
        return { scores: top, floor, higherIsBetter, caption };
    }, [hits, unfollowed, relation, claimSim]);

    const floorStrip = ranked ? (
        <div className="ask-desk-floor">
            <FloorStrip
                scores={ranked.scores}
                floor={ranked.floor}
                higherIsBetter={ranked.higherIsBetter}
            />
            <p className="ask-desk-hist-caption">{ranked.caption}</p>
        </div>
    ) : null;

    if (!hits.length) {
        return (
            <p className="lab-panel-body" style={{ margin: 0 }}>
                No matches in this Ask yet. Run Search on the Research desk — this figure
                fills from Sense scores and works in the current result set.
            </p>
        );
    }

    if (compact) {
        return (
            <div className="ask-desk-charts">
                <p className="research-ui-label" style={{ marginBottom: "0.25rem" }}>
                    Matches vs Not followed
                </p>
                <div
                    className={
                        sentenceBins
                            ? "ask-desk-charts-grid ask-desk-charts-grid--triple"
                            : "ask-desk-charts-grid"
                    }
                >
                    <ChartFrame height={112}>
                        {({ width, height }) => (
                            <FollowedSplit
                                width={width}
                                height={height}
                                held={hits.length}
                                aside={unfollowed.length}
                            />
                        )}
                    </ChartFrame>
                    <div className="ask-desk-hist">
                        <ChartFrame height={112}>
                            {({ width, height }) => (
                                <SenseHist
                                    width={width}
                                    height={height}
                                    bins={bins}
                                    showAxisLabel={false}
                                    axisLabel={histAxis}
                                />
                            )}
                        </ChartFrame>
                        <p className="ask-desk-hist-caption">{histCaption}</p>
                    </div>
                    {sentenceBins ? (
                        <div className="ask-desk-hist">
                            <ChartFrame height={112}>
                                {({ width, height }) => (
                                    <SenseHist
                                        width={width}
                                        height={height}
                                        bins={sentenceBins}
                                        showAxisLabel={false}
                                        axisLabel="Sentence cosine"
                                    />
                                )}
                            </ChartFrame>
                            <p className="ask-desk-hist-caption">{sentenceCaption}</p>
                        </div>
                    ) : null}
                </div>
                {floorStrip}
            </div>
        );
    }

    return (
        <div className="space-y-3">
            <p className="lab-panel-body" style={{ marginBottom: 0 }}>
                {hits.length} match{hits.length === 1 ? "" : "es"}
                {unfollowed.length ? ` · ${unfollowed.length} glanced at and left aside` : ""}
                {query ? ` · Ask “${query}”` : ""}
            </p>
            <p className="lab-panel-body" style={{ marginTop: 0, opacity: 0.7, fontSize: "0.78rem" }}>
                Ask cosine is the Match unit; Sentence is the fuller Motif span when scored.
                {relation === "opposite"
                    ? " Contrary: lower Ask is better."
                    : relation === "orthogonal"
                      ? " Neither: Ask near zero."
                      : " Similar: higher Ask is better."}{" "}
                Below: Matches per work (count, not quality).
            </p>
            <div
                className="grid gap-3"
                style={{
                    gridTemplateColumns: sentenceBins ? "1fr 1fr 1fr" : "1fr 1fr",
                }}
            >
                <ChartFrame height={160}>
                    {({ width, height }) => (
                        <FollowedSplit
                            width={width}
                            height={height}
                            held={hits.length}
                            aside={unfollowed.length}
                        />
                    )}
                </ChartFrame>
                <div className="ask-desk-hist">
                    <ChartFrame height={160}>
                        {({ width, height }) => (
                            <SenseHist
                                width={width}
                                height={height}
                                bins={bins}
                                axisLabel={histAxis}
                            />
                        )}
                    </ChartFrame>
                    <p className="ask-desk-hist-caption">{histCaption}</p>
                </div>
                {sentenceBins ? (
                    <div className="ask-desk-hist">
                        <ChartFrame height={160}>
                            {({ width, height }) => (
                                <SenseHist
                                    width={width}
                                    height={height}
                                    bins={sentenceBins}
                                    axisLabel="Sentence cosine"
                                />
                            )}
                        </ChartFrame>
                        <p className="ask-desk-hist-caption">{sentenceCaption}</p>
                    </div>
                ) : null}
            </div>
            {floorStrip}
            {works.length > 0 ? (
                <>
                    <p className="lab-kicker" style={{ marginBottom: "0.35rem" }}>
                        Matches from each work
                    </p>
                    <ChartFrame height={Math.min(260, 40 + works.length * 28)}>
                        {({ width, height }) => <WorksBars width={width} height={height} rows={works} />}
                    </ChartFrame>
                </>
            ) : null}
        </div>
    );
}
