"use client";

import { useEffect, useState } from "react";
import type { SearchDecision, SearchGlance, SearchHit } from "../constants";
import DualSpaceChart from "../lab/DualSpaceChart";
import FeedbackPrefsChart from "../lab/FeedbackPrefsChart";
import HeldAskCharts from "../lab/HeldAskCharts";
import PathsAsideCharts from "../lab/PathsAsideCharts";

type FigureId = "held" | "dual" | "paths" | "prefs";

type FigureDef = {
    id: FigureId;
    kicker: string;
    title: string;
    blurb: string;
    detail: string[];
    /** Live Ask only vs persistent store (tuning / exploration). */
    needsLive?: boolean;
    /** Needs unfollowed / trail / tried — not just held hits. */
    needsAside?: boolean;
};

/** Research desk figures — live Ask + preference store. Chicago priors → Calibrate Sound. */
const FIGURES: FigureDef[] = [
    {
        id: "held",
        kicker: "Live · this Ask",
        title: "What Sense matched",
        blurb: "Works, score spread, and what was left aside — from the current Search.",
        detail: [
            "Filled only from lines kept as Matches for this Ask — not Chicago lab scores.",
            "Split bar = Matches vs Not followed. Histogram = how close each Match is. Work bars = count of Matches from each book (not a quality score).",
        ],
        needsLive: true,
    },
    {
        id: "dual",
        kicker: "Live · this Ask",
        title: "Meaning nearness",
        blurb: "Match scores as a graph. Sound scatter appears after Explore sound on a card.",
        detail: [
            "Bars = MiniLM cosine to your Ask (closest at the top). Click a bar to inspect one line.",
            "After Explore sound, a Meaning × Sound scatter joins the same points — not a second match list.",
        ],
        needsLive: true,
    },
    {
        id: "paths",
        kicker: "Debug · auto steps",
        title: "Paths not taken",
        blurb: "Lines scored but not kept as Matches, plus each automatic search step.",
        detail: [
            "Shows once Sense leaves lines in Not followed, or runs more than one auto step.",
            "Green = how many lines stayed on Matches that step. Red = how many went to Not followed. Click a line or step query to load it into Ask.",
        ],
        needsAside: true,
    },
    {
        id: "prefs",
        kicker: "Store · tuning",
        title: "Dismiss & rank prefs",
        blurb: "“Not a match” and ↑↓ nudges from the desk — charted from the preference store.",
        detail: [
            "Pulls from the persistent preference log (JSONL now; same API for DB/cache later). Filterable to this Ask or all Asks.",
            "Useful for tuning exploration: where Sense looked strong but you dismissed it, and which ranks get nudged.",
        ],
        needsLive: false,
    },
];

function FigureBody({
    id,
    hits,
    unfollowed,
    query,
    trail,
    triedQueries,
    feedbackEpoch,
    prefsScope,
    onTuneAsk,
}: {
    id: FigureId;
    hits: SearchHit[];
    unfollowed: SearchGlance[];
    query: string;
    trail: SearchDecision[];
    triedQueries: string[];
    feedbackEpoch: number;
    prefsScope: "ask" | "all";
    onTuneAsk?: (text: string) => void;
}) {
    switch (id) {
        case "held":
            return <HeldAskCharts hits={hits} unfollowed={unfollowed} query={query} />;
        case "dual":
            return <DualSpaceChart height={280} liveHits={hits} allowSketch={false} />;
        case "paths":
            return (
                <PathsAsideCharts
                    unfollowed={unfollowed}
                    held={hits}
                    trail={trail}
                    triedQueries={triedQueries}
                    query={query}
                    onTuneAsk={onTuneAsk}
                />
            );
        case "prefs":
            return (
                <FeedbackPrefsChart
                    ask={prefsScope === "ask" ? query : undefined}
                    mode="all"
                    refreshKey={feedbackEpoch}
                    scopeNote={
                        prefsScope === "ask" && query
                            ? `Filtered to this Ask (“${query}”). Switch scope for the full store — later: user vs public exploration modes.`
                            : "All stored dismiss / rank prefs. Later the same endpoint can serve user or public exploration modes from DB/cache."
                    }
                />
            );
        default:
            return null;
    }
}

/**
 * Floating figure popups over the Research desk — live Ask + preference store.
 */
export default function ResearchFiguresDialog({
    open,
    onClose,
    hits = [],
    unfollowed = [],
    query = "",
    trail = [],
    triedQueries = [],
    initialFigure = null,
    feedbackEpoch = 0,
    onTuneAsk,
}: {
    open: boolean;
    onClose: () => void;
    hits?: SearchHit[];
    unfollowed?: SearchGlance[];
    query?: string;
    trail?: SearchDecision[];
    triedQueries?: string[];
    initialFigure?: FigureId | null;
    /** Bump when the user records Not a match / rank prefs. */
    feedbackEpoch?: number;
    onTuneAsk?: (text: string) => void;
}) {
    const [active, setActive] = useState<FigureId | null>(null);
    const [prefsScope, setPrefsScope] = useState<"ask" | "all">("all");
    const hasLive = hits.length > 0 || unfollowed.length > 0;
    const hasAside =
        unfollowed.length > 0 ||
        trail.length > 0 ||
        triedQueries.some((q) => q.trim() && q.trim() !== query.trim());

    const catalog = FIGURES.filter((f) => !(f.needsAside && !hasAside));

    useEffect(() => {
        if (!open) {
            setActive(null);
            return;
        }
        const want = initialFigure ?? null;
        if (want === "paths" && !hasAside) {
            setActive(null);
            return;
        }
        setActive(want);
    }, [open, initialFigure, hasAside]);

    useEffect(() => {
        if (!open) return;
        const onKey = (e: KeyboardEvent) => {
            if (e.key !== "Escape") return;
            if (active) setActive(null);
            else onClose();
        };
        window.addEventListener("keydown", onKey);
        return () => window.removeEventListener("keydown", onKey);
    }, [open, active, onClose]);

    if (!open) return null;

    const fig = active ? FIGURES.find((f) => f.id === active) : null;

    return (
        <div className="research-figures-layer" role="presentation">
            <button
                type="button"
                className="research-figures-veil"
                aria-label="Dismiss figures"
                onClick={onClose}
            />

            {!fig ? (
                <div
                    className="research-figures-popup research-figures-popup--catalog"
                    role="dialog"
                    aria-modal="true"
                    aria-labelledby="research-figures-title"
                >
                    <header className="research-figures-popup-head">
                        <div>
                            <p className="lab-kicker" style={{ marginBottom: "0.2rem" }}>
                                Figures · Ask + forks + prefs
                            </p>
                            <h2 id="research-figures-title" className="research-figures-title">
                                Figures
                            </h2>
                            <p className="research-figures-lede">
                                Live match graphs, optional fork debug, and dismiss / rank
                                prefs from the store.
                            </p>
                        </div>
                        <button
                            type="button"
                            className="research-figures-close"
                            onClick={onClose}
                            aria-label="Close figures"
                        >
                            Close
                        </button>
                    </header>

                    <div className="research-figures-popup-body">
                        <div className="research-figures-catalog">
                            {catalog.map((f) => {
                                const ready = f.id === "prefs" ? true : hasLive;
                                const pill =
                                    f.id === "prefs"
                                        ? "from store"
                                        : f.id === "paths"
                                          ? `${unfollowed.length || trail.length} aside`
                                          : hasLive
                                            ? `${hits.length} matches`
                                            : "needs Ask";
                                return (
                                    <button
                                        key={f.id}
                                        type="button"
                                        className="research-figure-card"
                                        onClick={() => setActive(f.id)}
                                    >
                                        <span className="research-figure-card-kicker">
                                            {f.kicker}
                                            <span
                                                className={
                                                    ready
                                                        ? "research-figure-pill on"
                                                        : "research-figure-pill"
                                                }
                                            >
                                                {pill}
                                            </span>
                                        </span>
                                        <span className="research-figure-card-title">
                                            {f.title}
                                        </span>
                                        <span className="research-figure-card-blurb">
                                            {f.blurb}
                                        </span>
                                    </button>
                                );
                            })}
                        </div>
                    </div>

                    <footer className="research-figures-popup-foot">
                        <p className="research-figures-more" style={{ margin: 0, opacity: 0.65 }}>
                            Couplet / Sound@k priors → Calibrate Sound
                        </p>
                    </footer>
                </div>
            ) : (
                <div
                    className="research-figures-popup research-figures-popup--figure"
                    role="dialog"
                    aria-modal="true"
                    aria-labelledby="research-figure-active-title"
                >
                    <header className="research-figures-popup-head">
                        <div>
                            <p className="lab-kicker" style={{ marginBottom: "0.2rem" }}>
                                {fig.kicker}
                            </p>
                            <h2
                                id="research-figure-active-title"
                                className="research-figures-title"
                            >
                                {fig.title}
                            </h2>
                            <p className="research-figures-lede">{fig.blurb}</p>
                        </div>
                        <div className="research-figures-head-actions">
                            <button
                                type="button"
                                className="research-figures-close"
                                onClick={() => setActive(null)}
                            >
                                All figures
                            </button>
                            <button
                                type="button"
                                className="research-figures-close"
                                onClick={onClose}
                                aria-label="Close figure"
                            >
                                Close
                            </button>
                        </div>
                    </header>

                    <div className="research-figures-popup-body">
                        <article className="research-figure-detail">
                            <div className="research-figure-detail-copy">
                                {fig.detail.map((p) => (
                                    <p key={p.slice(0, 48)} className="lab-panel-body">
                                        {p}
                                    </p>
                                ))}
                                {fig.id === "prefs" ? (
                                    <div className="research-figure-prefs-scope">
                                        <button
                                            type="button"
                                            className={
                                                prefsScope === "all"
                                                    ? "research-figure-scope is-active"
                                                    : "research-figure-scope"
                                            }
                                            onClick={() => setPrefsScope("all")}
                                        >
                                            All Asks
                                        </button>
                                        <button
                                            type="button"
                                            className={
                                                prefsScope === "ask"
                                                    ? "research-figure-scope is-active"
                                                    : "research-figure-scope"
                                            }
                                            disabled={!query.trim()}
                                            onClick={() => setPrefsScope("ask")}
                                            title={
                                                query.trim()
                                                    ? "Filter store to this Ask"
                                                    : "Run an Ask first"
                                            }
                                        >
                                            This Ask
                                        </button>
                                    </div>
                                ) : fig.needsLive && !hasLive ? (
                                    <p className="lab-panel-body research-figure-live-gap">
                                        No matches yet — run Search on the desk, then reopen.
                                    </p>
                                ) : fig.id !== "paths" ? (
                                    <p className="lab-panel-body research-figure-live-ok">
                                        Live for{query ? ` “${query}”` : " this Ask"} ·{" "}
                                        {hits.length} matches
                                        {unfollowed.length
                                            ? ` · ${unfollowed.length} not followed`
                                            : ""}
                                    </p>
                                ) : (
                                    <p className="lab-panel-body research-figure-live-ok">
                                        {unfollowed.length} not followed
                                        {trail.length ? ` · ${trail.length} forks` : ""}
                                    </p>
                                )}
                            </div>
                            <div className="research-figure-detail-chart">
                                <FigureBody
                                    id={fig.id}
                                    hits={hits}
                                    unfollowed={unfollowed}
                                    query={query}
                                    trail={trail}
                                    triedQueries={triedQueries}
                                    feedbackEpoch={feedbackEpoch}
                                    prefsScope={prefsScope}
                                    onTuneAsk={onTuneAsk}
                                />
                            </div>
                        </article>
                    </div>
                </div>
            )}
        </div>
    );
}
