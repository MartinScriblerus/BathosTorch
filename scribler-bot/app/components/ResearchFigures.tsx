"use client";

import { useEffect, useState } from "react";
import type { SearchGlance, SearchHit } from "../constants";
import DualSpaceChart from "../lab/DualSpaceChart";
import HeldAskCharts from "../lab/HeldAskCharts";

type FigureId = "held" | "dual";

type FigureDef = {
    id: FigureId;
    kicker: string;
    title: string;
    blurb: string;
    detail: string[];
};

/** Research desk figures — live Sense scores (+ Sound after Explore). */
const FIGURES: FigureDef[] = [
    {
        id: "held",
        kicker: "Live · this Ask",
        title: "What Sense matched",
        blurb: "Works, score spread, and what was left aside — from the current Search.",
        detail: [
            "Filled from lines kept as Matches for this Ask.",
            "Split bar = Matches vs Not followed. Histogram = how close each Match is. Work bars = count of Matches from each book (not a quality score).",
        ],
    },
    {
        id: "dual",
        kicker: "Live · this Ask",
        title: "Meaning nearness",
        blurb: "Match scores as a graph. Sound scatter appears after Explore sound on a card.",
        detail: [
            "Bars = MiniLM cosine to your Ask (closest at the top). Click a bar to inspect one line.",
            "After Explore sound, a Meaning × Sound scatter joins the same points — separate channels, not a fused score.",
        ],
    },
];

/**
 * Floating figure popups over the Research desk — Sense (and Sound) scoring HUD.
 */
export default function ResearchFiguresDialog({
    open,
    onClose,
    hits = [],
    unfollowed = [],
    query = "",
    relation = "similar",
    initialFigure = null,
}: {
    open: boolean;
    onClose: () => void;
    hits?: SearchHit[];
    unfollowed?: SearchGlance[];
    query?: string;
    relation?: "similar" | "opposite" | "orthogonal";
    initialFigure?: FigureId | null;
}) {
    const [active, setActive] = useState<FigureId | null>(null);
    const hasLive = hits.length > 0 || unfollowed.length > 0;

    useEffect(() => {
        if (!open) {
            setActive(null);
            return;
        }
        setActive(initialFigure ?? null);
    }, [open, initialFigure]);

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
                                Figures · Sense scores
                            </p>
                            <h2 id="research-figures-title" className="research-figures-title">
                                Figures
                            </h2>
                            <p className="research-figures-lede">
                                Live match graphs for this Ask. Sound scatter joins after
                                Explore sound on a card.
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
                            {FIGURES.map((f) => {
                                const pill = hasLive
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
                                                    hasLive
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

                    <footer className="research-figures-popup-foot" />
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
                                {!hasLive ? (
                                    <p className="lab-panel-body research-figure-live-gap">
                                        No matches yet — run Search on the desk, then reopen.
                                    </p>
                                ) : (
                                    <p className="lab-panel-body research-figure-live-ok">
                                        Live for{query ? ` “${query}”` : " this Ask"} ·{" "}
                                        {hits.length} matches
                                        {unfollowed.length
                                            ? ` · ${unfollowed.length} not followed`
                                            : ""}
                                    </p>
                                )}
                            </div>
                            <div className="research-figure-detail-chart">
                                {fig.id === "held" ? (
                                    <HeldAskCharts
                                        hits={hits}
                                        unfollowed={unfollowed}
                                        query={query}
                                        relation={relation}
                                    />
                                ) : (
                                    <DualSpaceChart
                                        height={280}
                                        liveHits={hits}
                                        allowSketch={false}
                                    />
                                )}
                            </div>
                        </article>
                    </div>
                </div>
            )}
        </div>
    );
}
