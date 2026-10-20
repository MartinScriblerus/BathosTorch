"use client";

import { useEffect, useState } from "react";
import type { SearchGlance, SearchHit } from "../constants";
import DualSpaceChart from "../lab/DualSpaceChart";
import HeldAskCharts from "../lab/HeldAskCharts";
import SoundAtKFigure from "./SoundAtKFigure";
import SoundSenseFigure from "./SoundSenseFigure";
import { loadLastSenseCheck } from "./SenseCheck";
import { loadTrainPrefs } from "./trainPrefs";

type FigureId = "held" | "dual" | "sound-sense" | "sound-k";

function FiguresChannelNote() {
    const [note, setNote] = useState("");
    useEffect(() => {
        const mix = loadTrainPrefs().lastMix;
        const sense = loadLastSenseCheck();
        const soundOk = Boolean(mix?.savedAt || mix?.roundId);
        const senseOk = Boolean(sense?.at && sense.similarMrr != null);
        if (soundOk && senseOk) {
            setNote(
                `Channels checked · Sound mix saved · Sense@k Similar MRR ${sense!.similarMrr}. Richer figure ideas can build on both.`
            );
        } else if (soundOk) {
            setNote(
                "Sound mix is saved. Run Check Sense on the pad so Motif gold is measured before inventing denser figures."
            );
        } else if (senseOk) {
            setNote(
                `Sense@k ran (Similar MRR ${sense!.similarMrr}). Save a Sound mix from the Sound desk so both channels are trustworthy.`
            );
        } else {
            setNote(
                "Richer figures wait on two checks: Sound desk → Calibrate Sound → Save mix, and Check Sense (measure only)."
            );
        }
    }, []);
    if (!note) return null;
    return <p className="research-figures-channel-note">{note}</p>;
}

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
    {
        id: "sound-sense",
        kicker: "Archive · verse",
        title: "Sound neighbors and sense",
        blurb: "Run the bar sweep or the couplet test, or read the thirty highest stored couplet pairs.",
        detail: [
            "A couplet is two end words. The test asks whether another instance is closer in meaning, including when the match sits on either line.",
            "The highest pairs are couplets the same printing says again. A second edition is left off. The Similar bar is a floor, so a cosine near 1 still clears 0.56 and 0.70.",
            "Real poem lines and stored MiniLM vectors. Nothing here changes Search. The reserved fifth is not scored.",
        ],
    },
    {
        id: "sound-k",
        kicker: "Measure",
        title: "Sound@k",
        blurb: "Partner rank on the saved mix. Open a work or a quiz line.",
        detail: [
            "The marked partner should land near the top of the sound list for that line.",
            "Each mix is scored on the same quiz lines. Open a work or a line to see the rank.",
            "This reads the saved Calibrate Sound mix. It does not change Sense Ask order.",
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
    onOpenSenseCheck,
}: {
    open: boolean;
    onClose: () => void;
    hits?: SearchHit[];
    unfollowed?: SearchGlance[];
    query?: string;
    relation?: "similar" | "opposite" | "orthogonal";
    initialFigure?: "held" | "dual" | null;
    onOpenSenseCheck?: () => void;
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
                                Live match graphs, the couplet test, Sound@k, and Sense@k.
                            </p>
                            <FiguresChannelNote />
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
                                const isTest = f.id === "sound-sense" || f.id === "sound-k";
                                const pill = isTest
                                    ? "run"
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
                                                    isTest || hasLive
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
                            {onOpenSenseCheck ? (
                                <button
                                    type="button"
                                    className="research-figure-card"
                                    onClick={onOpenSenseCheck}
                                >
                                    <span className="research-figure-card-kicker">
                                        Measure
                                        <span className="research-figure-pill on">pad</span>
                                    </span>
                                    <span className="research-figure-card-title">Check Sense</span>
                                    <span className="research-figure-card-blurb">
                                        Sense@k on the pad gold. Measure only. The pad still has this too.
                                    </span>
                                </button>
                            ) : null}
                        </div>
                    </div>

                    <footer className="research-figures-popup-foot" />
                </div>
            ) : (
                <div
                    className={
                        fig.id === "sound-sense" || fig.id === "sound-k"
                            ? "research-figures-popup research-figures-popup--figure research-figures-popup--wide"
                            : "research-figures-popup research-figures-popup--figure"
                    }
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
                                {fig.id === "sound-sense" || fig.id === "sound-k" ? null : !hasLive ? (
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
                                {fig.id === "sound-sense" ? (
                                    <SoundSenseFigure />
                                ) : fig.id === "sound-k" ? (
                                    <SoundAtKFigure />
                                ) : fig.id === "held" ? (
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
