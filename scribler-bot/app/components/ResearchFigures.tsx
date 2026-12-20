"use client";

import { useEffect, useState } from "react";
import type { SearchGlance, SearchHit } from "../constants";
import SoundAtKFigure from "./SoundAtKFigure";
import SoundSenseFigure from "./SoundSenseFigure";
import SearchLatencyFigure, {
    type SearchLatencySnapshot,
} from "./SearchLatencyFigure";
import ContraryEvaluationFigure, {
    type ContraryEvaluationFigureId,
} from "./ContraryEvaluationFigures";
import ProsodyEvalFigures from "./ProsodyEvalFigures";
import { loadLastSenseCheck } from "./SenseCheck";
import { loadTrainPrefs } from "./trainPrefs";

export type FigureId =
    | "sound-sense"
    | "sound-k"
    | "search-latency"
    | "prosody-eval"
    | ContraryEvaluationFigureId;

function FiguresChannelNote() {
    const [note, setNote] = useState("");
    useEffect(() => {
        const mix = loadTrainPrefs().lastMix;
        const sense = loadLastSenseCheck();
        const soundOk = Boolean(mix?.savedAt || mix?.roundId);
        const senseOk = Boolean(sense?.at && sense.similarMrr != null);
        if (soundOk && senseOk) {
            setNote(
                `Your Sound mix is saved, and the last Sense check scored a Similar MRR of ${sense!.similarMrr}.`
            );
        } else if (soundOk) {
            setNote(
                "Your Sound mix is saved. Run Check Sense on the pad to measure your marked passages too."
            );
        } else if (senseOk) {
            setNote(
                `The last Sense check scored a Similar MRR of ${sense!.similarMrr}. Save a Sound mix from the Sound desk to check Sound as well.`
            );
        } else {
            setNote(
                "Neither check has been run yet. Calibrate and save a Sound mix on the Sound desk, then run Check Sense."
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
    pill?: string;
};

/** Research desk figures — live Sense scores (+ Sound after Explore). */
const FIGURES: FigureDef[] = [
    {
        id: "contrary-pareto",
        kicker: "Contrary evaluation · 26 Ask / 98 passage",
        title: "Reranker Pareto frontier",
        blurb: "Compares local rerankers and frontier LLMs on quality, net latency, and known parameter footprint.",
        detail: [
            "All local rows score the same frozen candidate pool. API latency subtracts the 1500 ms pacing delay; API parameter counts remain undisclosed.",
            "Row 3 is the fastest measured quality leader: MRR 0.3635 and Hit@1 0.3077 at approximately 28 ms net rerank time.",
        ],
        pill: "frozen",
    },
    {
        id: "contrary-slices",
        kicker: "Contrary evaluation · diagnostics",
        title: "Contrary slice breakdown",
        blurb: "Compares satiric, monosemous, polysemous, and anachronism performance.",
        detail: [
            "Row 3 leads satiric Hit@1 at 0.3571 and monosemous Hit@1 at 0.4167.",
            "Claude Opus 5.5 is strongest on the anachronism slice (MRR 0.3125); gpt-4o uses its saved n=23 completed-query denominator.",
        ],
        pill: "slices",
    },
    {
        id: "contrary-progression",
        kicker: "Contrary evaluation · same pool",
        title: "Ablation step progression",
        blurb: "Shows the lift from baseline graph to bi-encoder to repaired cross-encoder.",
        detail: [
            "Every row keeps 98 passages across 26 queries, mean 3.8 returned passages, three zero-result queries, and zero errors.",
            "MRR rises 25.5%, Hit@1 doubles, and nDCG@10 rises 16.5% from the baseline graph to the full local reranker.",
        ],
        pill: "ablation",
    },
    {
        id: "prosody-eval",
        kicker: "Prosody evaluation · Ridge v4",
        title: "Prosody Evaluation & Figures",
        blurb: "Matched-sample Sound ranking against gpt-4o-mini, learned Ridge weights, and 7-poem leave-one-poem-out generalization.",
        detail: [
            "The table and Pareto chart use the matched sample of 140 queries. Local rankers lead MRR and are about 90× faster than gpt-4o-mini.",
            "The generalization chart holds out each of the 7 poems in turn. Arbuthnot is the held-out check.",
        ],
        pill: "frozen",
    },
    {
        id: "sound-sense",
        kicker: "Archive · verse",
        title: "Sound neighbors and sense",
        blurb: "Tests whether couplets that repeat each other sit closer in meaning than random lines.",
        detail: [
            "This test asks whether another instance of a poetic couplet is closer in meaning than a randomly selected line.",
            // "The highest pairs are couplets the same printing says again. A second edition is left off. The Similar bar is a floor, so a cosine near 1 still clears 0.56 and 0.70.",
            // "Real poem lines and stored MiniLM vectors. Nothing here changes Search. The reserved fifth is not scored.",
        ],
    },
    {
        id: "sound-k",
        kicker: "Measure",
        title: "Sound@k",
        blurb: "Shows where the line you marked as a sound partner ranks, for each quiz line.",
        detail: [
            "The marked partner should land near the top of the sound ranking for that line.",
            "Each mix is scored on the same quiz lines, and you can open a work or a line to see the rank.",
            "This reads the saved Calibrate Sound mix and does not change how Research orders results.",
        ],
    },
    {
        id: "search-latency",
        kicker: "Measure",
        title: "Search latency",
        // blurb: "Compare total latency across Research Asks; click one to drill into its per-term retrieves.",
        blurb: "",
        detail: [
            // "Top bars are Asks side-by-side (wall time). Click an Ask to see Motif / DNB / period term retrieves for that run.",
            // "History stays in the browser. The same numbers print in the API terminal as a paste block.",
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
    latency = null,
}: {
    open: boolean;
    onClose: () => void;
    hits?: SearchHit[];
    unfollowed?: SearchGlance[];
    query?: string;
    relation?: "similar" | "opposite" | "orthogonal";
    initialFigure?: FigureId | null;
    onOpenSenseCheck?: () => void;
    latency?: SearchLatencySnapshot | null;
}) {
    const [active, setActive] = useState<FigureId | null>(null);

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
                                Figures
                            </p>
                            <h2 id="research-figures-title" className="research-figures-title">
                                Checks you can run
                            </h2>
                            <p className="research-figures-lede">
                                Each card below opens a check on your marked data.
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
                                return (
                                    <button
                                        key={f.id}
                                        type="button"
                                        className="research-figure-card"
                                        onClick={() => setActive(f.id)}
                                    >
                                        <span className="research-figure-card-kicker">
                                            {f.kicker}
                                            <span className="research-figure-pill on">{f.pill || "run"}</span>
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
                                        Scores how highly the embedding model ranks the passages you marked. It does not change Research.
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
                        fig.id === "sound-sense" ||
                        fig.id === "sound-k" ||
                        fig.id === "search-latency" ||
                        fig.id === "contrary-pareto" ||
                        fig.id === "contrary-slices" ||
                        fig.id === "contrary-progression" ||
                        fig.id === "prosody-eval"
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
                            </div>
                            <div className="research-figure-detail-chart">
                                {fig.id === "sound-sense" ? (
                                    <SoundSenseFigure />
                                ) : fig.id === "search-latency" ? (
                                    <SearchLatencyFigure live={latency} />
                                ) : fig.id === "contrary-pareto" ||
                                  fig.id === "contrary-slices" ||
                                  fig.id === "contrary-progression" ? (
                                    <ContraryEvaluationFigure figure={fig.id} />
                                ) : fig.id === "prosody-eval" ? (
                                    <ProsodyEvalFigures />
                                ) : (
                                    <SoundAtKFigure />
                                )}
                            </div>
                        </article>
                    </div>
                </div>
            )}
        </div>
    );
}
