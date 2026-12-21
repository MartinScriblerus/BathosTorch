"use client";

import { useEffect, useState } from "react";
import type { SearchGlance, SearchHit } from "../constants";
import SearchLatencyFigure, {
    type SearchLatencySnapshot,
} from "./SearchLatencyFigure";
import ContraryEvaluationFigure, {
    type ContraryEvaluationFigureId,
} from "./ContraryEvaluationFigures";
import ProsodyEvalFigures from "./ProsodyEvalFigures";

export type FigureId =
    | "search-latency"
    | "prosody-eval"
    | ContraryEvaluationFigureId;

type FigureDef = {
    id: FigureId;
    kicker: string;
    title: string;
    blurb: string;
    pill?: string;
};

/** Research desk figures — Sense / Contrary / Prosody scoring HUD. */
const FIGURES: FigureDef[] = [
    {
        id: "contrary-pareto",
        kicker: "Contrary evaluation · 26 Ask / 98 passage",
        title: "Reranker vs. Frontier Benchmarks",
        blurb:
            "Compares local rerankers and zero-shot frontier LLMs (gpt-4o, claude-opus-4.5) on ranking quality, net inference latency, and disclosed parameter footprint across same frozen 26-query candidate pool (API latency subtracts the 1,500 ms pacing delay; provider parameter counts remain undisclosed). Row 3 (fine-tuned bi-encoder + repaired cross-encoder) wins on speed and quality, achieving MRR 0.3635 and Hit@1 0.3077 at ~28 ms net rerank time.",
        pill: "frozen",
    },
    {
        id: "contrary-slices",
        kicker: "Contrary evaluation · diagnostics",
        title: "Contrary Category Breakdown",
        blurb:
            "Breaks down Contrary retrieval performance across satiric, monosemous, polysemous, and anachronism categories (gpt-4o reflects n=23 completed-query denominator after provider errors). Full bi-encoder and cross-encoder pipeline leads on satiric (0.3571 Hit@1) and monosemous (0.4167 Hit@1) queries, whereas claude-opus-4.5 currently leads in anachronism retrieval (0.3125 MRR).",
        pill: "slices",
    },
    {
        id: "contrary-progression",
        kicker: "Contrary evaluation · same pool",
        title: "Ablation Step Progression",
        blurb:
            "Traces Contrary ranking lift from baseline (Row 1) to fine-tuned bi-encoder (Row 2) to repaired cross-encoder (Row 3). Tests a fixed candidate pool of 98 passages across 26 queries (mean 3.8 returned, 3 zero-result queries, 0 errors). Moving from baseline to the full local reranker lifts MRR by +25.5% (0.2897 → 0.3635), doubles Hit@1 (0.1538 → 0.3077), and lifts nDCG@10 by +16.5%.",
        pill: "ablation",
    },
    {
        id: "prosody-eval",
        kicker: "Prosody evaluation · Ridge v4",
        title: "Prosody Evaluation",
        blurb:
            "Evaluates local Sound ranking against gpt-4o-mini across a 140-query matched sample, alongside learned Ridge weights (α=100) and 7-poem leave-one-poem-out generalization ordered by poem sample length. Local rankers lead overall MRR (0.8819–0.8929 vs. 0.8615) and full-list nDCG (0.800 for Ridge) while running ~90× faster (~14 ms vs. 1.25 s) at zero API cost.",
        pill: "frozen",
    },
    {
        id: "search-latency",
        kicker: "Measure",
        title: "Latency Across Asks",
        blurb:
            "Displays total wall-clock latency per Ask across live search runs—click any bar to inspect its underlying term-retrieval breakdown.",
        pill: "live",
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
    latency = null,
}: {
    open: boolean;
    onClose: () => void;
    hits?: SearchHit[];
    unfollowed?: SearchGlance[];
    query?: string;
    relation?: "similar" | "opposite" | "orthogonal";
    initialFigure?: FigureId | null;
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
                                            {/* <span className="research-figure-pill on">
                                                {f.pill || "run"}
                                            </span> */}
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
                    className="research-figures-popup research-figures-popup--figure research-figures-popup--wide"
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
                            <div className="research-figure-detail-chart">
                                {fig.id === "search-latency" ? (
                                    <SearchLatencyFigure live={latency} />
                                ) : fig.id === "contrary-pareto" ||
                                  fig.id === "contrary-slices" ||
                                  fig.id === "contrary-progression" ? (
                                    <ContraryEvaluationFigure figure={fig.id} />
                                ) : (
                                    <ProsodyEvalFigures />
                                )}
                            </div>
                        </article>
                    </div>
                </div>
            )}
        </div>
    );
}
