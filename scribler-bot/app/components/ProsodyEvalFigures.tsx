"use client";

/**
 * Ridge v4 prosody evaluation figures — Calibrate Sound / Evaluate.
 * Static PNGs from training/out/prosody/ridge_v4_final/figures.
 */

import { useState } from "react";

const FIGURES: {
    src: string;
    caption: string;
    alt: string;
}[] = [
    {
        src: "/figures/prosody/a_rhyme_in_out_ablation.png",
        caption:
            "Rhyme-In vs. Rhyme-Out, with Zero-Shot LLM (gpt-4o-mini) on the same matched sample",
        alt: "Bar chart comparing Defaults, Calibrated, Ridge v4, and Zero-Shot LLM Sound ranking",
    },
    {
        src: "/figures/prosody/b_ridge_v4_feature_weights.png",
        caption: "Learned Line-Tape & Phonetic Weights",
        alt: "Bar chart of Ridge v4 Line Tape and phonetic feature weights",
    },
    {
        src: "/figures/prosody/c_per_poem_generalization.png",
        caption: "7-Poem Leave-One-Poem-Out Generalization",
        alt: "Per-poem leave-one-poem-out Sound generalization chart",
    },
];

export default function ProsodyEvalFigures() {
    const [open, setOpen] = useState(false);

    return (
        <section className="train-panel train-prosody-eval space-y-3">
            <div className="flex items-start justify-between gap-3">
                <div>
                    <p className="train-panel-kicker">Prosody Evaluation & Figures</p>
                    <p className="text-[0.72rem] opacity-60 leading-relaxed mt-1 max-w-xl">
                        Ridge v4 Line-Tape ranker. Matched sample: 0.882 MRR vs. 0.862
                        Zero-Shot LLM at 14 ms. Full 7-poem LOPO is the generalization
                        figure, not this sample.
                    </p>
                </div>
                <button
                    type="button"
                    className="train-chip shrink-0"
                    aria-expanded={open}
                    onClick={() => setOpen((o) => !o)}
                >
                    {open ? "Hide" : "Show"}
                </button>
            </div>

            {open ? (
                <div className="train-prosody-eval-grid">
                    <div className="train-prosody-eval-table-wrap">
                        <p className="train-prosody-eval-table-kicker">
                            Untrained LLM vs local Sound rankers
                        </p>
                        <table className="train-prosody-eval-table">
                            <thead>
                                <tr>
                                    <th>Policy</th>
                                    <th>MRR</th>
                                    <th>Sound@5</th>
                                    <th>nDCG@5</th>
                                    <th>s/query</th>
                                </tr>
                            </thead>
                            <tbody>
                                <tr>
                                    <td>Defaults</td>
                                    <td>0.893</td>
                                    <td>0.971</td>
                                    <td>0.738</td>
                                    <td>0.013</td>
                                </tr>
                                <tr>
                                    <td>Calibrated</td>
                                    <td>0.886</td>
                                    <td>0.986</td>
                                    <td>0.797</td>
                                    <td>0.012</td>
                                </tr>
                                <tr>
                                    <td>Ridge v4</td>
                                    <td>0.882</td>
                                    <td>0.979</td>
                                    <td>0.800</td>
                                    <td>0.014</td>
                                </tr>
                                <tr>
                                    <td>Zero-shot LLM</td>
                                    <td>0.862</td>
                                    <td>1.000</td>
                                    <td>0.841</td>
                                    <td>1.251</td>
                                </tr>
                            </tbody>
                        </table>
                        <p className="train-prosody-eval-note">
                            n=140 queries, pool≤12, gpt-4o-mini. Local rankers beat the
                            untrained LLM on MRR and are ~90× faster. The LLM leads
                            nDCG@5 on this small pool. Figure A’s orange LLM bar is a
                            rhyme-in reference, not a true rhyme-out ablation.
                        </p>
                    </div>
                    {FIGURES.map((fig) => (
                        <figure key={fig.src} className="train-prosody-eval-card">
                            {/* Static export from ridge_v4_final; next/image is unnecessary here. */}
                            {/* eslint-disable-next-line @next/next/no-img-element */}
                            <img src={fig.src} alt={fig.alt} />
                            <figcaption>{fig.caption}</figcaption>
                        </figure>
                    ))}
                </div>
            ) : null}
        </section>
    );
}
