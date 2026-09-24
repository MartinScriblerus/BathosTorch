"use client";

/**
 * Calibrate Sound orientation + build stamp (Create Dataset is ScansionDesk alone).
 */

import { useEffect, useState } from "react";
import { loadTrainPrefs } from "./TrainFineTune";

/** Bump when Train / Echo / dual_space contracts change. */
export const SCRIBLER_TRAIN_BUILD = "0.2.1-calibrate-sound";

const FLOW = [
    {
        id: "mark",
        title: "Mark",
        body: "Create Dataset → mark sound links → download JSONL.",
    },
    {
        id: "calibrate",
        title: "Calibrate",
        body: "Upload here → annotate phones → build pairs → write Sound blend weights.",
    },
    {
        id: "test",
        title: "Test",
        body: "Smoke-test Sound here with the round’s blend. Research Explore sound stays on the legacy poetic scorer.",
    },
] as const;

export default function TrainFlowNote() {
    const [stamp, setStamp] = useState(SCRIBLER_TRAIN_BUILD);

    useEffect(() => {
        const updated = loadTrainPrefs().lastUpdated;
        const round = loadTrainPrefs().activeRoundId;
        const bits = [SCRIBLER_TRAIN_BUILD];
        if (round) bits.push(`round ${round}`);
        if (updated) bits.push(`prefs ${updated.slice(0, 19).replace("T", " ")}`);
        setStamp(bits.join(" · "));
    }, []);

    return (
        <div className="train-flow shrink-0 mb-3 max-w-3xl">
            <div className="train-flow-head">
                <p className="train-kicker">Mark → Calibrate → Test</p>
                <p className="train-build" title="Bump SCRIBLER_TRAIN_BUILD when contracts change">
                    {stamp}
                </p>
            </div>

            <ol className="train-flow-steps">
                {FLOW.map((step, i) => (
                    <li key={step.id} className={i === 1 ? "is-here" : undefined}>
                        <span className="train-step-num">{i + 1}</span>
                        <div>
                            <p className="train-step-title">{step.title}</p>
                            <p className="train-step-body">{step.body}</p>
                        </div>
                    </li>
                ))}
            </ol>

            <p className="train-thesis">
                <em>“The Sound must seem an Echo to the Sense.”</em>
                {" "}
                This page reweights Sound from labeled prosody links. Sense Ask stays MiniLM.
            </p>
        </div>
    );
}
