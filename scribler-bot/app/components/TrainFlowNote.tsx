"use client";

/**
 * Calibrate Sound orientation + build stamp (Create Dataset is ScansionDesk alone).
 */

import { useEffect, useState } from "react";
import { loadTrainPrefs } from "./TrainFineTune";

/** Bump when Train / Echo / dual_space contracts change. */
export const SCRIBLER_TRAIN_BUILD = "0.3.4-spondee-gold";

const FLOW = [
    {
        id: "mark",
        title: "Mark",
        body: "Create Dataset: feet, substitutions, end-rhyme, feminine/semi/slant/eye/identical, internal rhyme, assonance/consonance, run-ons. Unpaired scanned lines count for the line exam.",
    },
    {
        id: "quiz",
        title: "Quiz",
        body: "Try quiz: each poem is its own exam. Expected feet come from the marked meter. A spondee you marked is a spondee; a dictionary spondee you balanced to the meter is not. Assonance, consonance, and internal rhyme are equal in-line measurements. Couplet Sound is last-word chime vs a mute line in the whole poem, not filling the famous second line.",
    },
    {
        id: "save",
        title: "Save",
        body: "Save mix writes the Sound ranker and the meter-and-words prior. Shared inversions can then score in Research Sound. Sense Ask stays MiniLM.",
    },
    {
        id: "assess",
        title: "Assess",
        body: "Same-work first, other couplet works second, blank verse only tangentially. Research Sound can then mark shared inversions.",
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
                <p className="train-kicker">Mark → Quiz → Save → Assess</p>
                <p className="train-build" title="Bump SCRIBLER_TRAIN_BUILD when contracts change">
                    {stamp}
                </p>
            </div>

            <ol className="train-flow-steps">
                {FLOW.map((step, i) => (
                    <li key={step.id} className={i === 2 ? "is-here" : undefined}>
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
                This page turns desk encodings into Sound predictions and exams.
                Sense Ask stays MiniLM.
            </p>
        </div>
    );
}
