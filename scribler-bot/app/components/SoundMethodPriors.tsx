"use client";

/**
 * Chicago / Sound method figures — live next to Calibrate Sound, not dumped on /lab.
 * Plus Sense preference charts from the feedback store (tuning / exploration).
 */

import { useState } from "react";
import CoupletPressureChart from "../lab/CoupletPressureChart";
import FeedbackPrefsChart from "../lab/FeedbackPrefsChart";
import PopeSpineChart from "../lab/PopeSpineChart";
import SoundAtKAndForms from "../lab/SoundAtKAndForms";
import { BYRON_COUPLET_CAVEAT, CHICAGO_SOURCE, EVAL_NOTE } from "../lab/data";

type PanelId = "couplet" | "spine" | "soundk" | "senseprefs";

const PANELS: {
    id: PanelId;
    tab: string;
    title: string;
    why: string;
    caption: string;
}[] = [
    {
        id: "couplet",
        tab: "Couplet pressure",
        title: "How often neighboring lines share a rhyme",
        why: "Augustan satire lives on adjacent AA pairs. That density is why Sound weights rhyme heavily when you calibrate — Pope and Dryden sit near the top of this Chicago gold comparison.",
        caption: `${CHICAGO_SOURCE} ${BYRON_COUPLET_CAVEAT}`,
    },
    {
        id: "spine",
        tab: "Pope’s spine",
        title: "How long the rhyme pattern runs",
        why: "Pope’s markings are usually chains of couplets (AABBCC…), not lone pairs. Create Dataset can treat consecutive rhyming links as Sound positives without re-labeling every couplet by hand.",
        caption: "From english_gold/pope.pgold — end-words per marked stanza.",
    },
    {
        id: "soundk",
        tab: "Sound@k",
        title: "How often the right rhyme neighbor sits near the top",
        why: "This is the eval Calibrate Sound runs on holdout pairs. After you upload JSONL, the live Sound@k numbers on this page replace the sketch — rhyme / partial-phone / meter weights chase that curve.",
        caption: EVAL_NOTE,
    },
    {
        id: "senseprefs",
        tab: "Sense prefs",
        title: "How you’ve assessed Sense matches",
        why: "Not a match and ↑↓ on the Research desk write to the preference store. Charted here for tuning exploration — same backend payload Figures use. Swap JSONL for DB/cache later without changing the chart.",
        caption:
            "GET /scriblerus/feedback/sense?view=chart — local store now; user/public modes when the DB lands.",
    },
];

export default function SoundMethodPriors() {
    const [open, setOpen] = useState(false);
    const [active, setActive] = useState<PanelId>("couplet");
    const panel = PANELS.find((p) => p.id === active) || PANELS[0];

    return (
        <section className="train-panel train-method-priors space-y-3">
            <div className="flex items-start justify-between gap-3">
                <div>
                    <p className="train-panel-kicker">Method figures · Sound priors + Sense prefs</p>
                    <p className="text-[0.72rem] opacity-60 leading-relaxed mt-1 max-w-xl">
                        Chicago markings for Sound calibration, plus your Sense assessments
                        from the preference store. Open one at a time.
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
                <>
                    <div className="train-method-tabs" role="tablist" aria-label="Method figures">
                        {PANELS.map((p) => (
                            <button
                                key={p.id}
                                type="button"
                                role="tab"
                                aria-selected={p.id === active}
                                className={
                                    p.id === active
                                        ? "train-method-tab is-active"
                                        : "train-method-tab"
                                }
                                onClick={() => setActive(p.id)}
                            >
                                {p.tab}
                            </button>
                        ))}
                    </div>

                    <div className="train-method-body">
                        <h2 className="train-method-title">{panel.title}</h2>
                        <p className="text-[0.78rem] leading-relaxed opacity-75 mb-3">
                            {panel.why}
                        </p>
                        <div className="train-method-chart">
                            {panel.id === "couplet" ? (
                                <CoupletPressureChart height={300} />
                            ) : null}
                            {panel.id === "spine" ? <PopeSpineChart height={280} /> : null}
                            {panel.id === "soundk" ? <SoundAtKAndForms /> : null}
                            {panel.id === "senseprefs" ? (
                                <FeedbackPrefsChart mode="all" />
                            ) : null}
                        </div>
                        <p className="train-method-caption">{panel.caption}</p>
                    </div>
                </>
            ) : null}
        </section>
    );
}
