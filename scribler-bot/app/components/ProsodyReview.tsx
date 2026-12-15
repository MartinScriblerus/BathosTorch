"use client";

import { useCallback, useEffect, useState } from "react";

type SyllableWord = { raw?: string; syllables?: string[] };
type Foot = { foot_type?: string; substitution?: boolean };
type Markup = {
    meter?: string;
    meter_length?: string;
    syllable_count?: number;
    rhyme_part?: string;
    feet?: Foot[];
    contour?: { value?: string };
    words?: SyllableWord[];
    phenomena?: string[];
};

type Candidate = {
    candidate_id: string;
    work_id: string;
    text: string;
    system_markup: Markup;
};

type Seed = {
    seed_id: string;
    work_id: string;
    split: string;
    text: string;
    human_markup: Markup;
    candidates: Candidate[];
};

type Payload = {
    done?: boolean;
    completed?: number;
    total?: number;
    batch_label?: string;
    seed?: Seed | null;
    detail?: string;
};

type Tier = "tier_1" | "tier_2" | "tier_3";
type Mark = { human_tier?: Tier };

const TIERS: { key: Tier; label: string }[] = [
    { key: "tier_1", label: "1 Strong / Echo" },
    { key: "tier_2", label: "2 Partial / Close" },
    { key: "tier_3", label: "3 No match" },
];

function syllableLine(words: SyllableWord[] | undefined): string {
    if (!words?.length) return "";
    return words
        .map((word) => (word.syllables?.length ? word.syllables.join("-") : word.raw || ""))
        .join("  ");
}

function feetLine(feet: Foot[] | undefined): string {
    if (!feet?.length) return "";
    return feet
        .map((foot) => `${foot.foot_type || "foot"}${foot.substitution ? "*" : ""}`)
        .join(" ");
}

function HumanMarkup({ markup }: { markup: Markup }) {
    const meter = [markup.meter, markup.meter_length].filter(Boolean).join(" ");
    const contour = markup.contour?.value;
    return (
        <div className="prosody-review-markup">
            <p>{[meter, contour && `contour ${contour}`].filter(Boolean).join(" · ")}</p>
            {markup.feet?.length ? <p>feet {feetLine(markup.feet)}</p> : null}
            {markup.words?.length ? <p className="prosody-review-syllables">{syllableLine(markup.words)}</p> : null}
        </div>
    );
}

function CandidateHint({ markup }: { markup: Markup }) {
    const bits = [
        markup.syllable_count ? `${markup.syllable_count} syllables` : "",
        markup.rhyme_part ? `rhyme ${markup.rhyme_part}` : "",
    ].filter(Boolean);
    if (!bits.length) return null;
    return <p className="prosody-review-subtle">{bits.join(" · ")}</p>;
}

export default function ProsodyReview() {
    const [payload, setPayload] = useState<Payload | null>(null);
    const [error, setError] = useState<string | null>(null);
    const [busy, setBusy] = useState(false);
    const [focus, setFocus] = useState(0);
    const [marks, setMarks] = useState<Record<string, Mark>>({});

    const load = useCallback(async () => {
        setError(null);
        const res = await fetch("/api/prosody-review/next", { cache: "no-store" });
        const data = (await res.json()) as Payload;
        if (!res.ok) {
            setError(data.detail || "Could not load the next seed.");
            setPayload(null);
            return;
        }
        setPayload(data);
        setFocus(0);
        setMarks({});
    }, []);

    useEffect(() => {
        void load();
    }, [load]);

    const seed = payload?.seed;
    const candidates = seed?.candidates || [];

    const setTier = useCallback((index: number, tier: Tier) => {
        const cand = candidates[index];
        if (!cand) return;
        setMarks((prev) => ({
            ...prev,
            [cand.candidate_id]: { human_tier: tier },
        }));
        setFocus(Math.min(index + 1, Math.max(candidates.length - 1, 0)));
    }, [candidates]);

    const save = useCallback(async () => {
        if (!seed || busy) return;
        setBusy(true);
        setError(null);
        try {
            const res = await fetch("/api/prosody-review/submit", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    seed_id: seed.seed_id,
                    judgments: candidates.map((cand) => ({
                        candidate_id: cand.candidate_id,
                        human_tier: marks[cand.candidate_id]?.human_tier ?? "tier_3",
                    })),
                }),
            });
            const data = (await res.json()) as Payload;
            if (!res.ok) {
                setError(data.detail || "Save failed.");
                return;
            }
            await load();
        } finally {
            setBusy(false);
        }
    }, [busy, candidates, load, marks, seed]);

    useEffect(() => {
        const onKey = (event: KeyboardEvent) => {
            const tag = (event.target as HTMLElement | null)?.tagName;
            if (tag === "INPUT" || tag === "TEXTAREA") return;
            if (event.key === "1" || event.key === "2" || event.key === "3") {
                event.preventDefault();
                const tier = event.key === "1" ? "tier_1" : event.key === "2" ? "tier_2" : "tier_3";
                setTier(focus, tier);
            } else if (event.key === "Enter") {
                event.preventDefault();
                void save();
            }
        };
        window.addEventListener("keydown", onKey);
        return () => window.removeEventListener("keydown", onKey);
    }, [focus, save, setTier]);

    if (error && !seed) {
        return <p className="prosody-review-note">{error}</p>;
    }
    if (!payload) {
        return <p className="prosody-review-note">Loading the next seed.</p>;
    }
    if (payload.done || !seed) {
        return (
            <p className="prosody-review-note">
                Review complete. {payload.completed ?? 0} / {payload.total ?? 0} seeds saved.
            </p>
        );
    }

    return (
        <div className="prosody-review">
            <header className="prosody-review-banner">
                <p className="prosody-review-kicker">
                    {payload.completed ?? 0} / {payload.total ?? 0}
                    {payload.batch_label ? ` · ${payload.batch_label}` : ""}
                </p>
                {/* <p className="prosody-review-kicker">
                    Human grading for prosody ablations and ranker fine-tuning.
                </p> */}
                {/* <p>
                    Pinning graded human relevance (2 / 1 / 0) to measure ranking quality (NDCG@k) for prosody ablations and future ranker fine-tuning.
                </p> */}
                <p className="prosody-review-kicker">Judge by ear against the pinned seed</p>
                <ul className="prosody-review-rubric">
                    <li>1 — Strong / Echo (2 pts): Shares meter AND sonic texture (rhyme, assonance, alliteration, or internal echoes).</li>
                    <li>2 — Partial / Close (1 pt): Shares noticeable rhythm, rhyme, or sound similarities, even if the full line differs.</li>
                    <li>3 — No Match (0 pts): Distinct sound and rhythm (even if words or topic overlap).</li>
                </ul>
            </header>
            <div className="prosody-review-meta">
                <span className="create-data-tab is-active">{seed.split}</span>
                <span className="prosody-review-note">1 or 2 on a match · Enter saves, leaving the rest as no match</span>
            </div>
            {error ? <p className="prosody-review-note">{error}</p> : null}
            <article className="prosody-review-seed">
                <p className="prosody-review-kicker">{seed.work_id}</p>
                <p className="prosody-review-line">{seed.text}</p>
                <HumanMarkup markup={seed.human_markup} />
            </article>
            <ol className="prosody-review-list">
                {candidates.map((cand, index) => {
                    const chosen = marks[cand.candidate_id]?.human_tier ?? "tier_3";
                    return (
                        <li
                            key={cand.candidate_id}
                            className={index === focus ? "prosody-review-card is-focus" : "prosody-review-card"}
                            onClick={() => setFocus(index)}
                        >
                            <p className="prosody-review-kicker">{cand.work_id} · {cand.candidate_id}</p>
                            <p className="prosody-review-line">{cand.text}</p>
                            <CandidateHint markup={cand.system_markup} />
                            <div className="prosody-review-actions" role="group" aria-label="Judgment">
                                {TIERS.map((tier) => (
                                    <button
                                        key={tier.key}
                                        type="button"
                                        className={
                                            chosen === tier.key
                                                ? "create-data-tab is-active"
                                                : "create-data-tab"
                                        }
                                        onClick={(event) => {
                                            event.stopPropagation();
                                            setTier(index, tier.key);
                                        }}
                                    >
                                        {tier.label}
                                    </button>
                                ))}
                            </div>
                        </li>
                    );
                })}
            </ol>
            <button
                type="button"
                className="create-data-tab is-active"
                disabled={busy}
                onClick={() => void save()}
            >
                {busy ? "Saving" : "Save and next"}
            </button>
        </div>
    );
}
