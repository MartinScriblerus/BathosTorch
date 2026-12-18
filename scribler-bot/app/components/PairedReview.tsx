"use client";

/**
 * Paired Review — mark Sound × Sense cells for dual-channel eval.
 * Primary marks are two binaries. Literary names are derived glosses.
 */

import { useEffect, useMemo, useState } from "react";

const STORAGE_KEY = "scribler_paired_review_v1";

type SoundLock = "yes" | "no" | "unsure";
type SenseOfAsk = "similar" | "contrary" | "neither" | "other_motif";
type FormKind = "verse" | "prose";
type SearchTier = "thorough" | "shortlist" | "hop" | "unknown";

type PairedMark = {
    id: string;
    ask: string;
    seed_line: string;
    candidate_text: string;
    candidate_form: FormKind;
    sound_lock: SoundLock;
    sense_of_ask: SenseOfAsk;
    other_motif: string;
    sense_false_friend: boolean;
    search_tier: SearchTier;
    notes: string;
    cell: string;
    gloss: string;
    saved_at: string;
};

const SOUND_OPTS: { key: SoundLock; label: string }[] = [
    { key: "yes", label: "Sound locks" },
    { key: "no", label: "Sound does not lock" },
    { key: "unsure", label: "Unsure" },
];

const SENSE_OPTS: { key: SenseOfAsk; label: string }[] = [
    { key: "similar", label: "Sense of the Ask · Similar" },
    { key: "contrary", label: "Sense of the Ask · Contrary" },
    { key: "neither", label: "Not the Ask's Sense" },
    { key: "other_motif", label: "A different Motif" },
];

function senseHolds(sense: SenseOfAsk): boolean {
    return sense === "similar" || sense === "contrary";
}

export function pairedCell(sound: SoundLock, sense: SenseOfAsk): string {
    if (sound === "unsure") return "pending";
    const soundYes = sound === "yes";
    const senseYes = senseHolds(sense);
    if (soundYes && senseYes) return "sound_and_sense";
    if (soundYes && !senseYes) return "sound_without_sense";
    if (!soundYes && senseYes) return "sense_without_sound";
    return "neither";
}

export function pairedGloss(
    sound: SoundLock,
    sense: SenseOfAsk,
    otherMotif: string,
): string {
    const cell = pairedCell(sound, sense);
    if (cell === "pending") return "Hold the literary name until Sound is judged.";
    if (cell === "sound_and_sense" && sense === "similar") {
        return "Echo · Sound locks and Sense holds the Ask.";
    }
    if (cell === "sound_and_sense" && sense === "contrary") {
        return "Opposite chime · Sound locks and the Contrary pole holds.";
    }
    if (cell === "sound_without_sense" && sense === "other_motif") {
        return otherMotif.trim()
            ? `Bridge · Sound locks and Sense opens “${otherMotif.trim()}”.`
            : "Bridge · Sound locks and Sense opens another Motif. Name that Motif.";
    }
    if (cell === "sound_without_sense") {
        return "Sound without Sense · cadence without the Ask.";
    }
    if (cell === "sense_without_sound") {
        return "Muted Sense · the Ask holds and Sound does not lock.";
    }
    return "Neither · no Sound lock and no Sense of the Ask.";
}

const CELL_LABEL: Record<string, string> = {
    sound_and_sense: "Sound + Sense of the Ask",
    sound_without_sense: "Sound without Sense",
    sense_without_sound: "Sense without Sound · muted Sense",
    neither: "Neither",
    pending: "Pending",
};

function emptyDraft(): Omit<PairedMark, "id" | "cell" | "gloss" | "saved_at"> {
    return {
        ask: "",
        seed_line: "",
        candidate_text: "",
        candidate_form: "verse",
        sound_lock: "unsure",
        sense_of_ask: "neither",
        other_motif: "",
        sense_false_friend: false,
        search_tier: "unknown",
        notes: "",
    };
}

function loadMarks(): PairedMark[] {
    if (typeof window === "undefined") return [];
    try {
        const raw = window.localStorage.getItem(STORAGE_KEY);
        const parsed = raw ? JSON.parse(raw) : [];
        return Array.isArray(parsed) ? parsed : [];
    } catch {
        return [];
    }
}

export default function PairedReview() {
    const [draft, setDraft] = useState(emptyDraft);
    const [marks, setMarks] = useState<PairedMark[]>([]);
    const [status, setStatus] = useState("");

    useEffect(() => {
        setMarks(loadMarks());
    }, []);

    const cell = pairedCell(draft.sound_lock, draft.sense_of_ask);
    const gloss = pairedGloss(draft.sound_lock, draft.sense_of_ask, draft.other_motif);
    const canSave =
        draft.ask.trim().length > 0 &&
        draft.candidate_text.trim().length > 0 &&
        draft.sound_lock !== "unsure";

    const counts = useMemo(() => {
        const next: Record<string, number> = {};
        for (const row of marks) {
            next[row.cell] = (next[row.cell] || 0) + 1;
        }
        return next;
    }, [marks]);

    const persist = (next: PairedMark[]) => {
        setMarks(next);
        window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    };

    const save = () => {
        if (!canSave) {
            setStatus("Need an Ask, a candidate line, and a Sound judgment.");
            return;
        }
        const row: PairedMark = {
            ...draft,
            ask: draft.ask.trim(),
            seed_line: draft.seed_line.trim(),
            candidate_text: draft.candidate_text.trim(),
            other_motif: draft.other_motif.trim(),
            notes: draft.notes.trim(),
            id: `pr_${Date.now()}`,
            cell,
            gloss,
            saved_at: new Date().toISOString(),
        };
        persist([row, ...marks]);
        setDraft(emptyDraft());
        setStatus("Saved in this browser. Download the JSONL before you clear it.");
    };

    const download = () => {
        const body = marks.map((row) => JSON.stringify(row)).join("\n");
        const blob = new Blob([body ? `${body}\n` : ""], { type: "application/jsonl" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "paired_review.jsonl";
        a.click();
        URL.revokeObjectURL(url);
    };

    return (
        <div className="paired-review">
            <h1 className="sense-pad-title">Paired Review</h1>
            <p className="sense-pad-lede">
                Mark one candidate against an Ask. Judge two facts by hand:
                whether Sound locks, and whether Sense holds the Ask. The
                four cells below are the test labels. Echo, irony, and bridge
                are glosses derived from those cells. Marks stay in this
                browser until you download <code>paired_review.jsonl</code>.
                This desk does not write Sound gold or the Sense pad.
            </p>

            <section className="paired-review-grid" aria-label="Test cells">
                <article>
                    <p className="prosody-review-kicker">Sound + Sense of the Ask</p>
                    <p>Cadence locks and the line holds the Ask, Similar or Contrary.</p>
                </article>
                <article>
                    <p className="prosody-review-kicker">Sound without Sense</p>
                    <p>Cadence locks. The Ask does not hold. A named other Motif is a bridge.</p>
                </article>
                <article>
                    <p className="prosody-review-kicker">Sense without Sound</p>
                    <p>The Ask holds. Cadence does not lock. Muted Sense.</p>
                </article>
                <article>
                    <p className="prosody-review-kicker">Neither</p>
                    <p>No Sound lock and no Sense of the Ask. A distractor.</p>
                </article>
            </section>

            <form
                className="paired-review-form"
                onSubmit={(event) => {
                    event.preventDefault();
                    save();
                }}
            >
                <label>
                    Ask / Motif
                    <input
                        value={draft.ask}
                        onChange={(e) => setDraft({ ...draft, ask: e.target.value })}
                        placeholder="What is this about?"
                    />
                </label>
                <label>
                    Seed line, if this is a second hop
                    <input
                        value={draft.seed_line}
                        onChange={(e) => setDraft({ ...draft, seed_line: e.target.value })}
                        placeholder="Optional held line"
                    />
                </label>
                <label>
                    Candidate line
                    <textarea
                        value={draft.candidate_text}
                        onChange={(e) =>
                            setDraft({ ...draft, candidate_text: e.target.value })
                        }
                        rows={3}
                        placeholder="The line under review"
                    />
                </label>
                <div className="paired-review-row">
                    <label>
                        Form
                        <select
                            value={draft.candidate_form}
                            onChange={(e) =>
                                setDraft({
                                    ...draft,
                                    candidate_form: e.target.value as FormKind,
                                })
                            }
                        >
                            <option value="verse">Verse</option>
                            <option value="prose">Prose</option>
                        </select>
                    </label>
                    <label>
                        Search tier that produced it
                        <select
                            value={draft.search_tier}
                            onChange={(e) =>
                                setDraft({
                                    ...draft,
                                    search_tier: e.target.value as SearchTier,
                                })
                            }
                        >
                            <option value="unknown">Unknown / typed by hand</option>
                            <option value="thorough">Thorough · every verse line</option>
                            <option value="shortlist">Sense-card shortlist · 2,500</option>
                            <option value="hop">Explore hop · 2,500</option>
                        </select>
                    </label>
                </div>

                <fieldset>
                    <legend>1. Sound lock, by ear</legend>
                    <div className="prosody-review-actions">
                        {SOUND_OPTS.map((opt) => (
                            <button
                                key={opt.key}
                                type="button"
                                className={
                                    draft.sound_lock === opt.key
                                        ? "create-data-tab is-active"
                                        : "create-data-tab"
                                }
                                onClick={() => setDraft({ ...draft, sound_lock: opt.key })}
                            >
                                {opt.label}
                            </button>
                        ))}
                    </div>
                </fieldset>

                <fieldset>
                    <legend>2. Sense of the Ask</legend>
                    <div className="prosody-review-actions">
                        {SENSE_OPTS.map((opt) => (
                            <button
                                key={opt.key}
                                type="button"
                                className={
                                    draft.sense_of_ask === opt.key
                                        ? "create-data-tab is-active"
                                        : "create-data-tab"
                                }
                                onClick={() =>
                                    setDraft({ ...draft, sense_of_ask: opt.key })
                                }
                            >
                                {opt.label}
                            </button>
                        ))}
                    </div>
                </fieldset>

                {draft.sense_of_ask === "other_motif" ? (
                    <label>
                        Other Motif
                        <input
                            value={draft.other_motif}
                            onChange={(e) =>
                                setDraft({ ...draft, other_motif: e.target.value })
                            }
                            placeholder="Name the Sense this line actually opens"
                        />
                    </label>
                ) : null}

                <label className="paired-review-check">
                    <input
                        type="checkbox"
                        checked={draft.sense_false_friend}
                        onChange={(e) =>
                            setDraft({
                                ...draft,
                                sense_false_friend: e.target.checked,
                            })
                        }
                    />
                    Sense false friend · the surface word is present, the period sense is wrong
                </label>

                <label>
                    Notes
                    <textarea
                        value={draft.notes}
                        onChange={(e) => setDraft({ ...draft, notes: e.target.value })}
                        rows={2}
                    />
                </label>

                <p className="paired-review-derived">
                    Cell: <strong>{CELL_LABEL[cell] || cell}</strong>
                    <br />
                    Gloss: {gloss}
                </p>
                <button type="submit" className="create-data-tab is-active" disabled={!canSave}>
                    Save mark
                </button>
                {status ? <p className="prosody-review-note">{status}</p> : null}
            </form>

            <section className="paired-review-bag">
                <div className="paired-review-row">
                    <p className="prosody-review-kicker">
                        {marks.length} mark{marks.length === 1 ? "" : "s"}
                        {counts.sound_and_sense
                            ? ` · ${counts.sound_and_sense} Sound+Sense`
                            : ""}
                        {counts.sound_without_sense
                            ? ` · ${counts.sound_without_sense} Sound without Sense`
                            : ""}
                        {counts.sense_without_sound
                            ? ` · ${counts.sense_without_sound} muted Sense`
                            : ""}
                        {counts.neither ? ` · ${counts.neither} neither` : ""}
                    </p>
                    <button
                        type="button"
                        className="create-data-tab"
                        onClick={download}
                        disabled={!marks.length}
                    >
                        Download paired_review.jsonl
                    </button>
                </div>
                <ol className="prosody-review-list">
                    {marks.map((row) => (
                        <li key={row.id} className="prosody-review-card">
                            <p className="prosody-review-kicker">
                                {CELL_LABEL[row.cell] || row.cell} · {row.candidate_form} ·{" "}
                                {row.search_tier}
                            </p>
                            <p className="prosody-review-line">{row.candidate_text}</p>
                            <p className="prosody-review-subtle">Ask: {row.ask}</p>
                            {row.seed_line ? (
                                <p className="prosody-review-subtle">Seed: {row.seed_line}</p>
                            ) : null}
                            <p className="prosody-review-subtle">{row.gloss}</p>
                            {row.sense_false_friend ? (
                                <p className="prosody-review-subtle">Sense false friend</p>
                            ) : null}
                        </li>
                    ))}
                </ol>
            </section>
        </div>
    );
}
