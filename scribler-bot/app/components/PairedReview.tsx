"use client";

/**
 * Paired Review — mark Sound × Sense cells for dual-channel eval.
 * Each row needs both judgments. Search path records how the candidate arrived.
 */

import { useEffect, useMemo, useState } from "react";
import { recalledSoundHopSeedSense } from "./soundHopSeedSense";
import { recalledSoundHopContext } from "./soundHopContext";

const STORAGE_KEY = "scribler_paired_review_v1";

type SoundLock = "yes" | "no" | "unsure";
type SenseOfAsk = "similar" | "contrary" | "neither" | "other_motif";
type SeedSense = "echoes_seed" | "contrasts_seed" | "different_theme";
type FormKind = "verse" | "prose";
type SearchPath = "unknown" | "similar" | "contrary" | "cold" | "hot";
type CellId =
    | "sound_and_sense"
    | "sound_without_sense"
    | "sense_without_sound"
    | "neither";
type TierId = "pilot" | "workshop" | "paper";

type FormPair = "verse_verse" | "prose_prose" | "verse_prose" | "prose_verse";

type PairedMark = {
    id: string;
    ask: string;
    seed_line: string;
    seed_form: FormKind;
    candidate_text: string;
    candidate_form: FormKind;
    sound_lock: SoundLock;
    sound_label: SoundLock;
    sense_of_ask: SenseOfAsk;
    ask_sense: SenseOfAsk;
    seed_sense: SeedSense | null;
    other_motif: string;
    sense_false_friend: boolean;
    search_tier: SearchPath;
    notes: string;
    cell: string;
    gloss: string;
    saved_at: string;
};

type Draft = Omit<
    PairedMark,
    "id" | "cell" | "gloss" | "saved_at" | "sense_of_ask" | "ask_sense" | "sound_label"
> & {
    sense_of_ask: SenseOfAsk | null;
};

const SOUND_OPTS: { key: SoundLock; label: string }[] = [
    { key: "yes", label: "Sound locks" },
    { key: "no", label: "Sound does not lock" },
    { key: "unsure", label: "Unsure" },
];

const SENSE_OPTS: { key: SenseOfAsk; label: string }[] = [
    { key: "similar", label: "Similar" },
    { key: "contrary", label: "Contrary" },
    { key: "neither", label: "Not the Ask" },
    { key: "other_motif", label: "Another Motif" },
];

const SEED_SENSE_OPTS: { key: SeedSense; label: string }[] = [
    { key: "echoes_seed", label: "Echoes seed" },
    { key: "contrasts_seed", label: "Contrasts seed" },
    { key: "different_theme", label: "Different theme" },
];

const SOUND_LOCKS = new Set<SoundLock>(["yes", "no", "unsure"]);
const ASK_SENSES = new Set<SenseOfAsk>([
    "similar",
    "contrary",
    "neither",
    "other_motif",
]);
const SEED_SENSES = new Set<SeedSense>([
    "echoes_seed",
    "contrasts_seed",
    "different_theme",
]);

const SEARCH_PATHS: { key: SearchPath; label: string }[] = [
    { key: "unknown", label: "Typed by hand" },
    { key: "similar", label: "Similar Search" },
    { key: "contrary", label: "Contrary Search" },
    { key: "cold", label: "Cold Sound Search · every verse line" },
    { key: "hot", label: "Find Sound Match · from a line on the desk" },
];

const CELL_LABEL: Record<CellId, string> = {
    sound_and_sense: "Sound + Sense",
    sound_without_sense: "Sound without Sense",
    sense_without_sound: "Sense without Sound",
    neither: "Neither",
};

const TIERS: Record<
    TierId,
    {
        label: string;
        perCell: number;
        asks: number;
        senseOrigin: number;
        soundOrigin: number;
        verseVerse: number;
        proseProse: number;
        verseProse: number;
        proseVerse: number;
    }
> = {
    pilot: {
        label: "Pilot",
        perCell: 8,
        asks: 8,
        senseOrigin: 8,
        soundOrigin: 8,
        verseVerse: 8,
        proseProse: 4,
        verseProse: 4,
        proseVerse: 4,
    },
    workshop: {
        label: "Workshop",
        perCell: 20,
        asks: 20,
        senseOrigin: 20,
        soundOrigin: 20,
        verseVerse: 16,
        proseProse: 8,
        verseProse: 8,
        proseVerse: 8,
    },
    paper: {
        label: "Paper-facing",
        perCell: 40,
        asks: 40,
        senseOrigin: 40,
        soundOrigin: 40,
        verseVerse: 32,
        proseProse: 12,
        verseProse: 12,
        proseVerse: 12,
    },
};

const FORM_PAIR_LABEL: Record<FormPair, string> = {
    verse_verse: "Poem to poem",
    prose_prose: "Prose to prose",
    verse_prose: "Poem to prose",
    prose_verse: "Prose to poem",
};

const TIER_ORDER: TierId[] = ["pilot", "workshop", "paper"];

const MATRIX: { sound: "yes" | "no"; senseHolds: boolean; cell: CellId }[] = [
    { sound: "yes", senseHolds: true, cell: "sound_and_sense" },
    { sound: "yes", senseHolds: false, cell: "sound_without_sense" },
    { sound: "no", senseHolds: true, cell: "sense_without_sound" },
    { sound: "no", senseHolds: false, cell: "neither" },
];

function senseHolds(sense: SenseOfAsk): boolean {
    return sense === "similar" || sense === "contrary";
}

function soundLocks(sound: unknown): boolean {
    const key = String(sound || "");
    return key === "yes" || key === "locks";
}

function askSenseAside(sense: unknown): boolean {
    const key = String(sense || "");
    return (
        key === "neither" ||
        key === "not_the_ask" ||
        key === "other_motif" ||
        key === "another_motif"
    );
}

/** Card badge: Ask Sense first, then seed Sense, else Sound Only. */
export function pairedMarkBadge(row: {
    sound_label?: unknown;
    sound_lock?: unknown;
    sense_of_ask?: unknown;
    ask_sense?: unknown;
    seed_sense?: unknown;
    cell?: unknown;
}): string {
    const sound = row.sound_label ?? row.sound_lock;
    const ask = row.sense_of_ask ?? row.ask_sense;
    const seed = normalizeSeedSense(row.seed_sense);
    if (soundLocks(sound)) {
        if (senseHolds((normalizeAskSense(ask) || ask) as SenseOfAsk)) {
            return "Sound + Ask Sense";
        }
        if (askSenseAside(ask) && seed === "echoes_seed") {
            return "Sound · Echoes Seed";
        }
        if (askSenseAside(ask) && seed === "contrasts_seed") {
            return "Sound · Contrasts Seed";
        }
        return "Sound Only";
    }
    const cell = pairedCell(
        normalizeSoundLock(sound),
        (normalizeAskSense(ask) || "neither") as SenseOfAsk,
    );
    if (cell === "pending") return "Pending";
    return CELL_LABEL[cell] || String(row.cell || cell);
}

function looksLikeMotif(text: string): boolean {
    const trimmed = text.trim();
    const words = trimmed.split(/\s+/).filter(Boolean);
    return words.length > 0 && words.length <= 4 && !/[.!?;:]$/.test(trimmed);
}

function seedIsLine(ask: string, seed: string): boolean {
    const line = seed.trim();
    if (!line) return false;
    if (normalizeAsk(line) === normalizeAsk(ask) && looksLikeMotif(ask)) {
        return false;
    }
    return true;
}

function normalizeForm(raw: unknown): FormKind {
    return String(raw || "") === "prose" ? "prose" : "verse";
}

function formPair(seed: FormKind, candidate: FormKind): FormPair {
    if (seed === "verse" && candidate === "verse") return "verse_verse";
    if (seed === "prose" && candidate === "prose") return "prose_prose";
    if (seed === "verse" && candidate === "prose") return "verse_prose";
    return "prose_verse";
}

function normalizeSearchPath(raw: unknown): SearchPath {
    const value = String(raw || "");
    if (value === "similar") return "similar";
    if (value === "contrary") return "contrary";
    if (value === "cold" || value === "thorough") return "cold";
    if (
        value === "hot" ||
        value === "hot_sound" ||
        value === "shortlist" ||
        value === "hop"
    ) {
        return "hot";
    }
    return "unknown";
}

function searchPathLabel(raw: unknown): string {
    const path = normalizeSearchPath(raw);
    return SEARCH_PATHS.find((row) => row.key === path)?.label || SEARCH_PATHS[0].label;
}

function isSenseOrigin(path: SearchPath): boolean {
    return path === "similar" || path === "contrary";
}

function isSoundOrigin(path: SearchPath): boolean {
    return path === "cold" || path === "hot";
}

export function pairedCell(sound: SoundLock, sense: SenseOfAsk): CellId | "pending" {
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

function emptyDraft(
    keep?: Pick<Draft, "ask" | "search_tier" | "seed_line" | "seed_form">,
): Draft {
    return {
        ask: keep?.ask || "",
        seed_line: keep?.seed_line || "",
        seed_form: keep?.seed_form || "verse",
        candidate_text: "",
        candidate_form: "verse",
        sound_lock: "unsure",
        sense_of_ask: null,
        seed_sense: null,
        other_motif: "",
        sense_false_friend: false,
        search_tier: keep?.search_tier || "unknown",
        notes: "",
    };
}

function normalizeSoundLock(value: unknown): SoundLock {
    const key = String(value || "");
    if (key === "locks") return "yes";
    if (key === "does_not_lock" || key === "no_lock") return "no";
    return SOUND_LOCKS.has(key as SoundLock) ? (key as SoundLock) : "unsure";
}

function normalizeAskSense(value: unknown): SenseOfAsk | null {
    const key = String(value || "");
    if (key === "not_the_ask") return "neither";
    if (key === "another_motif") return "other_motif";
    return ASK_SENSES.has(key as SenseOfAsk) ? (key as SenseOfAsk) : null;
}

function normalizeSeedSense(value: unknown): SeedSense | null {
    const key = String(value || "");
    return SEED_SENSES.has(key as SeedSense) ? (key as SeedSense) : null;
}

/** Non-destructive: missing seed_sense becomes null. Never rewrites ask_sense. */
export function migratePairedAnnotation(row: Record<string, unknown>): Record<string, unknown> {
    const next = { ...row };
    if (!Object.prototype.hasOwnProperty.call(next, "seed_sense") || next.seed_sense === undefined) {
        next.seed_sense = null;
    } else {
        next.seed_sense = normalizeSeedSense(next.seed_sense);
    }
    return next;
}

export function migratePairedAnnotations(rows: unknown): Record<string, unknown>[] {
    if (!Array.isArray(rows)) return [];
    return rows.map((row) =>
        migratePairedAnnotation(
            row && typeof row === "object" ? (row as Record<string, unknown>) : {},
        ),
    );
}

function loadMarks(): PairedMark[] {
    if (typeof window === "undefined") return [];
    try {
        const raw = window.localStorage.getItem(STORAGE_KEY);
        const parsed = raw ? JSON.parse(raw) : [];
        if (!Array.isArray(parsed)) return [];
        const migrated = migratePairedAnnotations(parsed);
        return migrated.map((row) => {
            const sense =
                normalizeAskSense(row.sense_of_ask) ||
                normalizeAskSense(row.ask_sense);
            const sound = normalizeSoundLock(row.sound_lock ?? row.sound_label);
            return {
                ...(row as unknown as PairedMark),
                search_tier: normalizeSearchPath(row?.search_tier),
                seed_form: normalizeForm(row?.seed_form),
                candidate_form: normalizeForm(row?.candidate_form),
                sound_lock: sound,
                sound_label: sound,
                sense_of_ask: (sense || (row.sense_of_ask as SenseOfAsk)),
                ask_sense: normalizeAskSense(row.ask_sense) || sense || (row.sense_of_ask as SenseOfAsk),
                seed_sense: normalizeSeedSense(row.seed_sense),
            };
        });
    } catch {
        return [];
    }
}

function normalizeAsk(ask: string): string {
    return ask.trim().replace(/\s+/g, " ").toLowerCase();
}

function computeProgress(marks: PairedMark[]) {
    const cells: Record<CellId, number> = {
        sound_and_sense: 0,
        sound_without_sense: 0,
        sense_without_sound: 0,
        neither: 0,
    };
    const asks = new Set<string>();
    let senseOrigin = 0;
    let soundOrigin = 0;
    const forms: Record<FormPair, number> = {
        verse_verse: 0,
        prose_prose: 0,
        verse_prose: 0,
        prose_verse: 0,
    };
    for (const row of marks) {
        if (row.cell in cells) cells[row.cell as CellId] += 1;
        asks.add(normalizeAsk(row.ask));
        const path = normalizeSearchPath(row.search_tier);
        if (isSenseOrigin(path)) senseOrigin += 1;
        if (isSoundOrigin(path)) soundOrigin += 1;
        forms[
            formPair(normalizeForm(row.seed_form), normalizeForm(row.candidate_form))
        ] += 1;
    }
    const distinctAsks = asks.size;
    const tierMet = (id: TierId) => {
        const t = TIERS[id];
        return (
            distinctAsks >= t.asks &&
            senseOrigin >= t.senseOrigin &&
            soundOrigin >= t.soundOrigin &&
            cells.sound_and_sense >= t.perCell &&
            cells.sound_without_sense >= t.perCell &&
            cells.sense_without_sound >= t.perCell &&
            cells.neither >= t.perCell &&
            forms.verse_verse >= t.verseVerse &&
            forms.prose_prose >= t.proseProse &&
            forms.verse_prose >= t.verseProse &&
            forms.prose_verse >= t.proseVerse
        );
    };
    let cleared: TierId | null = null;
    for (const id of TIER_ORDER) {
        if (tierMet(id)) cleared = id;
        else break;
    }
    const active: TierId =
        cleared === "paper"
            ? "paper"
            : cleared === "workshop"
              ? "paper"
              : cleared === "pilot"
                ? "workshop"
                : "pilot";
    const t = TIERS[active];
    const gates = [
        { id: "asks", label: "Distinct Asks", current: distinctAsks, target: t.asks },
        {
            id: "sound_and_sense",
            label: CELL_LABEL.sound_and_sense,
            current: cells.sound_and_sense,
            target: t.perCell,
        },
        {
            id: "sound_without_sense",
            label: CELL_LABEL.sound_without_sense,
            current: cells.sound_without_sense,
            target: t.perCell,
        },
        {
            id: "sense_without_sound",
            label: CELL_LABEL.sense_without_sound,
            current: cells.sense_without_sound,
            target: t.perCell,
        },
        { id: "neither", label: CELL_LABEL.neither, current: cells.neither, target: t.perCell },
        {
            id: "sense_origin",
            label: "From Similar or Contrary",
            current: senseOrigin,
            target: t.senseOrigin,
        },
        {
            id: "sound_origin",
            label: "From cold or hot Sound",
            current: soundOrigin,
            target: t.soundOrigin,
        },
        {
            id: "verse_verse",
            label: FORM_PAIR_LABEL.verse_verse,
            current: forms.verse_verse,
            target: t.verseVerse,
        },
        {
            id: "prose_prose",
            label: FORM_PAIR_LABEL.prose_prose,
            current: forms.prose_prose,
            target: t.proseProse,
        },
        {
            id: "verse_prose",
            label: FORM_PAIR_LABEL.verse_prose,
            current: forms.verse_prose,
            target: t.verseProse,
        },
        {
            id: "prose_verse",
            label: FORM_PAIR_LABEL.prose_verse,
            current: forms.prose_verse,
            target: t.proseVerse,
        },
    ].map((gate) => ({ ...gate, met: gate.current >= gate.target }));
    return {
        cells,
        gates,
        active,
        cleared,
        readyCount: gates.filter((gate) => gate.met).length,
        allReady: gates.every((gate) => gate.met),
    };
}

export default function PairedReview() {
    const [draft, setDraft] = useState<Draft>(emptyDraft);
    const [marks, setMarks] = useState<PairedMark[]>([]);
    const [status, setStatus] = useState("");

    useEffect(() => {
        setMarks(loadMarks());
        const hop = recalledSoundHopContext();
        if (!hop?.ask || !hop.seed_line) return;
        setDraft((prev) => {
            if (prev.ask.trim() || prev.seed_line.trim() || prev.candidate_text.trim()) {
                return prev;
            }
            return {
                ...prev,
                ask: hop.ask,
                seed_line: hop.seed_line,
                seed_form: hop.seed_form,
                candidate_text: hop.candidate_text,
                candidate_form: hop.candidate_form,
                search_tier: "hot",
            };
        });
    }, []);

    const cell =
        draft.sense_of_ask == null
            ? "pending"
            : pairedCell(draft.sound_lock, draft.sense_of_ask);
    const canSave =
        draft.ask.trim().length > 0 &&
        seedIsLine(draft.ask, draft.seed_line) &&
        draft.candidate_text.trim().length > 0 &&
        draft.sound_lock !== "unsure" &&
        draft.sense_of_ask != null &&
        (draft.sense_of_ask !== "other_motif" || draft.other_motif.trim().length > 0);

    const progress = useMemo(() => computeProgress(marks), [marks]);

    const persist = (next: PairedMark[]) => {
        setMarks(next);
        window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    };

    const setSearchPath = (search_tier: SearchPath) => {
        setDraft({
            ...draft,
            search_tier,
        });
    };

    const save = () => {
        if (!canSave || draft.sense_of_ask == null) {
            setStatus(
                "Need an Ask, a Sound seed window, a candidate, and both judgments.",
            );
            return;
        }
        const sense = draft.sense_of_ask;
        const row: PairedMark = {
            ...draft,
            sense_of_ask: sense,
            ask_sense: sense,
            sound_lock: draft.sound_lock,
            sound_label: draft.sound_lock,
            seed_sense:
                draft.seed_sense ??
                recalledSoundHopSeedSense(draft.seed_line, draft.candidate_text),
            ask: draft.ask.trim(),
            seed_line: draft.seed_line.trim(),
            candidate_text: draft.candidate_text.trim(),
            other_motif: draft.other_motif.trim(),
            notes: draft.notes.trim(),
            id: `pr_${Date.now()}`,
            cell: pairedCell(draft.sound_lock, sense),
            gloss: pairedGloss(draft.sound_lock, sense, draft.other_motif),
            saved_at: new Date().toISOString(),
        };
        persist([row, ...marks]);
        setDraft(
            emptyDraft({
                ask: row.ask,
                search_tier: row.search_tier,
                seed_line: row.seed_line,
                seed_form: row.seed_form,
            }),
        );
        setStatus("Saved. Ask, seed window, and search path stay for the next mark.");
    };

    const retagMark = (
        id: string,
        patch: Partial<Pick<PairedMark, "sense_of_ask" | "seed_sense" | "other_motif">>,
    ) => {
        persist(
            marks.map((row) => {
                if (row.id !== id) return row;
                const sense = patch.sense_of_ask ?? row.sense_of_ask;
                const seedSense =
                    patch.seed_sense === undefined ? row.seed_sense : patch.seed_sense;
                const otherMotif =
                    patch.other_motif === undefined ? row.other_motif : patch.other_motif;
                const sound = normalizeSoundLock(row.sound_label ?? row.sound_lock);
                const cell = pairedCell(sound, sense);
                return {
                    ...row,
                    sense_of_ask: sense,
                    ask_sense: sense,
                    seed_sense: seedSense,
                    other_motif: otherMotif,
                    sound_lock: sound,
                    sound_label: sound,
                    cell: cell === "pending" ? row.cell : cell,
                    gloss: pairedGloss(sound, sense, otherMotif),
                };
            }),
        );
    };

    const deleteMark = (id: string) => {
        persist(marks.filter((row) => row.id !== id));
        setStatus("Deleted mark.");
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
                Sense is judged against the Ask. Sound is judged against a
                seed window. Fill all four cells before a two-flashlight train
                or ablation.
            </p>

            <section
                className={
                    progress.allReady
                        ? "sense-pad-quality is-ready"
                        : "sense-pad-quality"
                }
                aria-label="Paired Review progress"
            >
                <div className="sense-pad-quality-head">
                    <p className="sense-pad-panel-title">
                        {TIERS[progress.active].label}
                        {progress.cleared
                            ? ` · cleared ${TIERS[progress.cleared].label}`
                            : ""}
                    </p>
                    <span
                        className={
                            progress.allReady
                                ? "sense-pad-quality-score is-met"
                                : "sense-pad-quality-score"
                        }
                    >
                        {progress.readyCount}/{progress.gates.length}
                    </span>
                </div>
                <ul className="sense-pad-quality-list">
                    {progress.gates.map((gate) => (
                        <li
                            key={gate.id}
                            className={
                                gate.met ? "sense-pad-gate is-met" : "sense-pad-gate"
                            }
                        >
                            <span className="sense-pad-gate-mark" aria-hidden>
                                {gate.met ? "✓" : "○"}
                            </span>
                            <span className="sense-pad-gate-label">{gate.label}</span>
                            <span className="sense-pad-gate-count">
                                {gate.current}/{gate.target}
                            </span>
                        </li>
                    ))}
                </ul>
            </section>

            <form
                className="paired-review-form"
                onSubmit={(event) => {
                    event.preventDefault();
                    save();
                }}
            >
                <fieldset className="paired-review-group">
                    <legend>Ask and candidate</legend>
                    <label>
                        Ask
                        <input
                            value={draft.ask}
                            onChange={(e) => setDraft({ ...draft, ask: e.target.value })}
                            placeholder="The Research Ask"
                        />
                    </label>
                    <label>
                        How this candidate was found
                        <select
                            value={draft.search_tier}
                            onChange={(e) =>
                                setSearchPath(e.target.value as SearchPath)
                            }
                        >
                            {SEARCH_PATHS.map((path) => (
                                <option key={path.key} value={path.key}>
                                    {path.label}
                                </option>
                            ))}
                        </select>
                    </label>
                    <label>
                        Sound seed window
                        <textarea
                            value={draft.seed_line}
                            onChange={(e) =>
                                setDraft({ ...draft, seed_line: e.target.value })
                            }
                            rows={4}
                            placeholder="Couplet, triplet, or sentence this candidate is judged against"
                        />
                    </label>
                    <label>
                        Seed form
                        <select
                            value={draft.seed_form}
                            onChange={(e) =>
                                setDraft({
                                    ...draft,
                                    seed_form: e.target.value as FormKind,
                                })
                            }
                        >
                            <option value="verse">Verse</option>
                            <option value="prose">Prose</option>
                        </select>
                    </label>
                    <label>
                        Candidate window (Sound – Sense Assessment)
                        <textarea
                            value={draft.candidate_text}
                            onChange={(e) =>
                                setDraft({
                                    ...draft,
                                    candidate_text: e.target.value,
                                    seed_sense: null,
                                })
                            }
                            rows={4}
                            placeholder="The couplet, triplet, or sentence under review"
                        />
                    </label>
                    <label>
                        Candidate form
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
                </fieldset>

                <fieldset>
                    <legend>Sound · against the seed window</legend>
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
                    <legend>Sense of the Ask</legend>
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

                <fieldset>
                    <legend>Sense · against the seed window</legend>
                    <div className="prosody-review-actions paired-review-seed-sense">
                        {SEED_SENSE_OPTS.map((opt) => (
                            <button
                                key={opt.key}
                                type="button"
                                className={
                                    draft.seed_sense === opt.key
                                        ? "create-data-tab is-active"
                                        : "create-data-tab"
                                }
                                onClick={() =>
                                    setDraft({
                                        ...draft,
                                        seed_sense:
                                            draft.seed_sense === opt.key ? null : opt.key,
                                    })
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

                <div
                    className="paired-review-matrix"
                    aria-label="Sound by Sense cell"
                >
                    <span />
                    <span className="paired-review-matrix-axis">Sense holds</span>
                    <span className="paired-review-matrix-axis">Sense does not</span>
                    <span className="paired-review-matrix-axis">Sound locks</span>
                    {MATRIX.filter((slot) => slot.sound === "yes").map((slot) => (
                        <span
                            key={slot.cell}
                            className={
                                cell === slot.cell
                                    ? "paired-review-matrix-cell is-on"
                                    : "paired-review-matrix-cell"
                            }
                        >
                            {CELL_LABEL[slot.cell]}
                            <em>
                                {progress.cells[slot.cell]}/
                                {TIERS[progress.active].perCell}
                            </em>
                        </span>
                    ))}
                    <span className="paired-review-matrix-axis">Sound does not</span>
                    {MATRIX.filter((slot) => slot.sound === "no").map((slot) => (
                        <span
                            key={slot.cell}
                            className={
                                cell === slot.cell
                                    ? "paired-review-matrix-cell is-on"
                                    : "paired-review-matrix-cell"
                            }
                        >
                            {CELL_LABEL[slot.cell]}
                            <em>
                                {progress.cells[slot.cell]}/
                                {TIERS[progress.active].perCell}
                            </em>
                        </span>
                    ))}
                </div>

                <label>
                    Notes
                    <textarea
                        value={draft.notes}
                        onChange={(e) => setDraft({ ...draft, notes: e.target.value })}
                        rows={2}
                    />
                </label>

                <button type="submit" className="create-data-tab is-active" disabled={!canSave}>
                    Save mark
                </button>
                {status ? <p className="prosody-review-note">{status}</p> : null}
            </form>

            <section className="paired-review-bag">
                <div className="paired-review-row">
                    <p className="prosody-review-kicker">
                        {marks.length} mark{marks.length === 1 ? "" : "s"}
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
                            <div className="paired-review-card-head">
                                <p className="prosody-review-kicker">
                                    {pairedMarkBadge(row)} ·{" "}
                                    {FORM_PAIR_LABEL[
                                        formPair(
                                            normalizeForm(row.seed_form),
                                            normalizeForm(row.candidate_form),
                                        )
                                    ]} · {searchPathLabel(row.search_tier)}
                                </p>
                                <button
                                    type="button"
                                    className="paired-review-card-delete"
                                    onClick={() => deleteMark(row.id)}
                                >
                                    Delete
                                </button>
                            </div>
                            <p className="prosody-review-line paired-review-window">{row.candidate_text}</p>
                            <p className="prosody-review-subtle">Ask: {row.ask}</p>
                            {row.seed_line ? (
                                <p className="prosody-review-subtle paired-review-window">
                                    Seed window: {row.seed_line}
                                </p>
                            ) : null}
                            <fieldset className="paired-review-card-pills">
                                <legend>Sense of the Ask</legend>
                                <div className="prosody-review-actions">
                                    {SENSE_OPTS.map((opt) => (
                                        <button
                                            key={opt.key}
                                            type="button"
                                            className={
                                                row.sense_of_ask === opt.key
                                                    ? "create-data-tab is-active"
                                                    : "create-data-tab"
                                            }
                                            onClick={() =>
                                                retagMark(row.id, { sense_of_ask: opt.key })
                                            }
                                        >
                                            {opt.label}
                                        </button>
                                    ))}
                                </div>
                            </fieldset>
                            <fieldset className="paired-review-card-pills">
                                <legend>Sense · against the seed window</legend>
                                <div className="prosody-review-actions paired-review-seed-sense">
                                    {SEED_SENSE_OPTS.map((opt) => (
                                        <button
                                            key={opt.key}
                                            type="button"
                                            className={
                                                row.seed_sense === opt.key
                                                    ? "create-data-tab is-active"
                                                    : "create-data-tab"
                                            }
                                            onClick={() =>
                                                retagMark(row.id, {
                                                    seed_sense:
                                                        row.seed_sense === opt.key
                                                            ? null
                                                            : opt.key,
                                                })
                                            }
                                        >
                                            {opt.label}
                                        </button>
                                    ))}
                                </div>
                            </fieldset>
                            {row.sense_of_ask === "other_motif" ? (
                                <label className="paired-review-card-motif">
                                    Other Motif
                                    <input
                                        value={row.other_motif}
                                        onChange={(e) =>
                                            retagMark(row.id, {
                                                other_motif: e.target.value,
                                            })
                                        }
                                        placeholder="Name the Sense this line actually opens"
                                    />
                                </label>
                            ) : null}
                        </li>
                    ))}
                </ol>
            </section>
        </div>
    );
}
