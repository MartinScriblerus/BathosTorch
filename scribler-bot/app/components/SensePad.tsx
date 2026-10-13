"use client";

/**
 * Sense@k gold pad — Ask↔passage judgments (not Save-mix / MiniLM / poem import).
 * Greimas axis only on the front door. Optional holdout / provenance.
 *
 * Note: “work / play / ironic / earnest” were example *Asks*, not metadata axes.
 */

import { useCallback, useEffect, useMemo, useState } from "react";
import {
    nestedWorksInCollection,
    SOURCE_COLLECTIONS,
} from "../literaryWorks";

const STORAGE_KEY = "scribler:sense_pad:bag";
const SHARED_URL = "/sense_pad.jsonl";
/** Repo-root filename when authors commit the shared pad back. */
const SHARED_FILENAME = "sense_pad.jsonl";

/** Club pick: collection lump and/or nested work (e.g. Epistle to Cobham). */
type ClubPick = { id: string; title: string };

const CLUB_GROUPS: { label: string; options: ClubPick[] }[] = SOURCE_COLLECTIONS.map(
    (c) => {
        const nested = nestedWorksInCollection(c);
        if (nested.length === 0) {
            return {
                label: c.title,
                options: [{ id: c.id, title: c.title }],
            };
        }
        return {
            label: c.title,
            options: [
                { id: c.id, title: `${c.title} (whole)` },
                ...nested.map((w) => ({ id: w.id, title: w.title })),
            ],
        };
    },
);

const CLUB_SOURCES: ClubPick[] = CLUB_GROUPS.flatMap((g) => g.options);

export type SenseRelation = "similar" | "opposite" | "orthogonal";
export type SenseUnit = "line" | "sentence" | "paragraph";
export type SenseSplit = "train" | "dev" | "test";
export type SenseOrigin = "shared" | "local";

export type SenseGoldRow = {
    record_type: "sense_gold";
    id: string;
    ask: string;
    relation: SenseRelation;
    line_text: string;
    unit: SenseUnit;
    /** Legacy optional fields — not collected in UI (were never Ask metadata). */
    stance?: string;
    register?: string;
    space?: string;
    figurative: boolean;
    fanout_notes: string;
    split: SenseSplit;
    /** Club scrape source key (e.g. peri_bathous) — scientific join, not free text. */
    source?: string;
    /** Display title derived from Club source (or legacy free text). */
    work_title?: string;
    table?: string;
    source_id?: number | string;
    note?: string;
    created_at: string;
    /** shared = from repo pad; local = marked here / imported as growth */
    origin?: SenseOrigin;
};

/**
 * Tiered N for Sense gold. 25 Asks is a *pilot* floor (procedure smoke), not a paper.
 * Targets rise when you clear a tier — UI shows current barrier + next.
 */
export type SensePadTier = "pilot" | "workshop" | "paper";

export const TIERS: Record<
    SensePadTier,
    {
        label: string;
        distinctAsks: number;
        similar: number;
        opposite: number;
        orthogonal: number;
        blurb: string;
    }
> = {
    pilot: {
        label: "Pilot",
        distinctAsks: 25,
        similar: 15,
        opposite: 15,
        orthogonal: 5,
        blurb: "Enough to debug the pad and a first Sense@k smoke — not for peer review.",
    },
    workshop: {
        label: "Workshop / demo",
        distinctAsks: 60,
        similar: 40,
        opposite: 40,
        orthogonal: 12,
        blurb: "Shareable method sketch; still thin for a full SLM retrieval claim.",
    },
    paper: {
        label: "Paper-facing",
        distinctAsks: 120,
        similar: 80,
        opposite: 80,
        orthogonal: 20,
        blurb: "Minimum serious pad for Sense@k + ablations vs MiniLM; hold out Asks in eval code.",
    },
};

const TIER_ORDER: SensePadTier[] = ["pilot", "workshop", "paper"];

const AXIS_LABEL: Record<SenseRelation, string> = {
    similar: "Similar",
    opposite: "Contrary",
    orthogonal: "Neither",
};

const AXIS_HINT: Record<SenseRelation, string> = {
    similar: "Same idea / motif echo",
    opposite: "Antithesis / contrary pole",
    orthogonal: "Off-axis trap (mark sparingly — path/hop cases, not random unrelated)",
};

type AxisFilter = SenseRelation | "all";

function newId(): string {
    return `sg_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

function normalizeAsk(ask: string): string {
    return ask.trim().toLowerCase();
}

function parseJsonl(text: string, defaultOrigin: SenseOrigin): SenseGoldRow[] {
    const rows: SenseGoldRow[] = [];
    for (const line of text.split("\n")) {
        const t = line.trim();
        if (!t) continue;
        let obj: Record<string, unknown>;
        try {
            obj = JSON.parse(t);
        } catch {
            continue;
        }
        if (obj?.record_type !== "sense_gold" || !obj.ask || !obj.line_text) continue;
        const rel = obj.relation as string;
        const relation: SenseRelation =
            rel === "contrary" || rel === "opposite"
                ? "opposite"
                : rel === "orthogonal"
                  ? "orthogonal"
                  : "similar";
        rows.push({
            record_type: "sense_gold",
            id: String(obj.id || newId()),
            ask: String(obj.ask),
            relation,
            line_text: String(obj.line_text),
            unit: (obj.unit as SenseUnit) || "line",
            stance: obj.stance ? String(obj.stance) : undefined,
            register: obj.register ? String(obj.register) : undefined,
            space: obj.space ? String(obj.space) : undefined,
            figurative: Boolean(obj.figurative),
            fanout_notes: String(obj.fanout_notes || ""),
            split: (obj.split as SenseSplit) || "train",
            source: obj.source ? String(obj.source) : undefined,
            work_title: obj.work_title ? String(obj.work_title) : undefined,
            table: obj.table ? String(obj.table) : undefined,
            source_id: obj.source_id as number | string | undefined,
            note: obj.note ? String(obj.note) : undefined,
            created_at: String(obj.created_at || new Date().toISOString()),
            origin: (obj.origin as SenseOrigin) || defaultOrigin,
        });
    }
    return rows;
}

function loadLocalBag(): SenseGoldRow[] {
    if (typeof window === "undefined") return [];
    try {
        const raw = localStorage.getItem(STORAGE_KEY);
        if (!raw) return [];
        const parsed = JSON.parse(raw);
        if (!Array.isArray(parsed)) return [];
        return parsed.map((r: SenseGoldRow) => ({
            ...r,
            origin: r.origin || "local",
        }));
    } catch {
        return [];
    }
}

function saveLocalBag(rows: SenseGoldRow[]) {
    const localOnly = rows.filter((r) => r.origin === "local");
    localStorage.setItem(STORAGE_KEY, JSON.stringify(localOnly));
}

function mergeById(shared: SenseGoldRow[], local: SenseGoldRow[]): SenseGoldRow[] {
    // Shared baseline, then local overlays (local wins on id clash = research growth).
    const out = new Map<string, SenseGoldRow>();
    for (const r of shared) out.set(r.id, { ...r, origin: "shared" });
    for (const r of local) out.set(r.id, { ...r, origin: "local" });
    return [...out.values()].sort((a, b) =>
        (b.created_at || "").localeCompare(a.created_at || "")
    );
}

function downloadJsonl(rows: SenseGoldRow[], filename: string) {
    const body =
        rows.map((r) => JSON.stringify({ ...r, origin: undefined })).join("\n") +
        (rows.length ? "\n" : "");
    const blob = new Blob([body], { type: "application/x-ndjson" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
}

type QualityGate = {
    id: string;
    label: string;
    detail: string;
    met: boolean;
    current: number;
    target: number;
};

function tierMet(
    tier: SensePadTier,
    asks: number,
    byRelation: Record<SenseRelation, number>,
): boolean {
    const t = TIERS[tier];
    return (
        asks >= t.distinctAsks &&
        byRelation.similar >= t.similar &&
        byRelation.opposite >= t.opposite &&
        byRelation.orthogonal >= t.orthogonal
    );
}

function computeQuality(bag: SenseGoldRow[]): {
    gates: QualityGate[];
    readyCount: number;
    allReady: boolean;
    byRelation: Record<SenseRelation, number>;
    distinctAsks: number;
    clearedTier: SensePadTier | null;
    activeTier: SensePadTier;
    nextTier: SensePadTier | null;
} {
    const byRelation: Record<SenseRelation, number> = {
        similar: 0,
        opposite: 0,
        orthogonal: 0,
    };
    const asksAll = new Set<string>();

    for (const r of bag) {
        byRelation[r.relation] = (byRelation[r.relation] || 0) + 1;
        asksAll.add(normalizeAsk(r.ask));
    }
    const asks = asksAll.size;

    let clearedTier: SensePadTier | null = null;
    for (const id of TIER_ORDER) {
        if (tierMet(id, asks, byRelation)) clearedTier = id;
        else break;
    }
    const activeTier: SensePadTier =
        clearedTier === "paper"
            ? "paper"
            : clearedTier === "workshop"
              ? "paper"
              : clearedTier === "pilot"
                ? "workshop"
                : "pilot";
    const nextTier: SensePadTier | null =
        clearedTier === "paper"
            ? null
            : clearedTier === "workshop"
              ? "paper"
              : clearedTier === "pilot"
                ? "workshop"
                : "pilot";

    const t = TIERS[activeTier];
    const gates: QualityGate[] = [
        {
            id: "asks",
            label: "Distinct Asks",
            detail: "Different motifs — not one Ask with many lines",
            met: asks >= t.distinctAsks,
            current: asks,
            target: t.distinctAsks,
        },
        {
            id: "similar",
            label: "Similar",
            detail: AXIS_HINT.similar,
            met: byRelation.similar >= t.similar,
            current: byRelation.similar,
            target: t.similar,
        },
        {
            id: "contrary",
            label: "Contrary",
            detail: AXIS_HINT.opposite,
            met: byRelation.opposite >= t.opposite,
            current: byRelation.opposite,
            target: t.opposite,
        },
        {
            id: "orthogonal",
            label: "Neither (traps)",
            detail: AXIS_HINT.orthogonal,
            met: byRelation.orthogonal >= t.orthogonal,
            current: byRelation.orthogonal,
            target: t.orthogonal,
        },
    ];

    const readyCount = gates.filter((g) => g.met).length;
    return {
        gates,
        readyCount,
        allReady: readyCount === gates.length,
        byRelation,
        distinctAsks: asks,
        clearedTier,
        activeTier,
        nextTier,
    };
}

type Props = {
    onGoResearch?: () => void;
};

export default function SensePad({ onGoResearch }: Props) {
    const [bag, setBag] = useState<SenseGoldRow[]>([]);
    const [sharedCount, setSharedCount] = useState(0);
    const [status, setStatus] = useState("");
    const [loadingShared, setLoadingShared] = useState(true);
    const [axisFilter, setAxisFilter] = useState<AxisFilter>("all");

    const [ask, setAsk] = useState("");
    const [relation, setRelation] = useState<SenseRelation>("similar");
    const [lineText, setLineText] = useState("");
    const [unit, setUnit] = useState<SenseUnit>("line");
    const [clubSource, setClubSource] = useState("");

    const hydrate = useCallback(async (opts?: { quiet?: boolean }) => {
        setLoadingShared(true);
        const local = loadLocalBag();
        let shared: SenseGoldRow[] = [];
        try {
            const res = await fetch(SHARED_URL, { cache: "no-store" });
            if (res.ok) {
                const text = await res.text();
                shared = parseJsonl(text, "shared");
            }
        } catch {
            /* empty shared is fine — local research origin */
        }
        setSharedCount(shared.length);
        const merged = mergeById(shared, local);
        setBag(merged);
        setLoadingShared(false);
        if (!opts?.quiet) {
            setStatus(
                `Shared ${shared.length} · local ${local.length} · bag ${merged.length}`
            );
        }
    }, []);

    useEffect(() => {
        void hydrate();
    }, [hydrate]);

    const quality = useMemo(() => computeQuality(bag), [bag]);

    const localCount = useMemo(
        () => bag.filter((r) => r.origin === "local").length,
        [bag]
    );

    const visible = useMemo(() => {
        if (axisFilter === "all") return bag;
        return bag.filter((r) => r.relation === axisFilter);
    }, [bag, axisFilter]);

    const persistLocal = (next: SenseGoldRow[]) => {
        setBag(next);
        saveLocalBag(next);
    };

    const addGold = () => {
        const a = ask.trim();
        const line = lineText.trim();
        if (!a || !line) {
            setStatus("Need an Ask and a passage.");
            return;
        }
        const club = CLUB_SOURCES.find((c) => c.id === clubSource);
        const row: SenseGoldRow = {
            record_type: "sense_gold",
            id: newId(),
            ask: a,
            relation,
            line_text: line,
            unit,
            figurative: false,
            fanout_notes: "",
            split: "train",
            // Nested epistle ids (epistle_to_cobham, …) or collection lumps.
            source: club?.id,
            work_title: club?.title,
            created_at: new Date().toISOString(),
            origin: "local",
        };
        persistLocal([row, ...bag]);
        setLineText("");
        setStatus(`Saved · ${AXIS_LABEL[relation]} · “${a}”`);
    };

    const removeRow = (id: string) => {
        const row = bag.find((r) => r.id === id);
        if (row?.origin === "shared") {
            // Soft-delete: keep shared on disk but hide by not storing a local tombstone —
            // for now, only allow removing local rows; shared stays until export replaces file.
            setStatus("Shared rows stay until you export a new pad and replace the repo file.");
            return;
        }
        persistLocal(bag.filter((r) => r.id !== id));
        setStatus("Removed local row.");
    };

    const exportBag = () => {
        if (!bag.length) {
            setStatus("Bag is empty.");
            return;
        }
        downloadJsonl(bag, SHARED_FILENAME);
        setStatus(
            `Downloaded ${SHARED_FILENAME} · ${bag.length} rows — commit to public/ + repo root when ready (eval only).`
        );
    };

    const clearLocal = () => {
        if (!localCount) return;
        if (!window.confirm(`Clear ${localCount} local Sense gold rows? Shared baseline stays.`))
            return;
        localStorage.removeItem(STORAGE_KEY);
        void hydrate({ quiet: true });
        setStatus("Local growth cleared · shared baseline reloaded.");
    };

    const importFile = async (file: File | null) => {
        if (!file) return;
        try {
            const text = await file.text();
            const rows = parseJsonl(text, "local");
            if (!rows.length) {
                setStatus("No sense_gold rows in that file.");
                return;
            }
            const stamped = rows.map((r) => ({ ...r, origin: "local" as const }));
            const merged = mergeById(
                bag.filter((r) => r.origin === "shared"),
                [...loadLocalBag(), ...stamped]
            );
            persistLocal(merged);
            setStatus(`Imported ${rows.length} as local · bag ${merged.length}.`);
        } catch (e: unknown) {
            setStatus(e instanceof Error ? e.message : "Import failed.");
        }
    };


    console.log("current sense tier blurb: ", TIERS[quality.activeTier].blurb);
    console.log("current sense tier stakes: ", quality.nextTier && quality.allReady
        ? ` Next barrier: ${TIERS[quality.nextTier].label} (${TIERS[quality.nextTier].distinctAsks} Asks).`
        : quality.nextTier && !quality.allReady
          ? ` Numbers rise after you clear this tier.`
          : quality.clearedTier === "paper"
            ? " Paper floor met — still run held-out Sense@k in eval code."
            : ""); 
            
    return (
        <div className="sense-pad create-data-pane">
            <h1 className="sense-pad-title">Sense pad</h1>
            <p className="sense-pad-lede">
                You are judging pairs: an <strong>Ask</strong> and a{" "}
                <strong>passage</strong> (Similar / Contrary / Neither). These examples are
                the durable gold — a future one-poem Sound+Sense desk must{" "}
                <em>attach</em> to them (same Ask + passage), not make you re-mark. Prefer
                Club passages and pick the Club work from the list so titles stay stable
                (Peri Bathous = <code>peri_bathous</code>, not free-text aliases). Outside
                Club text is fine for a general judgment tool, but it will not join Club
                retrieve science.
            </p>

            <div className="desk-export-strip" role="region" aria-label="Sense pad bag">
                <span className="desk-export-strip-status">
                    {loadingShared
                        ? "Loading…"
                        : `${bag.length} example${bag.length === 1 ? "" : "s"}`}
                    {localCount ? ` · ${localCount} new here` : ""}
                    {sharedCount ? ` · ${sharedCount} from shared file` : ""}
                </span>
                <button
                    type="button"
                    className="desk-export-strip-btn"
                    onClick={exportBag}
                    disabled={!bag.length}
                    title="Save your examples as a file"
                >
                    Download examples
                </button>
                <label
                    className="desk-export-strip-btn desk-export-strip-btn--quiet"
                    style={{ cursor: "pointer", position: "relative" }}
                >
                    Load examples file
                    <input
                        type="file"
                        accept=".jsonl,.json,.txt"
                        style={{ position: "absolute", width: 1, height: 1, opacity: 0 }}
                        onChange={(e) => {
                            void importFile(e.target.files?.[0] ?? null);
                            e.target.value = "";
                        }}
                    />
                </label>
                <button
                    type="button"
                    className="desk-export-strip-btn desk-export-strip-btn--quiet"
                    onClick={clearLocal}
                    disabled={!localCount}
                >
                    Clear my additions
                </button>
                {onGoResearch ? (
                    <button
                        type="button"
                        className="desk-export-strip-btn desk-export-strip-btn--go"
                        onClick={onGoResearch}
                    >
                        Try Ask in Research →
                    </button>
                ) : null}
            </div>

            <section
                className={
                    quality.allReady
                        ? "sense-pad-quality is-ready"
                        : "sense-pad-quality"
                }
                aria-label="Progress"
            >
                <div className="sense-pad-quality-head">
                    <p className="sense-pad-panel-title">
                        Progress · {TIERS[quality.activeTier].label}
                        {quality.clearedTier
                            ? ` (cleared ${TIERS[quality.clearedTier].label})`
                            : ""}
                    </p>
                    <span
                        className={
                            quality.clearedTier === "paper"
                                ? "sense-pad-quality-score is-met"
                                : "sense-pad-quality-score"
                        }
                    >
                        {quality.readyCount}/{quality.gates.length} for this tier
                    </span>
                </div>
                {/* <p className="sense-pad-optional-note"> */}
                    {/* {TIERS[quality.activeTier].blurb} */}
                    {/* {quality.nextTier && quality.allReady
                        ? ` Next barrier: ${TIERS[quality.nextTier].label} (${TIERS[quality.nextTier].distinctAsks} Asks).`
                        : quality.nextTier && !quality.allReady
                          ? ` Numbers rise after you clear this tier.`
                          : quality.clearedTier === "paper"
                            ? " Paper floor met — still run held-out Sense@k in eval code."
                            : ""} */}
                {/* </p> */}
                <ul className="sense-pad-quality-list">
                    {quality.gates.map((g) => (
                        <li
                            key={g.id}
                            className={g.met ? "sense-pad-gate is-met" : "sense-pad-gate"}
                            title={g.detail}
                        >
                            <span className="sense-pad-gate-mark" aria-hidden>
                                {g.met ? "✓" : "○"}
                            </span>
                            <span className="sense-pad-gate-label">{g.label}</span>
                            <span className="sense-pad-gate-count">
                                {g.current}/{g.target}
                            </span>
                        </li>
                    ))}
                </ul>
            </section>

            <div className="sense-pad-axes" role="tablist" aria-label="Filter by kind">
                {(
                    [
                        ["all", "All", bag.length],
                        ["similar", AXIS_LABEL.similar, quality.byRelation.similar],
                        ["opposite", AXIS_LABEL.opposite, quality.byRelation.opposite],
                        ["orthogonal", AXIS_LABEL.orthogonal, quality.byRelation.orthogonal],
                    ] as const
                ).map(([key, label, n]) => {
                    const filter = key as AxisFilter;
                    return (
                        <button
                            key={key}
                            type="button"
                            role="tab"
                            aria-selected={axisFilter === filter}
                            className={
                                axisFilter === filter
                                    ? "sense-pad-axis-tab is-active"
                                    : "sense-pad-axis-tab"
                            }
                            onClick={() => {
                                setAxisFilter(filter);
                                if (filter !== "all") setRelation(filter);
                            }}
                        >
                            {label}
                            <span className="sense-pad-axis-n">{n}</span>
                        </button>
                    );
                })}
            </div>

            <section className="sense-pad-panel">
                <p className="sense-pad-panel-title">Add an example</p>
                <div className="sense-pad-grid">
                    <label className="sense-pad-field sense-pad-field--wide">
                        <span>Ask — the Search query in Research</span>
                        <input
                            value={ask}
                            onChange={(e) => setAsk(e.target.value)}
                            placeholder=""
                            autoComplete="off"
                        />
                    </label>
                    <label className="sense-pad-field">
                        <span>How does the passage relate?</span>
                        <select
                            value={relation}
                            onChange={(e) => {
                                const rel = e.target.value as SenseRelation;
                                setRelation(rel);
                                setAxisFilter(rel);
                            }}
                        >
                            <option value="similar">Similar — same idea</option>
                            <option value="opposite">Contrary — opposite idea</option>
                            <option value="orthogonal">Neither</option>
                        </select>
                    </label>
                    <label className="sense-pad-field">
                        <span>Prosodic Context</span>
                        <select
                            value={unit}
                            onChange={(e) => setUnit(e.target.value as SenseUnit)}
                        >
                            <option value="line">One line</option>
                            <option value="sentence">Sentence (to a period)</option>
                            <option value="paragraph">Paragraph</option>
                        </select>
                    </label>
                    <label className="sense-pad-field sense-pad-field--wide">
                        <span>Paste the passage</span>
                        <textarea
                            value={lineText}
                            onChange={(e) => setLineText(e.target.value)}
                            rows={4}
                            placeholder=""
                        />
                    </label>
                    <label className="sense-pad-field sense-pad-field--wide">
                        <span>Club work (optional)</span>
                        <select
                            value={clubSource}
                            onChange={(e) => setClubSource(e.target.value)}
                        >
                            <option value="">—</option>
                            {CLUB_GROUPS.map((g) => (
                                <optgroup key={g.label} label={g.label}>
                                    {g.options.map((c) => (
                                        <option key={c.id} value={c.id}>
                                            {c.title}
                                        </option>
                                    ))}
                                </optgroup>
                            ))}
                        </select>
                    </label>
                </div>

                <div className="sense-pad-actions">
                    <button
                        type="button"
                        className="desk-export-strip-btn desk-export-strip-btn--go"
                        onClick={addGold}
                    >
                        Save example
                    </button>
                    {status ? <span className="sense-pad-status">{status}</span> : null}
                </div>
            </section>

            {visible.length > 0 ? (
                <ul className="sense-pad-list">
                    {visible.map((r) => (
                        <li key={r.id}>
                            <div className="sense-pad-list-meta">
                                <span
                                    className={`sense-pad-chip sense-pad-chip--${r.relation}`}
                                >
                                    {AXIS_LABEL[r.relation]}
                                </span>
                                {r.origin === "local" ? (
                                    <button
                                        type="button"
                                        className="sense-pad-x"
                                        onClick={() => removeRow(r.id)}
                                    >
                                        ×
                                    </button>
                                ) : null}
                            </div>
                            <p className="sense-pad-ask">Ask · {r.ask}</p>
                            <p className="sense-pad-passage">{r.line_text}</p>
                            {r.work_title || r.source ? (
                                <p className="sense-pad-work">
                                    {r.work_title || r.source}
                                    {r.source ? (
                                        <span className="sense-pad-fanout">
                                            {" "}
                                            · {r.source}
                                        </span>
                                    ) : null}
                                </p>
                            ) : null}
                        </li>
                    ))}
                </ul>
            ) : (
                <p className="sense-pad-empty">
                    {axisFilter === "all"
                        ? "No examples yet. Type an Ask, paste a passage, choose Similar / Contrary / Neither, Save."
                        : `No ${AXIS_LABEL[axisFilter]} examples yet.`}
                </p>
            )}
        </div>
    );
}
