"use client";

/**
 * Sense@k gold pad — Ask↔passage judgments (not Save-mix / MiniLM / poem import).
 * Greimas axis only on the front door. Optional holdout / provenance.
 *
 * Note: “work / play / ironic / earnest” were example *Asks*, not metadata axes.
 */

import { useCallback, useEffect, useMemo, useState } from "react";
import { TEAM_SHARING_UI } from "../teamSharing";
import {
    clubWorkGroups,
    ILIAD_SOURCE,
    type ClubPick,
} from "../literaryWorks";

const STORAGE_KEY = "scribler:sense_pad:bag";
/** Shared-row ids hidden in this browser until Download replaces the repo file. */
const TOMBSTONE_KEY = "scribler:sense_pad:tombstones";
/** Ask-norms whose passage lists are unfolded (default: all folded). */
const EXPANDED_ASKS_KEY = "scribler:sense_pad:expanded_asks";
const SHARED_URL = "/sense_pad.jsonl";
/** Repo-root filename when authors commit the shared pad back. */
const SHARED_FILENAME = "sense_pad.jsonl";

/** One Club source for Pope's Iliad. Nested poem/preface ids are the same translation. */
const ILIAD_TITLE = "Iliad translation";
const ILIAD_SOURCE_IDS = new Set(["pope_iliad", "iliad", "iliad_preface"]);

function canonicalClubRef(
    source?: string,
    workTitle?: string
): { source?: string; work_title?: string } {
    const src = (source || "").trim();
    const title = (workTitle || "").trim();
    if (ILIAD_SOURCE_IDS.has(src)) {
        return { source: ILIAD_SOURCE, work_title: ILIAD_TITLE };
    }
    return {
        source: src || undefined,
        work_title: title || undefined,
    };
}

const CLUB_GROUPS: { label: string; options: ClubPick[] }[] = clubWorkGroups();

const CLUB_SOURCES: ClubPick[] = CLUB_GROUPS.flatMap((g) => g.options);

export type SenseRelation = "similar" | "opposite" | "orthogonal";
export type SenseUnit = "line" | "sentence" | "paragraph";
export type SenseSplit = "train" | "dev" | "test";
export type SenseOrigin = "shared" | "local";
/** Graded Motif fit for IR (nDCG). 1 = best among that Ask’s Similar or Contrary marks. */
export type SenseRank = number;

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
    fanout_notes: string;
    split: SenseSplit;
    /** Club scrape source key (e.g. peri_bathous) — scientific join, not free text. */
    source?: string;
    /** Display title derived from Club source (or legacy free text). */
    work_title?: string;
    table?: string;
    source_id?: number | string;
    note?: string;
    /**
     * Motif-fit among this Ask’s Similar (or Contrary) marks.
     * IR practice: **1 = best**. Scale is 1…N for how many marks you have —
     * leave the rest unranked (null) rather than inventing weak extras.
     * `null` in the local overlay means “cleared” (do not inherit shared).
     */
    rank?: SenseRank | null;
    /**
     * Satiric Motif (false wisdom, inverted praise, &c.). Annotation only —
     * does **not** change live retrieval. Works on Similar *or* Contrary;
     * cool hits; may Rank 1. Feeds eval strata + fine-tune export.
     * `null` clears overlay.
     *
     * ABLATION A7_irony (future): pad stratum only until a desk irony channel
     * exists — SENSE_IR_ABLATIONS.md. Mark Contraries with Satiric where
     * inverted Motif is the point; retrieve does not honor it yet.
     */
    satiric?: boolean | null;
    /**
     * Mildly orthogonal Motif: adjacent but not strictly Similar or Contrary.
     * Annotation only; no live retrieval change; feeds eval and fine-tune export.
     * `null` clears the local overlay.
     */
    mild_orthogonal?: boolean | null;
    /**
     * Persona / title / character-voice hit for the Ask. Annotation only —
     * does **not** change live retrieval. Either pole; high Rank ok;
     * eval strata + fine-tune export. `null` clears overlay.
     */
    persona?: boolean | null;
    /**
     * Ask-level case flag: Motif is hard *because* the Ask is polysemous
     * (multiple Club senses). Annotation only — not Voice, not retrieve.
     * Stamped on every row for that Ask; `null` clears overlay.
     * Serialized as ``polysemous`` (legacy JSONL ``polysemy`` still loads).
     */
    polysemous?: boolean | null;
    /**
     * Ask-level: modern term / dominant modern sense ≠ 18c usage.
     * Annotation only — not retrieve. Stamped on every row for that Ask.
     */
    anachronism?: boolean | null;
    /**
     * Ask-level optional gloss (sense split or 18c equivalent).
     * Eval / fine-tune metadata only — never fed to live retrieve or SLM prompts.
     */
    gloss?: string | null;
    created_at: string;
    /** shared = from repo pad; local = marked here / imported as growth */
    origin?: SenseOrigin;
};

/** Pad marking axes — Similar / Contrary only. Research may still retrieve mid-cosine. */
export type SensePadRelation = "similar" | "opposite";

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
        blurb: string;
    }
> = {
    pilot: {
        label: "Pilot",
        distinctAsks: 25,
        similar: 15,
        opposite: 15,
        blurb: "Enough to debug the pad and a first Sense@k smoke — not for peer review.",
    },
    workshop: {
        label: "Workshop / demo",
        distinctAsks: 60,
        similar: 40,
        opposite: 40,
        blurb: "Shareable method sketch; still thin for a full SLM retrieval claim.",
    },
    paper: {
        label: "Paper-facing",
        distinctAsks: 120,
        similar: 80,
        opposite: 80,
        blurb: "Minimum serious pad for Sense@k + ablations vs gte-small (Sense SLM); hold out Asks in eval code.",
    },
};

const TIER_ORDER: SensePadTier[] = ["pilot", "workshop", "paper"];

const AXIS_LABEL: Record<SenseRelation, string> = {
    similar: "Similar",
    opposite: "Contrary",
    orthogonal: "Legacy neither",
};

const AXIS_HINT: Record<SensePadRelation, string> = {
    similar: "Same idea / motif echo",
    opposite: "Antithesis / contrary pole",
};

type AxisFilter = SensePadRelation | "all" | "satiric";

function normalizePassage(text: string): string {
    return text.trim().toLowerCase().replace(/\s+/g, " ");
}

function passageDedupeKey(ask: string, line: string): string {
    return `${normalizeAsk(ask)}::${normalizePassage(line)}`;
}

function annotationRichness(r: SenseGoldRow): number {
    let s = 0;
    if (r.satiric) s += 2;
    if (r.mild_orthogonal) s += 2;
    if (r.persona) s += 2;
    if (r.polysemous) s += 1;
    if (r.anachronism) s += 1;
    if ((r.gloss || "").trim()) s += 0.5;
    if (typeof r.rank === "number") s += 1;
    if ((r.fanout_notes || "").trim()) s += 1;
    if (r.origin === "local") s += 0.5;
    return s;
}

function parseTriBool(value: unknown): boolean | null | undefined {
    if (value === null) return null;
    if (value === true || value === false) return value;
    if (typeof value === "string") {
        const s = value.trim().toLowerCase();
        if (s === "true" || s === "1" || s === "yes") return true;
        if (s === "false" || s === "0" || s === "no") return false;
        if (s === "null") return null;
    }
    return undefined;
}

function normalizeSingletonRanks(rows: SenseGoldRow[]): SenseGoldRow[] {
    const counts = new Map<string, number>();
    for (const row of rows) {
        if (row.relation !== "similar" && row.relation !== "opposite") continue;
        const key = `${normalizeAsk(row.ask)}::${row.relation}`;
        counts.set(key, (counts.get(key) || 0) + 1);
    }
    return rows.map((row) => {
        if (row.relation !== "similar" && row.relation !== "opposite") return row;
        const key = `${normalizeAsk(row.ask)}::${row.relation}`;
        return counts.get(key) === 1 ? { ...row, rank: 1 } : row;
    });
}

/**
 * Collapse same Ask + same passage text (local overlay often doubles shared).
 * Prefer richer annotations; merge satiric/persona/ask-meta onto the keeper.
 */
function prunePassageDupes(rows: SenseGoldRow[]): {
    rows: SenseGoldRow[];
    removed: number;
    tombstoneIds: string[];
} {
    const groups = new Map<string, SenseGoldRow[]>();
    for (const r of rows) {
        if (r.relation !== "similar" && r.relation !== "opposite") continue;
        const key = passageDedupeKey(r.ask, r.line_text);
        const list = groups.get(key);
        if (list) list.push(r);
        else groups.set(key, [r]);
    }
    const drop = new Set<string>();
    const tombstoneIds: string[] = [];
    const upgrades = new Map<string, SenseGoldRow>();
    for (const group of groups.values()) {
        if (group.length < 2) continue;
        const ranked = [...group].sort((a, b) => {
            const d = annotationRichness(b) - annotationRichness(a);
            if (d !== 0) return d;
            return (b.created_at || "").localeCompare(a.created_at || "");
        });
        const keep = { ...ranked[0] };
        for (const other of ranked.slice(1)) {
            if (other.satiric) keep.satiric = true;
            if (other.mild_orthogonal) keep.mild_orthogonal = true;
            if (other.persona) keep.persona = true;
            if (other.polysemous) keep.polysemous = true;
            if (other.anachronism) keep.anachronism = true;
            if (!(keep.gloss || "").trim() && (other.gloss || "").trim()) {
                keep.gloss = other.gloss;
            }
            if (keep.rank == null && typeof other.rank === "number") {
                keep.rank = other.rank;
            }
            if (!(keep.fanout_notes || "").trim() && (other.fanout_notes || "").trim()) {
                keep.fanout_notes = other.fanout_notes;
            }
            drop.add(other.id);
            if (other.origin === "shared") tombstoneIds.push(other.id);
        }
        upgrades.set(keep.id, keep);
    }
    const next = rows
        .filter((r) => !drop.has(r.id))
        .map((r) => upgrades.get(r.id) || r);
    return { rows: next, removed: drop.size, tombstoneIds };
}

type PoleGap = {
    ask: string;
    askNorm: string;
    hasSimilar: boolean;
    hasContrary: boolean;
    missing: SensePadRelation;
    sampleClub?: string;
};

function newId(): string {
    return `sg_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

function normalizeAsk(ask: string): string {
    return ask.trim().toLowerCase();
}

function loadExpandedAsks(): Set<string> {
    if (typeof window === "undefined") return new Set();
    try {
        const raw = sessionStorage.getItem(EXPANDED_ASKS_KEY);
        if (!raw) return new Set();
        const parsed = JSON.parse(raw) as unknown;
        if (!Array.isArray(parsed)) return new Set();
        return new Set(
            parsed.filter((x): x is string => typeof x === "string" && !!x)
        );
    } catch {
        return new Set();
    }
}

function saveExpandedAsks(expanded: Set<string>) {
    if (typeof window === "undefined") return;
    try {
        sessionStorage.setItem(
            EXPANDED_ASKS_KEY,
            JSON.stringify([...expanded])
        );
    } catch {
        /* ignore quota */
    }
}

/** Rank buttons 1…N for a Similar/Contrary group (keep current if oversize). */
function rankOptionsForGroup(
    groupSize: number
): SenseRank[] {
    const n = Math.max(1, Math.floor(groupSize) || 1);
    return Array.from({ length: n }, (_, i) => i + 1);
}

function parseRank(value: unknown): SenseRank | undefined {
    const n =
        typeof value === "number"
            ? value
            : typeof value === "string"
              ? Number(value.trim())
              : NaN;
    if (!Number.isFinite(n)) return undefined;
    const i = Math.floor(n);
    if (i >= 1 && i <= 99) return i;
    return undefined;
}

function poleGroupKey(ask: string, relation: SenseRelation): string {
    return `${normalizeAsk(ask)}::${relation}`;
}

/**
 * List order: Ask A–Z, then Similars before Contraries, then Motif-fit
 * **ascending** (1 = best first); unranked last.
 */
function comparePadRows(
    a: SenseGoldRow,
    b: SenseGoldRow,
    opts: { similarsFirst: boolean }
): number {
    const askCmp = normalizeAsk(a.ask).localeCompare(normalizeAsk(b.ask));
    if (askCmp !== 0) return askCmp;
    if (opts.similarsFirst) {
        const ra = a.relation === "similar" ? 0 : 1;
        const rb = b.relation === "similar" ? 0 : 1;
        if (ra !== rb) return ra - rb;
    }
    const ar = a.rank ?? 0;
    const br = b.rank ?? 0;
    if (ar === 0 && br === 0) {
        /* both unranked */
    } else if (ar === 0) return 1;
    else if (br === 0) return -1;
    else if (ar !== br) return ar - br;
    return (b.created_at || "").localeCompare(a.created_at || "");
}

type SensePadListBlock =
    | { kind: "ask"; ask: string; askNorm: string; count: number }
    | { kind: "row"; row: SenseGoldRow };

/** Ask headers + indented passage rows — boundaries stay readable. */
function buildVisibleBlocks(rows: SenseGoldRow[]): SensePadListBlock[] {
    const counts = new Map<string, number>();
    for (const row of rows) {
        const askNorm = normalizeAsk(row.ask);
        counts.set(askNorm, (counts.get(askNorm) || 0) + 1);
    }
    const blocks: SensePadListBlock[] = [];
    let prevAskNorm = "";
    for (const row of rows) {
        const askNorm = normalizeAsk(row.ask);
        if (askNorm !== prevAskNorm) {
            blocks.push({
                kind: "ask",
                ask: row.ask,
                askNorm,
                count: counts.get(askNorm) || 0,
            });
            prevAskNorm = askNorm;
        }
        blocks.push({ kind: "row", row });
    }
    return blocks;
}

/** Asks that have only one Motif pole — candidates for a second mark. */
function computePoleGaps(rows: SenseGoldRow[]): {
    both: number;
    gaps: PoleGap[];
} {
    type Acc = {
        ask: string;
        hasSimilar: boolean;
        hasContrary: boolean;
        sampleClub?: string;
    };
    const by = new Map<string, Acc>();
    for (const r of rows) {
        if (r.relation !== "similar" && r.relation !== "opposite") continue;
        const askNorm = normalizeAsk(r.ask);
        if (!askNorm) continue;
        let acc = by.get(askNorm);
        if (!acc) {
            acc = { ask: r.ask, hasSimilar: false, hasContrary: false };
            by.set(askNorm, acc);
        }
        if (r.relation === "similar") acc.hasSimilar = true;
        if (r.relation === "opposite") acc.hasContrary = true;
        if (!acc.sampleClub && r.source) acc.sampleClub = r.source;
        // Prefer Title Case display already on the row
        if (r.ask && r.ask !== acc.ask && r.ask[0] === r.ask[0].toUpperCase()) {
            acc.ask = r.ask;
        }
    }
    const gaps: PoleGap[] = [];
    let both = 0;
    for (const [askNorm, acc] of by) {
        if (acc.hasSimilar && acc.hasContrary) {
            both += 1;
            continue;
        }
        if (acc.hasSimilar || acc.hasContrary) {
            gaps.push({
                ask: acc.ask,
                askNorm,
                hasSimilar: acc.hasSimilar,
                hasContrary: acc.hasContrary,
                missing: acc.hasSimilar ? "opposite" : "similar",
                sampleClub: acc.sampleClub,
            });
        }
    }
    gaps.sort((a, b) => a.ask.localeCompare(b.ask));
    return { both, gaps };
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
        // Legacy Exact / Near-word / Figurative keys (match_kind, figurative,
        // near_word) are ignored — evals compute Exact/Near-word post-hoc.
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
            fanout_notes: String(obj.fanout_notes || ""),
            split: (obj.split as SenseSplit) || "train",
            ...canonicalClubRef(
                obj.source ? String(obj.source) : undefined,
                obj.work_title ? String(obj.work_title) : undefined
            ),
            table: obj.table ? String(obj.table) : undefined,
            source_id: obj.source_id as number | string | undefined,
            note: obj.note ? String(obj.note) : undefined,
            rank: parseRank(obj.rank),
            satiric: parseTriBool(obj.satiric),
            mild_orthogonal: parseTriBool(obj.mild_orthogonal) ?? false,
            persona: parseTriBool(obj.persona),
            // Ask-level meta: new key ``polysemous``; legacy ``polysemy`` still loads.
            polysemous:
                parseTriBool(obj.polysemous) ??
                parseTriBool(obj.polysemy) ??
                false,
            anachronism: parseTriBool(obj.anachronism) ?? false,
            gloss:
                obj.gloss == null || obj.gloss === undefined
                    ? ""
                    : String(obj.gloss),
            created_at: String(obj.created_at || new Date().toISOString()),
            origin: (obj.origin as SenseOrigin) || defaultOrigin,
        });
    }
    return normalizeSingletonRanks(rows);
}

function stripRetiredMatchFields<T extends Record<string, unknown>>(row: T): T {
    const {
        figurative: _f,
        match_kind: _m,
        near_word: _n,
        ...rest
    } = row;
    return rest as T;
}

function loadLocalBag(): SenseGoldRow[] {
    if (typeof window === "undefined") return [];
    try {
        const raw = localStorage.getItem(STORAGE_KEY);
        if (!raw) return [];
        const parsed = JSON.parse(raw);
        if (!Array.isArray(parsed)) return [];
        return parsed.map((r: SenseGoldRow & { polysemy?: boolean | null }) => {
            const {
                polysemy: legacyPoly,
                ...rest
            } = r;
            const poly =
                parseTriBool(rest.polysemous) ??
                parseTriBool(legacyPoly) ??
                false;
            return stripRetiredMatchFields({
                ...rest,
                origin: (rest.origin || "local") as SenseOrigin,
                polysemous: poly,
                anachronism: parseTriBool(rest.anachronism) ?? false,
                gloss:
                    rest.gloss == null || rest.gloss === undefined
                        ? ""
                        : String(rest.gloss),
            });
        });
    } catch {
        return [];
    }
}

function saveLocalBag(rows: SenseGoldRow[]) {
    const localOnly = rows.filter((r) => r.origin === "local");
    localStorage.setItem(STORAGE_KEY, JSON.stringify(localOnly));
}

function loadTombstones(): Set<string> {
    if (typeof window === "undefined") return new Set();
    try {
        const raw = localStorage.getItem(TOMBSTONE_KEY);
        if (!raw) return new Set();
        const parsed = JSON.parse(raw);
        if (!Array.isArray(parsed)) return new Set();
        return new Set(parsed.map(String));
    } catch {
        return new Set();
    }
}

function saveTombstones(ids: Set<string>) {
    localStorage.setItem(TOMBSTONE_KEY, JSON.stringify([...ids]));
}

function mergeById(shared: SenseGoldRow[], local: SenseGoldRow[]): SenseGoldRow[] {
    // Shared baseline, then local overlays (local wins on id clash = research growth).
    // Empty local fanout_notes do not wipe shared notes.
    const tombstones = loadTombstones();
    const out = new Map<string, SenseGoldRow>();
    for (const r of shared) {
        if (tombstones.has(r.id)) continue;
        out.set(r.id, { ...r, origin: "shared" });
    }
    for (const r of local) {
        if (tombstones.has(r.id)) continue;
        const prev = out.get(r.id);
        const localNote = (r.fanout_notes || "").trim();
        const sharedNote = (prev?.fanout_notes || "").trim();
        const localHasRank = Object.prototype.hasOwnProperty.call(r, "rank");
        const localHasSatiric = Object.prototype.hasOwnProperty.call(
            r,
            "satiric"
        );
        const localHasMildOrthogonal =
            Object.prototype.hasOwnProperty.call(r, "mild_orthogonal");
        const localHasPersona = Object.prototype.hasOwnProperty.call(
            r,
            "persona"
        );
        const localHasPolysemous =
            Object.prototype.hasOwnProperty.call(r, "polysemous") ||
            Object.prototype.hasOwnProperty.call(r, "polysemy");
        const localHasAnachronism = Object.prototype.hasOwnProperty.call(
            r,
            "anachronism"
        );
        const localHasGloss = Object.prototype.hasOwnProperty.call(r, "gloss");
        const localPoly = localHasPolysemous
            ? parseTriBool(
                  (r as SenseGoldRow & { polysemy?: boolean | null }).polysemous ??
                      (r as SenseGoldRow & { polysemy?: boolean | null }).polysemy
              ) ?? null
            : prev?.polysemous;
        out.set(
            r.id,
            stripRetiredMatchFields({
                ...r,
                origin: "local" as const,
                fanout_notes: localNote || sharedNote || "",
                // Explicit local rank (incl. null clear) wins; omitted key inherits shared.
                rank: localHasRank
                    ? parseRank(r.rank)
                    : prev?.rank,
                satiric: localHasSatiric
                    ? parseTriBool(r.satiric) ?? null
                    : prev?.satiric,
                mild_orthogonal: localHasMildOrthogonal
                    ? parseTriBool(r.mild_orthogonal) ?? null
                    : prev?.mild_orthogonal,
                persona: localHasPersona
                    ? parseTriBool(r.persona) ?? null
                    : prev?.persona,
                polysemous: localPoly,
                anachronism: localHasAnachronism
                    ? parseTriBool(r.anachronism) ?? null
                    : prev?.anachronism,
                gloss: localHasGloss
                    ? r.gloss == null
                        ? null
                        : String(r.gloss)
                    : prev?.gloss,
            })
        );
    }
    const merged = [...out.values()].sort((a, b) =>
        (b.created_at || "").localeCompare(a.created_at || "")
    );
    return normalizeSingletonRanks(merged);
}

function jsonlBody(rows: SenseGoldRow[]): string {
    return (
        rows
            .map((r) => {
                const {
                    origin: _origin,
                    rank,
                    satiric,
                    mild_orthogonal,
                    persona,
                    polysemous,
                    anachronism,
                    gloss,
                    ...rest
                } = r;
                const grade = parseRank(rank);
                // Drop retired Exact / Near-word / Figurative fields if a local
                // overlay still carries them from an older pad revision.
                // Also drop legacy ``polysemy`` key — serialize as ``polysemous``.
                let row: Record<string, unknown> = stripRetiredMatchFields(
                    rest as Record<string, unknown>
                );
                delete row.polysemy;
                if (grade !== undefined) row = { ...row, rank: grade };
                if (satiric === true) row = { ...row, satiric: true };
                if (mild_orthogonal === true) {
                    row = { ...row, mild_orthogonal: true };
                }
                if (persona === true) row = { ...row, persona: true };
                row.polysemous = polysemous === true;
                row.anachronism = anachronism === true;
                row.gloss =
                    gloss == null || gloss === undefined
                        ? ""
                        : String(gloss);
                return JSON.stringify(row);
            })
            .join("\n") + (rows.length ? "\n" : "")
    );
}

function downloadJsonl(rows: SenseGoldRow[], filename: string) {
    const body = jsonlBody(rows);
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
    byRelation: Record<SensePadRelation, number>,
): boolean {
    const t = TIERS[tier];
    return (
        asks >= t.distinctAsks &&
        byRelation.similar >= t.similar &&
        byRelation.opposite >= t.opposite
    );
}

function computeQuality(bag: SenseGoldRow[]): {
    gates: QualityGate[];
    readyCount: number;
    allReady: boolean;
    byRelation: Record<SensePadRelation, number>;
    distinctAsks: number;
    clearedTier: SensePadTier | null;
    activeTier: SensePadTier;
    nextTier: SensePadTier | null;
} {
    const byRelation: Record<SensePadRelation, number> = {
        similar: 0,
        opposite: 0,
    };
    const asksAll = new Set<string>();

    for (const r of bag) {
        if (r.relation === "similar" || r.relation === "opposite") {
            byRelation[r.relation] += 1;
            asksAll.add(normalizeAsk(r.ask));
        }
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
    onGoSenseCheck?: () => void;
};

export default function SensePad({ onGoSenseCheck }: Props) {
    const [bag, setBag] = useState<SenseGoldRow[]>([]);
    const [sharedCount, setSharedCount] = useState(0);
    const [status, setStatus] = useState("");
    const [loadingShared, setLoadingShared] = useState(true);
    const [axisFilter, setAxisFilter] = useState<AxisFilter>("all");

    const [ask, setAsk] = useState("");
    const [relation, setRelation] = useState<SensePadRelation>("similar");
    const [lineText, setLineText] = useState("");
    const [unit, setUnit] = useState<SenseUnit>("line");
    const [clubSource, setClubSource] = useState("");
    const [fanoutNotes, setFanoutNotes] = useState("");
    /** Ask-norms with passages shown; all others stay folded for a scannable list. */
    const [expandedAsks, setExpandedAsks] = useState<Set<string>>(
        () => loadExpandedAsks()
    );
    /** After saving one pole, offer the other for the same Ask. */
    const [pairNudge, setPairNudge] = useState<{
        ask: string;
        next: SensePadRelation;
    } | null>(null);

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
        const pruned = prunePassageDupes(merged);
        if (pruned.tombstoneIds.length) {
            const tombs = loadTombstones();
            for (const id of pruned.tombstoneIds) tombs.add(id);
            saveTombstones(tombs);
        }
        if (pruned.removed > 0) {
            // Drop local losers from overlay; keep merged annotations on survivors.
            saveLocalBag(pruned.rows);
        }
        setBag(pruned.rows);
        setLoadingShared(false);
        if (!opts?.quiet) {
            const pruneNote =
                pruned.removed > 0
                    ? ` · pruned ${pruned.removed} text dupe${pruned.removed === 1 ? "" : "s"}`
                    : "";
            setStatus(
                `Shared ${shared.length} · local ${local.length} · bag ${pruned.rows.length}${pruneNote}`
            );
        }
    }, []);

    useEffect(() => {
        void hydrate();
    }, [hydrate]);

    const quality = useMemo(() => computeQuality(bag), [bag]);

    const padBag = useMemo(
        () =>
            bag.filter(
                (r) => r.relation === "similar" || r.relation === "opposite"
            ),
        [bag]
    );

    const poleCoverage = useMemo(() => computePoleGaps(padBag), [padBag]);

    const localCount = useMemo(
        () => padBag.filter((r) => r.origin === "local").length,
        [padBag]
    );

    const visible = useMemo(() => {
        let filtered = padBag;
        if (axisFilter === "satiric") {
            filtered = padBag.filter((r) => r.satiric === true);
        } else if (axisFilter !== "all") {
            filtered = padBag.filter((r) => r.relation === axisFilter);
        }
        return [...filtered].sort((a, b) =>
            comparePadRows(a, b, {
                similarsFirst: axisFilter === "all" || axisFilter === "satiric",
            })
        );
    }, [padBag, axisFilter]);

    const visibleBlocks = useMemo(
        () => buildVisibleBlocks(visible),
        [visible]
    );

    /** Per Ask × Similar/Contrary: how many passages — drives Rank 1…N. */
    const poleGroupSizes = useMemo(() => {
        const sizes = new Map<string, number>();
        for (const r of padBag) {
            if (r.relation !== "similar" && r.relation !== "opposite") continue;
            const key = poleGroupKey(r.ask, r.relation);
            sizes.set(key, (sizes.get(key) || 0) + 1);
        }
        return sizes;
    }, [padBag]);

    const visibleAskNorms = useMemo(() => {
        const norms: string[] = [];
        const seen = new Set<string>();
        for (const block of visibleBlocks) {
            if (block.kind !== "ask") continue;
            if (seen.has(block.askNorm)) continue;
            seen.add(block.askNorm);
            norms.push(block.askNorm);
        }
        return norms;
    }, [visibleBlocks]);

    const persistExpandedAsks = (next: Set<string>) => {
        setExpandedAsks(next);
        saveExpandedAsks(next);
    };

    const toggleAskFold = (askNorm: string) => {
        const next = new Set(expandedAsks);
        if (next.has(askNorm)) next.delete(askNorm);
        else next.add(askNorm);
        persistExpandedAsks(next);
    };

    const foldAllAsks = () => persistExpandedAsks(new Set());

    const unfoldAllAsks = () =>
        persistExpandedAsks(new Set(visibleAskNorms));

    const persistLocal = (next: SenseGoldRow[]) => {
        setBag(next);
        saveLocalBag(next);
    };

    /** Motif-fit 1…N (1 = best) for Similar or Contrary; persists via local overlay. */
    const setRank = (id: string, rank: SenseRank | undefined) => {
        const next = bag.map((r) =>
            r.id === id
                ? {
                      ...r,
                      // null = cleared in overlay (survives JSON round-trip).
                      rank: rank === undefined ? null : rank,
                      origin: "local" as const,
                  }
                : r
        );
        persistLocal(next);
        const askLabel = bag.find((r) => r.id === id)?.ask;
        setStatus(
            rank === undefined
                ? `Rank cleared${askLabel ? ` · “${askLabel}”` : ""} — Save as project baseline to write the pad file.`
                : `Rank ${rank} (1 = best)${askLabel ? ` · “${askLabel}”` : ""} — in this browser until you save the pad baseline.`
        );
    };

    const setVoiceFlag = (
        id: string,
        flag: "satiric" | "mild_orthogonal" | "persona",
        on: boolean | undefined
    ) => {
        const next = bag.map((r) =>
            r.id === id
                ? {
                      ...r,
                      [flag]: on === undefined ? null : on,
                      origin: "local" as const,
                  }
                : r
        );
        persistLocal(next);
        const label =
            flag === "satiric"
                ? "Satiric"
                : flag === "mild_orthogonal"
                  ? "Mild Orthogonal"
                  : "Persona";
        setStatus(
            on
                ? `${label} on — annotation only (no retrieve change); may Rank 1; keeps for fine-tune. Save baseline to keep.`
                : `${label} cleared.`
        );
    };

    /** Ask-level polysemy case flag — stamps every passage under that Ask. */
    const setAskPolysemous = (askNorm: string, on: boolean | undefined) => {
        const next = bag.map((r) =>
            normalizeAsk(r.ask) === askNorm
                ? {
                      ...r,
                      polysemous: on === undefined ? null : on,
                      origin: "local" as const,
                  }
                : r
        );
        persistLocal(next);
        const label =
            bag.find((r) => normalizeAsk(r.ask) === askNorm)?.ask || askNorm;
        setStatus(
            on
                ? `Polysemy on · “${label}” — Ask is hard due to multiple meanings (annotation only). Save baseline to keep.`
                : `Polysemy cleared · “${label}”.`
        );
    };

    /** Ask-level anachronism — modern sense ≠ 18c; stamps every passage under Ask. */
    const setAskAnachronism = (askNorm: string, on: boolean | undefined) => {
        const next = bag.map((r) =>
            normalizeAsk(r.ask) === askNorm
                ? {
                      ...r,
                      anachronism: on === undefined ? null : on,
                      origin: "local" as const,
                  }
                : r
        );
        persistLocal(next);
        const label =
            bag.find((r) => normalizeAsk(r.ask) === askNorm)?.ask || askNorm;
        setStatus(
            on
                ? `Anachronism on · “${label}” — modern term / sense shift vs 18c (annotation only). Save baseline to keep.`
                : `Anachronism cleared · “${label}”.`
        );
    };

    /** Ask-level gloss — stamps every passage; eval/FT metadata only (not retrieve). */
    const setAskGloss = (askNorm: string, gloss: string) => {
        const next = bag.map((r) =>
            normalizeAsk(r.ask) === askNorm
                ? {
                      ...r,
                      gloss,
                      origin: "local" as const,
                  }
                : r
        );
        persistLocal(next);
    };

    const pruneDupesNow = () => {
        const pruned = prunePassageDupes(bag);
        if (pruned.removed === 0) {
            setStatus("No text dupes (same Ask + same passage).");
            return;
        }
        if (pruned.tombstoneIds.length) {
            const tombs = loadTombstones();
            for (const id of pruned.tombstoneIds) tombs.add(id);
            saveTombstones(tombs);
        }
        persistLocal(pruned.rows);
        setStatus(
            `Pruned ${pruned.removed} text dupe${pruned.removed === 1 ? "" : "s"} · bag ${pruned.rows.length}. Save baseline to promote.`
        );
    };

    const beginOtherPole = (
        askText: string,
        nextRel: SensePadRelation,
        clubId?: string
    ) => {
        setAsk(askText);
        setRelation(nextRel);
        setAxisFilter(nextRel);
        setLineText("");
        setFanoutNotes("");
        if (clubId) setClubSource(clubId);
        setPairNudge(null);
        setStatus(
            `Same Ask · now mark ${AXIS_LABEL[nextRel]} — paste the opposite Motif passage.`
        );
        document
            .getElementById("sense-pad-add")
            ?.scrollIntoView({ behavior: "smooth", block: "start" });
    };

    const addGold = () => {
        const a = ask.trim();
        const line = lineText.trim();
        if (!a || !line) {
            setStatus("Need an Ask and a passage.");
            return;
        }
        const club = CLUB_SOURCES.find((c) => c.id === clubSource);
        const cited = canonicalClubRef(club?.id, club?.title);
        const askNormNew = normalizeAsk(a);
        const askMeta = bag.find((r) => normalizeAsk(r.ask) === askNormNew);
        const row: SenseGoldRow = {
            record_type: "sense_gold",
            id: newId(),
            ask: a,
            relation,
            line_text: line,
            unit,
            fanout_notes: fanoutNotes.trim(),
            split: "train",
            // Nested epistle ids (epistle_to_cobham, …) or collection lumps.
            // Iliad poem and preface both cite pope_iliad.
            source: cited.source,
            work_title: cited.work_title,
            polysemous: askMeta?.polysemous === true,
            anachronism: askMeta?.anachronism === true,
            gloss: (askMeta?.gloss || "").trim() || "",
            created_at: new Date().toISOString(),
            origin: "local",
        };
        const nextBag = [row, ...bag];
        persistLocal(nextBag);
        setLineText("");
        setFanoutNotes("");

        const norm = normalizeAsk(a);
        // Keep the Ask you just marked open so the new card is visible.
        if (!expandedAsks.has(norm)) {
            const nextExpanded = new Set(expandedAsks);
            nextExpanded.add(norm);
            persistExpandedAsks(nextExpanded);
        }
        const poles = nextBag.filter(
            (r) =>
                normalizeAsk(r.ask) === norm &&
                (r.relation === "similar" || r.relation === "opposite")
        );
        const hasSim = poles.some((r) => r.relation === "similar");
        const hasOpp = poles.some((r) => r.relation === "opposite");
        if (hasSim && hasOpp) {
            setPairNudge(null);
            setStatus(
                `Saved · ${AXIS_LABEL[relation]} · “${a}” — both Motif poles marked for this Ask.`
            );
        } else {
            const nextRel: SensePadRelation =
                relation === "similar" ? "opposite" : "similar";
            setPairNudge({ ask: a, next: nextRel });
            setStatus(
                `Saved · ${AXIS_LABEL[relation]} · “${a}” — still need ${AXIS_LABEL[nextRel]} for a full Motif pair.`
            );
        }
    };

    const removeRow = (id: string) => {
        const row = bag.find((r) => r.id === id);
        const next = bag.filter((r) => r.id !== id);
        if (row?.origin === "shared") {
            const tombs = loadTombstones();
            tombs.add(id);
            saveTombstones(tombs);
            setBag(next);
            saveLocalBag(next);
            setStatus(
                "Removed from this pad · Download examples + replace shared file to drop it for everyone."
            );
            return;
        }
        persistLocal(next);
        setStatus("Removed local row.");
    };

    const exportBag = () => {
        if (!padBag.length) {
            setStatus("Bag is empty.");
            return;
        }
        downloadJsonl(padBag, SHARED_FILENAME);
        setStatus(
            `Downloaded ${SHARED_FILENAME} (${padBag.length} examples). To make this the team baseline, replace both project copies of that file, then refresh.`
        );
    };

    const saveBaseline = async () => {
        if (!padBag.length) {
            setStatus("Bag is empty.");
            return;
        }
        if (
            !window.confirm(
                `Write these ${padBag.length} examples as the project's sense_pad.jsonl (both copies)? The current baseline is backed up first.`
            )
        )
            return;
        try {
            const res = await fetch("/api/scriblerus/sense/pad-save", {
                method: "POST",
                headers: { "Content-Type": "application/x-ndjson" },
                body: jsonlBody(padBag),
            });
            const data = (await res.json().catch(() => ({}))) as {
                ok?: boolean;
                message?: string;
                rows?: number;
                previous_rows?: number;
            };
            if (!res.ok || data.ok === false) {
                setStatus(data.message || "Could not save the baseline.");
                return;
            }
            // Everything is in the project file now; nothing is left only in the browser.
            localStorage.removeItem(STORAGE_KEY);
            await hydrate({ quiet: true });
            setStatus(
                `Saved ${data.rows} examples to the project baseline (was ${data.previous_rows ?? 0}). Check Sense and the eval now read them.`
            );
        } catch (e: unknown) {
            setStatus(e instanceof Error ? e.message : "Could not save the baseline.");
        }
    };

    const clearLocal = () => {
        if (!localCount) return;
        if (!window.confirm(`Clear ${localCount} local Sense gold rows? Shared baseline stays (hidden removals stay hidden).`))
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
            setStatus(
                `Loaded ${rows.length} into this browser only · bag ${merged.length}. Press “Save as project baseline” to write it to the project files.`
            );
        } catch (e: unknown) {
            setStatus(e instanceof Error ? e.message : "Import failed.");
        }
    };


    return (
        <div className="sense-pad create-data-pane">
            <h1 className="sense-pad-title">Sense pad</h1>
            <p className="sense-pad-lede">
                Mark Motif pairs: an <strong>Ask</strong> and a <strong>passage</strong>{" "}
                as <strong>Similar</strong> or <strong>Contrary</strong>. Prefer Club
                passages and pick the Club work from the list. Rank each card{" "}
                <strong>1…N</strong> (1 = best Motif fit; leave the rest unranked).
                Optional <strong>Satiric</strong> marks inverted / false-wisdom Motif
                (either pole; may Rank high; filter for strata). On the Ask
                header, <strong>Polysemy</strong> flags multiple Club senses,{" "}
                <strong>Anachronism</strong> flags modern / period-shifted Asks,
                and an optional <strong>Gloss</strong> notes the intended 18c
                sense (eval / fine-tune only — never live retrieve). Cards
                group by Ask.
                Outside-Club text is fine for practice, but it will not join Club
                retrieve science.
            </p>

            {TEAM_SHARING_UI ? (
            <section className="sense-pad-howto" aria-label="How to save and share">
                <p className="sense-pad-panel-title">How to save &amp; share</p>
                <ol className="sense-pad-howto-list">
                    <li>
                        <strong>Mark here</strong> — new examples stay in{" "}
                        <em>this browser</em> until you download or clear them.
                    </li>
                    <li>
                        <strong>Save as project baseline</strong> — writes your pad
                        into <code>sense_pad.jsonl</code> and{" "}
                        <code>scribler-bot/public/sense_pad.jsonl</code> in one step
                        (the old baseline is backed up). Check Sense and the eval read
                        that file. Works on localhost.
                    </li>
                    <li>
                        <strong>Download my pad file</strong> — a copy for your
                        computer. <strong>Load a pad file</strong> reads one into this
                        browser only; save it as the baseline to keep it.
                    </li>
                    <li>
                        <strong>Check Sense</strong> — measure Sense@k on the baseline
                        or your downloaded file (reports only; does not change Search).
                    </li>
                </ol>
                {onGoSenseCheck ? (
                    <p className="sense-pad-howto-cta">
                        <button
                            type="button"
                            className="desk-export-strip-btn"
                            onClick={onGoSenseCheck}
                        >
                            Check Sense →
                        </button>
                    </p>
                ) : null}
            </section>
            ) : onGoSenseCheck ? (
                <p className="sense-pad-howto-cta">
                    <button
                        type="button"
                        className="desk-export-strip-btn"
                        onClick={onGoSenseCheck}
                    >
                        Check Sense →
                    </button>
                </p>
            ) : null}

            <div className="desk-export-strip" role="region" aria-label="Sense pad bag">
                <span className="desk-export-strip-status">
                    {loadingShared
                        ? "Loading…"
                        : `${padBag.length} example${padBag.length === 1 ? "" : "s"}`}
                    {localCount ? ` · ${localCount} only in this browser` : ""}
                    {TEAM_SHARING_UI && sharedCount
                        ? ` · ${
                              bag.filter(
                                  (r) =>
                                      r.origin === "shared" &&
                                      (r.relation === "similar" ||
                                          r.relation === "opposite")
                              ).length
                          } from team baseline`
                        : ""}
                </span>
                <button
                    type="button"
                    className="desk-export-strip-btn"
                    onClick={exportBag}
                    disabled={!padBag.length}
                    title="Save sense_pad.jsonl to your computer"
                >
                    Download my pad file
                </button>
                {TEAM_SHARING_UI ? (
                <button
                    type="button"
                    className="desk-export-strip-btn"
                    onClick={() => void saveBaseline()}
                    disabled={!padBag.length}
                    title="Write this pad to sense_pad.jsonl in the project (both copies). Check Sense and the eval read it."
                >
                    Save as project baseline
                </button>
                ) : null}
                <label
                    className="desk-export-strip-btn desk-export-strip-btn--quiet"
                    style={{ cursor: "pointer", position: "relative" }}
                    title="Open a sense_pad.jsonl you already downloaded"
                >
                    Load a pad file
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
                    title="Remove only-in-this-browser examples; team baseline stays"
                >
                    Clear my additions
                </button>
                <button
                    type="button"
                    className="desk-export-strip-btn desk-export-strip-btn--quiet"
                    onClick={pruneDupesNow}
                    disabled={!padBag.length}
                    title="Same Ask + same passage text — keep the richer card (local overlay often doubles shared)"
                >
                    Prune text dupes
                </button>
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
                        [
                            "all",
                            "All",
                            quality.byRelation.similar + quality.byRelation.opposite,
                        ],
                        ["similar", AXIS_LABEL.similar, quality.byRelation.similar],
                        ["opposite", AXIS_LABEL.opposite, quality.byRelation.opposite],
                        [
                            "satiric",
                            "Satiric",
                            padBag.filter((r) => r.satiric === true).length,
                        ],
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
                                if (filter === "similar" || filter === "opposite") {
                                    setRelation(filter);
                                }
                            }}
                        >
                            {label}
                            <span className="sense-pad-axis-n">{n}</span>
                        </button>
                    );
                })}
            </div>

            <section className="sense-pad-panel sense-pad-pair-builder" aria-label="Motif pairs">
                <p className="sense-pad-panel-title">Build Motif pairs</p>
                <p className="sense-pad-pair-lede">
                    Best for Sense check: the <em>same</em> Ask gets one{" "}
                    <strong>Similar</strong> passage and one <strong>Contrary</strong>{" "}
                    passage (opposite Motif). One pole alone is still valid gold;
                    pairs unlock the stronger Contrary measure.
                </p>
                <p className="sense-pad-pair-stats">
                    {poleCoverage.both} Ask
                    {poleCoverage.both === 1 ? "" : "s"} with both poles
                    {poleCoverage.gaps.length
                        ? ` · ${poleCoverage.gaps.length} waiting for the other pole`
                        : " · every Ask has both poles"}
                </p>
                {pairNudge ? (
                    <div className="sense-pad-pair-nudge">
                        <p>
                            Continue “{pairNudge.ask}” with{" "}
                            {AXIS_LABEL[pairNudge.next]}?
                        </p>
                        <button
                            type="button"
                            className="desk-export-strip-btn desk-export-strip-btn--go"
                            onClick={() =>
                                beginOtherPole(
                                    pairNudge.ask,
                                    pairNudge.next,
                                    clubSource || undefined
                                )
                            }
                        >
                            Add {AXIS_LABEL[pairNudge.next]} for this Ask
                        </button>
                        <button
                            type="button"
                            className="desk-export-strip-btn desk-export-strip-btn--quiet"
                            onClick={() => setPairNudge(null)}
                        >
                            Not now
                        </button>
                    </div>
                ) : null}
                {poleCoverage.gaps.length > 0 ? (
                    <ul className="sense-pad-pair-gaps">
                        {poleCoverage.gaps.slice(0, 12).map((g) => (
                            <li key={g.askNorm}>
                                <span className="sense-pad-pair-gap-ask">{g.ask}</span>
                                <span className="sense-pad-pair-gap-need">
                                    needs {AXIS_LABEL[g.missing]}
                                </span>
                                <button
                                    type="button"
                                    className="sense-pad-pair-gap-go"
                                    onClick={() =>
                                        beginOtherPole(
                                            g.ask,
                                            g.missing,
                                            g.sampleClub
                                        )
                                    }
                                >
                                    Mark it →
                                </button>
                            </li>
                        ))}
                        {poleCoverage.gaps.length > 12 ? (
                            <li className="sense-pad-pair-gap-more">
                                +{poleCoverage.gaps.length - 12} more — filter the
                                list or keep marking from this queue.
                            </li>
                        ) : null}
                    </ul>
                ) : null}
            </section>

            <section className="sense-pad-panel" id="sense-pad-add">
                <p className="sense-pad-panel-title">Add an example</p>
                <div className="sense-pad-grid">
                    <label className="sense-pad-field sense-pad-field--wide">
                        <span>Ask — the Search query in Research</span>
                        <input
                            value={ask}
                            onChange={(e) => {
                                setAsk(e.target.value);
                                setPairNudge(null);
                            }}
                            placeholder=""
                            autoComplete="off"
                        />
                    </label>
                    <label className="sense-pad-field">
                        <span>How does the passage relate?</span>
                        <select
                            value={relation}
                            onChange={(e) => {
                                const rel = e.target.value as SensePadRelation;
                                setRelation(rel);
                                setAxisFilter(rel);
                            }}
                        >
                            <option value="similar">Similar — same idea</option>
                            <option value="opposite">Contrary — opposite idea</option>
                        </select>
                    </label>
                    <label className="sense-pad-field">
                        <span>Sense unit (what you pasted)</span>
                        <select
                            value={unit}
                            onChange={(e) => setUnit(e.target.value as SenseUnit)}
                            title="Line = one verse line (Club retrieve grain). Sentence = to a strong stop — may be a couplet or more. Couplet is not a separate mark: paste the lines and pick line or sentence by the Motif span."
                        >
                            <option value="line">
                                Verse line — one line (not a couplet)
                            </option>
                            <option value="sentence">
                                Sentence — to a period (may span a couplet)
                            </option>
                            <option value="paragraph">
                                Longer span — two+ sentences / stanza block
                            </option>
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
                        <span>Note (optional)</span>
                        <textarea
                            value={fanoutNotes}
                            onChange={(e) => setFanoutNotes(e.target.value)}
                            rows={2}
                            placeholder="Optional — Motif gloss, form note, stance…"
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
                <>
                    <div className="sense-pad-fold-bar" role="toolbar" aria-label="Fold Asks">
                        <span className="sense-pad-fold-hint">
                            Asks fold by word — expand one to rank; keep adding above.
                        </span>
                        <div className="sense-pad-fold-actions">
                            <button
                                type="button"
                                className="sense-pad-fold-all"
                                onClick={foldAllAsks}
                                disabled={expandedAsks.size === 0}
                            >
                                Fold all
                            </button>
                            <button
                                type="button"
                                className="sense-pad-fold-all"
                                onClick={unfoldAllAsks}
                                disabled={
                                    visibleAskNorms.length > 0 &&
                                    visibleAskNorms.every((n) =>
                                        expandedAsks.has(n)
                                    )
                                }
                            >
                                Unfold all
                            </button>
                        </div>
                    </div>
                <ul className="sense-pad-list">
                    {visibleBlocks.map((block) => {
                        if (block.kind === "ask") {
                            const open = expandedAsks.has(block.askNorm);
                            const askRows = padBag.filter(
                                (r) => normalizeAsk(r.ask) === block.askNorm
                            );
                            const polysemousOn = askRows.some(
                                (r) => r.polysemous === true
                            );
                            const anachronismOn = askRows.some(
                                (r) => r.anachronism === true
                            );
                            const askGloss =
                                askRows.find((r) => (r.gloss || "").trim())
                                    ?.gloss || "";
                            return (
                                <li
                                    key={`ask:${block.askNorm}`}
                                    className={
                                        open
                                            ? "sense-pad-ask-group is-open"
                                            : "sense-pad-ask-group is-folded"
                                    }
                                >
                                    <div className="sense-pad-ask-row">
                                        <button
                                            type="button"
                                            className="sense-pad-ask-heading"
                                            aria-expanded={open}
                                            onClick={() =>
                                                toggleAskFold(block.askNorm)
                                            }
                                        >
                                            <span
                                                className="sense-pad-ask-chevron"
                                                aria-hidden
                                            >
                                                {open ? "▾" : "▸"}
                                            </span>
                                            <span className="sense-pad-ask-kicker">
                                                Ask
                                            </span>
                                            <span className="sense-pad-ask-word">
                                                {block.ask}
                                            </span>
                                            <span className="sense-pad-ask-count">
                                                {block.count}{" "}
                                                {block.count === 1
                                                    ? "passage"
                                                    : "passages"}
                                                {open ? "" : " · folded"}
                                            </span>
                                        </button>
                                        <div
                                            className="sense-pad-ask-meta"
                                            onClick={(e) => e.stopPropagation()}
                                        >
                                            <button
                                                type="button"
                                                className={
                                                    polysemousOn
                                                        ? "sense-pad-voice-btn is-active is-polysemy"
                                                        : "sense-pad-voice-btn"
                                                }
                                                aria-pressed={polysemousOn}
                                                title="Polysemy — multiple Club senses (synchronic; annotation only)"
                                                onClick={() =>
                                                    setAskPolysemous(
                                                        block.askNorm,
                                                        polysemousOn
                                                            ? undefined
                                                            : true
                                                    )
                                                }
                                            >
                                                Polysemy
                                            </button>
                                            <button
                                                type="button"
                                                className={
                                                    anachronismOn
                                                        ? "sense-pad-voice-btn is-active is-anachronism"
                                                        : "sense-pad-voice-btn"
                                                }
                                                aria-pressed={anachronismOn}
                                                title="Anachronism — modern term or modern sense ≠ 18c usage (annotation only)"
                                                onClick={() =>
                                                    setAskAnachronism(
                                                        block.askNorm,
                                                        anachronismOn
                                                            ? undefined
                                                            : true
                                                    )
                                                }
                                            >
                                                Anachronism
                                            </button>
                                            <input
                                                type="text"
                                                className="sense-pad-ask-gloss"
                                                value={askGloss}
                                                placeholder="Add explanatory gloss..."
                                                title="Ask gloss — eval / fine-tune metadata only (not retrieve)"
                                                aria-label={`Gloss for Ask ${block.ask}`}
                                                onChange={(e) =>
                                                    setAskGloss(
                                                        block.askNorm,
                                                        e.target.value
                                                    )
                                                }
                                            />
                                        </div>
                                    </div>
                                </li>
                            );
                        }
                        if (!expandedAsks.has(normalizeAsk(block.row.ask))) {
                            return null;
                        }
                        const r = block.row;
                        const poleSize =
                            r.relation === "similar" ||
                            r.relation === "opposite"
                                ? poleGroupSizes.get(
                                      poleGroupKey(r.ask, r.relation)
                                  ) || 1
                                : 1;
                        const voiceTagged =
                            r.satiric === true ||
                            r.mild_orthogonal === true ||
                            r.persona === true;
                        // Rank within this Ask × relation only. Voice/Mild marks
                        // annotate a hit but must not inflate the rank button count.
                        const groupSize = poleSize;
                        const rankOpts = rankOptionsForGroup(
                            groupSize
                        );
                        return (
                            <li key={r.id} className="sense-pad-passage-card">
                                <div className="sense-pad-list-meta">
                                    <span
                                        className={`sense-pad-chip sense-pad-chip--${r.relation}`}
                                    >
                                        {AXIS_LABEL[r.relation]}
                                    </span>
                                    {r.satiric === true ? (
                                        <span
                                            className="sense-pad-chip sense-pad-chip--satiric"
                                            title="Satiric Motif — cool hit; may Rank 1"
                                        >
                                            Satiric
                                        </span>
                                    ) : null}
                                    {r.mild_orthogonal === true ? (
                                        <span
                                            className="sense-pad-chip sense-pad-chip--mild-orthogonal"
                                            title="Mild Orthogonal Motif — adjacent but not strictly Similar or Contrary"
                                        >
                                            Mild Orthogonal
                                        </span>
                                    ) : null}
                                    {r.persona === true ? (
                                        <span
                                            className="sense-pad-chip sense-pad-chip--persona"
                                            title="Persona / title voice for this Ask"
                                        >
                                            Persona
                                        </span>
                                    ) : null}
                                    <div
                                        className="sense-pad-rank"
                                        role="group"
                                        aria-label={
                                            voiceTagged
                                                ? `Best-first rank 1 to ${groupSize} among ${AXIS_LABEL[r.relation]} passages for ${r.ask}; annotation may stay on either relation`
                                                : `Best-first rank 1 to ${groupSize} among ${AXIS_LABEL[r.relation]} for Ask ${r.ask}`
                                        }
                                    >
                                        <span className="sense-pad-rank-label">
                                            Rank (1 = best)
                                        </span>
                                        {rankOpts.map((n) => (
                                            <button
                                                key={n}
                                                type="button"
                                                className={
                                                    r.rank === n
                                                        ? "sense-pad-rank-btn is-active"
                                                        : "sense-pad-rank-btn"
                                                }
                                                aria-pressed={r.rank === n}
                                                title={
                                                    n === 1
                                                        ? voiceTagged
                                                            ? `Rank 1 — best Motif fit among ${AXIS_LABEL[r.relation]} passages for this Ask`
                                                            : `Rank 1 — best ${AXIS_LABEL[r.relation]} Motif fit among ${groupSize} for this Ask`
                                                        : `Rank ${n} of ${groupSize} (1 = best). Leave unmarked if you would be reaching.`
                                                }
                                                onClick={() =>
                                                    setRank(
                                                        r.id,
                                                        r.rank === n
                                                            ? undefined
                                                            : n
                                                    )
                                                }
                                            >
                                                {n}
                                            </button>
                                        ))}
                                    </div>
                                    <div
                                        className="sense-pad-voice-flags"
                                        role="group"
                                        aria-label={`Passage annotations for Ask ${r.ask}`}
                                    >
                                        <button
                                            type="button"
                                            className={
                                                r.satiric === true
                                                    ? "sense-pad-voice-btn is-active is-satiric"
                                                    : "sense-pad-voice-btn"
                                            }
                                            aria-pressed={r.satiric === true}
                                            title="Satiric / inverted Motif — annotation only (no retrieve change); may Rank 1; fine-tune stratum"
                                            onClick={() =>
                                                setVoiceFlag(
                                                    r.id,
                                                    "satiric",
                                                    r.satiric === true
                                                        ? undefined
                                                        : true
                                                )
                                            }
                                        >
                                            Satiric
                                        </button>
                                        <button
                                            type="button"
                                            className={
                                                r.mild_orthogonal === true
                                                    ? "sense-pad-voice-btn is-active is-mild-orthogonal"
                                                    : "sense-pad-voice-btn"
                                            }
                                            aria-pressed={r.mild_orthogonal === true}
                                            title="Mild Orthogonal Motif — adjacent to the Ask but not strictly Similar or Contrary; annotation only"
                                            onClick={() =>
                                                setVoiceFlag(
                                                    r.id,
                                                    "mild_orthogonal",
                                                    r.mild_orthogonal === true
                                                        ? undefined
                                                        : true
                                                )
                                            }
                                        >
                                            Mild Orthogonal
                                        </button>
                                    </div>
                                    <button
                                        type="button"
                                        className="sense-pad-x"
                                        onClick={() => removeRow(r.id)}
                                        title={
                                            TEAM_SHARING_UI && r.origin === "shared"
                                                ? "Hide shared row here (Download to promote)"
                                                : "Remove local row"
                                        }
                                    >
                                        ×
                                    </button>
                                </div>
                                <div className="sense-pad-passage-body">
                                    <p className="sense-pad-passage">
                                        {r.line_text}
                                    </p>
                                    {r.fanout_notes ? (
                                        <p className="sense-pad-note">
                                            {r.fanout_notes}
                                        </p>
                                    ) : null}
                                    {r.work_title || r.source ? (
                                        <p className="sense-pad-work">
                                            {r.work_title || r.source}
                                            {r.source &&
                                            r.source !== ILIAD_SOURCE ? (
                                                <span className="sense-pad-fanout">
                                                    {" "}
                                                    · {r.source}
                                                </span>
                                            ) : null}
                                        </p>
                                    ) : null}
                                </div>
                            </li>
                        );
                    })}
                </ul>
                </>
            ) : (
                <p className="sense-pad-empty">
                    {axisFilter === "all"
                        ? "No examples yet. Type an Ask, paste a passage, choose Similar or Contrary, Save."
                        : axisFilter === "satiric"
                          ? "No Satiric marks yet — toggle Satiric on a cool inverted Motif hit."
                          : `No ${AXIS_LABEL[axisFilter]} examples yet.`}
                </p>
            )}
        </div>
    );
}
