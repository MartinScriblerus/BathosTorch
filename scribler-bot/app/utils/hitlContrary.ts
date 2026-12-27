/**
 * Contrary-only human steering: per-Ask ban list and event logging.
 *
 * - The ban list lives in this browser's localStorage, keyed by the whole Ask
 *   phrase (multi-word Asks are fine). It expires after BAN_TTL_MS so a foil
 *   that was wrong for one search does not silently shape a later session.
 *   It is sent as `contrary_banned` for that Ask only. A banned phrase such as
 *   "secular official" is one unit; the backend never splits it into words.
 * - Events are POSTed to the append-only HITL log. Logging is fire-and-forget:
 *   it never blocks a search and never throws into the UI.
 * - Nothing here ever runs for Similar. Callers must pass relation "opposite".
 */

import { POST } from "../constants";
import { fetchData } from "./utils";

const BANS_KEY = "scribler.hitl.contrary.bans.v1";
const WINDOW_KEY = "scribler.hitl.contrary.window.v1";

/** A kick means "wrong for this search", so it expires. */
export const BAN_TTL_MS = 24 * 60 * 60 * 1000;

type BanStore = Record<string, { words: string[]; at: number }>;

export type HitlAction =
    | "lock_in"
    | "kick_out"
    | "zero_held_fallback"
    | "propose"
    | "final_retrieve"
    | "annotate"
    | "undo";

export type HitlEvent = {
    action: HitlAction;
    ask: string;
    event_id?: string;
    ref_event_id?: string;
    thread_id?: string;
    proposal_id?: string;
    slot_index?: number;
    foils_target?: number;
    held_count?: number;
    concept?: string;
    contrast_axis?: string | null;
    rationale?: string | null;
    cues?: string[];
    source?: string | null;
    via?: string | null;
    period_from?: string | null;
    banned_foils_snapshot?: string[];
    locked_foils_snapshot?: string[];
    reason?: string;
    reason_tags?: string[];
    pipeline?: string;
    decide_ms?: number;
    paths?: Array<Record<string, unknown>>;
};

/** Whole-phrase key. Whitespace and case do not split one Ask into two. */
export function hitlAskKey(ask: string): string {
    return (ask || "").trim().replace(/\s+/g, " ").toLowerCase();
}

/** One id per browser tab, so several open windows stay distinguishable. */
export function hitlWindowId(): string {
    if (typeof window === "undefined") return "ssr";
    try {
        let id = window.sessionStorage.getItem(WINDOW_KEY);
        if (!id) {
            id =
                typeof crypto !== "undefined" && "randomUUID" in crypto
                    ? crypto.randomUUID().slice(0, 8)
                    : Math.random().toString(36).slice(2, 10);
            window.sessionStorage.setItem(WINDOW_KEY, id);
        }
        return id;
    } catch {
        return "unknown";
    }
}

function readStore(now: number): BanStore {
    if (typeof window === "undefined") return {};
    try {
        const raw = window.localStorage.getItem(BANS_KEY);
        const parsed = raw ? (JSON.parse(raw) as BanStore) : {};
        const fresh: BanStore = {};
        for (const [k, v] of Object.entries(parsed || {})) {
            if (v && Array.isArray(v.words) && now - Number(v.at) < BAN_TTL_MS) {
                fresh[k] = { words: v.words.map(String), at: Number(v.at) };
            }
        }
        return fresh;
    } catch {
        return {};
    }
}

function writeStore(store: BanStore): void {
    if (typeof window === "undefined") return;
    try {
        window.localStorage.setItem(BANS_KEY, JSON.stringify(store));
    } catch {
        /* storage full or blocked: bans just do not persist */
    }
}

/** Foils kicked for this Ask and still within the TTL. */
export function getBans(ask: string): string[] {
    const store = readStore(Date.now());
    return store[hitlAskKey(ask)]?.words ?? [];
}

export function addBan(ask: string, foil: string): string[] {
    const now = Date.now();
    const key = hitlAskKey(ask);
    const word = (foil || "").trim();
    if (!key || !word) return getBans(ask);
    const store = readStore(now);
    const words = store[key]?.words ?? [];
    if (!words.some((w) => w.toLowerCase() === word.toLowerCase())) words.push(word);
    store[key] = { words, at: now };
    writeStore(store);
    return words;
}

export function removeBan(ask: string, foil: string): string[] {
    const now = Date.now();
    const key = hitlAskKey(ask);
    const store = readStore(now);
    const entry = store[key];
    if (!entry) return [];
    entry.words = entry.words.filter((w) => w.toLowerCase() !== (foil || "").trim().toLowerCase());
    if (!entry.words.length) delete store[key];
    writeStore(store);
    return entry.words;
}

/** "Clear bans for this Ask". Other Asks are untouched. */
export function clearBans(ask: string): void {
    const store = readStore(Date.now());
    delete store[hitlAskKey(ask)];
    writeStore(store);
}

function hitlEventId(): string {
    const bytes = new Uint8Array(16);
    crypto.getRandomValues(bytes);
    return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

/** Fire-and-forget. Resolves to the logged event id, or null on any failure. */
export async function logHitlEvent(ev: HitlEvent): Promise<string | null> {
    try {
        const res = await fetchData("scriblerus/feedback/contrary", POST, {
            relation: "opposite",
            window_id: hitlWindowId(),
            ...ev,
            event_id: ev.event_id || hitlEventId(),
        });
        return typeof res?.event_id === "string" ? res.event_id : null;
    } catch {
        return null;
    }
}

/** Attach a reason later. Appends an `annotate` row; never edits history. */
export function annotateHitlEvent(
    refEventId: string,
    ask: string,
    reason: string,
    tags: string[] = []
): Promise<string | null> {
    return logHitlEvent({
        action: "annotate",
        ask,
        ref_event_id: refEventId,
        reason,
        reason_tags: tags,
    });
}

/**
 * Live snapshot of Keep / Drop for a search that is already running. The
 * backend reads it between steps, so a Drop stops work that has not happened
 * yet. Full snapshot each time (an undo is just a smaller one). Fire-and-forget.
 */
export function pushSteer(
    ask: string,
    banned: string[],
    locked: string[],
    userAction = false,
): void {
    const previous = userAction ? pauseContraryRun() : 0;
    void fetchData("scriblerus/steer/contrary", POST, {
        window_id: hitlWindowId(),
        ask,
        banned,
        locked,
        ...(previous ? { run_id: previous, cancel: true } : {}),
    }).catch(() => undefined);
}

/** Shared generation for Contrary searches, expansions, and reader decisions. */
let contraryRunId = 0;
let contraryPaused = false;
const contraryListeners = new Set<(runId: number) => void>();
const contraryControllers = new Set<AbortController>();

export function currentContraryRunId(): number {
    return contraryRunId;
}

export function isContraryPaused(): boolean {
    return contraryPaused;
}

export function beginContraryRun(): number {
    for (const c of contraryControllers) c.abort();
    contraryControllers.clear();
    contraryRunId = Math.max(contraryRunId + 1, Date.now());
    contraryPaused = false;
    return contraryRunId;
}

export function trackContraryController(controller: AbortController): () => void {
    contraryControllers.add(controller);
    return () => {
        contraryControllers.delete(controller);
    };
}

export function onContraryPause(listener: (runId: number) => void): () => void {
    contraryListeners.add(listener);
    return () => {
        contraryListeners.delete(listener);
    };
}

/** Reader Keep / Drop: invalidate and abort the current generation. */
export function pauseContraryRun(): number {
    const previous = contraryRunId;
    contraryPaused = true;
    contraryRunId = Math.max(contraryRunId + 1, Date.now());
    for (const c of contraryControllers) c.abort();
    contraryControllers.clear();
    for (const listener of contraryListeners) listener(contraryRunId);
    return previous;
}

export function contraryFoilKey(value: unknown): string {
    return String(value ?? "")
        .trim()
        .replace(/[_\-/]+/g, " ")
        .replace(/\s+/g, " ")
        .toLowerCase();
}

/** Keep passages unless every foil that seated them has been dropped. */
export function pruneDroppedContraryHits<T>(hits: T[], banned: Iterable<string>): T[] {
    const keys = new Set(Array.from(banned, contraryFoilKey).filter(Boolean));
    if (!keys.size) return hits;
    return hits.filter((hit) => {
        const h = hit as unknown as {
            contrary_concepts?: unknown[];
            contrary_concept?: unknown;
            probe_query?: unknown;
            widen_probe?: unknown;
        };
        const poles = [
            ...(Array.isArray(h?.contrary_concepts) ? h.contrary_concepts : []),
            h?.contrary_concept,
        ]
            .map(contraryFoilKey)
            .filter(Boolean);
        const names = poles.length
            ? poles
            : [h?.probe_query, h?.widen_probe].map(contraryFoilKey).filter(Boolean);
        return !(names.length && names.every((n) => keys.has(n)));
    });
}
