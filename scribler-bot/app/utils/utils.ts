import { API_BASE_URL } from "../constants"
import { nestedWorksInCollection, SOURCE_COLLECTIONS } from "../literaryWorks"

export type SearchScope = {
    sources: string[];
    works: string[];
};

export const estimateSyllables = (text: string): number => {
    const words = text.toLowerCase().match(/\b[a-z']+\b/g);
    if (!words) return 0;
    return words.reduce((sum, word) => {
        const groups = word.replace(/[^a-z]/g, "").match(/[aeiouy]+/g);
        return sum + Math.max(1, groups?.length ?? 1);
    }, 0);
}

/**
 * Checked lumps + nested works. Empty arrays = whole corpus.
 * Under a checked collection, selectedWorks false = exclude that work
 * (scope expands to the remaining work ids instead of the whole source).
 */
export const buildSearchScope = (
    collections?: Map<string, boolean>,
    works?: Map<string, boolean>,
): SearchScope => {
    const sources: string[] = [];
    const workIds: string[] = [];

    for (const collection of SOURCE_COLLECTIONS) {
        const lumpChecked = collections?.get(collection.id) ?? false;
        const nested = nestedWorksInCollection(collection);

        if (lumpChecked) {
            if (collection.scopeWork) {
                workIds.push(collection.scopeWork);
                continue;
            }
            if (collection.scopeWorks?.length) {
                const included = nested.filter((w) => works?.get(w.id) !== false);
                if (included.length === nested.length) {
                    workIds.push(...collection.scopeWorks);
                } else {
                    for (const w of included) workIds.push(w.id);
                }
                continue;
            }
            if (!nested.length) {
                sources.push(collection.id);
                continue;
            }
            const included = nested.filter((w) => works?.get(w.id) !== false);
            const excluded = nested.length - included.length;
            if (excluded === 0) {
                sources.push(collection.id);
            } else if (included.length > 0) {
                for (const w of included) workIds.push(w.id);
            }
            continue;
        }

        for (const work of nested) {
            if (works?.get(work.id)) {
                workIds.push(work.id);
            }
        }
    }

    return { sources, works: workIds };
}

export const fetchData = async(endpoint: string, method: string, args?: any, signal?: AbortSignal) => {
    const origin = typeof window !== "undefined" ? window.location.origin : "http://127.0.0.1:3000";
    const url = new URL(API_BASE_URL + endpoint, origin);
    
    // 1. Prepare options object
    const options: RequestInit = {
        method: method,
        ...(signal ? { signal } : {}),
    };

    // 2. Separate logic based on HTTP method
    if (method.toUpperCase() === "GET") {
        // GET: Append parameters strictly to the URL
        if (args) {
            for (const arg in args) {
                if (args[arg] !== undefined && args[arg] !== null) {
                    url.searchParams.append(arg, String(args[arg]));
                }
            }
        }
    } else {
        // POST/PUT/PATCH: Send data inside the body as a JSON string
        if (args) {
            options.body = JSON.stringify(args);
            options.headers = {
                "Content-Type": "application/json",
            };
        }
    }

    // console.log("what is URL? ", url);

    const hitlContrary =
        endpoint === "scriblerus/feedback/contrary" || endpoint === "scriblerus/steer/contrary";
    try {
        const send = async () => {
            try {
                return await fetch(url.toString(), options);
            } catch (err) {
                if (!hitlContrary) throw err;
                return new Response("Internal Server Error", { status: 500 });
            }
        };
        let response = await send();
        // The dev rewrite can reset a keep-alive connection while Contrary is busy.
        if (hitlContrary) {
            for (let attempt = 0; attempt < 2 && response.status >= 500; attempt++) {
                await new Promise((resolve) => setTimeout(resolve, 150 * (attempt + 1)));
                response = await send();
            }
        }
        
        if (!response.ok) {
            const raw = await response.text();
            let errorBody: unknown = raw;
            try {
                errorBody = JSON.parse(raw);
            } catch {
                errorBody = raw.slice(0, 300);
            }
            console.error("Search request failed:", response.status, errorBody);
            throw new Error(`Response status: ${response.status}`);
        }
        
        return await response.json();
    } catch (e: any) {
        const aborted =
            Boolean(signal?.aborted) ||
            e?.name === "AbortError" ||
            e?.code === 20;
        if (!aborted) {
            console.error(`[ERROR:] ${e.message}`);
        }
        throw e; // Re-throw so the calling component knows it failed
    }
}

/** Same-origin App Router proxy — Next rewrites buffer SSE. */
export const askStreamUrl = (): string => "/api/scriblerus/ask";

const SEARCH_MARK = "scribler:search";

function clipTrace(value: unknown, n = 100): string {
    const text = String(value ?? "").replace(/\s+/g, " ").trim();
    return text.length <= n ? text : `${text.slice(0, n - 1)}…`;
}

function searchTrace(step: string, fields: Record<string, unknown>) {
    const parts = [`${SEARCH_MARK} step=${clipTrace(step, 40)}`];
    for (const [key, value] of Object.entries(fields)) {
        if (value == null || value === "") continue;
        parts.push(`${key}=${clipTrace(value)}`);
    }
    console.log(parts.join(" "));
}

export type AskProgressEvent = {
    type: "preview" | "status" | "partial" | "done";
    run_id?: number;
    preview?: string;
    phase?: string;
    loop?: number;
    sense_query?: string;
    research_interest?: string;
    motive?: string;
    scope?: string;
    sources?: string[];
    works?: string[];
    approved_n?: number;
    pass_n?: number;
    note?: string;
    tried_queries?: string[];
    looking_at?: { title: string; n: number }[];
    aside_works?: { title: string; n: number }[];
    glances?: {
        text: string;
        work?: string;
        similarity?: number;
        followed?: boolean;
        stage?: string;
        reason?: string;
    }[];
    scoring?: {
        text: string;
        work?: string;
        similarity?: number;
        followed?: boolean;
        stage?: string;
        reason?: string;
    }[];
    scoring_n?: number;
    held_preview?: {
        text: string;
        work?: string;
        similarity?: number;
        followed?: boolean;
        stage?: string;
    }[];
    retrieval?: {
        floor?: number | null;
        on_target?: number;
        claim_sim?: number | null;
        pole_min?: number;
        mean_sim?: number;
        best_sim?: number;
        held_n?: number;
        above_floor_n?: number;
        above_floor_share?: number | null;
        score_note?: string;
    };
    unfollowed_n?: number;
    citations?: unknown[];
    step?: string | number;
    decision_trail?: import("../constants").SearchDecision[];
    contrary_fan?: import("../constants").ContraryFanReceipt | null;
    /** Top corpus lines grounding the Ask sense (Contrary invent / desk). */
    anchor_lines?: import("../constants").CorpusAnchorLine[] | null;
    /** Active corpus-anchor index (0..2). */
    anchor_index?: number;
};

export type AskProgressFn = (event: AskProgressEvent) => void;

/** Same copy for stream-cut / idle failures — shown in the Ask status banner under Search. */
export const ASK_STREAM_CUT_MESSAGE =
    "Search stream cut before a result (connection dropped while the Ask was still running — often tab sleep, display sleep, or an idle timeout). Re-run the Ask.";

export const ASK_STREAM_ENDED_MESSAGE =
    "Ask stream ended without a result (upstream closed with no done frame). Re-run the Ask.";

/** Soft stall after no preview change (Ollama can legitimately take minutes). */
// export const ASK_STALL_MS = 90_000;
export const ASK_STALL_MS = 120_000;

export function askStallHint(lastPreview: string): string {
    const last = (lastPreview || "").trim();
    const tail = last ? ` Last step: “${last}”.` : "";
    return (
        `No new Search progress for a while.${tail} ` +
        "Ask can take several minutes with Ollama — Re-run if this looks stuck."
    );
}

/** Stream LangGraph progress, partial citations, then return the type=done snapshot. */
export const streamAsk = async (
    args: Record<string, unknown>,
    onProgress?: AskProgressFn,
    signal?: AbortSignal,
) => {
    const url = askStreamUrl();
    searchTrace("browser.ask", {
        relation: args.relation,
        ask: args.question,
    });
    // Reduce display-sleep kills during long Contrary invent/verify.
    let wakeLock: WakeLockSentinel | null = null;
    try {
        if (typeof navigator !== "undefined" && navigator.wakeLock?.request) {
            wakeLock = await navigator.wakeLock.request("screen");
        }
    } catch {
        wakeLock = null;
    }
    const releaseWake = async () => {
        try {
            await wakeLock?.release();
        } catch {
            /* already released */
        }
        wakeLock = null;
    };
    let response: Response;
    try {
        response = await fetch(url, {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
                Accept: "text/event-stream",
            },
            body: JSON.stringify(args),
            cache: "no-store",
            signal,
        });
    } catch (err) {
        await releaseWake();
        if (signal?.aborted || (err instanceof Error && err.name === "AbortError")) {
            throw err;
        }
        searchTrace("browser.cut", {
            error: err instanceof Error ? err.message : err,
        });
        throw err;
    }
    searchTrace("browser.upstream", { status: response.status });
    if (!response.ok) {
        await releaseWake();
        const raw = await response.text();
        searchTrace("browser.upstream", { status: response.status, body: raw });
        console.error("Ask stream failed:", response.status, raw.slice(0, 300));
        throw new Error(`Response status: ${response.status}`);
    }
    const ctype = response.headers.get("content-type") || "";
    if (!ctype.includes("text/event-stream")) {
        await releaseWake();
        return await response.json();
    }
    if (!response.body) {
        await releaseWake();
        throw new Error("Ask stream had no body");
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    let doneSnap: Record<string, unknown> | null = null;
    /** Last partial/preview with citations — recover Matches if `done` never arrives. */
    let lastPartialSnap: Record<string, unknown> | null = null;
    let lastStep = "";
    const recoverFromPartial = (): Record<string, unknown> | null => {
        if (!lastPartialSnap) return null;
        const cites = (lastPartialSnap as { citations?: unknown }).citations;
        if (!Array.isArray(cites) || !cites.length) return null;
        searchTrace("browser.recover", {
            n: cites.length,
            phase: (lastPartialSnap as { phase?: string }).phase,
        });
        return {
            ...lastPartialSnap,
            type: "done",
            phase:
                String((lastPartialSnap as { phase?: string }).phase || "") ||
                "guide",
            preview:
                String(
                    (lastPartialSnap as { preview?: string }).preview || ""
                ) || "Matches recovered after stream cut",
            citations: cites,
            approved_n:
                Number((lastPartialSnap as { approved_n?: number }).approved_n) ||
                cites.length,
        };
    };
    const takeFrame = (frame: string) => {
        // Proxy keepalive comments (`: keepalive …`) have no data: line —
        // still count as progress so the stall banner resets.
        if (!frame.includes("data:") && frame.trim().startsWith(":")) {
            onProgress?.({
                type: "preview",
                preview: "Search still running…",
                phase: "search",
            });
            return;
        }
        for (const line of frame.split("\n")) {
            if (!line.startsWith("data:")) continue;
            let payload: AskProgressEvent;
            try {
                payload = JSON.parse(line.slice(5).trim()) as AskProgressEvent;
            } catch (parseErr) {
                // Invalid JSON (e.g. bare NaN from Python) — skip frame; keep stream.
                searchTrace("browser.bad_frame", {
                    error:
                        parseErr instanceof Error
                            ? parseErr.message
                            : parseErr,
                    head: line.slice(0, 80),
                });
                continue;
            }
            const stepKey = `${payload?.type || ""}|${payload?.phase || ""}|${payload?.preview || ""}`;
            if (stepKey !== lastStep) {
                lastStep = stepKey;
                searchTrace("browser.step", {
                    type: payload?.type,
                    phase: payload?.phase,
                    preview: payload?.preview,
                });
            }
            if (payload?.type === "done") {
                doneSnap = payload as unknown as Record<string, unknown>;
                // Land final asides on the live desk before the spinner clears.
                if (onProgress && Array.isArray((payload as any).unfollowed)) {
                    onProgress({
                        ...(payload as AskProgressEvent),
                        type: "preview",
                        glances: (payload as any).unfollowed,
                        unfollowed_n: ((payload as any).unfollowed || []).length,
                    });
                }
                continue;
            }
            if (
                (payload?.type === "partial" || payload?.type === "preview") &&
                Array.isArray((payload as any).citations) &&
                (payload as any).citations.length
            ) {
                lastPartialSnap = payload as unknown as Record<string, unknown>;
            }
            if (payload?.type && onProgress) {
                onProgress(payload);
            }
        }
    };
    try {
        while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            buf += decoder.decode(value, { stream: true });
            let sep = buf.indexOf("\n\n");
            while (sep >= 0) {
                takeFrame(buf.slice(0, sep));
                buf = buf.slice(sep + 2);
                sep = buf.indexOf("\n\n");
            }
        }
    } catch (e) {
        await releaseWake();
        if (signal?.aborted) {
            const err = new Error("Ask aborted");
            err.name = "AbortError";
            throw err;
        }
        searchTrace("browser.cut", {
            error: e instanceof Error ? e.message : e,
        });
        if (doneSnap) return doneSnap;
        const recovered = recoverFromPartial();
        if (recovered) return recovered;
        // Keep the failure visible — do not soft-retry or invent a result.
        throw new Error(ASK_STREAM_CUT_MESSAGE);
    }
    await releaseWake();
    if (signal?.aborted) {
        const err = new Error("Ask aborted");
        err.name = "AbortError";
        throw err;
    }
    if (buf.trim()) takeFrame(buf);
    if (doneSnap) return doneSnap;
    const recovered = recoverFromPartial();
    if (recovered) return recovered;
    throw new Error(ASK_STREAM_ENDED_MESSAGE);
};

export type TrainProgressEvent = {
    type?: "step" | "done" | "error";
    step?: string;
    phase?: string;
    preview?: string;
    detail?: string;
    pct?: number;
    counts?: { lines?: number; links?: number; total?: number };
    sound_weights?: Record<string, number>;
    positive_sound_pairs?: number;
    round_id?: string;
    error?: string;
    [key: string]: unknown;
};

export type TrainProgressFn = (event: TrainProgressEvent) => void;

/** Stream Calibrate Sound ingest steps (save → annotate → pairs → calibrate → done). */
export const streamTrainIngest = async (
    file: File,
    onProgress?: TrainProgressFn,
    signal?: AbortSignal,
) => {
    const url = "/api/scriblerus/train/ingest";
    const body = new FormData();
    body.append("file", file);
    const response = await fetch(url, {
        method: "POST",
        headers: { Accept: "text/event-stream" },
        body,
        cache: "no-store",
        signal,
    });
    if (!response.ok) {
        const raw = await response.text();
        let detail = `Ingest failed (${response.status})`;
        try {
            const j = JSON.parse(raw);
            if (typeof j?.detail === "string") detail = j.detail;
        } catch {
            /* use default */
        }
        throw new Error(detail);
    }
    const ctype = response.headers.get("content-type") || "";
    if (!ctype.includes("text/event-stream")) {
        return (await response.json()) as Record<string, unknown>;
    }
    if (!response.body) throw new Error("Train stream had no body");
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    let doneSnap: Record<string, unknown> | null = null;
    const takeFrame = (frame: string) => {
        for (const line of frame.split("\n")) {
            if (!line.startsWith("data:")) continue;
            const payload = JSON.parse(line.slice(5).trim()) as TrainProgressEvent;
            if (payload?.type === "done") {
                doneSnap = payload as unknown as Record<string, unknown>;
                onProgress?.(payload);
                continue;
            }
            if (payload?.type === "error") {
                throw new Error(payload.error || payload.preview || "Training failed");
            }
            onProgress?.(payload);
        }
    };
    while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let sep = buf.indexOf("\n\n");
        while (sep >= 0) {
            takeFrame(buf.slice(0, sep));
            buf = buf.slice(sep + 2);
            sep = buf.indexOf("\n\n");
        }
    }
    if (buf.trim()) takeFrame(buf);
    if (!doneSnap) throw new Error("Train stream ended without a result");
    return doneSnap;
};