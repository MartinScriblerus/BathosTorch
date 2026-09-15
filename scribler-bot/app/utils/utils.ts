import { API_BASE_URL } from "../constants"
import { SOURCE_COLLECTIONS } from "../literaryWorks"

export type SearchScope = {
    sources?: string[];
    works?: string[];
};

export const estimateSyllables = (text: string): number => {
    const words = text.toLowerCase().match(/\b[a-z']+\b/g);
    if (!words) return 0;
    return words.reduce((sum, word) => {
        const groups = word.replace(/[^a-z]/g, "").match(/[aeiouy]+/g);
        return sum + Math.max(1, groups?.length ?? 1);
    }, 0);
}

export const buildSearchScope = (
    collections?: Map<string, boolean>,
    works?: Map<string, boolean>,
): SearchScope => {
    const sources: string[] = [];
    const workIds: string[] = [];

    for (const collection of SOURCE_COLLECTIONS) {
        const lumpChecked = collections?.get(collection.id) ?? false;
        if (lumpChecked) {
            sources.push(collection.id);
            continue;
        }
        if (!collection.works?.length) continue;
        for (const work of collection.works) {
            if (works?.get(work.id)) {
                workIds.push(work.id);
            }
        }
    }

    return {
        ...(sources.length ? { sources } : {}),
        ...(workIds.length ? { works: workIds } : {}),
    };
}

export const fetchData = async(endpoint: string, method: string, args?: any) => {
    const origin = typeof window !== "undefined" ? window.location.origin : "http://127.0.0.1:3000";
    const url = new URL(API_BASE_URL + endpoint, origin);
    
    // 1. Prepare options object
    const options: RequestInit = {
        method: method,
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

    console.log("what is URL? ", url);

    try {
        const response = await fetch(url.toString(), options);
        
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
        console.error(`[ERROR:] ${e.message}`);
        throw e; // Re-throw so the calling component knows it failed
    }
}

/** Same-origin App Router proxy — Next rewrites buffer SSE. */
export const askStreamUrl = (): string => "/api/scriblerus/ask";

export type AskPreviewFn = (preview: string, phase?: string) => void;

/** Stream LangGraph preview phrases, then return the type=done snapshot. */
export const streamAsk = async (args: Record<string, unknown>, onPreview?: AskPreviewFn) => {
    const url = askStreamUrl();
    const response = await fetch(url, {
        method: "POST",
        headers: {
            "Content-Type": "application/json",
            Accept: "text/event-stream",
        },
        body: JSON.stringify(args),
        cache: "no-store",
    });
    if (!response.ok) {
        const raw = await response.text();
        console.error("Ask stream failed:", response.status, raw.slice(0, 300));
        throw new Error(`Response status: ${response.status}`);
    }
    const ctype = response.headers.get("content-type") || "";
    if (!ctype.includes("text/event-stream")) {
        return await response.json();
    }
    if (!response.body) {
        throw new Error("Ask stream had no body");
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    let doneSnap: Record<string, unknown> | null = null;
    const takeFrame = (frame: string) => {
        for (const line of frame.split("\n")) {
            if (!line.startsWith("data:")) continue;
            const payload = JSON.parse(line.slice(5).trim());
            if (payload?.type === "preview" && payload.preview && onPreview) {
                onPreview(String(payload.preview), payload.phase ? String(payload.phase) : undefined);
            }
            if (payload?.type === "done") {
                doneSnap = payload;
            }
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
    if (!doneSnap) {
        throw new Error("Ask stream ended without a result");
    }
    return doneSnap;
};