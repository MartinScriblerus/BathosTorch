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