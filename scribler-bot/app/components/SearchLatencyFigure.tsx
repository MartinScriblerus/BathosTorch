"use client";

import { useMemo, useState } from "react";

const LAST_LATENCY_KEY = "scribler:search_latency:last";
const HISTORY_KEY = "scribler:search_latency:history";
const HISTORY_MAX = 12;

export type LatencyMark = {
    name: string;
    dt_ms: number;
    total_ms: number;
    [key: string]: string | number | boolean | null | undefined;
};

export type LatencyRetrieve = {
    term: string;
    kind: string;
    dt_ms: number;
    n?: number;
    pool?: number;
    loop?: number;
};

export type SearchLatencySnapshot = {
    at?: string;
    ask?: string;
    relation?: string;
    total_ms?: number;
    /** Held Matches for this Ask — not the over-fetch pool. */
    hits?: number;
    marks?: LatencyMark[];
    retrieves?: LatencyRetrieve[];
};

function kindLabel(kind: string): string {
    switch (kind) {
        case "ask":
            return "Ask";
        case "widen":
            return "Widen";
        case "motif":
            return "Motif";
        case "dnb_alias":
            return "DNB";
        case "period_fork":
            return "Period";
        case "contrary":
            return "Contrary";
        default:
            return kind || "Retrieve";
    }
}

function kindClass(kind: string): string {
    switch (kind) {
        case "ask":
            return "is-ask";
        case "widen":
            return "is-widen";
        case "motif":
            return "is-motif";
        case "dnb_alias":
            return "is-dnb";
        case "period_fork":
            return "is-period";
        case "contrary":
            return "is-contrary";
        default:
            return "is-other";
    }
}

export function loadLastSearchLatency(): SearchLatencySnapshot | null {
    if (typeof window === "undefined") return null;
    try {
        const raw = localStorage.getItem(LAST_LATENCY_KEY);
        if (!raw) return null;
        return JSON.parse(raw) as SearchLatencySnapshot;
    } catch {
        return null;
    }
}

export function loadLatencyHistory(): SearchLatencySnapshot[] {
    if (typeof window === "undefined") return [];
    try {
        const raw = localStorage.getItem(HISTORY_KEY);
        if (!raw) return [];
        const parsed = JSON.parse(raw);
        return Array.isArray(parsed) ? (parsed as SearchLatencySnapshot[]) : [];
    } catch {
        return [];
    }
}

function snapKey(snap: SearchLatencySnapshot): string {
    return `${snap.ask || ""}|${snap.relation || ""}|${snap.at || ""}|${snap.total_ms || 0}`;
}

/** One bar per Ask×relation — live + saved must not twin (ignore at/ms drift). */
function snapAskIdentity(snap: SearchLatencySnapshot): string {
    return `${(snap.ask || "").trim().toLowerCase()}|${
        (snap.relation || "similar").trim().toLowerCase()
    }`;
}

/** Collapse stored twins from older keys that included at/total_ms. */
function dedupeLatencyHistory(
    snaps: SearchLatencySnapshot[]
): SearchLatencySnapshot[] {
    const seen = new Set<string>();
    const out: SearchLatencySnapshot[] = [];
    for (const h of snaps) {
        const id = snapAskIdentity(h);
        if (seen.has(id)) continue;
        seen.add(id);
        out.push(h);
    }
    return out;
}

function pushLatencyHistory(snap: SearchLatencySnapshot) {
    if (typeof window === "undefined") return;
    try {
        const at = snap.at || new Date().toISOString();
        const entry: SearchLatencySnapshot = { ...snap, at };
        const id = snapAskIdentity(entry);
        const prev = dedupeLatencyHistory(loadLatencyHistory()).filter(
            (h) => snapAskIdentity(h) !== id
        );
        const next = [entry, ...prev].slice(0, HISTORY_MAX);
        localStorage.setItem(HISTORY_KEY, JSON.stringify(next));
    } catch {
        /* ignore quota */
    }
}

export function saveLastSearchLatency(snap: SearchLatencySnapshot) {
    if (typeof window === "undefined") return;
    try {
        const stamped = {
            ...snap,
            at: snap.at || new Date().toISOString(),
        };
        localStorage.setItem(LAST_LATENCY_KEY, JSON.stringify(stamped));
        pushLatencyHistory(stamped);
    } catch {
        /* ignore quota */
    }
}

function fmtSec(ms: unknown): string {
    if (typeof ms !== "number" || Number.isNaN(ms)) return "—";
    return `${(ms / 1000).toFixed(2)}s`;
}

/** Map a mark name → retrieve kind (backend stamps search.done, not retrieve.done). */
function kindFromMarkName(name: string): string | null {
    switch (name) {
        case "search.done":
        case "search.corpus.done":
            return "ask";
        case "period_fork.retrieve.done":
            return "period_fork";
        case "contrary.probe.done":
            return "contrary";
        case "motif.synonym.done":
        case "motif_synonym.done":
            return "motif";
        case "dnb.alias.done":
        case "dnb_alias.done":
            return "dnb_alias";
        case "retrieve.done":
            return "retrieve";
        default:
            return null;
    }
}

/** Per-term retrieves for one Ask — no synthetic “rest of Ask” pad. */
function retrievesOf(snap: SearchLatencySnapshot): LatencyRetrieve[] {
    if (Array.isArray(snap.retrieves) && snap.retrieves.length) {
        return snap.retrieves
            .map((r) => ({
                term: String(r.term || ""),
                kind: String(r.kind || "retrieve"),
                dt_ms: Number(r.dt_ms) || 0,
                n: Number(r.n) || 0,
                pool:
                    r.pool != null && r.pool !== undefined
                        ? Number(r.pool) || 0
                        : undefined,
                loop: Number(r.loop) || 0,
            }))
            .filter((r) => r.term);
    }
    const marks = snap.marks || [];
    const hasCorpusAsk = marks.some(
        (m) =>
            m.name === "search.corpus.done" &&
            String(m.q || "").trim()
    );
    const out: LatencyRetrieve[] = [];
    for (const m of marks) {
        const name = String(m.name || "");
        if (name === "search.done" && hasCorpusAsk) continue;
        const fromName = kindFromMarkName(name);
        if (!fromName) continue;
        const kind =
            fromName === "retrieve"
                ? String(m.kind || "retrieve")
                : fromName;
        const term = String(m.q || m.fork || m.concept || m.term || "");
        if (!term) continue;
        out.push({
            term,
            kind,
            dt_ms: Number(m.dt_ms) || 0,
            n: Number(m.n) || 0,
            pool:
                m.pool != null && m.pool !== undefined
                    ? Number(m.pool) || 0
                    : undefined,
            loop: Number(m.loop) || 0,
        });
    }
    return out;
}

function pasteBlock(snap: SearchLatencySnapshot): string {
    const ask = snap.ask || "?";
    const rel = snap.relation || "similar";
    const total = fmtSec(snap.total_ms);
    const hits =
        typeof snap.hits === "number" ? ` · held ${snap.hits}` : "";
    const lines = [
        `=== Search latency · “${ask}” · ${rel} · total ${total}${hits} ===`,
    ];
    const retrieves = retrievesOf(snap);
    if (retrieves.length) {
        lines.push("  — retrieves by term —");
        const tw = Math.max(8, ...retrieves.map((r) => r.term.length));
        for (const r of retrieves) {
            lines.push(
                `  ${r.term.padEnd(tw)}  ${kindLabel(r.kind).padEnd(10)}  +${fmtSec(r.dt_ms).padStart(7)}  n=${r.n ?? 0}`
            );
        }
    }
    const marks = snap.marks || [];
    if (marks.length) {
        lines.push("  — all marks —");
        const width = Math.max(8, ...marks.map((m) => (m.name || "").length));
        for (const m of marks) {
            const extra = Object.entries(m)
                .filter(([k]) => !["name", "dt_ms", "total_ms"].includes(k))
                .map(([k, v]) => `${k}=${v}`)
                .join(", ");
            lines.push(
                `  ${(m.name || "").padEnd(width)}  +${fmtSec(m.dt_ms).padStart(7)}  cumulative ${fmtSec(m.total_ms).padStart(7)}${extra ? `  (${extra})` : ""}`
            );
        }
    }
    lines.push("=== end latency ===");
    return lines.join("\n");
}

/**
 * Figures → Search latency — compare Ask totals side-by-side, drill into terms.
 */
export default function SearchLatencyFigure({
    live,
}: {
    live?: SearchLatencySnapshot | null;
}) {
    const [focusKey, setFocusKey] = useState<string | null>(null);
    const [termIdx, setTermIdx] = useState<number | null>(null);
    const [showMarks, setShowMarks] = useState(false);
    const [copied, setCopied] = useState(false);
    const [liveSigPrev, setLiveSigPrev] = useState("");

    const history = useMemo(() => {
        let next = dedupeLatencyHistory(loadLatencyHistory());
        if (live && (live.marks?.length || live.retrieves?.length || live.total_ms)) {
            const stamped = {
                ...live,
                at: live.at || new Date().toISOString(),
            };
            const id = snapAskIdentity(stamped);
            next = dedupeLatencyHistory([
                stamped,
                ...next.filter((h) => snapAskIdentity(h) !== id),
            ]).slice(0, HISTORY_MAX);
        } else if (!next.length) {
            const last = loadLastSearchLatency();
            if (last) next = [last];
        }
        return next;
    }, [live]);

    const liveSig = `${live?.ask || ""}|${live?.total_ms ?? ""}|${live?.marks?.length ?? 0}|${live?.retrieves?.length ?? 0}`;
    if (liveSig !== liveSigPrev) {
        setLiveSigPrev(liveSig);
        if (live && (live.marks?.length || live.retrieves?.length || live.total_ms)) {
            const stamped = {
                ...live,
                at: live.at || new Date().toISOString(),
            };
            setFocusKey(snapKey(stamped));
        } else if (!focusKey && history.length) {
            setFocusKey(snapKey(history[0]));
        }
        setTermIdx(null);
        setShowMarks(false);
    }

    const focus = useMemo(() => {
        if (!history.length) return null;
        if (focusKey) {
            const hit = history.find((h) => snapKey(h) === focusKey);
            if (hit) return hit;
        }
        return history[0];
    }, [history, focusKey]);

    const asksScale = Math.max(
        1,
        ...history.map((h) => Number(h.total_ms) || 0)
    );
    const retrieves = useMemo(
        () => (focus ? retrievesOf(focus) : []),
        [focus]
    );
    const termScale = Math.max(1, ...retrieves.map((r) => r.dt_ms), 1);
    const selectedTerm = termIdx != null ? retrieves[termIdx] : null;
    const askTerm = (focus?.ask || "").trim().toLowerCase();

    if (!history.length || !focus) {
        return (
            <div className="search-latency-figure">
                <p className="lab-panel-body">
                    Run Research Asks. Each Ask becomes a bar so you can compare
                    latency across queries; click one to see its per-term retrieves.
                </p>
            </div>
        );
    }

    return (
        <div className="search-latency-figure">
            <div className="search-latency-history-label">Latency across Asks</div>
            <p className="lab-panel-body search-latency-hint">
                Each bar is one Ask’s total wall time. Click an Ask to open its
                term retrieves underneath.
            </p>

            <div className="search-latency-bars" role="list">
                {history.map((h, i) => {
                    const ms = Number(h.total_ms) || 0;
                    const pct = Math.max(
                        ms > 0 ? 2 : 0,
                        Math.min(100, Math.round((ms / asksScale) * 1000) / 10)
                    );
                    const key = snapKey(h);
                    const active = focusKey ? key === focusKey : i === 0;
                    const held =
                        typeof h.hits === "number" ? h.hits : null;
                    return (
                        <button
                            key={`${key}-${i}`}
                            type="button"
                            className={`search-latency-row is-ask-compare${
                                active ? " is-active is-ask-term" : ""
                            }`}
                            onClick={() => {
                                setFocusKey(key);
                                setTermIdx(null);
                                setShowMarks(false);
                            }}
                            aria-pressed={active}
                            title={`“${h.ask || "?"}” · ${fmtSec(ms)}${
                                held != null ? ` · held ${held}` : ""
                            }${h.relation ? ` · ${h.relation}` : ""}`}
                        >
                            <span className="search-latency-row-meta">
                                <span className="search-latency-term">
                                    {h.ask || "?"}
                                    {active ? (
                                        <span className="search-latency-ask-tag">
                                            focus
                                        </span>
                                    ) : null}
                                </span>
                                <span className="search-latency-kind">
                                    {h.relation || "similar"}
                                </span>
                                <span className="search-latency-dt">
                                    {fmtSec(ms)}
                                </span>
                                <span className="search-latency-n">
                                    {held != null
                                        ? `${held} held`
                                        : "— held"}
                                </span>
                            </span>
                            <span className="search-latency-bar-track">
                                <span
                                    className="search-latency-bar is-ask"
                                    style={{ width: `${pct}%` }}
                                />
                            </span>
                        </button>
                    );
                })}
            </div>

            <div className="search-latency-drill">
                <div className="search-latency-drill-head">
                    <strong>{focus.ask || "?"}</strong>
                    <span>
                        {focus.relation || "similar"} · {fmtSec(focus.total_ms)}
                        {typeof focus.hits === "number"
                            ? ` · ${focus.hits} held`
                            : ""}
                        {focus.at
                            ? ` · ${new Date(focus.at).toLocaleString()}`
                            : ""}
                    </span>
                </div>

                {retrieves.length ? (
                    <div className="search-latency-bars search-latency-term-bars" role="list">
                        {retrieves.map((r, i) => {
                            const pct = Math.max(
                                r.dt_ms > 0 ? 2 : 0,
                                Math.min(
                                    100,
                                    Math.round((r.dt_ms / termScale) * 1000) / 10
                                )
                            );
                            const isAskTerm =
                                r.kind === "ask" ||
                                (askTerm &&
                                    r.term.trim().toLowerCase() === askTerm);
                            const active = termIdx === i;
                            const nLabel = `locks ${r.n ?? 0}`;
                            return (
                                <button
                                    key={`${r.kind}-${r.term}-${i}`}
                                    type="button"
                                    className={`search-latency-row ${kindClass(r.kind)}${
                                        isAskTerm ? " is-ask-term" : ""
                                    }${active ? " is-active" : ""}`}
                                    onClick={() =>
                                        setTermIdx((cur) =>
                                            cur === i ? null : i
                                        )
                                    }
                                    aria-pressed={active}
                                    title={`${r.term} · ${kindLabel(r.kind)} · ${fmtSec(r.dt_ms)} · ${nLabel}`}
                                >
                                    <span className="search-latency-row-meta">
                                        <span className="search-latency-term">
                                            {r.term}
                                            {isAskTerm ? (
                                                <span className="search-latency-ask-tag">
                                                    ask
                                                </span>
                                            ) : null}
                                        </span>
                                        <span className="search-latency-kind">
                                            {kindLabel(r.kind)}
                                        </span>
                                        <span className="search-latency-dt">
                                            {fmtSec(r.dt_ms)}
                                        </span>
                                        <span className="search-latency-n">
                                            {nLabel}
                                        </span>
                                    </span>
                                    <span className="search-latency-bar-track">
                                        <span
                                            className={`search-latency-bar ${kindClass(r.kind)}`}
                                            style={{ width: `${pct}%` }}
                                        />
                                    </span>
                                </button>
                            );
                        })}
                    </div>
                ) : (
                    <p className="lab-panel-body search-latency-hint">
                        No per-term retrieves recorded for this Ask.
                    </p>
                )}

                {selectedTerm ? (
                    <p className="lab-panel-body" style={{ marginTop: "0.45rem" }}>
                        <strong>{selectedTerm.term}</strong>
                        {" · "}
                        {kindLabel(selectedTerm.kind)}
                        {" · "}
                        {fmtSec(selectedTerm.dt_ms)}
                        {selectedTerm.n != null
                            ? ` · ${selectedTerm.n} Motif lock${selectedTerm.n === 1 ? "" : "s"}`
                            : ""}
                    </p>
                ) : null}
            </div>

            <div className="search-latency-actions">
                <button
                    type="button"
                    className="research-figures-close"
                    onClick={() => setShowMarks((v) => !v)}
                >
                    {showMarks ? "Hide marks" : "Show all marks"}
                </button>
                <button
                    type="button"
                    className="research-figures-close"
                    onClick={async () => {
                        try {
                            await navigator.clipboard.writeText(pasteBlock(focus));
                            setCopied(true);
                            window.setTimeout(() => setCopied(false), 1600);
                        } catch {
                            setCopied(false);
                        }
                    }}
                >
                    {copied ? "Copied" : "Copy paste block"}
                </button>
            </div>

            {showMarks ? (
                <pre className="search-latency-paste">{pasteBlock(focus)}</pre>
            ) : null}
        </div>
    );
}
