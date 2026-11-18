"use client";

import { useEffect, useState } from "react";

const LAST_LATENCY_KEY = "scribler:search_latency:last";

export type LatencyMark = {
    name: string;
    dt_ms: number;
    total_ms: number;
    [key: string]: string | number | boolean | null | undefined;
};

export type SearchLatencySnapshot = {
    at?: string;
    ask?: string;
    relation?: string;
    total_ms?: number;
    marks?: LatencyMark[];
};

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

export function saveLastSearchLatency(snap: SearchLatencySnapshot) {
    if (typeof window === "undefined") return;
    try {
        localStorage.setItem(
            LAST_LATENCY_KEY,
            JSON.stringify({
                ...snap,
                at: snap.at || new Date().toISOString(),
            })
        );
    } catch {
        /* ignore quota */
    }
}

function fmtSec(ms: unknown): string {
    if (typeof ms !== "number" || Number.isNaN(ms)) return "—";
    return `${(ms / 1000).toFixed(2)}s`;
}

function pasteBlock(snap: SearchLatencySnapshot): string {
    const ask = snap.ask || "?";
    const rel = snap.relation || "similar";
    const total = fmtSec(snap.total_ms);
    const lines = [
        `=== Search latency · “${ask}” · ${rel} · total ${total} ===`,
    ];
    const marks = snap.marks || [];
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
    lines.push("=== end latency ===");
    return lines.join("\n");
}

/**
 * Figures → Search latency — last Ask wall-clock marks (also printed in the API terminal).
 */
export default function SearchLatencyFigure({
    live,
}: {
    live?: SearchLatencySnapshot | null;
}) {
    const [snap, setSnap] = useState<SearchLatencySnapshot | null>(null);
    const [copied, setCopied] = useState(false);

    useEffect(() => {
        if (live && (live.marks?.length || live.total_ms)) {
            setSnap(live);
            return;
        }
        setSnap(loadLastSearchLatency());
    }, [live, live?.ask, live?.total_ms, live?.marks?.length]);

    if (!snap || !(snap.marks?.length || snap.total_ms)) {
        return (
            <div className="search-latency-figure">
                <p className="lab-panel-body">
                    Run a Research Ask. Marks land at search, next-query, concept,
                    period-fork invent, reassess, and brief — same numbers print in
                    the API terminal as a paste block.
                </p>
            </div>
        );
    }

    const marks = snap.marks || [];
    // Share of wall-clock total — not of the largest step (that made one
    // corpus blob look like 100% and every other mark empty).
    const totalMs = Math.max(
        1,
        Number(snap.total_ms) || 0,
        ...marks.map((m) => Number(m.total_ms) || 0),
    );

    return (
        <div className="search-latency-figure">
            <p className="lab-panel-body" style={{ marginBottom: "0.75rem" }}>
                {snap.ask ? (
                    <>
                        Last Ask · “{snap.ask}”
                        {snap.relation ? ` · ${snap.relation}` : ""}
                        {" · "}
                        <strong>{fmtSec(snap.total_ms)}</strong> total
                    </>
                ) : (
                    <>Total {fmtSec(snap.total_ms)}</>
                )}
                {snap.at ? (
                    <span style={{ opacity: 0.65 }}>
                        {" "}
                        · {new Date(snap.at).toLocaleString()}
                    </span>
                ) : null}
            </p>
            <p className="lab-panel-body" style={{ marginBottom: "0.65rem", opacity: 0.75 }}>
                Share is each mark’s +time as a fraction of total wall time.
                Zero-width bars are real (sub-second steps after a long corpus pass).
            </p>

            <div className="sound-sense-table-wrap">
                <table className="sound-sense-table">
                    <thead>
                        <tr>
                            <th>Mark</th>
                            <th>+time</th>
                            <th>Cumulative</th>
                            <th>Share of total</th>
                        </tr>
                    </thead>
                    <tbody>
                        {marks.map((m, i) => {
                            const dt = Number(m.dt_ms) || 0;
                            const share = Math.min(100, Math.round((dt / totalMs) * 1000) / 10);
                            return (
                                <tr key={`${m.name}-${i}`}>
                                    <td>
                                        <code>{m.name}</code>
                                    </td>
                                    <td>{fmtSec(dt)}</td>
                                    <td>{fmtSec(m.total_ms)}</td>
                                    <td>
                                        <div className="search-latency-bar-track">
                                            <div
                                                className="search-latency-bar"
                                                style={{ width: `${share}%` }}
                                                title={`${share}% of total`}
                                            />
                                        </div>
                                        <span style={{ opacity: 0.55, fontSize: "0.75em" }}>
                                            {share}%
                                        </span>
                                    </td>
                                </tr>
                            );
                        })}
                    </tbody>
                </table>
            </div>

            <div className="search-latency-actions">
                <button
                    type="button"
                    className="research-figures-close"
                    onClick={async () => {
                        try {
                            await navigator.clipboard.writeText(pasteBlock(snap));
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

            <pre className="search-latency-paste">{pasteBlock(snap)}</pre>
        </div>
    );
}
