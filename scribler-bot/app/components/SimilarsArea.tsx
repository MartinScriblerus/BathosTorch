"use client";

import { useState, type ReactNode } from "react";
import { POST, SearchHit, SearchHitVariant, SimilarsProps } from "../constants";
import { workTitle } from "../literaryWorks";
import { fetchData } from "../utils/utils";
import { CircularProgress } from "@mui/material";

/** Prefer a complete sentence: stretch past a soft length to the next . ! ? ; */
function clipToSentenceEnd(text: string, softMax = 720, hardMax = 1100): string {
    const t = text.trim();
    if (!t || t.length <= softMax) return t;

    const window = t.slice(0, hardMax);
    const afterSoft = window.slice(softMax);
    const forward = afterSoft.match(/[.!?…;]["')\]]*/);
    if (forward && forward.index !== undefined) {
        return window.slice(0, softMax + forward.index + forward[0].length).trimEnd();
    }

    for (let i = window.length - 1; i > softMax / 2; i--) {
        if (".!?…;".includes(window[i])) {
            let end = i + 1;
            while (end < window.length && "\"')]".includes(window[end])) end++;
            return window.slice(0, end).trimEnd();
        }
    }
    return window.trimEnd();
}

function hitDisplayText(hit: SearchHit | SearchHitVariant): string {
    const raw =
        "full_text" in hit && typeof hit.full_text === "string" && hit.full_text
            ? hit.full_text
            : hit.text;
    return clipToSentenceEnd(raw);
}

function foldForMatch(s: string): string {
    return s
        .replace(/[\u2018\u2019\u02bc\u0060]/g, "'")
        .replace(/[\u201c\u201d]/g, '"')
        .replace(/[\u2013\u2014]/g, "-")
        .replace(/\s+/g, " ")
        .trim();
}

function locateFolded(display: string, needle: string): { start: number; end: number } | null {
    if (!needle) return null;

    const origIdx: number[] = [];
    let folded = "";
    for (let i = 0; i < display.length; i++) {
        const raw = display[i];
        let ch = raw;
        if ("\u2018\u2019\u02bc\u0060".includes(raw)) ch = "'";
        else if ("\u201c\u201d".includes(raw)) ch = '"';
        else if ("\u2013\u2014".includes(raw)) ch = "-";
        else if (/\s/.test(raw)) ch = " ";

        if (ch === " " && folded.endsWith(" ")) continue;
        folded += ch;
        origIdx.push(i);
    }
    while (folded.startsWith(" ")) {
        folded = folded.slice(1);
        origIdx.shift();
    }
    while (folded.endsWith(" ")) {
        folded = folded.slice(0, -1);
        origIdx.pop();
    }
    const n = foldForMatch(needle);
    if (!folded || !n) return null;

    if (n.length > folded.length && n.startsWith(folded)) {
        return { start: 0, end: display.length };
    }

    const at = folded.indexOf(n);
    if (at < 0) return null;
    const start = origIdx[at];
    const last = origIdx[Math.min(at + n.length, origIdx.length) - 1];
    if (start === undefined || last === undefined) return null;
    return { start, end: last + 1 };
}

function locateMatch(display: string, match: string): { start: number; end: number } | null {
    if (!match || !display) return null;

    const exact = display.indexOf(match);
    if (exact >= 0) return { start: exact, end: exact + match.length };

    const folded = locateFolded(display, match);
    if (folded) return folded;

    const firstLine = match.split("\n").map((l) => l.trim()).find(Boolean);
    if (firstLine && firstLine !== match) {
        const lineHit = locateMatch(display, firstLine);
        if (lineHit) return lineHit;
    }

    const words = foldForMatch(match).split(" ").filter((w) => w.length > 2);
    if (words.length >= 4) {
        const prefix = words.slice(0, 6).join(" ");
        const prefixHit = locateFolded(display, prefix);
        if (prefixHit) return prefixHit;
    }

    return null;
}

/** Sky mark only on the scored span — not the whole expanded card. */
function highlightHitText(hit: SearchHit | SearchHitVariant): ReactNode {
    const display = hitDisplayText(hit);
    const match = (hit.match_text || "").trim();

    if (!display) return null;
    if (match && match === display) {
        return (
            <mark className="bg-sky-500/75 rounded px-0.5 font-medium">{display}</mark>
        );
    }

    const loc = match ? locateMatch(display, match) : null;
    if (!loc) {
        return display;
    }

    const before = display.slice(0, loc.start);
    const matched = display.slice(loc.start, loc.end);
    const after = display.slice(loc.end);
    return (
        <>
            {before ? <span className="opacity-75">{before}</span> : null}
            <mark className="bg-sky-500/85 rounded px-0.5 font-medium">{matched}</mark>
            {after ? <span className="opacity-75">{after}</span> : null}
        </>
    );
}

function hitMeta(hit: SearchHit | SearchHitVariant) {
    const title =
        ("work_title" in hit && hit.work_title) ||
        workTitle(hit.source, "category" in hit ? hit.category : undefined);
    const pct =
        typeof hit.similarity === "number"
            ? ` · ${(hit.similarity * 100).toFixed(0)}%`
            : "";
    return (
        <>
            {title}
            {pct}
        </>
    );
}

function HitCard({
    hit,
    query,
    expanded,
    onToggleVariants,
    soundScope,
}: {
    hit: SearchHit;
    query?: string;
    expanded: boolean;
    onToggleVariants: () => void;
    soundScope?: SimilarsProps["soundScope"];
}) {
    const variants = hit.variants ?? [];
    const [context, setContext] = useState(
        ("context" in hit && hit.context) ? hit.context.trim() : ""
    );
    const [loadingContext, setLoadingContext] = useState(false);
    const [contextError, setContextError] = useState("");
    const [soundHits, setSoundHits] = useState<SearchHit[]>([]);
    const [soundOpen, setSoundOpen] = useState(false);
    const [loadingSound, setLoadingSound] = useState(false);
    const [soundError, setSoundError] = useState("");
    const echo = hit.role === "echo";
    const seedLine = (hit.match_text || hit.text || "").split("\n")[0].trim();

    const provideContext = async () => {
        if (loadingContext) return;
        setLoadingContext(true);
        setContextError("");
        try {
            const res = await fetchData("scriblerus/context", POST, {
                question: query || "",
                table: hit.table,
                id: hit.id,
                source: hit.source,
                category: hit.category,
                text: hit.text,
                match_text: hit.match_text,
                full_text: hit.full_text,
            });
            const note = (res?.context || "").trim();
            if (note) {
                setContext(note);
            } else {
                setContextError("Could not situate this line.");
            }
        } catch {
            setContextError("Could not situate this line.");
        } finally {
            setLoadingContext(false);
        }
    };

    const exploreSound = async () => {
        if (loadingSound || !seedLine) return;
        if (soundHits.length) {
            setSoundOpen((open) => !open);
            return;
        }
        setLoadingSound(true);
        setSoundError("");
        try {
            const res = await fetchData("scriblerus/search-by-sound", POST, {
                query: seedLine,
                limit: 8,
                relation: "similar",
                from_line: true,
                exclude_table: hit.table,
                exclude_id: hit.id,
                ...(soundScope?.sources ? { sources: soundScope.sources } : {}),
                ...(soundScope?.works ? { works: soundScope.works } : {}),
            });
            const rows = (res?.results || []) as SearchHit[];
            setSoundHits(rows);
            setSoundOpen(true);
            if (!rows.length) {
                setSoundError("No distinct Sound neighbors for this line.");
            }
        } catch {
            setSoundError("Sound search failed.");
        } finally {
            setLoadingSound(false);
        }
    };

    return (
                <div className={`rounded border px-3 py-2 ${echo ? "border-sky-500/70" : "border-zinc-700/50"}`}>
                    {context ? (
                        <p className="text-sm leading-relaxed mb-2 opacity-90 whitespace-pre-line">{context}</p>
                    ) : null}
                    {contextError ? (
                        <p className="text-xs text-red-400 mb-2">{contextError}</p>
                    ) : null}
                    <p className="text-sm leading-relaxed whitespace-pre-line break-words">
                        {highlightHitText(hit)}
                    </p>
                    <p className="text-xs mt-1 opacity-60">
                        {hitMeta(hit)}
                    </p>
                    <div className="mt-2 flex flex-wrap gap-2">
                        <button
                            type="button"
                            onClick={provideContext}
                            disabled={loadingContext}
                            className="text-xs px-2 py-1 rounded border border-teal-700/80 text-teal-300 hover:bg-teal-900/40 disabled:opacity-50"
                        >
                            {loadingContext ? "Reading…" : context ? "Refresh context" : "Provide context"}
                        </button>
                        {seedLine ? (
                            <button
                                type="button"
                                onClick={exploreSound}
                                disabled={loadingSound}
                                title={echo ? "This line stands apart — a strong Sound seed" : "Fold out lines that sound like this one"}
                                className={
                                    echo
                                        ? "text-xs px-2 py-1 rounded bg-sky-600 text-white hover:bg-sky-500 disabled:opacity-50"
                                        : "text-xs px-2 py-1 rounded border border-sky-700/80 text-sky-300 hover:bg-sky-900/40 disabled:opacity-50"
                                }
                            >
                                {loadingSound
                                    ? "Sound…"
                                    : soundHits.length
                                      ? (soundOpen ? "Hide sound" : `Show sound · ${soundHits.length}`)
                                      : echo
                                        ? "Explore sound · strong echo"
                                        : "Explore sound"}
                            </button>
                        ) : null}
                    </div>

            {soundError ? (
                <p className="text-xs text-red-400 mt-2">{soundError}</p>
            ) : null}
            {soundOpen && soundHits.length > 0 && (
                <div className="mt-2 space-y-2 rounded border border-sky-500/50 bg-sky-950/40 pl-3 pr-2 py-2 border-l-4 border-l-sky-400">
                    {soundHits.map((echoHit) => (
                        <div key={`sound-${echoHit.table ?? "t"}-${echoHit.id}`} className="py-1">
                            <p className="text-sm leading-relaxed whitespace-pre-line break-words text-sky-50">
                                {highlightHitText(echoHit)}
                            </p>
                            <p className="text-xs text-sky-400/80 mt-1">{hitMeta(echoHit)}</p>
                        </div>
                    ))}
                </div>
            )}

            {variants.length > 0 && (
                <div className="mt-2">
                    <button
                        type="button"
                        onClick={onToggleVariants}
                        className="text-xs text-teal-400/90 hover:text-teal-500"
                    >
                        {expanded ? "Hide" : "Show"} {variants.length} overlapping line
                        {variants.length === 1 ? "" : "s"}
                    </button>

                    {expanded && (
                        <div className="mt-2 space-y-2 border-l border-zinc-700/60 pl-3">
                            {variants.map((variant) => (
                                <div key={`${variant.table ?? "variant"}-${variant.id}`}>
                                    {variant.context ? (
                                        <p className="text-xs leading-relaxed opacity-70 mb-1 whitespace-pre-line">{variant.context}</p>
                                    ) : null}
                                    <p className="text-sm leading-relaxed whitespace-pre-line break-words opacity-90">
                                        {highlightHitText(variant)}
                                    </p>
                                    <p className="text-xs opacity-50 mt-1">{hitMeta(variant)}</p>
                                </div>
                            ))}
                        </div>
                    )}
                </div>
            )}
        </div>
    );
}

export default function SimilarsArea(props: SimilarsProps) {
    const { results, query, showSpinner, searchPreview, askResult, soundScope } = props;
    const [expandedKeys, setExpandedKeys] = useState<Set<string>>(new Set());

    if (showSpinner) {
        return (
            <div className="background-white flex flex-col justify-center items-center h-full w-full text-sm opacity-60 gap-3">
                <CircularProgress aria-label={searchPreview || "Searching…"} />
                <p className="text-sm tracking-wide" aria-live="polite">
                    {searchPreview || "Parsing intent"}
                </p>
            </div>
        );
    }

    const showDirect = Boolean(askResult?.answer);
    if (!results.length && !showDirect && !askResult?.error) {
        return (
            <div className="background-white flex flex-col justify-center items-center h-full w-full text-sm opacity-60">
                {query ? "No matching lines." : "Ask the corpus from the right-hand pipe."}
            </div>
        );
    }

    const groupedCount = results.reduce((count, hit) => count + (hit.variants?.length ?? 0), 0);
    const totalLines = results.length + groupedCount;

    const toggleVariants = (key: string) => {
        setExpandedKeys((prev) => {
            const next = new Set(prev);
            if (next.has(key)) {
                next.delete(key);
            } else {
                next.add(key);
            }
            return next;
        });
    };

    return (
        <div className="flex flex-col h-full w-full overflow-hidden">
            <div className="text-xs opacity-70 px-3 py-2 shrink-0">
                {askResult?.error
                    ? "Ask failed"
                    : (
                    <>
                        {results.length} unique match{results.length === 1 ? "" : "es"}
                        {groupedCount > 0 ? ` (${totalLines} lines, ${groupedCount} grouped)` : ""}
                        {query ? ` for “${query}”` : ""}
                    </>
                    )}
            </div>
            <div className="flex-1 overflow-y-auto px-3 pb-3 space-y-3">
                {askResult?.error ? (
                    <p className="text-sm text-red-400">{askResult.error}</p>
                ) : null}
                {showDirect ? (
                    <div className="rounded border border-teal-800/60 px-3 py-2">
                        <p className="text-sm leading-relaxed whitespace-pre-wrap">{askResult?.answer}</p>
                    </div>
                ) : null}
                {results.map((hit) => {
                    const key = `${hit.table ?? "hit"}-${hit.id}`;
                    return (
                        <HitCard
                            key={key}
                            hit={hit}
                            query={query}
                            expanded={expandedKeys.has(key)}
                            onToggleVariants={() => toggleVariants(key)}
                            soundScope={soundScope}
                        />
                    );
                })}
            </div>
        </div>
    );
}
