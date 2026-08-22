"use client";

import { useState, type ReactNode } from "react";
import { SearchHit, SearchHitVariant, SimilarsProps } from "../constants";
import { collectionTitle } from "../literaryWorks";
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

function locateMatch(display: string, match: string): { start: number; end: number } | null {
    if (!match) return null;
    const exact = display.indexOf(match);
    if (exact >= 0) return { start: exact, end: exact + match.length };

    const firstLine = match.split("\n").map((l) => l.trim()).find(Boolean);
    if (firstLine) {
        const lineIdx = display.indexOf(firstLine);
        if (lineIdx >= 0) return { start: lineIdx, end: lineIdx + firstLine.length };
    }
    return null;
}

/** Sky mark only on the scored line — no scattered query-word teal. */
function highlightHitText(hit: SearchHit | SearchHitVariant): ReactNode {
    const display = hitDisplayText(hit);
    const match = ("match_text" in hit ? hit.match_text : undefined)?.trim();
    if (!match || match === display) {
        return (
            <mark className="bg-sky-500/75 rounded px-0.5 font-medium">{display}</mark>
        );
    }

    const loc = locateMatch(display, match);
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
    return (
        <>
            {collectionTitle(hit.source ?? "")}
            {hit.category ? ` · ${hit.category}` : ""}
            {` · ${(hit.similarity * 100).toFixed(0)}%`}
        </>
    );
}

function HitCard({
    hit,
    expanded,
    onToggleVariants,
}: {
    hit: SearchHit;
    expanded: boolean;
    onToggleVariants: () => void;
}) {
    const variants = hit.variants ?? [];

    return (
        <div className="rounded border border-zinc-700/50 px-3 py-2">
            <p className="text-sm leading-relaxed whitespace-pre-line break-words">
                {highlightHitText(hit)}
            </p>
            <p className="text-xs opacity-60 mt-1">{hitMeta(hit)}</p>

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
    const { results, query, showSpinner } = props;
    const [expandedKeys, setExpandedKeys] = useState<Set<string>>(new Set());

    console.log("SHOW SPINNER ", showSpinner);

    if (!results.length || showSpinner) {
        return (
            <div className="background-white flex flex-col justify-center items-center h-full w-full text-sm opacity-60">
                {showSpinner ? <CircularProgress aria-label="Loading…" /> :
                    query ? "No matching lines." : "Search by sense or sound to see matches here."
                }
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
                {results.length} unique match{results.length === 1 ? "" : "es"}
                {groupedCount > 0 ? ` (${totalLines} lines, ${groupedCount} grouped)` : ""}
                {query ? ` for “${query}”` : ""}
            </div>
            <div className="flex-1 overflow-y-auto px-3 pb-3 space-y-2">
                {results.map((hit) => {
                    const key = `${hit.table ?? "hit"}-${hit.id}`;
                    return (
                        <HitCard
                            key={key}
                            hit={hit}
                            expanded={expandedKeys.has(key)}
                            onToggleVariants={() => toggleVariants(key)}
                        />
                    );
                })}
            </div>
        </div>
    );
}
