"use client";

import type { HopFrame } from "../constants";

/**
 * Breadcrumb + compact path diagram for Ask → Sound → Sense bridge.
 * Click a segment to restore that frame (parent Ask never wiped).
 */
export default function HopTrail({
    stack,
    index,
    onSelect,
}: {
    stack: HopFrame[];
    index: number;
    onSelect: (i: number) => void;
}) {
    if (stack.length < 1) return null;

    const clip = (s: string, n = 36) => {
        const t = (s || "").replace(/\s+/g, " ").trim();
        if (!t) return "—";
        return t.length > n ? `${t.slice(0, n - 1)}…` : t;
    };

    return (
        <div className="hop-trail" aria-label="Research hop path">
            <nav className="hop-trail-crumbs" aria-label="Backtrack hops">
                {stack.map((frame, i) => (
                    <span key={`${frame.kind}-${i}`} className="hop-trail-crumb-wrap">
                        {i > 0 ? <span className="hop-trail-sep" aria-hidden>›</span> : null}
                        <button
                            type="button"
                            className={
                                i === index
                                    ? "hop-trail-crumb is-active"
                                    : "hop-trail-crumb"
                            }
                            onClick={() => onSelect(i)}
                            title={frame.askText || frame.seedLine || frame.label}
                        >
                            <span className="hop-trail-kind">
                                {frame.kind === "ask"
                                    ? "Ask"
                                    : frame.kind === "sound"
                                      ? "Sound"
                                      : "Sense"}
                            </span>
                            <span className="hop-trail-label">
                                {frame.kind === "ask"
                                    ? clip(frame.askText || frame.label, 28)
                                    : frame.kind === "sound"
                                      ? clip(frame.seedLine || frame.label, 28)
                                      : `${frame.relation || "similar"} · ${clip(
                                            frame.seedLine || frame.label,
                                            22
                                        )}`}
                            </span>
                        </button>
                    </span>
                ))}
            </nav>

            {stack.length > 1 ? (
                <ol className="hop-path-diagram" aria-label="Hop sequence">
                    {stack.map((frame, i) => (
                        <li
                            key={`path-${frame.kind}-${i}`}
                            className={
                                i === index
                                    ? `hop-path-node hop-path-node--${frame.kind} is-active`
                                    : `hop-path-node hop-path-node--${frame.kind}`
                            }
                        >
                            <button type="button" onClick={() => onSelect(i)}>
                                <span className="hop-path-letter">
                                    {frame.kind === "ask"
                                        ? "M"
                                        : frame.kind === "sound"
                                          ? "A"
                                          : "B"}
                                </span>
                                <span className="hop-path-cap">{frame.label}</span>
                            </button>
                            {i < stack.length - 1 ? (
                                <span className="hop-path-arrow" aria-hidden>
                                    →
                                </span>
                            ) : null}
                        </li>
                    ))}
                </ol>
            ) : null}
        </div>
    );
}
