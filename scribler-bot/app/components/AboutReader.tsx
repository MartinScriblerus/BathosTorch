"use client";

import { useEffect, useState, type ReactNode } from "react";

const PAPER_CTA =
    "Read Working Paper: Pope, Swift, and the Early History of AI (Dec 21, 2026) →";

const BENCHMARK_HEADING = "Empirical Evaluation & Ablation Findings";

function ReaderShell({
    labelledBy,
    onClose,
    children,
    wide = false,
}: {
    labelledBy: string;
    onClose: () => void;
    children: ReactNode;
    wide?: boolean;
}) {
    useEffect(() => {
        const onKey = (e: KeyboardEvent) => {
            if (e.key === "Escape") onClose();
        };
        window.addEventListener("keydown", onKey);
        return () => window.removeEventListener("keydown", onKey);
    }, [onClose]);

    return (
        <div className="research-reader-layer" role="presentation">
            <button
                type="button"
                className="research-figures-veil"
                aria-label="Dismiss"
                onClick={onClose}
            />
            <div
                className={
                    wide
                        ? "research-reader-popup research-reader-popup--essay"
                        : "research-reader-popup"
                }
                role="dialog"
                aria-modal="true"
                aria-labelledby={labelledBy}
            >
                {children}
            </div>
        </div>
    );
}

export function AboutDialog({
    open,
    onClose,
    onOpenEssay,
}: {
    open: boolean;
    onClose: () => void;
    onOpenEssay: () => void;
}) {
    if (!open) return null;
    return (
        <ReaderShell labelledBy="research-about-title" onClose={onClose}>
            <header className="research-figures-popup-head">
                <div>
                    <p className="lab-kicker" style={{ marginBottom: "0.2rem" }}>
                        About
                    </p>
                    <h2 id="research-about-title" className="research-figures-title">
                        Echo to the Sense
                    </h2>
                </div>
                <button
                    type="button"
                    className="research-figures-close"
                    onClick={onClose}
                    aria-label="Close about"
                >
                    Close
                </button>
            </header>
            <div className="research-about-body">
                <p>
                    Echo to the Sense is a local research desk for the Scriblerus Club
                    corpus of about 44,000 passages. Similar and Contrary search use a
                    decoupled <code>thenlper/gte-small</code> Sense index, with a
                    cross-encoder reranker on the Contrary list. Sound stays a separate
                    CMUdict prosodic channel. Deterministic LangGraph guardrails keep the
                    live Ask path on the same retrieve, reassess, and brief steps, and an
                    offline ablation testbed records the frozen Contrary and prosody checks.
                </p>
                <p>
                    The desk is built for literary reading: Sense asks what a passage is
                    about, Contrary asks what opposes it, and Sound asks how a verse line
                    goes. The working paper below sets that retrieval work beside Pope,
                    Swift, and the early history of artificial intelligence.
                </p>
                <button
                    type="button"
                    className="research-about-paper"
                    onClick={onOpenEssay}
                >
                    {PAPER_CTA}
                </button>
            </div>
        </ReaderShell>
    );
}

function inline(text: string): ReactNode {
    return text;
}

function EssayBody({
    markdown,
    onOpenFigures,
}: {
    markdown: string;
    onOpenFigures: () => void;
}) {
    const lines = markdown.replace(/\r\n/g, "\n").split("\n");
    const nodes: ReactNode[] = [];
    let i = 0;
    let key = 0;
    let headerLines = 0;
    const nextKey = () => `essay-${key++}`;

    const isVerse = (line: string) => /^\s+\S/.test(line) || line.startsWith("\t");

    while (i < lines.length) {
        const line = lines[i];
        if (!line.trim()) {
            i += 1;
            continue;
        }
        if (headerLines < 3 && !line.startsWith("#")) {
            const cls =
                headerLines === 0
                    ? "research-essay-kicker"
                    : headerLines === 1
                      ? "research-essay-stamp"
                      : "research-essay-note";
            nodes.push(
                <p key={nextKey()} className={cls}>
                    {line.trim()}
                </p>
            );
            headerLines += 1;
            i += 1;
            continue;
        }
        const heading = /^(#{1,3})\s+(.*)$/.exec(line);
        if (heading) {
            const level = heading[1].length;
            const text = heading[2].replace(/\s+$/, "");
            const Tag = (level === 1 ? "h1" : level === 2 ? "h2" : "h3") as
                | "h1"
                | "h2"
                | "h3";
            nodes.push(
                <Tag key={nextKey()} className={`research-essay-h${level}`}>
                    {text}
                </Tag>
            );
            if (text.includes(BENCHMARK_HEADING)) {
                nodes.push(
                    <p key={nextKey()} className="research-essay-jump">
                        <button type="button" onClick={onOpenFigures}>
                            Open Figures for the live benchmarks →
                        </button>
                    </p>
                );
            }
            i += 1;
            continue;
        }
        if (line.trim().startsWith("•")) {
            const items: string[] = [];
            while (i < lines.length && lines[i].trim().startsWith("•")) {
                items.push(lines[i].trim().replace(/^•\s*/, ""));
                i += 1;
            }
            nodes.push(
                <ul key={nextKey()} className="research-essay-list">
                    {items.map((item) => (
                        <li key={item.slice(0, 40)}>{inline(item)}</li>
                    ))}
                </ul>
            );
            continue;
        }
        if (isVerse(line)) {
            const verse: string[] = [];
            while (i < lines.length && (isVerse(lines[i]) || !lines[i].trim())) {
                if (!lines[i].trim()) {
                    if (verse.length && i + 1 < lines.length && isVerse(lines[i + 1])) {
                        verse.push("");
                        i += 1;
                        continue;
                    }
                    break;
                }
                verse.push(lines[i].replace(/^\s+/, ""));
                i += 1;
            }
            nodes.push(
                <blockquote key={nextKey()} className="research-essay-verse">
                    {verse.map((v, idx) => (
                        <span key={`${idx}-${v.slice(0, 12)}`}>
                            {v || "\u00a0"}
                            <br />
                        </span>
                    ))}
                </blockquote>
            );
            continue;
        }
        const para: string[] = [line.trim()];
        i += 1;
        while (
            i < lines.length &&
            lines[i].trim() &&
            !/^(#{1,3})\s+/.test(lines[i]) &&
            !lines[i].trim().startsWith("•") &&
            !isVerse(lines[i])
        ) {
            para.push(lines[i].trim());
            i += 1;
        }
        nodes.push(
            <p key={nextKey()} className="research-essay-p">
                {inline(para.join(" "))}
            </p>
        );
    }

    return <article className="research-essay">{nodes}</article>;
}

export function EssayDialog({
    open,
    onClose,
    onOpenFigures,
}: {
    open: boolean;
    onClose: () => void;
    onOpenFigures: () => void;
}) {
    const [markdown, setMarkdown] = useState("");
    const [error, setError] = useState("");

    useEffect(() => {
        if (!open) return;
        let cancelled = false;
        setError("");
        fetch("/api/essay")
            .then(async (res) => {
                if (!res.ok) throw new Error("missing");
                return res.text();
            })
            .then((text) => {
                if (!cancelled) setMarkdown(text);
            })
            .catch(() => {
                if (!cancelled) setError("The working paper could not be loaded.");
            });
        return () => {
            cancelled = true;
        };
    }, [open]);

    if (!open) return null;
    return (
        <ReaderShell labelledBy="research-essay-title" onClose={onClose} wide>
            <header className="research-figures-popup-head">
                <div>
                    <p className="lab-kicker" style={{ display: "flex", flexDirection: "row", marginBottom: "0.2rem" }}>
                        Working paper <span style={{ marginLeft: "0.5rem", marginRight: "0.5rem" }}> • </span>  
                        <span className="research-essay-stamp"> December 21, 2026</span>
                    </p>
                    {/* <h2 id="research-essay-title" className="research-figures-title">
                        Pope, Swift, and the Early History of AI
                    </h2> */}
                  
                </div>
                <button
                    type="button"
                    className="research-figures-close"
                    onClick={onClose}
                    aria-label="Close working paper"
                >
                    Close
                </button>
            </header>
            <div className="research-reader-body">
                {error ? <p className="research-essay-p">{error}</p> : null}
                {!error && !markdown ? (
                    <p className="research-essay-p">Loading the working paper…</p>
                ) : null}
                {markdown ? (
                    <EssayBody markdown={markdown} onOpenFigures={onOpenFigures} />
                ) : null}
            </div>
        </ReaderShell>
    );
}
