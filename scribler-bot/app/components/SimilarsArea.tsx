"use client";

import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { AskResult, GET, POST, SearchDecision, SearchGlance, SearchHit, SearchHitVariant, SearchProgress, SimilarsProps, type SoundDeskActivity } from "../constants";
import HeldAskCharts from "../lab/HeldAskCharts";
import PathsAsideCharts from "../lab/PathsAsideCharts";
import HopTrail from "./HopTrail";
import { workTitle } from "../literaryWorks";
import { fetchData } from "../utils/utils";
import { CircularProgress } from "@mui/material";

export type { SoundDeskActivity };

/** Prefer a complete sentence: stretch past a soft length to the next . ! ? ; */
function clipToSentenceEnd(text: string, softMax = 280, hardMax = 480): string {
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
    const unit =
        "display_unit" in hit && hit.display_unit && typeof hit.display_unit === "object"
            ? (hit.display_unit as {
                  display_kind?: string;
                  line_count?: number | null;
                  rhyme_unit?: number | null;
              })
            : null;
    // Footnote / note: seed only — never pad with neighbors.
    if (unit?.display_kind === "footnote") {
        return (raw || "").trim();
    }
    // Verse: trust the backend cell (one rhyme period ± same-sound echo). Do not
    // soft-clip to 720 chars — that re-opened multi-couplet dumps.
    if (unit?.display_kind === "verse") {
        const lines = (raw || "").split(/\n/);
        const n =
            typeof unit.line_count === "number" && unit.line_count > 0
                ? unit.line_count
                : typeof unit.rhyme_unit === "number" && unit.rhyme_unit > 0
                  ? unit.rhyme_unit
                  : lines.length;
        return lines.slice(0, Math.max(1, n)).join("\n").trim();
    }
    // Play speech: already clipped to one speaker on the backend.
    if (unit?.display_kind === "speech") {
        return (raw || "").trim();
    }
    return clipToSentenceEnd(raw || "");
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
            <span className="bg-sky-500/25 text-sky-100">{display}</span>
        );
    }
    const loc = match ? locateMatch(display, match) : null;
    if (!loc) return display;
    return (
        <>
            {display.slice(0, loc.start)}
            <span className="bg-sky-500/25 text-sky-100">{display.slice(loc.start, loc.end)}</span>
            {display.slice(loc.end)}
        </>
    );
}

function hitMeta(hit: SearchHit | SearchHitVariant): string {
    const title =
        ("work_title" in hit && hit.work_title) ||
        workTitle(hit.source, hit.category);
    const sim = typeof hit.similarity === "number" ? hit.similarity : null;
    const fitness =
        sim == null
            ? ""
            : ` · Sense ${sim.toFixed(2)}`;
    const unit =
        "display_unit" in hit && hit.display_unit && typeof hit.display_unit === "object"
            ? (hit.display_unit as {
                  rhyme_scheme?: string | null;
                  speaker?: string;
                  act_number?: number | null;
                  scene_number?: number | null;
              })
            : null;
    const speaker =
        ("speaker" in hit && hit.speaker) ||
        unit?.speaker ||
        "";
    const cue = speaker ? ` · ${speaker}` : "";
    const locus =
        unit?.act_number != null && unit?.scene_number != null
            ? ` · ${unit.act_number}.${unit.scene_number}`
            : "";
    const schemeRaw = (unit?.rhyme_scheme || "").trim();
    const scheme =
        schemeRaw && !/^(couplet|aa|heroic(\s+couplet)?)$/i.test(schemeRaw)
            ? ` · ${schemeRaw}`
            : "";
    return `${title}${fitness}${cue}${locus}${scheme}`;
}

function HitCard({
    hit,
    query,
    expanded,
    onToggleVariants,
    soundScope,
    onTuneAsk,
    onDismiss,
    onSoundEchoes,
    onBridgeSense,
    onSoundActivity,
    compact = false,
    preferOrthogonalEcho = false,
}: {
    hit: SearchHit;
    query?: string;
    expanded: boolean;
    onToggleVariants: () => void;
    soundScope?: SimilarsProps["soundScope"];
    onTuneAsk?: (text: string) => void;
    onDismiss?: (hit: SearchHit) => void;
    onSoundEchoes?: (hit: SearchHit, echoes: SearchHit[]) => void;
    onBridgeSense?: (
        neighbor: SearchHit,
        relation: "similar" | "opposite" | "orthogonal",
        seed?: SearchHit
    ) => void;
    onSoundActivity?: (activity: SoundDeskActivity | null) => void;
    compact?: boolean;
    preferOrthogonalEcho?: boolean;
}) {
    const variants = hit.variants ?? [];
    const context =
        "context" in hit && hit.context ? hit.context.trim() : "";
    const [soundHits, setSoundHits] = useState<SearchHit[]>(() =>
        (hit.sound_echoes as SearchHit[] | undefined)?.length
            ? ([...(hit.sound_echoes as SearchHit[])])
            : []
    );
    const [soundOpen, setSoundOpen] = useState(false);
    const [loadingSound, setLoadingSound] = useState(false);
    const [soundPhase, setSoundPhase] = useState("");
    const [soundError, setSoundError] = useState("");
    const [soundBlendNote, setSoundBlendNote] = useState("");
    const [echoHops, setEchoHops] = useState<
        {
            text: string;
            label: string;
            verdict: string;
            axis?: string | null;
            parallelism?: string | null;
            work_title?: string;
        }[]
    >([]);
    const [bridgingRel, setBridgingRel] = useState<string | null>(null);
    const [echoAxes, setEchoAxes] = useState({
        similar: !preferOrthogonalEcho,
        opposite: true,
        orthogonal: true,
    });
    const echo = hit.role === "echo";
    const seedLine = (hit.match_text || hit.text || "").split("\n")[0].trim();

    /** Blended Sound similarity (prosody) — not Sense MiniLM cosine. */
    const topSoundSim = useMemo(() => {
        const pool = soundHits.length
            ? soundHits
            : ((hit.sound_echoes as SearchHit[] | undefined) || []);
        let best = 0;
        for (const r of pool) {
            const s = Number(r.similarity) || 0;
            if (s > best) best = s;
        }
        return best;
    }, [soundHits, hit.sound_echoes]);
    const strongEcho = echo || topSoundSim >= 0.48;

    const runEchoLens = async (rows: SearchHit[]) => {
        const axes: string[] = [];
        if (echoAxes.similar) axes.push("similar");
        if (echoAxes.opposite) axes.push("opposite");
        if (echoAxes.orthogonal) axes.push("orthogonal", "irony");
        const lens = await fetchData("scriblerus/echo-lens", POST, {
            seed_text: seedLine,
            ask: query || "",
            axes,
            neighbors: rows.map((r) => ({
                text: r.match_text || r.text,
                match_text: r.match_text,
                full_text: r.full_text,
                similarity: r.similarity,
                work_title: r.work_title,
                source: r.source,
                table: r.table,
                id: r.id,
            })),
        });
        setEchoHops(Array.isArray(lens?.hops) ? lens.hops : []);
    };

    const exploreSound = async () => {
        if (loadingSound || !seedLine) return;
        if (soundHits.length) {
            setSoundOpen((open) => !open);
            return;
        }
        setLoadingSound(true);
        setSoundOpen(true);
        setSoundError("");
        setEchoHops([]);
        setSoundPhase("Listening for cadence neighbors…");
        onSoundActivity?.({
            phase: "start",
            message: "Sound · listening for cadence neighbors…",
            glances: [],
        });
        try {
            const res = await fetchData("scriblerus/search-by-sound", POST, {
                query: seedLine,
                limit: 8,
                relation: "similar",
                from_line: true,
                exclude_table: hit.table,
                exclude_id: hit.id,
                exclude_source: hit.source,
                ...(soundScope?.sources?.length ? { sources: soundScope.sources } : {}),
                ...(soundScope?.works?.length ? { works: soundScope.works } : {}),
            });
            const rows = (res?.results || []) as SearchHit[];
            setSoundHits(rows);
            setSoundOpen(true);
            if (rows.length) {
                onSoundEchoes?.(hit, rows);
                const top = Number(rows[0]?.similarity) || 0;
                setSoundPhase(
                    `Found ${rows.length} Sound neighbor${rows.length === 1 ? "" : "s"}` +
                        (top ? ` · top ${top.toFixed(2)}` : "")
                );
                onSoundActivity?.({
                    phase: "done",
                    message: `Sound · ${rows.length} neighbor${rows.length === 1 ? "" : "s"}`,
                    glances: rows.slice(0, 12).map((r) => ({
                        text: (r.match_text || r.text || "").split("\n")[0].trim(),
                        similarity: r.similarity,
                        work: r.work_title || r.source,
                        table: r.table,
                        id: r.id,
                        reason: "sound",
                        followed: false,
                    })),
                });
            } else {
                setSoundPhase("No distinct Sound neighbors for this line.");
                setSoundError("No distinct Sound neighbors for this line.");
                onSoundActivity?.({
                    phase: "done",
                    message: "Sound · no neighbors",
                    glances: [],
                });
            }
            if (res?.sound_weights) {
                const w = res.sound_weights;
                const src = res.sound_weights_source || "defaults";
                setSoundBlendNote(
                    `Sound blend (${src}${res.sound_weights_round_id ? ` · ${res.sound_weights_round_id}` : ""}): rhyme ${w.rhyme} · partial ${w.partial_phone} · meter ${w.meter}`,
                );
            } else if (res?.sound_weights_source === "legacy_poetic") {
                setSoundBlendNote("Sound: legacy poetic scorer (phone shape · rhyme · onset)");
            } else {
                setSoundBlendNote("");
            }
            if (rows.length) {
                try {
                    await runEchoLens(rows);
                } catch {
                    setEchoHops([]);
                }
            }
        } catch {
            setSoundError("Sound search failed.");
            setSoundPhase("Sound search failed.");
            onSoundActivity?.({
                phase: "error",
                message: "Sound · failed",
                glances: [],
            });
        } finally {
            setLoadingSound(false);
            window.setTimeout(() => onSoundActivity?.(null), 3200);
        }
    };

    return (
                <div className={`hit-card rounded border px-3 py-2 ${echo || strongEcho ? "border-sky-500/70" : "border-zinc-700/50"}`}>
                    <div className="hit-card-top">
                        <div className="hit-card-body min-w-0 flex-1">
                    {context ? (
                        <p className="hit-verse hit-verse--variant mb-2 opacity-90">{context}</p>
                    ) : null}
                    <p className="hit-verse select-text">
                        {highlightHitText(hit)}
                    </p>
                    <p className="text-xs mt-1 opacity-60">
                        {hitMeta(hit)}
                    </p>
                        </div>
                    </div>
                    <div className="hit-card-actions">
                        <div className="hit-card-actions-main">
                        {seedLine ? (
                            <button
                                type="button"
                                onClick={exploreSound}
                                disabled={loadingSound}
                                aria-busy={loadingSound}
                                title={
                                    strongEcho
                                        ? "Strong cadence lock — find Sound neighbors (prosody score, not Sense)"
                                        : "Find lines that sound like this one (prosody, not Sense)"
                                }
                                className={[
                                    "hit-sound-btn",
                                    loadingSound ? "is-loading" : "",
                                    strongEcho && !soundOpen ? "is-strong" : "",
                                    soundOpen && soundHits.length ? "is-open" : "",
                                ]
                                    .filter(Boolean)
                                    .join(" ")}
                            >
                                {loadingSound ? (
                                    <CircularProgress size={12} sx={{ color: "#e0f2fe" }} />
                                ) : null}
                                {loadingSound
                                    ? "Sound…"
                                    : soundHits.length
                                      ? (soundOpen ? "Hide sound" : `Sound · ${soundHits.length}`)
                                      : strongEcho
                                        ? "Explore sound"
                                        : "Find similar sounds"}
                            </button>
                        ) : null}
                        </div>
                        {onDismiss ? (
                            <div className="hit-card-actions-side">
                                <button
                                    type="button"
                                    onClick={() => onDismiss(hit)}
                                    title="Remove from this Ask — log as not a match"
                                    className="hit-dismiss-btn"
                                >
                                    Not a match
                                </button>
                            </div>
                        ) : null}
                    </div>
                    {loadingSound || (soundPhase && !soundError) ? (
                        <p className="hit-sound-status" aria-live="polite">
                            {loadingSound ? soundPhase || "Listening…" : soundPhase}
                        </p>
                    ) : null}

            {soundError ? (
                <p className="text-xs text-red-400 mt-2">{soundError}</p>
            ) : null}
            {soundBlendNote ? (
                <p className="text-[10px] text-sky-300/70 mt-1 leading-snug">{soundBlendNote}</p>
            ) : null}
            {(soundOpen && soundHits.length > 0) || loadingSound ? (
                <div className="mt-2 space-y-2 rounded border border-sky-500/50 bg-sky-950/40 pl-3 pr-2 py-2 border-l-4 border-l-sky-400">
                    <p className="text-[10px] uppercase tracking-wide text-sky-300/70">
                        {loadingSound && !soundHits.length
                            ? "Sound listening…"
                            : "Lines that sound like this one"}
                    </p>
                    {loadingSound && !soundHits.length ? (
                        <p className="text-[11px] text-sky-200/70 flex items-center gap-2">
                            <CircularProgress size={12} sx={{ color: "#7dd3fc" }} />
                            Scanning cadence neighbors…
                        </p>
                    ) : null}
                    {soundHits.length > 0 ? (
                    <>
                    <p className="text-[10px] text-sky-200/50 leading-snug">
                        Compared to your Ask: same idea, opposite idea, or neither.
                    </p>
                    <div className="flex flex-wrap gap-2 text-[10px]">
                        {(
                            [
                                ["similar", "Same idea"],
                                ["opposite", "Opposite idea"],
                                ["orthogonal", "Neither"],
                            ] as const
                        ).map(([key, label]) => (
                            <label key={key} className="flex items-center gap-1 opacity-80">
                                <input
                                    type="checkbox"
                                    checked={echoAxes[key]}
                                    onChange={async (e) => {
                                        const checked = e.target.checked;
                                        const next = { ...echoAxes, [key]: checked };
                                        // Keep at least one axis — empty filter is noise, not a square.
                                        if (!next.similar && !next.opposite && !next.orthogonal) {
                                            return;
                                        }
                                        setEchoAxes(next);
                                        if (!soundHits.length) return;
                                        try {
                                            const axes: string[] = [];
                                            if (next.similar) axes.push("similar");
                                            if (next.opposite) axes.push("opposite");
                                            if (next.orthogonal) axes.push("orthogonal", "irony");
                                            const lens = await fetchData("scriblerus/echo-lens", POST, {
                                                seed_text: seedLine,
                                                ask: query || "",
                                                axes,
                                                neighbors: soundHits.map((r) => ({
                                                    text: r.match_text || r.text,
                                                    match_text: r.match_text,
                                                    full_text: r.full_text,
                                                    similarity: r.similarity,
                                                    work_title: r.work_title,
                                                    source: r.source,
                                                    table: r.table,
                                                    id: r.id,
                                                })),
                                            });
                                            setEchoHops(Array.isArray(lens?.hops) ? lens.hops : []);
                                        } catch {
                                            /* keep prior hops */
                                        }
                                    }}
                                />
                                {label}
                            </label>
                        ))}
                    </div>
                    {echoHops.length > 0 ? (
                        <ul className="space-y-1.5 mb-2">
                            {echoHops.map((h, i) => (
                                <li key={`hop-${i}`} className="text-[11px] leading-snug">
                                    <button
                                        type="button"
                                        className="text-left w-full hover:bg-sky-900/40 rounded px-1 py-0.5"
                                        onClick={() => onTuneAsk?.(h.text)}
                                    >
                                        <span
                                            className={
                                                h.verdict === "echo_similar"
                                                    ? "text-teal-300"
                                                    : h.verdict === "echo_contrary"
                                                      ? "text-violet-300"
                                                      : h.verdict === "echo_contradictory"
                                                        ? "text-amber-300"
                                                        : h.verdict === "ironic_sound"
                                                          ? "text-orange-300/90"
                                                          : "text-zinc-400"
                                            }
                                        >
                                            {h.label}
                                        </span>
                                        <span className="block text-sky-50/90 mt-0.5">{h.text}</span>
                                        {h.work_title ? (
                                            <span className="opacity-50">{h.work_title}</span>
                                        ) : null}
                                    </button>
                                </li>
                            ))}
                        </ul>
                    ) : (
                        <p className="text-[11px] opacity-50 mb-2">
                            Nothing on these filters — try another checkbox.
                        </p>
                    )}
                    {soundHits.map((echoHit) => (
                        <div key={`sound-${echoHit.table ?? "t"}-${echoHit.id}`} className="py-1">
                            <p className="hit-verse hit-verse--echo">
                                {highlightHitText(echoHit)}
                            </p>
                            <p className="text-xs text-sky-400/80 mt-1">{hitMeta(echoHit)}</p>
                            {onBridgeSense ? (
                                <div className="flex flex-wrap gap-1.5 mt-1.5">
                                    {(
                                        [
                                            ["similar", "Sense · same"],
                                            ["opposite", "Sense · contrary"],
                                            ["orthogonal", "Sense · neither"],
                                        ] as const
                                    ).map(([rel, label]) => (
                                        <button
                                            key={rel}
                                            type="button"
                                            disabled={bridgingRel != null}
                                            className="text-[10px] px-1.5 py-0.5 rounded border border-teal-600/50 text-teal-200/90 hover:bg-teal-950/50 disabled:opacity-50"
                                            title="Run Sense from this Sound line (same / contrary / neither to your Ask). Opens a hop on the trail — does not wipe the Ask."
                                            onClick={async () => {
                                                setBridgingRel(rel);
                                                try {
                                                    await onBridgeSense(echoHit, rel, hit);
                                                } finally {
                                                    setBridgingRel(null);
                                                }
                                            }}
                                        >
                                            {bridgingRel === rel ? "Sense…" : label}
                                        </button>
                                    ))}
                                </div>
                            ) : null}
                        </div>
                    ))}
                    </>
                    ) : null}
                </div>
            ) : null}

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
                                    <p className="hit-verse hit-verse--variant">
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

const PHASES = [
    "intent",
    "search",
    "language",
    "topic",
    "echo",
    "reassess",
    "widen",
    "bear_down",
    "brief",
    "guide",
] as const;

const PHASE_LABELS: Record<string, string> = {
    intent: "Read your Ask",
    search: "Scan the library (Sense)",
    language: "Check the wording",
    topic: "Sign the lines",
    echo: "Listen for echoes",
    reassess: "Decide next step",
    widen: "Widen the net",
    bear_down: "Zoom in",
    brief: "Set the list",
    guide: "Ready for you",
};

function MatchWorksStrip({
    hits,
    onTuneAsk,
}: {
    hits: SearchHit[];
    onTuneAsk?: (text: string) => void;
}) {
    const rows = (() => {
        const counts = new Map<string, { n: number; best: number }>();
        for (const h of hits) {
            const title = (h.work_title || h.source || "Untitled").trim() || "Untitled";
            const sim = Number(h.similarity) || 0;
            const prev = counts.get(title);
            if (!prev) counts.set(title, { n: 1, best: sim });
            else counts.set(title, { n: prev.n + 1, best: Math.max(prev.best, sim) });
        }
        return [...counts.entries()]
            .map(([title, v]) => ({ title, n: v.n, best: v.best }))
            .sort((a, b) => b.n - a.n || b.best - a.best);
    })();
    if (rows.length < 2) return null;
    const shown = rows.slice(0, 6);
    const more = rows.length - shown.length;
    return (
        <div className="match-works-strip" aria-label="How many Matches from each work">
            <span className="research-ui-label" style={{ width: "100%", marginBottom: "0.15rem" }}>
                Matches by work
            </span>
            {shown.map((r) => (
                <button
                    key={r.title}
                    type="button"
                    className="match-works-chip"
                    title={`${r.n} Match${r.n === 1 ? "" : "es"} · best score ${r.best.toFixed(2)} · load work into Ask`}
                    onClick={() => onTuneAsk?.(r.title)}
                >
                    <span className="match-works-chip-title">{r.title}</span>
                    <span className="match-works-chip-n">{r.n}</span>
                </button>
            ))}
            {more > 0 ? (
                <span className="match-works-more">+{more} more</span>
            ) : null}
        </div>
    );
}

function phaseIndex(phase?: string): number {
    const p = (phase || "").replace(/^search_.*/, "search");
    const i = PHASES.indexOf(p as (typeof PHASES)[number]);
    return i < 0 ? 0 : i;
}

function foldAsk(s: string): string {
    return s.toLowerCase().replace(/[“”"']/g, "").replace(/\s+/g, " ").trim();
}

/** Drop log / tried noise that only restates the current Ask. */
function isSameAsk(a: string, b: string): boolean {
    const x = foldAsk(a);
    const y = foldAsk(b);
    return Boolean(x) && x === y;
}

function statusWithoutAsk(preview: string, sense: string): string {
    const p = (preview || "").trim();
    if (!p) return "Reading your Ask";
    if (!sense) return p;
    const folded = foldAsk(sense);
    // Strip trailing · "query" / for 'query' echoes from backend previews
    let cleaned = p
        .replace(new RegExp(`[·•]\\s*[“"']?${folded.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}[”"']?\\s*$`, "i"), "")
        .replace(new RegExp(`\\s+for\\s+[“"']${folded.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}[”"']\\.?$`, "i"), "")
        .trim();
    if (isSameAsk(cleaned, sense)) return "Working";
    return cleaned || "Working";
}

type FeedRow = SearchGlance & { key: string };

/**
 * Tiny Ollama HUD — motif chips from Not-followed glances.
 * Suggestions only; never writes training labels or JSONL.
 */
export function MotifHud({
    ask,
    glances,
    onTuneAsk,
}: {
    ask: string;
    glances: SearchGlance[];
    onTuneAsk?: (text: string) => void;
}) {
    const [motifs, setMotifs] = useState<string[]>([]);
    const [available, setAvailable] = useState<boolean | null>(null);
    const [enabled, setEnabled] = useState(true);
    const lastKey = useRef("");

    useEffect(() => {
        try {
            const raw = localStorage.getItem("scribler:train:prefs");
            if (!raw) return;
            const prefs = JSON.parse(raw);
            if (typeof prefs.ollamaMotifHud === "boolean") {
                setEnabled(prefs.ollamaMotifHud);
            }
        } catch {
            /* ignore */
        }
    }, []);

    useEffect(() => {
        if (!enabled) {
            setMotifs([]);
            return;
        }
        const texts = glances.map((g) => g.text).filter(Boolean).slice(0, 8);
        const key = `${ask}|${texts.join("¦")}`;
        if (!texts.length || key === lastKey.current) return;
        lastKey.current = key;
        let cancelled = false;
        const t = window.setTimeout(async () => {
            try {
                const res = await fetchData("scriblerus/motifs/suggest", POST, {
                    ask: ask || "",
                    glances: texts,
                    limit: 4,
                });
                if (cancelled) return;
                setAvailable(Boolean(res?.ollama));
                setMotifs(Array.isArray(res?.motifs) ? res.motifs.slice(0, 4) : []);
            } catch {
                if (!cancelled) {
                    setAvailable(false);
                    setMotifs([]);
                }
            }
        }, 900);
        return () => {
            cancelled = true;
            window.clearTimeout(t);
        };
    }, [ask, glances, enabled]);

    if (!enabled || available === false) return null;
    if (!motifs.length) return null;

    return (
        <div className="not-followed-motifs" aria-label="Motif suggestions">
            <p className="not-followed-motifs-label">Nearby motifs</p>
            <div className="not-followed-motifs-chips">
                {motifs.map((m) => (
                    <button
                        key={m}
                        type="button"
                        onClick={() => onTuneAsk?.(m)}
                        className="not-followed-motif-chip"
                        title="Load into Ask"
                    >
                        {m}
                    </button>
                ))}
            </div>
        </div>
    );
}

/**
 * Not Followed ticker — rotating edges Sense scored but Search did not hold.
 * During live search, may show `scoring` pool (still in flight) until reassess
 * stamps true asides.
 */
export function NotFollowedFeed({
    glances,
    onTuneAsk,
    paceMs = 1400,
    windowSize = 5,
    live = true,
    mode = "aside",
}: {
    glances: SearchGlance[];
    onTuneAsk?: (text: string) => void;
    paceMs?: number;
    windowSize?: number;
    live?: boolean;
    /** aside = dropped · scoring = Sense in flight · sound = Explore sound chatter */
    mode?: "aside" | "scoring" | "sound";
}) {
    const unique = useMemo(() => {
        const seen = new Set<string>();
        const out: FeedRow[] = [];
        // Backend sends newest-first — walk forward, do not reverse.
        for (const g of glances) {
            const text = (g?.text || "").trim();
            if (!text) continue;
            const key =
                g.table != null && g.id != null
                    ? `${g.table}-${g.id}`
                    : text.toLowerCase();
            if (seen.has(key)) continue;
            seen.add(key);
            out.push({ ...g, text, key });
        }
        return out;
    }, [glances]);

    const [cursor, setCursor] = useState(0);
    useEffect(() => {
        setCursor(0);
    }, [unique.length, unique[0]?.key]);

    useEffect(() => {
        if (!live || unique.length <= windowSize) return;
        const id = window.setInterval(() => {
            setCursor((c) => (c + 1) % unique.length);
        }, Math.max(700, paceMs));
        return () => window.clearInterval(id);
    }, [live, unique.length, windowSize, paceMs]);

    const rows = useMemo(() => {
        if (!unique.length) return [];
        // Settled Ask: full aside list (scroll). Live: rotating window.
        if (!live || unique.length <= windowSize) return unique;
        const out: FeedRow[] = [];
        for (let i = 0; i < windowSize; i++) {
            out.push(unique[(cursor + i) % unique.length]);
        }
        return out;
    }, [unique, cursor, windowSize, live]);

    if (!rows.length && !live) {
        return null;
    }

    const title =
        mode === "scoring"
            ? "Under consideration"
            : mode === "sound"
              ? "Sound listening"
              : "Not followed";
    const hint =
        mode === "scoring"
            ? rows.length
                ? "scoring · not dropped yet"
                : live
                  ? "Sense scanning…"
                  : ""
            : mode === "sound"
              ? rows.length
                  ? "cadence neighbors · click → Ask"
                  : live
                    ? "listening…"
                    : ""
              : rows.length
                ? "dropped · click → Ask"
                : live
                  ? "waiting for reassess…"
                  : "";

    const reasonLabel = (r?: string) => {
        if (!r || r === "scoring") return "";
        if (r === "not_held") return "not held";
        if (r === "below_floor") return "below floor";
        if (r === "illegible") return "illegible";
        if (r === "unsigned") return "unsigned";
        return r.replace(/_/g, " ");
    };

    return (
        <div
            className={
                mode === "scoring" || mode === "sound"
                    ? "not-followed-feed not-followed-feed--scoring"
                    : "not-followed-feed"
            }
        >
            <div className="not-followed-feed-head">
                <p className="not-followed-feed-title">
                    {title}
                    {unique.length > 0 ? ` · ${unique.length}` : ""}
                    {live ? " · live" : ""}
                </p>
                <p className="not-followed-feed-hint">{hint}</p>
            </div>
            {rows.length ? (
                <ul className="not-followed-feed-list">
                    {rows.map((g) => (
                        <li key={`${g.key}-${cursor}`} className="not-followed-row-enter">
                            <button
                                type="button"
                                onClick={() => onTuneAsk?.(g.text)}
                                className="not-followed-row-btn"
                            >
                                <p className="not-followed-row-text">{g.text}</p>
                                <p className="not-followed-row-meta">
                                    {typeof g.similarity === "number"
                                        ? `${g.similarity.toFixed(2)} · `
                                        : ""}
                                    {reasonLabel(g.reason)
                                        ? `${reasonLabel(g.reason)} · `
                                        : ""}
                                    {g.work || "—"}
                                </p>
                            </button>
                        </li>
                    ))}
                </ul>
            ) : (
                <p className="not-followed-feed-empty">
                    {live
                        ? mode === "scoring"
                            ? "Neighbors appear as Sense scores batches…"
                            : mode === "sound"
                              ? "Cadence neighbors appear as Sound scans…"
                              : "Drops land when the graph finishes a pass…"
                        : "Nothing left aside for this Ask."}
                </p>
            )}
        </div>
    );
}

export function ResearchLiveDesk({
    progress,
    preview,
    results,
    query,
    soundScope,
    onTuneAsk,
    askResult = null,
    live = false,
    compact = false,
    onOpenFigures,
    onDismissHit,
    onSoundEchoes,
    onBridgeSense,
    onSoundActivity,
    hopStack,
    hopIndex,
    onHopSelect,
}: {
    progress: SearchProgress | null | undefined;
    preview: string;
    results: SearchHit[];
    query?: string;
    soundScope?: SimilarsProps["soundScope"];
    onTuneAsk?: (text: string) => void;
    askResult?: AskResult | null;
    live?: boolean;
    compact?: boolean;
    onOpenFigures?: (figure?: "held" | "dual" | "paths" | "prefs") => void;
    onDismissHit?: (hit: SearchHit) => void;
    onSoundEchoes?: (hit: SearchHit, echoes: SearchHit[]) => void;
    onBridgeSense?: (
        neighbor: SearchHit,
        relation: "similar" | "opposite" | "orthogonal",
        seed?: SearchHit
    ) => void;
    onSoundActivity?: (activity: SoundDeskActivity | null) => void;
    hopStack?: import("../constants").HopFrame[];
    hopIndex?: number;
    onHopSelect?: (index: number) => void;
}) {
    const [expandedKeys, setExpandedKeys] = useState<Set<string>>(new Set());
    const [soundRound, setSoundRound] = useState<{
        round_id?: string;
        sound_weights?: { rhyme?: number; partial_phone?: number; meter?: number };
    } | null>(null);
    const sense = progress?.sense_query || askResult?.research_interest || query || "";
    const settledUnfollowed = askResult?.unfollowed || [];
    const lookingAt =
        progress?.looking_at?.length
            ? progress.looking_at
            : askResult?.looking_at || [];
    const trail =
        progress?.decision_trail?.length
            ? progress.decision_trail
            : askResult?.decision_trail || [];
    const triedAlt = (
        progress?.tried_queries?.length
            ? progress.tried_queries
            : askResult?.tried_queries || []
    ).filter((q) => {
        if (isSameAsk(q, sense)) return false;
        const k = q.trim().toLowerCase();
        return !trail.some((s) => {
            const a = (s.next_query || "").trim().toLowerCase();
            const b = (s.sense_query || "").trim().toLowerCase();
            return k === a || k === b;
        });
    });
    const log = progress?.log || [];
    const logLines = (() => {
        const out: { preview: string; key: string }[] = [];
        for (const entry of [...log].reverse().slice(0, 16)) {
            const raw = (entry.preview || "").trim();
            if (!raw) continue;
            const line = statusWithoutAsk(raw, sense);
            if (isSameAsk(raw, sense) || isSameAsk(line, sense)) continue;
            if (out.length && out[out.length - 1].preview === line) continue;
            out.push({ preview: line, key: `${entry.step ?? raw}-${out.length}` });
            if (out.length >= 8) break;
        }
        return out;
    })();
    const statusLine = live ? statusWithoutAsk(preview, sense) : "";
    const motiveUseful =
        live &&
        progress?.motive &&
        !isSameAsk(progress.motive, sense) &&
        foldAsk(progress.motive).indexOf(foldAsk(sense)) < 0;
    const maxLook = Math.max(1, ...lookingAt.map((w) => w.n));
    const phaseKey = (progress?.phase || "").replace(/^search_.*/, "search");
    const phaseLabel = PHASE_LABELS[phaseKey] || progress?.phase || "Working";
    const relation = askResult?.relation || "similar";
    const showSoundBridges =
        !live && (relation === "orthogonal" || relation === "opposite") && results.length > 0 && Boolean(sense);

    useEffect(() => {
        let cancelled = false;
        (async () => {
            try {
                const res = await fetchData("scriblerus/train/status", GET);
                if (cancelled) return;
                if (res?.active && res.round_id) {
                    setSoundRound({
                        round_id: res.round_id,
                        sound_weights: res.sound_weights,
                    });
                } else {
                    setSoundRound(null);
                }
            } catch {
                if (!cancelled) setSoundRound(null);
            }
        })();
        return () => {
            cancelled = true;
        };
    }, [results.length, preview]);

    return (
        <div
            className={
                compact
                    ? "research-live-desk flex flex-col w-full"
                    : "research-live-desk flex flex-col h-full w-full min-h-0 overflow-y-auto"
            }
        >
            <div className="px-3 pt-2.5 pb-2 border-b border-zinc-700/45 space-y-2">
                {hopStack && hopStack.length > 1 && onHopSelect != null && hopIndex != null ? (
                    <HopTrail stack={hopStack} index={hopIndex} onSelect={onHopSelect} />
                ) : null}
                <div className="flex items-start gap-2">
                    {live ? (
                        <CircularProgress size={16} className="mt-1" aria-label={statusLine || "Searching…"} />
                    ) : null}
                    <div className="min-w-0 flex-1">
                        <p className="research-ui-label">
                            {live ? `Search live desk · ${phaseLabel}` : "Matches under Search"}
                        </p>
                        <p className="research-live-status" aria-live="polite">
                            {live
                                ? (
                                    <>
                                        {statusLine}
                                        {typeof progress?.approved_n === "number" && progress.approved_n > 0
                                            ? ` · ${progress.approved_n} matches`
                                            : ""}
                                        {typeof progress?.pass_n === "number" && progress.pass_n > 0
                                            ? ` · ${progress.pass_n} this pass`
                                            : ""}
                                        {typeof progress?.scoring_n === "number" && progress.scoring_n > 0
                                            ? ` · ${progress.scoring_n} scoring`
                                            : ""}
                                        {typeof progress?.unfollowed_n === "number" && progress.unfollowed_n > 0
                                            ? ` · ${progress.unfollowed_n} aside`
                                            : ""}
                                        {typeof progress?.loop === "number" && progress.loop > 0
                                            ? ` · widen ${progress.loop}`
                                            : ""}
                                        {progress?.retrieval?.floor != null
                                            ? ` · floor ${progress.retrieval.floor.toFixed(2)}`
                                            : ""}
                                        {progress?.retrieval?.mean_sim != null &&
                                        (progress?.retrieval?.held_n || 0) > 0
                                            ? ` · mean ${progress.retrieval.mean_sim.toFixed(2)}`
                                            : ""}
                                        {progress?.retrieval?.on_target != null
                                            ? ` · on-target ${progress.retrieval.on_target.toFixed(2)}`
                                            : ""}
                                    </>
                                )
                                : (
                                    <>
                                        {results.length} match{results.length === 1 ? "" : "es"}
                                        {settledUnfollowed.length
                                            ? ` · ${settledUnfollowed.length} not followed`
                                            : ""}
                                        {askResult?.retrieval?.mean_sim != null
                                            ? ` · mean ${askResult.retrieval.mean_sim.toFixed(2)}`
                                            : ""}
                                        {askResult?.retrieval?.floor != null
                                            ? ` · floor ${askResult.retrieval.floor.toFixed(2)}`
                                            : ""}
                                    </>
                                )}
                        </p>
                        {sense ? (
                            <p className="research-live-ask">
                                Ask · <span className="italic">“{sense}”</span>
                            </p>
                        ) : null}
                        {(results.length > 0 || settledUnfollowed.length > 0) && onOpenFigures ? (
                            <div className="flex flex-wrap gap-2">
                                <button
                                    type="button"
                                    className="research-live-figures-btn"
                                    onClick={() => onOpenFigures("held")}
                                >
                                    Open figures →
                                </button>
                            </div>
                        ) : null}
                        {motiveUseful ? (
                            <p className="research-live-motive">{progress?.motive}</p>
                        ) : null}
                        {live && progress?.scope ? (
                            <p className="research-live-scope">{progress.scope}</p>
                        ) : null}
                    </div>
                </div>

                {live ? (
                    <div className="flex gap-0.5" aria-hidden>
                        {PHASES.map((p, i) => {
                            const cur = phaseIndex(progress?.phase);
                            const on = i <= cur;
                            return (
                                <div
                                    key={p}
                                    className={`h-1 flex-1 rounded-sm ${on ? "bg-teal-500/80" : "bg-zinc-700/60"}`}
                                    title={PHASE_LABELS[p] || p}
                                />
                            );
                        })}
                    </div>
                ) : null}

                {triedAlt.length > 0 ? (
                    <div className="research-tried-scroll" aria-label="Also tried">
                        <span className="research-ui-label">Also tried</span>
                        <div className="research-tried-chips">
                            {triedAlt.map((q) => (
                                <button
                                    key={q}
                                    type="button"
                                    onClick={() => onTuneAsk?.(q)}
                                    className="text-[11px] px-1.5 py-0.5 rounded-sm border border-zinc-600/70 opacity-80 hover:opacity-100 hover:border-teal-600/70 hover:text-teal-200 max-w-[14rem] truncate shrink-0"
                                    title="Load this into Ask"
                                >
                                    {q}
                                </button>
                            ))}
                        </div>
                    </div>
                ) : null}

                {lookingAt.length > 0 ? (
                    <div className="space-y-1">
                        <p className="research-ui-label">Works with Matches so far</p>
                        {lookingAt.map((w) => (
                            <button
                                key={w.title}
                                type="button"
                                onClick={() => onTuneAsk?.(w.title)}
                                className="w-full flex items-center gap-2 text-left group ui"
                                title={`${w.n} line${w.n === 1 ? "" : "s"} from this work · load into Ask`}
                            >
                                <span className="text-[11px] w-28 shrink-0 truncate opacity-80 group-hover:text-teal-200">
                                    {w.title}
                                </span>
                                <span className="flex-1 h-1.5 rounded bg-zinc-800 overflow-hidden">
                                    <span
                                        className="block h-full bg-teal-600/70"
                                        style={{ width: `${Math.max(8, (w.n / maxLook) * 100)}%` }}
                                    />
                                </span>
                                <span className="text-[10px] opacity-50 w-4 text-right">{w.n}</span>
                            </button>
                        ))}
                    </div>
                ) : null}

                {logLines.length > 0 || soundRound?.round_id ? (
                    <details className="research-pass-log">
                        <summary className="research-pass-log-summary">
                            Pass log
                            {logLines.length ? ` · ${logLines.length}` : ""}
                        </summary>
                        <ol className="space-y-0.5 max-h-24 overflow-y-auto mt-1 pl-0">
                            {soundRound?.round_id ? (
                                <li className="research-live-logline">
                                    Sound blend active
                                    {soundRound.sound_weights
                                        ? ` · rhyme ${soundRound.sound_weights.rhyme} / partial ${soundRound.sound_weights.partial_phone} / meter ${soundRound.sound_weights.meter}`
                                        : ""}
                                </li>
                            ) : null}
                            {logLines.map((entry) => (
                                <li key={entry.key} className="research-live-logline">
                                    {entry.preview}
                                </li>
                            ))}
                        </ol>
                    </details>
                ) : null}

            </div>

            <div
                className={
                    compact
                        ? "px-3 py-2 space-y-2 max-h-[min(36vh,22rem)] overflow-y-auto overscroll-y-auto"
                        : "px-3 py-2 space-y-2"
                }
            >
                {askResult?.error ? (
                    <p className="text-sm text-red-400">{askResult.error}</p>
                ) : null}
                {!live && askResult?.answer && results.length === 0 ? (
                    <div className="rounded border border-teal-800/60 px-3 py-2">
                        <p className="text-sm leading-relaxed whitespace-pre-wrap">{askResult.answer}</p>
                    </div>
                ) : null}
                {showSoundBridges ? (
                    <SoundSenseBridgePanel
                        ask={sense}
                        relation={relation}
                        hits={results}
                        onTuneAsk={onTuneAsk}
                    />
                ) : null}
                {results.length > 0 ? (
                    <>
                        <div className="space-y-1.5">
                            <p className="research-ui-label">
                                {live ? "Matches so far" : "Matches"}
                                {` · ${results.length}`}
                                {" · closest meaning first"}
                            </p>
                            <MatchWorksStrip
                                hits={results}
                                onTuneAsk={onTuneAsk}
                            />
                            {!live && results.length > 0 ? (
                                <div className="research-inline-nearness">
                                    <HeldAskCharts
                                        hits={results}
                                        unfollowed={settledUnfollowed}
                                        query={sense}
                                        compact
                                    />
                                    {trail.length > 1 ? (
                                        <div style={{ marginTop: "0.55rem" }}>
                                            <PathsAsideCharts
                                                unfollowed={settledUnfollowed}
                                                held={results}
                                                trail={trail}
                                                triedQueries={triedAlt}
                                                query={sense}
                                                onTuneAsk={onTuneAsk}
                                                compact
                                            />
                                        </div>
                                    ) : null}
                                </div>
                            ) : null}
                        </div>
                        {results.map((hit, idx) => {
                            const key = `${hit.table ?? "hit"}-${hit.id}`;
                            return (
                                <HitCard
                                    key={key}
                                    hit={hit}
                                    query={query}
                                    expanded={expandedKeys.has(key)}
                                    onToggleVariants={() => {
                                        setExpandedKeys((prev) => {
                                            const next = new Set(prev);
                                            if (next.has(key)) next.delete(key);
                                            else next.add(key);
                                            return next;
                                        });
                                    }}
                                    soundScope={soundScope}
                                    onTuneAsk={onTuneAsk}
                                    onDismiss={onDismissHit}
                                    onSoundEchoes={onSoundEchoes}
                                    onBridgeSense={onBridgeSense}
                                    onSoundActivity={onSoundActivity}
                                    compact={compact}
                                    preferOrthogonalEcho={
                                        relation === "orthogonal" || relation === "opposite"
                                    }
                                />
                            );
                        })}
                    </>
                ) : live ? (
                    <p className="text-[11px] opacity-45 px-1 pt-1">
                        {progress?.motive
                            || (preview ? preview : "No matches yet.")}
                    </p>
                ) : null}
            </div>
        </div>
    );
}

function SoundSenseBridgePanel({
    ask,
    relation,
    hits,
    onTuneAsk,
}: {
    ask: string;
    relation: "opposite" | "orthogonal";
    hits: SearchHit[];
    onTuneAsk?: (text: string) => void;
}) {
    const [bridges, setBridges] = useState<
        {
            text: string;
            label: string;
            kind: string;
            work_title?: string;
            sound_score?: number;
        }[]
    >([]);
    const [thesis, setThesis] = useState("");
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState("");
    const hitKey = hits.map((h) => `${h.table}-${h.id}`).join(",");

    useEffect(() => {
        if (!ask.trim() || !hits.length) {
            setBridges([]);
            return;
        }
        let cancelled = false;
        setLoading(true);
        setError("");
        (async () => {
            try {
                const res = await fetchData("scriblerus/sound-sense-bridges", POST, {
                    ask,
                    relation,
                    hits: hits.map((h) => ({
                        text: h.match_text || h.text,
                        match_text: h.match_text,
                        full_text: h.full_text,
                        work_title: h.work_title,
                        source: h.source,
                        table: h.table,
                        id: h.id,
                    })),
                });
                if (cancelled) return;
                setThesis(res?.thesis || "");
                setBridges(Array.isArray(res?.bridges) ? res.bridges : []);
            } catch {
                if (!cancelled) setError("Could not score Sound bridges.");
            } finally {
                if (!cancelled) setLoading(false);
            }
        })();
        return () => {
            cancelled = true;
        };
    }, [ask, relation, hitKey]); // hits captured via hitKey

    if (!hits.length) return null;

    return (
        <div className="rounded border border-violet-500/45 bg-violet-950/25 px-3 py-2 space-y-2">
            <p className="text-[10px] uppercase tracking-wide text-violet-200/70">
                Same cadence, different idea
            </p>
            <p className="text-[11px] leading-snug text-violet-100/70">
                {thesis ||
                    "These matches sound like your Ask even though their meaning sits apart."}
            </p>
            {loading ? (
                <p className="text-[11px] opacity-50">Checking cadence…</p>
            ) : null}
            {error ? <p className="text-[11px] text-red-300/90">{error}</p> : null}
            {!loading && !error && !bridges.length ? (
                <p className="text-[11px] opacity-50">
                    No cadence overlap here — try Find similar sounds on one match.
                </p>
            ) : null}
            {bridges.length > 0 ? (
                <ul className="space-y-1.5">
                    {bridges.map((b, i) => (
                        <li key={`bridge-${i}`}>
                            <button
                                type="button"
                                className="text-left w-full rounded px-1 py-0.5 hover:bg-violet-900/40"
                                onClick={() => onTuneAsk?.(b.text)}
                            >
                                <span className="text-[10px] text-violet-300">{b.label}</span>
                                <span className="block text-[12px] text-violet-50/95 mt-0.5 leading-snug">
                                    {b.text}
                                </span>
                                {b.work_title ? (
                                    <span className="text-[10px] opacity-45">{b.work_title}</span>
                                ) : null}
                            </button>
                        </li>
                    ))}
                </ul>
            ) : null}
        </div>
    );
}

export default function SimilarsArea(props: SimilarsProps) {
    const { results, query, showSpinner, searchPreview, searchProgress, askResult, soundScope, onTuneAsk } = props;
    const [expandedKeys, setExpandedKeys] = useState<Set<string>>(new Set());
    const unfollowed = askResult?.unfollowed || [];
    const relation = askResult?.relation || "similar";
    const showSoundBridges = relation === "orthogonal" || relation === "opposite";

    if (showSpinner) {
        return (
            <div className="background-white flex flex-col justify-center items-center h-full w-full text-sm opacity-55 px-4 text-center leading-snug">
                Search live desk is beside Search — glance &amp; retune there while Sense runs.
            </div>
        );
    }

    const showDirect = Boolean(askResult?.answer);
    if (!results.length && !showDirect && !askResult?.error && !unfollowed.length) {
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
                        {results.length} match{results.length === 1 ? "" : "es"}
                        {unfollowed.length ? ` · ${unfollowed.length} not followed` : ""}
                        {groupedCount > 0 ? ` (${totalLines} lines, ${groupedCount} grouped)` : ""}
                        {query ? ` for “${query}”` : ""}
                        {showSoundBridges ? ` · ${relation}` : ""}
                    </>
                    )}
            </div>
            <div className="flex-1 overflow-y-auto px-3 pb-3 space-y-3">
                {askResult?.error ? (
                    <p className="text-sm text-red-400">{askResult.error}</p>
                ) : null}
                {showDirect && !results.length ? (
                    <div className="rounded border border-teal-800/60 px-3 py-2">
                        <p className="text-sm leading-relaxed whitespace-pre-wrap">{askResult?.answer}</p>
                    </div>
                ) : null}

                {showSoundBridges && results.length > 0 && query ? (
                    <SoundSenseBridgePanel
                        ask={query}
                        relation={relation}
                        hits={results}
                        onTuneAsk={onTuneAsk}
                    />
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
                            onTuneAsk={onTuneAsk}
                            preferOrthogonalEcho={showSoundBridges}
                        />
                    );
                })}
            </div>
        </div>
    );
}
