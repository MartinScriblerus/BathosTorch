"use client";

/**
 * Calibrate Sound
 *
 * Feed ScansionDesk corpus.jsonl → annotate + pairs + Sound weight blend →
 * active round for Train smoke-tests. Sense (MiniLM Ask) is untouched.
 * Research Explore sound keeps the legacy poetic scorer.
 *
 * Prefs key: localStorage `scribler:train:prefs`
 */

import { useEffect, useMemo, useRef, useState } from "react";
import { CircularProgress } from "@mui/material";
import { API_BASE_URL } from "../constants";
import { streamTrainIngest, type TrainProgressEvent } from "../utils/utils";
import TrainFlowNote from "./TrainFlowNote";
import SoundMethodPriors from "./SoundMethodPriors";

export type TrainChannel = "sense" | "sound" | "both";

export type TrainPrefs = {
    channel: TrainChannel;
    axes: Record<string, boolean>;
    soundWeights: {
        rhyme: number;
        partial_phone: number;
        meter: number;
    };
    exposeInResearch: boolean;
    ollamaMotifHud: boolean;
    /** Last ingested round id from the API */
    activeRoundId?: string;
    lastUpdated?: string;
};

export const TRAIN_PREFS_KEY = "scribler:train:prefs";

/** Legacy axis keys may still sit in localStorage; UI no longer edits them here. */
const DEFAULT_PREFS: TrainPrefs = {
    channel: "sound",
    axes: {},
    soundWeights: { rhyme: 55, partial_phone: 25, meter: 20 },
    exposeInResearch: true,
    ollamaMotifHud: true,
};

const TRAIN_PHASES = [
    { id: "save", label: "Save upload" },
    { id: "annotate", label: "Annotate phones" },
    { id: "pairs", label: "Build pairs" },
    { id: "calibrate", label: "Calibrate + eval" },
    { id: "done", label: "Active" },
] as const;

export function loadTrainPrefs(): TrainPrefs {
    if (typeof window === "undefined") return DEFAULT_PREFS;
    try {
        const raw = localStorage.getItem(TRAIN_PREFS_KEY);
        if (!raw) return DEFAULT_PREFS;
        const parsed = JSON.parse(raw);
        return {
            ...DEFAULT_PREFS,
            ...parsed,
            axes: { ...DEFAULT_PREFS.axes, ...(parsed.axes || {}) },
            soundWeights: { ...DEFAULT_PREFS.soundWeights, ...(parsed.soundWeights || {}) },
        };
    } catch {
        return DEFAULT_PREFS;
    }
}

function saveTrainPrefs(prefs: TrainPrefs) {
    const next = { ...prefs, lastUpdated: new Date().toISOString() };
    localStorage.setItem(TRAIN_PREFS_KEY, JSON.stringify(next));
    return next;
}

type ActiveRound = {
    round_id?: string;
    created_at?: string;
    source_filename?: string;
    sound_weights?: { rhyme?: number; partial_phone?: number; meter?: number };
    positive_sound_pairs?: number;
    how_searches_feel?: string;
    annotate?: { annotated?: boolean; note?: string };
    build?: { sound_pairs?: number; lines?: number; links?: number; out?: string };
    test_seed_lines?: { text?: string; poem_id?: string }[];
    out_dir?: string;
    input_counts?: { lines?: number; links?: number; total?: number };
    split?: {
        policy?: string;
        n_train?: number;
        n_test?: number;
        chicago_prior?: number;
        chicago_note?: string;
    };
    eval_sound?: {
        headline?: {
            winner?: string;
            ranked_by_MRR?: {
                policy?: string;
                MRR?: number;
                "Recall@1"?: number;
                "Recall@3"?: number;
                "Recall@5"?: number;
                "Recall@10"?: number;
                MAP?: number;
            }[];
            sense_strata_MRR?: Record<string, { MRR?: number; n?: number }>;
            rhyme_rarity_MRR?: Record<string, { MRR?: number; n?: number }>;
        };
        corpus_headline?: { winner?: string };
        primary_pool?: string;
        split?: { policy?: string; n_test_queries?: number };
        policies?: Record<string, { metrics?: Record<string, number>; n_queries?: number }>;
        error?: string;
    };
    eval_cross?: {
        headline?: {
            sense_MRR_on_sound_gold?: number;
            sound_MRR_on_sound_gold?: number;
            channels_look_separate?: boolean;
            sense_lift_verdict?: string;
        };
        sense_lift?: {
            available?: boolean;
            verdict?: string;
            note?: string;
            delta_MRR_calibrated_minus_sense?: number;
            n_sense_pairs?: number;
            n_primary?: number;
            n_external?: number;
            sense_only?: { metrics?: { MRR?: number } };
        };
        error?: string;
    };
};

type SmokeResult = {
    ok?: boolean;
    seed?: string;
    hit_count?: number;
    hits?: { text?: string; score?: number; work_title?: string }[];
    feel?: string;
    endpoint?: string;
    script?: string;
    error?: string;
    sound_weights?: Record<string, number>;
    sound_weights_applied?: Record<string, number>;
    sound_weights_source?: string;
};

type TrainLogEntry = {
    preview: string;
    phase?: string;
    detail?: string;
    pct?: number;
};

type MergePart = {
    key: string;
    name: string;
    lines: number;
    links: number;
    poems: string[];
    text: string;
};

function parseJsonlStats(text: string): {
    lines: number;
    links: number;
    poems: string[];
    normalized: string;
} {
    const poems = new Set<string>();
    let lines = 0;
    let links = 0;
    const out: string[] = [];
    for (const raw of text.split(/\r?\n/)) {
        const row = raw.trim();
        if (!row) continue;
        try {
            const obj = JSON.parse(row);
            const rt = obj?.record_type;
            if (rt === "line") {
                lines += 1;
                if (obj.poem_id) poems.add(String(obj.poem_id));
            } else if (rt === "link") {
                links += 1;
            }
            out.push(JSON.stringify(obj));
        } catch {
            /* skip bad line */
        }
    }
    return {
        lines,
        links,
        poems: [...poems],
        normalized: out.length ? out.join("\n") + "\n" : "",
    };
}

function collidingPoemIds(parts: MergePart[]): string[] {
    const seen = new Map<string, number>();
    for (const p of parts) {
        for (const id of p.poems) {
            seen.set(id, (seen.get(id) || 0) + 1);
        }
    }
    return [...seen.entries()].filter(([, n]) => n > 1).map(([id]) => id);
}

const HOW_TO = [
    {
        title: "1 · Mark & download",
        body: "Create Dataset: scan a poem, add sound links (rhyme, echo, meter), then Download corpus.jsonl.",
    },
    {
        title: "2 · Calibrate here",
        body: "Upload one or more JSONL exports (merge in the browser), then Run calibration. Pipeline: save → phones → pairs → Sound blend weights.",
    },
    {
        title: "3 · Smoke-test",
        body: "Smoke-test applies this round’s weights. Research Explore sound does not — it keeps the legacy poetic scorer.",
    },
    {
        title: "4 · Research",
        body: "Back in Research, Explore sound on a hit (legacy poetic). Sense Ask stays MiniLM. Bridge Sense from a sound neighbor when you want parallels.",
    },
] as const;

function TrainLiveDesk({
    live,
    log,
    pct,
    phase,
}: {
    live: string;
    log: TrainLogEntry[];
    pct: number;
    phase?: string;
}) {
    const cur = TRAIN_PHASES.findIndex((p) => p.id === (phase || ""));
    return (
        <section className="train-panel space-y-3" aria-live="polite">
            <p className="train-panel-kicker">Calibration live desk</p>
            <div className="flex items-start gap-2">
                <CircularProgress size={16} className="mt-0.5" />
                <div className="min-w-0 flex-1">
                    <p className="text-sm" style={{ color: "#e8ecf4" }}>
                        {live || "Starting…"}
                    </p>
                    <p className="text-[0.7rem] opacity-55 mt-1">
                        Reweighting rhyme / partial-phone / meter from your labeled pairs — not
                        neural epochs. Sense Ask stays MiniLM.
                    </p>
                </div>
            </div>
            <div className="flex gap-0.5" aria-hidden>
                {TRAIN_PHASES.map((p, i) => (
                    <div
                        key={p.id}
                        className="h-1.5 flex-1 rounded-sm"
                        title={p.label}
                        style={{
                            background:
                                i <= cur
                                    ? "rgba(45, 212, 191, 0.75)"
                                    : "rgba(255,255,255,0.08)",
                        }}
                    />
                ))}
            </div>
            <div className="flex justify-between text-[10px] opacity-45 uppercase tracking-wide">
                {TRAIN_PHASES.map((p) => (
                    <span key={p.id}>{p.label}</span>
                ))}
            </div>
            <div
                className="h-1.5 rounded-sm overflow-hidden"
                style={{ background: "rgba(255,255,255,0.08)" }}
            >
                <div
                    className="h-full transition-all duration-300"
                    style={{
                        width: `${Math.max(4, Math.min(100, pct))}%`,
                        background: "rgba(45, 212, 191, 0.85)",
                    }}
                />
            </div>
            {log.length > 0 ? (
                <ol className="space-y-1 max-h-36 overflow-y-auto">
                    {[...log].reverse().slice(0, 10).map((entry, i) => (
                        <li key={`${entry.preview}-${i}`} className="text-[11px] leading-snug opacity-65">
                            <span className="opacity-90">{entry.preview}</span>
                            {entry.detail ? (
                                <span className="block opacity-45 mt-0.5">{entry.detail}</span>
                            ) : null}
                        </li>
                    ))}
                </ol>
            ) : null}
        </section>
    );
}

export default function TrainFineTune({
    onBack,
    onTryInResearch,
}: {
    onBack: () => void;
    /** Jump to Research with a Sound seed from this round (optional). */
    onTryInResearch?: (seed: string) => void;
}) {
    const [prefs, setPrefs] = useState<TrainPrefs>(DEFAULT_PREFS);
    const [saved, setSaved] = useState("");
    const [mergeParts, setMergeParts] = useState<MergePart[]>([]);
    const [busy, setBusy] = useState<"ingest" | "test" | null>(null);
    const [ingestError, setIngestError] = useState("");
    const [active, setActive] = useState<ActiveRound | null>(null);
    const [smoke, setSmoke] = useState<SmokeResult | null>(null);
    const [senseExportNote, setSenseExportNote] = useState("");
    const [trainLive, setTrainLive] = useState("");
    const [trainLog, setTrainLog] = useState<TrainLogEntry[]>([]);
    const [trainPct, setTrainPct] = useState(0);
    const [trainPhase, setTrainPhase] = useState<string | undefined>();
    const fileRef = useRef<HTMLInputElement>(null);

    const mergeStats = useMemo(() => {
        const lines = mergeParts.reduce((n, p) => n + p.lines, 0);
        const links = mergeParts.reduce((n, p) => n + p.links, 0);
        const poems = new Set(mergeParts.flatMap((p) => p.poems));
        const collisions = collidingPoemIds(mergeParts);
        return { lines, links, poems: poems.size, collisions };
    }, [mergeParts]);

    const mergedFile = useMemo(() => {
        if (!mergeParts.length) return null;
        const body = mergeParts.map((p) => p.text.replace(/\s+$/, "")).filter(Boolean).join("\n") + "\n";
        const stamp = new Date().toISOString().slice(0, 10);
        const name =
            mergeParts.length === 1
                ? mergeParts[0].name.replace(/\.(json|jsonl)$/i, "") + ".jsonl"
                : `corpus-merged-${mergeParts.length}works-${stamp}.jsonl`;
        return new File([body], name, { type: "application/jsonl" });
    }, [mergeParts]);

    const addFiles = async (list: FileList | File[] | null) => {
        if (!list || !list.length) return;
        setIngestError("");
        const incoming = Array.from(list);
        const next: MergePart[] = [...mergeParts];
        for (const f of incoming) {
            if (next.some((p) => p.name === f.name && p.key.startsWith(f.name))) {
                // allow same name from re-pick by keying with size+lastModified
            }
            try {
                const text = await f.text();
                const stats = parseJsonlStats(text);
                if (!stats.normalized) {
                    setIngestError(`No valid JSONL rows in ${f.name}`);
                    continue;
                }
                next.push({
                    key: `${f.name}-${f.size}-${f.lastModified}-${Math.random().toString(36).slice(2, 7)}`,
                    name: f.name,
                    lines: stats.lines,
                    links: stats.links,
                    poems: stats.poems,
                    text: stats.normalized,
                });
            } catch {
                setIngestError(`Could not read ${f.name}`);
            }
        }
        setMergeParts(next);
        if (fileRef.current) fileRef.current.value = "";
    };

    const removePart = (key: string) => {
        setMergeParts((prev) => prev.filter((p) => p.key !== key));
    };

    const clearParts = () => {
        setMergeParts([]);
        setIngestError("");
        if (fileRef.current) fileRef.current.value = "";
    };

    const downloadMerged = () => {
        if (!mergedFile) return;
        const url = URL.createObjectURL(mergedFile);
        const a = document.createElement("a");
        a.href = url;
        a.download = mergedFile.name;
        a.click();
        URL.revokeObjectURL(url);
    };

    const refreshStatus = async () => {
        try {
            const origin = window.location.origin;
            const res = await fetch(new URL(API_BASE_URL + "scriblerus/train/status", origin));
            const data = await res.json();
            if (data?.active) {
                setActive(data);
            } else {
                setActive(null);
            }
        } catch {
            /* API may be down while editing UI */
        }
    };

    useEffect(() => {
        setPrefs(loadTrainPrefs());
        refreshStatus();
    }, []);

    const update = (patch: Partial<TrainPrefs>) => {
        setPrefs((prev) => ({ ...prev, ...patch }));
        setSaved("");
    };

    const persist = (nextPrefs?: TrainPrefs) => {
        const next = saveTrainPrefs(nextPrefs ?? prefs);
        setPrefs(next);
        setSaved("Stored in this browser.");
        // Push slider blend into active_round for Train smoke-tests.
        if (next.exposeInResearch && active) {
            const origin = window.location.origin;
            fetch(new URL(API_BASE_URL + "scriblerus/train/weights", origin), {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(next.soundWeights),
            })
                .then(async (res) => {
                    const data = await res.json().catch(() => ({}));
                    if (res.ok && data?.sound_weights) {
                        setActive((prev) =>
                            prev
                                ? {
                                      ...prev,
                                      sound_weights: data.sound_weights,
                                      how_searches_feel:
                                          data.how_searches_feel || prev.how_searches_feel,
                                  }
                                : prev,
                        );
                        setSaved("Blend saved · pushed to active round.");
                    }
                })
                .catch(() => {
                    /* local prefs still saved */
                });
        }
        return next;
    };

    const applyRoundToPrefs = (round: ActiveRound) => {
        const w = round.sound_weights || {};
        setPrefs((prev) => {
            const next: TrainPrefs = {
                ...prev,
                activeRoundId: round.round_id,
                soundWeights: {
                    rhyme: Number(w.rhyme ?? prev.soundWeights.rhyme),
                    partial_phone: Number(w.partial_phone ?? prev.soundWeights.partial_phone),
                    meter: Number(w.meter ?? prev.soundWeights.meter),
                },
                exposeInResearch: true,
            };
            return saveTrainPrefs(next);
        });
        setSaved("Round weights stored — Sound search will use them.");
    };

    const applyProgress = (ev: TrainProgressEvent) => {
        const preview = (ev.preview || "").trim();
        if (preview) setTrainLive(preview);
        if (ev.phase) setTrainPhase(ev.phase);
        if (typeof ev.pct === "number") setTrainPct(ev.pct);
        if (preview) {
            setTrainLog((prev) => {
                const last = prev[prev.length - 1];
                if (last && last.preview === preview) return prev;
                const next = [
                    ...prev,
                    {
                        preview,
                        phase: ev.phase,
                        detail: typeof ev.detail === "string" ? ev.detail : undefined,
                        pct: ev.pct,
                    },
                ];
                return next.length > 24 ? next.slice(-24) : next;
            });
        }
    };

    const runIngest = async () => {
        if (!mergedFile) {
            setIngestError("Add one or more corpus.jsonl exports from Create Dataset.");
            return;
        }
        if (mergeStats.collisions.length) {
            setIngestError(
                `Same poem_id in more than one file (${mergeStats.collisions.slice(0, 3).join(", ")}). Rename or re-export so works stay distinct, or remove the duplicate.`,
            );
            return;
        }
        setBusy("ingest");
        setIngestError("");
        setSmoke(null);
        setTrainLive("Starting training round…");
        setTrainLog([]);
        setTrainPct(2);
        setTrainPhase("save");
        try {
            const data = (await streamTrainIngest(mergedFile, applyProgress)) as ActiveRound;
            setActive(data);
            applyRoundToPrefs(data);
            setTrainPhase("done");
            setTrainPct(100);
        } catch (e: any) {
            setIngestError(e?.message || "Ingest failed — is the API running?");
            setTrainLive("");
        } finally {
            setBusy(null);
        }
    };

    const runTest = async () => {
        setBusy("test");
        setIngestError("");
        try {
            const origin = window.location.origin;
            const res = await fetch(new URL(API_BASE_URL + "scriblerus/train/test", origin), {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ query: null }),
            });
            const data = await res.json().catch(() => ({}));
            if (!res.ok) {
                throw new Error(
                    typeof data?.detail === "string" ? data.detail : `Test failed (${res.status})`,
                );
            }
            setSmoke(data);
        } catch (e: any) {
            setSmoke({ ok: false, error: e?.message || "Test failed" });
        } finally {
            setBusy(null);
        }
    };

    const trySeed =
        smoke?.seed ||
        active?.test_seed_lines?.[0]?.text ||
        "";

    return (
        <div className="train-shell overflow-y-auto text-sm">
            <div className="train-shell-nav">
                <button type="button" onClick={onBack}>
                    ← Research
                </button>
                <h1 className="train-shell-title">Calibrate Sound</h1>
            </div>

            <TrainFlowNote />

            <div className="flex flex-col gap-3 max-w-3xl pb-8">
                <SoundMethodPriors />

                <section className="train-panel space-y-3">
                    <p className="train-panel-kicker">
                        Upload ScansionDesk JSONL → Sound blend for Train smoke-tests
                    </p>
                    <ol className="space-y-2.5">
                        {HOW_TO.map((step) => (
                            <li key={step.title} className="leading-snug">
                                <p className="text-[0.8rem] font-medium" style={{ color: "#e8ecf4" }}>
                                    {step.title}
                                </p>
                                <p className="text-[0.72rem] opacity-65 mt-0.5">{step.body}</p>
                            </li>
                        ))}
                    </ol>
                    <p className="text-[0.68rem] opacity-50 border-t border-[rgba(212,175,110,0.15)] pt-2 font-mono leading-snug">
                        This is weight calibration from your labeled pairs — not neural epochs.
                        Research Explore sound uses the legacy poetic scorer; Train smoke-test
                        can apply active_round.json.
                    </p>
                </section>

                <section className="train-panel space-y-3">
                    <p className="train-panel-kicker">Feed Create Dataset JSONL</p>
                    <p className="text-[0.72rem] opacity-60 leading-relaxed">
                        Add one export, or several (one per work). They merge in the browser into a
                        single corpus for this round — same as{" "}
                        <span className="font-mono opacity-80">cat a.jsonl b.jsonl</span>.
                    </p>
                    <input
                        ref={fileRef}
                        type="file"
                        multiple
                        accept=".jsonl,.json,application/jsonl,application/json"
                        className="block w-full text-xs file:mr-3 file:py-1.5 file:px-3 file:border file:border-[rgba(212,175,110,0.4)] file:bg-transparent file:text-[inherit] file:rounded-sm"
                        onChange={(e) => {
                            void addFiles(e.target.files);
                        }}
                    />
                    {mergeParts.length > 0 ? (
                        <ul className="space-y-1.5">
                            {mergeParts.map((p) => (
                                <li
                                    key={p.key}
                                    className="flex items-start gap-2 text-[0.72rem] leading-snug border-l-2 pl-2"
                                    style={{ borderColor: "rgba(212,175,110,0.35)" }}
                                >
                                    <div className="min-w-0 flex-1">
                                        <p className="opacity-90 truncate font-mono text-[0.68rem]">
                                            {p.name}
                                        </p>
                                        <p className="opacity-50 mt-0.5">
                                            {p.lines} lines · {p.links} links
                                            {p.poems.length
                                                ? ` · ${p.poems.length} poem_id(s): ${p.poems.slice(0, 3).join(", ")}${p.poems.length > 3 ? "…" : ""}`
                                                : ""}
                                        </p>
                                    </div>
                                    <button
                                        type="button"
                                        className="train-chip shrink-0"
                                        disabled={busy === "ingest"}
                                        onClick={() => removePart(p.key)}
                                    >
                                        Remove
                                    </button>
                                </li>
                            ))}
                        </ul>
                    ) : null}
                    {mergeParts.length > 0 ? (
                        <p className="text-[0.7rem] opacity-55">
                            Merged upload:{" "}
                            <span className="font-mono opacity-80">{mergedFile?.name}</span> ·{" "}
                            {mergeStats.lines} lines · {mergeStats.links} links ·{" "}
                            {mergeStats.poems} work(s)
                        </p>
                    ) : null}
                    {mergeStats.collisions.length > 0 ? (
                        <p className="text-xs text-amber-200/90 leading-snug">
                            Warning: poem_id appears in more than one file (
                            {mergeStats.collisions.join(", ")}). Links may mix across works —
                            remove a duplicate or re-export with distinct ids before running.
                        </p>
                    ) : null}
                    <div className="flex flex-wrap gap-2 items-center">
                        <button
                            type="button"
                            className="train-save"
                            disabled={busy === "ingest" || !mergedFile}
                            onClick={runIngest}
                        >
                            {busy === "ingest" ? "Running…" : "Run calibration"}
                        </button>
                        <button
                            type="button"
                            className="train-chip"
                            disabled={!mergedFile || busy === "ingest"}
                            onClick={downloadMerged}
                        >
                            Download merged JSONL
                        </button>
                        <button
                            type="button"
                            className="train-chip"
                            disabled={!mergeParts.length || busy === "ingest"}
                            onClick={clearParts}
                        >
                            Clear list
                        </button>
                        <button
                            type="button"
                            className="train-chip"
                            disabled={busy !== null || !active}
                            onClick={runTest}
                        >
                            {busy === "test" ? "Testing…" : "Smoke-test Sound"}
                        </button>
                        <button type="button" className="train-chip" onClick={onBack}>
                            Open Search
                        </button>
                    </div>
                    {ingestError ? (
                        <p className="text-xs text-red-300/90">{ingestError}</p>
                    ) : null}
                </section>

                {busy === "ingest" || trainLog.length > 0 ? (
                    <TrainLiveDesk
                        live={trainLive}
                        log={trainLog}
                        pct={trainPct}
                        phase={trainPhase}
                    />
                ) : null}

                {active ? (
                    <section className="train-panel space-y-2">
                        <p className="train-panel-kicker">Active round (wired into Sound)</p>
                        <p className="text-xs font-mono opacity-80">{active.round_id}</p>
                        <p className="text-[0.72rem] opacity-65 leading-relaxed">
                            {active.source_filename} ·{" "}
                            {active.positive_sound_pairs ?? "n/a"} positive Sound pairs · lines{" "}
                            {active.build?.lines ?? active.input_counts?.lines ?? "n/a"} · links{" "}
                            {active.build?.links ?? active.input_counts?.links ?? "n/a"}
                        </p>
                        {active.annotate?.note ? (
                            <p className="text-[0.7rem] opacity-50">{active.annotate.note}</p>
                        ) : null}
                        {active.sound_weights ? (
                            <div className="space-y-1.5 pt-1">
                                <p className="text-[0.72rem] opacity-70">
                                    Sound blend — how ranking weighs each cue
                                </p>
                                {(
                                    [
                                        ["rhyme", "Rhyme / echo", active.sound_weights.rhyme],
                                        [
                                            "partial_phone",
                                            "Assonance / consonance",
                                            active.sound_weights.partial_phone,
                                        ],
                                        ["meter", "Meter / stress", active.sound_weights.meter],
                                    ] as const
                                ).map(([key, label, val]) => (
                                    <div key={key} className="flex items-center gap-2">
                                        <span className="text-[11px] w-36 shrink-0 opacity-70">
                                            {label}
                                        </span>
                                        <span
                                            className="flex-1 h-1.5 rounded overflow-hidden"
                                            style={{ background: "rgba(255,255,255,0.08)" }}
                                        >
                                            <span
                                                className="block h-full"
                                                style={{
                                                    width: `${Math.max(4, Number(val) || 0)}%`,
                                                    background: "rgba(45, 212, 191, 0.7)",
                                                }}
                                            />
                                        </span>
                                        <span className="text-[10px] opacity-50 w-8 text-right">
                                            {val}
                                        </span>
                                    </div>
                                ))}
                            </div>
                        ) : null}
                        <p className="text-[0.75rem] leading-relaxed" style={{ color: "#b8ebe4" }}>
                            {active.how_searches_feel}
                        </p>
                        {active.eval_sound?.headline?.ranked_by_MRR?.length ? (
                            <div className="space-y-2 pt-2 border-t border-[rgba(212,175,110,0.15)]">
                                <p className="train-panel-kicker">Sound@k holdout</p>
                                <p className="text-[0.68rem] opacity-55">
                                    Split: {active.split?.policy || active.eval_sound.split?.policy || "—"}
                                    {typeof active.split?.n_test === "number"
                                        ? ` · ${active.split.n_train} train / ${active.split.n_test} test positives`
                                        : ""}
                                    {active.split?.chicago_prior
                                        ? ` · Chicago AA prior ×${active.split.chicago_prior}`
                                        : ""}
                                </p>
                                <table className="w-full text-[0.7rem] opacity-85">
                                    <thead>
                                        <tr className="opacity-50 text-left">
                                            <th className="py-0.5 font-normal">Policy</th>
                                            <th className="py-0.5 font-normal">MRR</th>
                                            <th className="py-0.5 font-normal">R@1</th>
                                            <th className="py-0.5 font-normal">R@3</th>
                                            <th className="py-0.5 font-normal">R@5</th>
                                            <th className="py-0.5 font-normal">R@10</th>
                                        </tr>
                                    </thead>
                                    <tbody>
                                        {active.eval_sound.headline.ranked_by_MRR.map((row) => (
                                            <tr
                                                key={row.policy}
                                                className={
                                                    row.policy === active.eval_sound?.headline?.winner
                                                        ? "text-teal-200/90"
                                                        : ""
                                                }
                                            >
                                                <td className="py-0.5 font-mono">{row.policy}</td>
                                                <td className="py-0.5">{row.MRR ?? "—"}</td>
                                                <td className="py-0.5">{row["Recall@1"] ?? "—"}</td>
                                                <td className="py-0.5">{row["Recall@3"] ?? "—"}</td>
                                                <td className="py-0.5">{row["Recall@5"] ?? "—"}</td>
                                                <td className="py-0.5">{row["Recall@10"] ?? "—"}</td>
                                            </tr>
                                        ))}
                                    </tbody>
                                </table>
                                <p className="text-[0.65rem] opacity-45 leading-snug">
                                    Primary pool: same_poem (couplet-fair). MRR = 1/rank of first
                                    gold; Recall@k = gold coverage in top k (both ranked). R@10
                                    kept for false-positive audit. Winner by MRR then R@1/R@3.
                                </p>
                                {active.eval_sound.headline.sense_strata_MRR ? (
                                    <p className="text-[0.65rem] opacity-55 leading-snug">
                                        Sense strata MRR (gold vs seed):{" "}
                                        {Object.entries(
                                            active.eval_sound.headline.sense_strata_MRR,
                                        )
                                            .map(
                                                ([band, v]) =>
                                                    `${band} ${(v as { MRR?: number }).MRR ?? "—"}`,
                                            )
                                            .join(" · ")}
                                    </p>
                                ) : null}
                                {active.eval_sound.headline.rhyme_rarity_MRR ? (
                                    <p className="text-[0.65rem] opacity-55 leading-snug">
                                        Chicago rhyme rarity MRR:{" "}
                                        {Object.entries(
                                            active.eval_sound.headline.rhyme_rarity_MRR,
                                        )
                                            .map(
                                                ([band, v]) =>
                                                    `${band} ${(v as { MRR?: number }).MRR ?? "—"}`,
                                            )
                                            .join(" · ")}
                                    </p>
                                ) : null}
                            </div>
                        ) : null}
                        {active.eval_cross?.headline ? (
                            <div className="space-y-1.5 pt-2 border-t border-[rgba(212,175,110,0.15)]">
                                <p className="train-panel-kicker">Sense × Sound cross-check</p>
                                <p className="text-[0.72rem] opacity-70 leading-relaxed">
                                    Sense MRR on Sound gold:{" "}
                                    <span className="font-mono">
                                        {active.eval_cross.headline.sense_MRR_on_sound_gold ?? "—"}
                                    </span>
                                    {" · "}
                                    Sound MRR:{" "}
                                    <span className="font-mono">
                                        {active.eval_cross.headline.sound_MRR_on_sound_gold ?? "—"}
                                    </span>
                                    {active.eval_cross.headline.channels_look_separate
                                        ? " · channels look separate"
                                        : " · channels may overlap"}
                                </p>
                                <p className="text-[0.68rem] opacity-55 leading-snug">
                                    Separability should stay high (Sound@k ≫ Sense@k on rhyme gold).
                                    That is the dual-space check — Sound calibration must not look like Sense gains.
                                </p>
                                {active.eval_cross.sense_lift?.available ? (
                                    <p className="text-[0.72rem] opacity-75 leading-relaxed">
                                        Sense gold ({active.eval_cross.sense_lift.n_sense_pairs ?? "—"}
                                        {typeof active.eval_cross.sense_lift.n_primary === "number"
                                            ? ` · ${active.eval_cross.sense_lift.n_primary} primary`
                                            : ""}
                                        {typeof active.eval_cross.sense_lift.n_external === "number" &&
                                        active.eval_cross.sense_lift.n_external > 0
                                            ? ` · ${active.eval_cross.sense_lift.n_external} external`
                                            : ""}
                                        ): MiniLM MRR{" "}
                                        <span className="font-mono">
                                            {(
                                                active.eval_cross.sense_lift.sense_only?.metrics
                                                    ?.MRR ?? "—"
                                            ).toString()}
                                        </span>
                                        {" · "}
                                        fusion Δ{" "}
                                        <span className="font-mono">
                                            {active.eval_cross.sense_lift
                                                .delta_MRR_calibrated_minus_sense ?? "—"}
                                        </span>
                                        {" — "}
                                        {active.eval_cross.sense_lift.verdict ||
                                            active.eval_cross.headline.sense_lift_verdict}
                                    </p>
                                ) : (
                                    <p className="text-[0.68rem] opacity-55 leading-snug">
                                        Prosody→Sense lift needs Ask↔line sense_pairs.jsonl
                                        (ScansionDesk motif tags + Train export). Absent that,
                                        separability above is the honest cross-check.
                                    </p>
                                )}
                                <button
                                    type="button"
                                    className="train-save"
                                    onClick={async () => {
                                        setSenseExportNote("");
                                        try {
                                            const res = await fetch(
                                                `${API_BASE_URL}scriblerus/feedback/sense/export-pairs`,
                                                { method: "POST" }
                                            );
                                            const data = await res.json();
                                            if (!res.ok) {
                                                setSenseExportNote(
                                                    data?.detail || "Export failed"
                                                );
                                                return;
                                            }
                                            setSenseExportNote(
                                                `Wrote ${data.n_positive ?? 0} positive · ${data.n_primary ?? 0} primary → ${data.path}`
                                            );
                                        } catch (e: any) {
                                            setSenseExportNote(
                                                e?.message || "Export failed"
                                            );
                                        }
                                    }}
                                >
                                    Export Sense pairs from Research feedback
                                </button>
                                {senseExportNote ? (
                                    <p className="text-[0.65rem] font-mono opacity-55">
                                        {senseExportNote}
                                    </p>
                                ) : null}
                            </div>
                        ) : null}
                        {trySeed && onTryInResearch ? (
                            <button
                                type="button"
                                className="train-save mt-1"
                                onClick={() => onTryInResearch(trySeed)}
                            >
                                Try Sound in Research with this seed
                            </button>
                        ) : null}
                        {active.out_dir ? (
                            <p className="text-[0.65rem] font-mono opacity-50 break-all">
                                {active.out_dir}
                            </p>
                        ) : null}
                    </section>
                ) : (
                    <section className="train-panel">
                        <p className="text-[0.72rem] opacity-55">
                            No active round yet. Download JSONL from Create Dataset, then feed it
                            above.
                        </p>
                    </section>
                )}

                {smoke ? (
                    <section className="train-panel space-y-2">
                        <p className="train-panel-kicker">Smoke test result</p>
                        {smoke.error ? (
                            <p className="text-xs text-red-300/90">{smoke.error}</p>
                        ) : (
                            <>
                                <p className="text-[0.72rem] opacity-70">
                                    Seed: <span className="opacity-90">{smoke.seed}</span>
                                </p>
                                <p className="text-[0.7rem] opacity-50 font-mono">
                                    {smoke.script || smoke.endpoint}
                                </p>
                                {smoke.sound_weights_source ? (
                                    <p className="text-[0.7rem] opacity-60">
                                        Weights source: {smoke.sound_weights_source}
                                        {smoke.sound_weights_applied
                                            ? ` · rhyme ${smoke.sound_weights_applied.rhyme} / partial ${smoke.sound_weights_applied.partial_phone} / meter ${smoke.sound_weights_applied.meter}`
                                            : ""}
                                    </p>
                                ) : null}
                                <p className="text-[0.72rem] opacity-65">
                                    {smoke.hit_count ?? 0} Sound neighbor(s) — same path Explore
                                    sound uses.
                                </p>
                                <ul className="space-y-1.5">
                                    {(smoke.hits || []).map((h, i) => (
                                        <li
                                            key={i}
                                            className="text-[0.72rem] leading-snug opacity-80 border-l-2 pl-2"
                                            style={{ borderColor: "rgba(45,212,191,0.35)" }}
                                        >
                                            {h.text}
                                            {h.work_title ? (
                                                <span className="block text-[0.65rem] opacity-45 mt-0.5">
                                                    {h.work_title}
                                                    {typeof h.score === "number"
                                                        ? ` · ${h.score.toFixed(3)}`
                                                        : ""}
                                                </span>
                                            ) : null}
                                        </li>
                                    ))}
                                </ul>
                                {smoke.seed && onTryInResearch ? (
                                    <button
                                        type="button"
                                        className="train-chip"
                                        onClick={() => onTryInResearch(smoke.seed!)}
                                    >
                                        Open Research with this seed
                                    </button>
                                ) : null}
                            </>
                        )}
                    </section>
                ) : null}

                <section className="train-panel space-y-3">
                    <p className="train-panel-kicker">Sound blend (browser + active round)</p>
                    <p className="text-[0.72rem] opacity-60 leading-relaxed">
                        Hand-tune rhyme / partial-phone / meter. Save stores the blend on the
                        active round for Train smoke-tests. Research Explore sound keeps the
                        legacy poetic scorer unless you pass an explicit override.
                    </p>
                    <div className="space-y-2">
                        {(
                            [
                                ["rhyme", "Rhyme / echo"],
                                ["partial_phone", "Partial phone"],
                                ["meter", "Meter"],
                            ] as const
                        ).map(([key, label]) => (
                            <label key={key} className="flex items-center gap-2 text-[0.72rem]">
                                <span className="w-28 shrink-0 opacity-70">{label}</span>
                                <input
                                    type="range"
                                    min={0}
                                    max={100}
                                    value={prefs.soundWeights[key]}
                                    onChange={(e) =>
                                        update({
                                            soundWeights: {
                                                ...prefs.soundWeights,
                                                [key]: Number(e.target.value),
                                            },
                                        })
                                    }
                                    className="flex-1"
                                />
                                <span className="w-8 text-right opacity-50">
                                    {prefs.soundWeights[key]}
                                </span>
                            </label>
                        ))}
                    </div>
                    <div className="flex flex-wrap gap-2 items-center">
                        <button type="button" className="train-save" onClick={() => persist()}>
                            Save blend
                        </button>
                        {saved ? (
                            <span className="text-[0.7rem] opacity-55">{saved}</span>
                        ) : null}
                    </div>
                </section>
            </div>
        </div>
    );
}
