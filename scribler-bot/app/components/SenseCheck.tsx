"use client";

/**
 * Check Sense — Calibrate-shaped, measure-only Sense@k on a pad file.
 * Does not Save-mix or change Research Ask ranking.
 */

import { useRef, useState } from "react";
import { TEAM_SHARING_UI } from "../teamSharing";

const LAST_CHECK_KEY = "scribler:sense_check:last";

export type SenseCheckSnapshot = {
    at: string;
    source: string;
    nAsks?: number;
    nRows?: number;
    similarMrr?: number | null;
    contraryMrr?: number | null;
    midBeatRate?: number | null;
    nTestAsks?: number;
};

export function loadLastSenseCheck(): SenseCheckSnapshot | null {
    if (typeof window === "undefined") return null;
    try {
        const raw = localStorage.getItem(LAST_CHECK_KEY);
        if (!raw) return null;
        return JSON.parse(raw) as SenseCheckSnapshot;
    } catch {
        return null;
    }
}

function saveLastSenseCheck(snap: SenseCheckSnapshot) {
    localStorage.setItem(LAST_CHECK_KEY, JSON.stringify(snap));
}

type Report = {
    ok?: boolean;
    error?: string;
    source?: string;
    inventory?: {
        n_rows?: number;
        n_asks?: number;
        by_relation?: Record<string, number>;
    };
    split?: {
        policy?: string;
        n_train_asks?: number;
        n_test_asks?: number;
    };
    similar?: { n_scored?: number; n_queries?: number; metrics?: Record<string, number> };
    similar_all_asks?: {
        n_scored?: number;
        metrics?: Record<string, number>;
        MRR_ci95?: number[] | null;
    };
    contrary?: {
        headline_metric?: string;
        axis_separation?: {
            n_asks_with_both_axes?: number;
            n_similar_closer_than_contrary?: number;
            rate_similar_beats_contrary?: number;
            mean_gap_similar_minus_contrary?: number;
            note?: string;
        };
        pair_class_separation?: {
            n_similar_pairs?: number;
            n_contrary_pairs?: number;
            mean_similar_cosine?: number;
            mean_contrary_cosine?: number;
            mean_gap?: number;
            rate_similar_pair_beats_contrary_pair?: number;
            mean_gap_ci95?: number[] | null;
            strata?: Record<
                string,
                {
                    n_similar_pairs?: number;
                    n_contrary_pairs?: number;
                    mean_similar_cosine?: number | null;
                    mean_contrary_cosine?: number | null;
                    mean_gap?: number;
                    mean_gap_ci95?: number[] | null;
                }
            >;
            note?: string;
        };
        legacy_farthest_proxy?: {
            n_scored?: number;
            n_queries?: number;
            metrics?: Record<string, number>;
            note?: string;
        };
    };
    hard_negatives?: {
        rate_beaten_by_mid?: number;
        n_first_gold_beaten_by_mid_cosine?: number;
        n_queries_scored?: number;
        note?: string;
    };
    headline?: Record<string, unknown>;
    judge?: string;
    skipped?: string;
    changes_research?: boolean;
};

type Props = {
    onBack: () => void;
    onGoPad?: () => void;
};

export default function SenseCheck({ onBack, onGoPad }: Props) {
    const fileRef = useRef<HTMLInputElement>(null);
    const [file, setFile] = useState<File | null>(null);
    const [busy, setBusy] = useState<"baseline" | "upload" | "inventory" | null>(
        null
    );
    const [error, setError] = useState("");
    const [report, setReport] = useState<Report | null>(null);

    const run = async (mode: "baseline" | "upload" | "inventory") => {
        setError("");
        setBusy(mode === "inventory" ? "inventory" : mode);
        try {
            const fd = new FormData();
            if (mode === "baseline" || mode === "inventory") {
                fd.append("use_baseline", "true");
            } else {
                if (!file) {
                    setError("Choose a sense_pad.jsonl from Create Data → Sense pad first.");
                    setBusy(null);
                    return;
                }
                fd.append("file", file);
            }
            if (mode === "inventory") {
                fd.append("skip_embed", "true");
            }
            const res = await fetch("/api/scriblerus/sense/pad-eval", {
                method: "POST",
                body: fd,
            });
            const data = (await res.json().catch(() => ({}))) as Report & {
                detail?: string;
            };
            if (!res.ok) {
                setError(
                    typeof data.detail === "string"
                        ? data.detail
                        : data.error || `Sense check failed (${res.status})`
                );
                setReport(null);
                return;
            }
            setReport(data);
            if (data.ok !== false && !data.skipped) {
                const inv = data.inventory || {};
                const head = data.headline || {};
                saveLastSenseCheck({
                    at: new Date().toISOString(),
                    source: String(data.source || mode),
                    nAsks: inv.n_asks,
                    nRows: inv.n_rows,
                    similarMrr:
                        typeof head.similar_MRR === "number"
                            ? head.similar_MRR
                            : data.similar?.metrics?.MRR ?? null,
                    contraryMrr:
                        typeof head.contrary_pair_rate === "number"
                            ? head.contrary_pair_rate
                            : typeof head.contrary_axis_rate === "number"
                              ? head.contrary_axis_rate
                              : data.contrary?.pair_class_separation
                                    ?.rate_similar_pair_beats_contrary_pair ??
                                data.contrary?.axis_separation
                                    ?.rate_similar_beats_contrary ??
                                null,
                    midBeatRate:
                        typeof head.mid_cosine_beat_rate === "number"
                            ? head.mid_cosine_beat_rate
                            : data.hard_negatives?.rate_beaten_by_mid ?? null,
                    nTestAsks:
                        typeof head.n_test_asks === "number"
                            ? head.n_test_asks
                            : data.split?.n_test_asks,
                });
            }
        } catch (e: unknown) {
            setError(e instanceof Error ? e.message : "Sense check failed.");
            setReport(null);
        } finally {
            setBusy(null);
        }
    };

    const m = (block?: Report["similar"]) => block?.metrics || {};

    return (
        <div className="train-shell desk-scroll text-sm">
            <div className="train-shell-nav">
                <button type="button" onClick={onBack}>
                    ← Research
                </button>
                <h1 className="train-shell-title">Check Sense</h1>
            </div>

            <div className="flex flex-col gap-3 max-w-3xl pb-8">
                <section className="train-panel space-y-3">
                    <p className="train-panel-kicker">Measure only</p>
                    <p className="text-[0.72rem] leading-relaxed opacity-70">
                        Run Sense@k on a Sense pad file{TEAM_SHARING_UI ? " (or the team baseline)" : ""}. This
                        reports whether stock MiniLM finds your Similar / Contrary
                        passages for held-out Asks. It does <strong>not</strong> change
                        Research ranking — unlike Calibrate Sound → Save mix.
                    </p>
                    <p className="text-[0.72rem] leading-relaxed opacity-70">
                        Mark examples in Create Data → Sense pad, download the file,
                        then check here. Figures stay simple until both Sound (Save
                        mix) and Sense (this check) look trustworthy.
                    </p>
                    {onGoPad ? (
                        <button type="button" className="train-chip" onClick={onGoPad}>
                            Open Sense pad →
                        </button>
                    ) : null}
                </section>

                <section className="train-panel space-y-3">
                    <p className="train-panel-kicker">Your pad file</p>
                    <input
                        ref={fileRef}
                        type="file"
                        accept=".jsonl,.json,application/jsonl,application/json"
                        className="block w-full text-xs file:mr-3 file:py-1.5 file:px-3 file:border file:border-[rgba(30,176,185,0.4)] file:bg-transparent file:text-[inherit] file:rounded-sm"
                        onChange={(e) => {
                            setFile(e.target.files?.[0] ?? null);
                            setError("");
                        }}
                    />
                    {file ? (
                        <p className="text-[0.72rem] opacity-60 font-mono truncate">
                            {file.name}
                        </p>
                    ) : TEAM_SHARING_UI ? (
                        <p className="text-[0.72rem] opacity-50">
                            Or score the team pad without uploading.
                        </p>
                    ) : (
                        <p className="text-[0.72rem] opacity-50">
                            Choose a pad file to score.
                        </p>
                    )}

                    <div className="space-y-3">
                        {TEAM_SHARING_UI ? (
                        <div className="flex flex-wrap items-center gap-2">
                            <button
                                type="button"
                                className="train-save"
                                disabled={busy !== null}
                                onClick={() => void run("baseline")}
                            >
                                {busy === "baseline" ? "Measuring…" : "Score the team pad"}
                            </button>
                            <span className="text-[0.68rem] opacity-55 leading-snug">
                                Uses the shared example pad; no upload needed.
                            </span>
                        </div>
                        ) : null}
                        <div className="flex flex-wrap items-center gap-2">
                            <button
                                type="button"
                                className="train-save"
                                disabled={busy !== null || !file}
                                onClick={() => void run("upload")}
                            >
                                {busy === "upload" ? "Measuring…" : "Score my file"}
                            </button>
                            <span className="text-[0.68rem] opacity-55 leading-snug">
                                Uses the pad file you chose above.
                            </span>
                        </div>
                    </div>
                    {error ? (
                        <p className="text-xs text-amber-200/90 leading-snug">{error}</p>
                    ) : null}
                </section>

                {report ? (
                    <section className="train-panel space-y-3">
                        <p className="train-panel-kicker">Results</p>
                        {report.inventory ? (
                            <p className="text-[0.78rem] leading-relaxed">
                                You marked {report.inventory.n_rows} passages across{" "}
                                {report.inventory.n_asks} Asks
                                {report.inventory.by_relation
                                    ? `: ${report.inventory.by_relation.similar ?? 0} Similar and ${report.inventory.by_relation.opposite ?? 0} Contrary.`
                                    : "."}
                            </p>
                        ) : null}
                        {report.skipped ? (
                            <p className="text-[0.78rem]">
                                This was an inventory check only, so nothing was scored.
                            </p>
                        ) : null}
                        {!report.skipped && report.similar ? (
                            <div className="text-[0.78rem] leading-relaxed space-y-2">
                                <p className="opacity-80">
                                    For each Ask, the embedding model ranks every marked passage in the pad. The
                                    bars show how highly your Similar passage ranks. All scores run from 0 to 1,
                                    and higher is better.
                                </p>
                                {(
                                    [
                                        ["First-rank score (MRR)", m(report.similar).MRR],
                                        ["Found in the top 5", m(report.similar)["Recall@5"]],
                                        ["Found in the top 10", m(report.similar)["Recall@10"]],
                                    ] as [string, number | undefined][]
                                ).map(([label, v]) => (
                                    <div key={label} className="flex items-center gap-2">
                                        <span className="w-40 shrink-0">{label}</span>
                                        <span className="h-2 flex-1 rounded bg-white/10">
                                            <span
                                                className="block h-2 rounded bg-teal-400/80"
                                                style={{ width: `${Math.round((v ?? 0) * 100)}%` }}
                                            />
                                        </span>
                                        <span className="w-10 text-right tabular-nums">{v ?? "—"}</span>
                                    </div>
                                ))}
                                <p className="opacity-60">
                                    Scored on {report.similar.n_scored} held-out Asks.
                                    {report.similar_all_asks?.metrics
                                        ? ` Across all ${report.similar_all_asks.n_scored} Asks the first-rank score is ${report.similar_all_asks.metrics.MRR ?? "—"}.`
                                        : ""}
                                </p>
                                {report.contrary?.pair_class_separation ? (
                                    <p>
                                        Passages you marked Similar sit closer to their Ask than passages you
                                        marked Contrary: the average similarity is{" "}
                                        {report.contrary.pair_class_separation.mean_similar_cosine} against{" "}
                                        {report.contrary.pair_class_separation.mean_contrary_cosine}. A Similar
                                        passage scored higher in{" "}
                                        {(
                                            (report.contrary.pair_class_separation
                                                .rate_similar_pair_beats_contrary_pair ?? 0) * 100
                                        ).toFixed(0)}
                                        % of pairs. This gap is expected, so it shows that the model separates
                                        the two kinds of passage but not that it finds Contrary passages.
                                    </p>
                                ) : null}
                                <p className="opacity-60">
                                    To test whether Research finds your marked passages in the whole corpus,
                                    including Contrary, run the pipeline eval from the command line. It writes a
                                    chart report. The command is in TOOL_METHODS.md.
                                </p>
                            </div>
                        ) : null}
                        {report.error ? (
                            <p className="text-xs text-amber-200/90">{report.error}</p>
                        ) : null}
                    </section>
                ) : null}
            </div>
        </div>
    );
}
