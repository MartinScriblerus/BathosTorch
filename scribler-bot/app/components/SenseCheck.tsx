"use client";

/**
 * Check Sense — Calibrate-shaped, measure-only Sense@k on a pad file.
 * Does not Save-mix or change Research Ask ranking.
 */

import { useRef, useState } from "react";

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
                        Run Sense@k on a Sense pad file (or the team baseline). This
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
                    ) : (
                        <p className="text-[0.72rem] opacity-50">
                            Or run on the team baseline without uploading.
                        </p>
                    )}

                    <div className="space-y-3">
                        <div className="flex flex-wrap items-center gap-2">
                            <button
                                type="button"
                                className="train-chip"
                                disabled={busy !== null}
                                onClick={() => void run("inventory")}
                            >
                                {busy === "inventory" ? "Counting…" : "Inventory only"}
                            </button>
                            <span className="text-[0.68rem] opacity-55 leading-snug">
                                Counts Asks / rows — no MiniLM.
                            </span>
                        </div>
                        <div className="flex flex-wrap items-center gap-2">
                            <button
                                type="button"
                                className="train-save"
                                disabled={busy !== null}
                                onClick={() => void run("baseline")}
                            >
                                {busy === "baseline" ? "Measuring…" : "Check team baseline"}
                            </button>
                            <span className="text-[0.68rem] opacity-55 leading-snug">
                                Sense@k on the shared pad file.
                            </span>
                        </div>
                        <div className="flex flex-wrap items-center gap-2">
                            <button
                                type="button"
                                className="train-save"
                                disabled={busy !== null || !file}
                                onClick={() => void run("upload")}
                            >
                                {busy === "upload" ? "Measuring…" : "Check this file"}
                            </button>
                            <span className="text-[0.68rem] opacity-55 leading-snug">
                                Sense@k on your upload — still measure only.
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
                        <p className="text-[0.72rem] opacity-70">
                            Source · {report.source || "—"}
                            {report.changes_research === false
                                ? " · Research unchanged"
                                : ""}
                        </p>
                        {report.inventory ? (
                            <p className="text-[0.78rem] leading-relaxed">
                                {report.inventory.n_rows} examples ·{" "}
                                {report.inventory.n_asks} Asks
                                {report.inventory.by_relation
                                    ? ` · Similar ${report.inventory.by_relation.similar ?? 0} / Contrary ${report.inventory.by_relation.opposite ?? 0}`
                                    : ""}
                            </p>
                        ) : null}
                        {report.split ? (
                            <p className="text-[0.72rem] opacity-60">
                                Hold out {report.split.n_test_asks} Asks for the test
                                (train {report.split.n_train_asks} unused for ranking).
                            </p>
                        ) : null}
                        {report.skipped ? (
                            <p className="text-[0.78rem]">Inventory only — no scores yet.</p>
                        ) : null}
                        {!report.skipped && report.similar ? (
                            <div className="text-[0.78rem] leading-relaxed space-y-1">
                                <p>
                                    <strong>Similar</strong> · MRR{" "}
                                    {m(report.similar).MRR ?? "—"} · R@5{" "}
                                    {m(report.similar)["Recall@5"] ?? "—"} · R@10{" "}
                                    {m(report.similar)["Recall@10"] ?? "—"}
                                    <span className="opacity-55">
                                        {" "}
                                        ({report.similar.n_scored}/
                                        {report.similar.n_queries} Asks)
                                    </span>
                                </p>
                                {report.similar_all_asks?.metrics ? (
                                    <p className="opacity-75">
                                        All Asks · MRR {report.similar_all_asks.metrics.MRR ?? "—"}
                                        {report.similar_all_asks.MRR_ci95
                                            ? ` (${report.similar_all_asks.MRR_ci95[0]}–${report.similar_all_asks.MRR_ci95[1]}, resampling Asks)`
                                            : ""}{" "}
                                        · {report.similar_all_asks.n_scored} Asks
                                    </p>
                                ) : null}
                                {report.contrary?.pair_class_separation ? (
                                    <p>
                                        <strong>Contrary</strong> · Similar pairs
                                        average cosine{" "}
                                        {
                                            report.contrary.pair_class_separation
                                                .mean_similar_cosine
                                        }{" "}
                                        vs Contrary{" "}
                                        {
                                            report.contrary.pair_class_separation
                                                .mean_contrary_cosine
                                        }{" "}
                                        · Similar beats Contrary in{" "}
                                        {(
                                            (report.contrary.pair_class_separation
                                                .rate_similar_pair_beats_contrary_pair ??
                                                0) * 100
                                        ).toFixed(0)}
                                        % of pair comparisons
                                        <span className="opacity-55">
                                            {" "}
                                            (one pole per Ask is fine)
                                        </span>
                                    </p>
                                ) : null}
                                {report.contrary?.pair_class_separation?.strata
                                    ?.no_lexical_overlap?.mean_gap !== undefined ? (
                                    <p className="opacity-75">
                                        Mismatch cases (the passage uses none of the Ask&apos;s
                                        words) · Similar{" "}
                                        {
                                            report.contrary.pair_class_separation.strata
                                                .no_lexical_overlap.mean_similar_cosine
                                        }{" "}
                                        vs Contrary{" "}
                                        {
                                            report.contrary.pair_class_separation.strata
                                                .no_lexical_overlap.mean_contrary_cosine
                                        }
                                        , gap{" "}
                                        {
                                            report.contrary.pair_class_separation.strata
                                                .no_lexical_overlap.mean_gap
                                        }
                                        {report.contrary.pair_class_separation.strata
                                            .no_lexical_overlap.mean_gap_ci95
                                            ? ` (${report.contrary.pair_class_separation.strata.no_lexical_overlap.mean_gap_ci95[0]}–${report.contrary.pair_class_separation.strata.no_lexical_overlap.mean_gap_ci95[1]})`
                                            : ""}
                                    </p>
                                ) : null}
                                {(report.contrary?.axis_separation
                                    ?.n_asks_with_both_axes ?? 0) > 0 ? (
                                    <p className="opacity-75">
                                        Same-Ask poles · Similar closer than
                                        Contrary on{" "}
                                        {(
                                            (report.contrary?.axis_separation
                                                ?.rate_similar_beats_contrary ??
                                                0) * 100
                                        ).toFixed(0)}
                                        % (
                                        {
                                            report.contrary?.axis_separation
                                                ?.n_asks_with_both_axes
                                        }{" "}
                                        Asks with both marks)
                                    </p>
                                ) : null}
                                {report.hard_negatives ? (
                                    <p className="opacity-75">
                                        Hard cases · mid-similarity wrong passages beat
                                        first gold on{" "}
                                        {(
                                            (report.hard_negatives.rate_beaten_by_mid ??
                                                0) * 100
                                        ).toFixed(0)}
                                        % of Similar Asks (
                                        {
                                            report.hard_negatives
                                                .n_first_gold_beaten_by_mid_cosine
                                        }
                                        /
                                        {report.hard_negatives.n_queries_scored})
                                    </p>
                                ) : null}
                            </div>
                        ) : null}
                        {report.judge ? (
                            <p className="text-[0.68rem] leading-relaxed opacity-55">
                                {report.judge}
                            </p>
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
