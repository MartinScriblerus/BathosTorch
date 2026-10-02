"use client";

/**
 * Calibrate Sound — upload JSONL, inspect, dry-run, write rhyme weights.
 * Explore sound still uses the legacy scorer unless a round is activated.
 */

import { useEffect, useMemo, useRef, useState } from "react";
import { CircularProgress } from "@mui/material";
import { API_BASE_URL } from "../constants";
import { streamTrainIngest, type TrainProgressEvent } from "../utils/utils";
import { MarksBars, MixBars, mergeLinkTypes } from "./CalibrateCharts";

export type TrainChannel = "sense" | "sound" | "both";

export type TrainPrefs = {
    channel: TrainChannel;
    axes: Record<string, boolean>;
    soundWeights: {
        rhyme: number;
        internal_rhyme: number;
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
    soundWeights: { rhyme: 40, internal_rhyme: 25, partial_phone: 20, meter: 15 },
    exposeInResearch: true,
    ollamaMotifHud: true,
};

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

type QuizRow = {
    policy?: string;
    MRR?: number;
    "Recall@1"?: number;
    "Recall@3"?: number;
    "Recall@5"?: number;
    "Recall@10"?: number;
};

type PoemQuiz = {
    poem_id?: string;
    n_positives?: number;
    n_rhyme?: number;
    in_mix?: boolean;
    n_queries?: number;
    n_pool_mean?: number;
    n_trivial_pool?: number;
    n_hidden_gold?: number;
    n_skipped_all_gold_hidden?: number;
    "Recall@1"?: number;
    "Recall@3"?: number;
    tied?: boolean;
    ranked_by_MRR?: QuizRow[];
    chime_beats_nonrhyme?: number | null;
    n_compared_to_nonrhyme?: number;
    n_other_chimes_in_poem?: number;
    this_couplet_first_among_chimes?: number | null;
    n_only_one_chime_in_poem?: number;
    n_hidden_partner_ids?: number;
};

type ActiveRound = {
    round_id?: string;
    created_at?: string;
    source_filename?: string;
    sound_weights?: {
        rhyme?: number;
        internal_rhyme?: number;
        partial_phone?: number;
        meter?: number;
    };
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
        mix_from?: string[];
        quiz_only?: string[];
        primary_poem?: string;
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
        split?: {
            policy?: string;
            n_test_queries?: number;
            n_test_positives?: number;
            n_test?: number;
            mix_from?: string[];
            quiz_only?: string[];
            primary_poem?: string;
        };
        by_poem?: PoemQuiz[];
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

const SOUND_LINK_TYPES = new Set([
    "rhyme",
    "end_rhyme",
    "internal_rhyme",
    "slant_rhyme",
    "eye_rhyme",
    "identical_rhyme",
    "feminine_rhyme",
    "semi_rhyme",
    "echo",
    "assonance",
    "consonance",
]);

type GoldCounts = {
    lines: number;
    links: number;
    sound: number;
    enjambment: number;
    caesura: number;
    sense: number;
    scanned: number;
    substitutions: number;
    poems: string[];
    types: Record<string, number>;
};

type MergePart = GoldCounts & {
    key: string;
    name: string;
    text: string;
};

function parseJsonlStats(text: string): GoldCounts & { normalized: string } {
    const poems = new Set<string>();
    const types: Record<string, number> = {};
    let lines = 0;
    let links = 0;
    let sound = 0;
    let enjambment = 0;
    let caesura = 0;
    let sense = 0;
    let scanned = 0;
    let substitutions = 0;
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
                const feet = Array.isArray(obj.feet) ? obj.feet : [];
                const real = feet.filter(
                    (f: { removed?: boolean; synthetic?: boolean }) =>
                        !f?.removed && !f?.synthetic,
                );
                if (real.length) {
                    scanned += 1;
                    substitutions += real.filter(
                        (f: { substitution?: boolean }) => f?.substitution,
                    ).length;
                }
                for (const ph of obj.phenomena || []) {
                    const pt = String(ph?.type || "").toLowerCase();
                    if (pt.includes("caesura")) caesura += 1;
                    if (pt === "feminine_ending") types[pt] = (types[pt] || 0) + 1;
                }
            } else if (rt === "link") {
                links += 1;
                const t = String(obj?.type || "").toLowerCase();
                types[t] = (types[t] || 0) + 1;
                if (t.includes("enjamb")) enjambment += 1;
                else if (SOUND_LINK_TYPES.has(t)) sound += 1;
            } else if (rt === "sense_pair") {
                sense += 1;
            }
            out.push(JSON.stringify(obj));
        } catch {
            /* skip bad line */
        }
    }
    return {
        lines,
        links,
        sound,
        enjambment,
        caesura,
        sense,
        scanned,
        substitutions,
        poems: [...poems],
        types,
        normalized: out.length ? out.join("\n") + "\n" : "",
    };
}

const MIX_LABEL: Record<string, string> = {
    defaults: "Built-in mix",
    equal: "Equal split",
    chicago_couplet_prior: "Couplet guess",
    calibrated: "Fitted ranker",
};

function asPct(n: unknown): string {
    if (typeof n !== "number" || Number.isNaN(n)) return "—";
    return `${Math.round(n * 100)}%`;
}

function prettyPoem(id: string): string {
    return id.replace(/_/g, " ");
}

function heldOutPoems(policy?: string): string[] {
    if (!policy?.startsWith("poem_held_out:")) return [];
    return policy
        .slice("poem_held_out:".length)
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
}

function HoldoutNote({
    policy,
    nQueries,
    nTest,
}: {
    policy?: string;
    nQueries?: number;
    nTest?: number;
}) {
    if (!policy) return null;
    if (policy.startsWith("pair_holdout") || policy.startsWith("all_as_train")) {
        return (
            <p className="text-[0.72rem] leading-relaxed opacity-80">
                One poem. The quiz can still find a couplet on the next line. Do not
                read this as a real test.
            </p>
        );
    }
    const held = heldOutPoems(policy);
    if (!held.length) return null;
    const hid = held.map(prettyPoem).join(", ");
    const n = nQueries ?? nTest;
    return (
        <p className="text-[0.72rem] leading-relaxed opacity-80">
            Hid {hid}
            {typeof n === "number" ? ` · ${n} quiz lines` : ""}. Mix learned from
            the other poems.
        </p>
    );
}

function MixFromNote({
    mixFrom,
    quizOnly,
}: {
    mixFrom?: string[];
    quizOnly?: string[];
}) {
    if (!mixFrom?.length) return null;
    const names = mixFrom.map(prettyPoem).join(", ");
    const skip = (quizOnly || []).map(prettyPoem);
    return (
        <p className="text-[0.72rem] leading-relaxed opacity-80">
            The four bars count how your couplet-archive marks split (end-rhyme vs
            internal vs shared phone vs unusual foot). Blank verse
            {skip.length ? ` (${skip.join(", ")})` : ""} does not set those bars.
            Couplet works in the mix: {names}.
        </p>
    );
}

function PoemQuizList({ poems }: { poems: PoemQuiz[] }) {
    const couplet = poems.filter((p) => p.in_mix);
    const check = poems.filter((p) => !p.in_mix);
    return (
        <div className="space-y-3">
            {couplet.length ? (
                <ul className="space-y-2">
                    {couplet.map((p) => (
                        <li key={p.poem_id || "poem"}>
                            <p className="text-[0.72rem] leading-relaxed opacity-85">
                                {prettyPoem(p.poem_id || "")}
                                {": last-word chime beat a line that does not chime on "}
                                {asPct(p.chime_beats_nonrhyme)}
                                {typeof p.n_compared_to_nonrhyme === "number"
                                    ? ` of ${p.n_compared_to_nonrhyme}`
                                    : ""}
                                {". Pool is every verse line in the poem"}
                                {typeof p.n_pool_mean === "number"
                                    ? ` (about ${p.n_pool_mean} other lines)`
                                    : ""}
                                {"."}
                            </p>
                            {p.n_hidden_partner_ids || p.n_hidden_gold ? (
                                <p className="text-[0.72rem] leading-relaxed opacity-60">
                                    {p.n_hidden_partner_ids || p.n_hidden_gold} marked
                                    partner(s) were not in this poem’s lines — not counted as
                                    misses.
                                </p>
                            ) : null}
                            {p.n_other_chimes_in_poem ? (
                                <p className="text-[0.72rem] leading-relaxed opacity-80">
                                    Another last-word chime sat in the poem (ants, not the
                                    famous partner): this couplet first{" "}
                                    {asPct(p.this_couplet_first_among_chimes)} of{" "}
                                    {p.n_other_chimes_in_poem}. That is this pair, not Sense
                                    and not “any rhyme.”
                                </p>
                            ) : null}
                            {p.n_only_one_chime_in_poem ? (
                                <p className="text-[0.72rem] leading-relaxed opacity-60">
                                    {p.n_only_one_chime_in_poem} seed(s) had only one chime
                                    in the pool — partner-first there is the rhyme class, not
                                    filling the famous second line.
                                </p>
                            ) : null}
                            {p.n_trivial_pool ? (
                                <p className="text-[0.72rem] leading-relaxed opacity-60">
                                    {p.n_trivial_pool} seed(s) had only the marked partner as
                                    a candidate. 100% there is not a Sound exam.
                                </p>
                            ) : null}
                            {p.tied ? (
                                <p className="text-[0.72rem] leading-relaxed opacity-60">
                                    Changing the four bars did not change this ranking.
                                </p>
                            ) : p.ranked_by_MRR?.length ? (
                                <QuizTable rows={p.ranked_by_MRR} nQueries={p.n_queries} />
                            ) : null}
                        </li>
                    ))}
                </ul>
            ) : null}
            {check.length ? (
                <div className="space-y-1">
                    <p className="train-panel-kicker">Blank-verse check — not the couplet exam</p>
                    {check.map((p) => (
                        <p
                            key={p.poem_id || "check"}
                            className="text-[0.72rem] leading-relaxed opacity-60"
                        >
                            {prettyPoem(p.poem_id || "")}: no end-rhyme gold. Do not read
                            partner-among-lines {asPct(p["Recall@1"])}
                            {typeof p.n_queries === "number" ? ` of ${p.n_queries}` : ""} as
                            a Scriblerus couplet score.
                        </p>
                    ))}
                </div>
            ) : null}
        </div>
    );
}

function quizTied(rows: QuizRow[]): boolean {
    const vals = rows.map((r) => Number(r["Recall@1"]) || 0);
    if (vals.length < 2) return true;
    return Math.max(...vals) - Math.min(...vals) < 0.051;
}

function QuizTable({
    rows,
    nQueries,
}: {
    rows: QuizRow[];
    nQueries?: number;
}) {
    if (!rows.length) return null;
    const cal = rows.find((r) => r.policy === "calibrated") || rows[0];
    const slot = asPct(cal["Recall@1"]);
    const top3 = asPct(cal["Recall@3"]);
    const ofN = typeof nQueries === "number" ? ` of ${nQueries}` : "";
    if (quizTied(rows)) {
        const thin = typeof nQueries === "number" && nQueries < 10;
        return (
            <p className="text-[0.72rem] leading-relaxed opacity-80">
                Marked couplet partner among other lines of the poem: {slot}
                {ofN}. In the first three: {top3}. Changing the four bars did not
                change this ranking
                {thin ? " — too few lines to trust." : "."}
            </p>
        );
    }
    return (
        <table className="w-full text-[0.72rem] opacity-85 max-w-sm">
            <thead>
                <tr className="opacity-50 text-left">
                    <th className="py-0.5 font-normal">Mix</th>
                    <th className="py-0.5 font-normal">Marked partner</th>
                    <th className="py-0.5 font-normal">In first 3</th>
                </tr>
            </thead>
            <tbody>
                {rows.map((row) => (
                    <tr key={row.policy || "row"}>
                        <td className="py-0.5">{MIX_LABEL[row.policy || ""] || row.policy}</td>
                        <td className="py-0.5">{asPct(row["Recall@1"])}</td>
                        <td className="py-0.5">{asPct(row["Recall@3"])}</td>
                    </tr>
                ))}
            </tbody>
        </table>
    );
}

function ScansionExam({ exam }: { exam?: Record<string, any> | null }) {
    if (!exam?.available) return null;
    const word = exam.word || {};
    const line = exam.line || {};
    const chime = exam.stressed_chime || {};
    const features = exam.features || {};
    const kin = exam.kinship || {};
    const pos = Array.isArray(line.by_position) ? line.by_position : [];
    const poems = Array.isArray(line.by_poem) ? line.by_poem : [];
    const buckets = kin.buckets || {};
    return (
        <div className="space-y-2">
            {word.available ? (
                <>
                    <p className="train-panel-kicker">Last-word rhyme — dictionary vs desk</p>
                    <p className="text-[0.72rem] leading-relaxed opacity-80">
                        CMU rhyming-part of the last word agreed on {asPct(word.agreement)} of{" "}
                        {word.n_pairs ?? "—"} marked end-rhyme pairs. That is the word, not
                        retrieval, and not filling the famous second line.
                    </p>
                </>
            ) : null}
            {line.available ? (
                <>
                    <p className="train-panel-kicker">Line scansion — expected meter, then words</p>
                    <p className="text-[0.72rem] leading-relaxed opacity-80">
                        Expected feet (the marked meter, all default):{" "}
                        {asPct(line.always_default_accuracy)} of {line.n_gold_feet ?? "—"}{" "}
                        positions. Dictionary-as-scanner: {asPct(line.cmu_accuracy)}.
                        Live predictor (template, then a CMU disagreement only where
                        the desk marked that foot):{" "}
                        {asPct(line.live_accuracy ?? line.same_form_prior_accuracy)}
                        {typeof line.substitution_recall_live === "number"
                            ? ` · recovered ${asPct(line.substitution_recall_live)} of ${line.n_substitutions ?? "—"} desk substitutions`
                            : typeof line.n_substitutions === "number"
                              ? ` · ${line.n_substitutions} desk substitutions`
                              : ""}
                        . {line.n_scanned_lines ?? 0} scanned lines.
                    </p>
                    {typeof line.cmu_accuracy_spondee_as_iamb === "number" ? (
                        <p className="text-[0.72rem] leading-relaxed opacity-70">
                            If every CMU spondee is read as the iamb you balanced it
                            toward: {asPct(line.cmu_accuracy_spondee_as_iamb)}. A spondee
                            you marked is still a spondee — this only asks how often the
                            dictionary’s spondee was one you did not keep.
                        </p>
                    ) : null}
                    {Array.isArray(line.cmu_proposals) && line.cmu_proposals.length ? (
                        <p className="text-[0.72rem] leading-relaxed opacity-70">
                            When CMU proposed a substitution, the desk kept the meter vs
                            followed:{" "}
                            {line.cmu_proposals
                                .slice(0, 6)
                                .map(
                                    (r: {
                                        cmu_type?: string;
                                        n?: number;
                                        desk_followed?: number;
                                        desk_kept_template?: number;
                                    }) =>
                                        `${r.cmu_type} n=${r.n} followed ${asPct(r.desk_followed)} · kept meter ${asPct(r.desk_kept_template)}`,
                                )
                                .join(" · ")}
                        </p>
                    ) : null}
                    {line.verdict ? (
                        <p className="text-[0.72rem] leading-relaxed opacity-70">{line.verdict}</p>
                    ) : null}
                    {pos.length ? (
                        <p className="text-[0.72rem] leading-relaxed opacity-70">
                            Substitution rate by foot:{" "}
                            {pos
                                .slice(0, 6)
                                .map(
                                    (p: { position?: number; substitution_rate?: number }) =>
                                        `${p.position} ${asPct(p.substitution_rate)}`,
                                )
                                .join(" · ")}
                        </p>
                    ) : null}
                    {poems.length ? (
                        <ul className="space-y-1">
                            {poems.map(
                                (p: {
                                    poem_id?: string;
                                    form?: string;
                                    cmu_accuracy?: number;
                                    live_accuracy?: number;
                                    n_feet?: number;
                                }) => (
                                    <li
                                        key={p.poem_id || "poem"}
                                        className="text-[0.72rem] leading-relaxed opacity-75"
                                    >
                                        {prettyPoem(p.poem_id || "")}
                                        {p.form ? ` · ${p.form}` : ""}
                                        {": live "}
                                        {asPct(p.live_accuracy ?? p.cmu_accuracy)}
                                        {" · dictionary "}
                                        {asPct(p.cmu_accuracy)}
                                        {typeof p.n_feet === "number" ? ` of ${p.n_feet} feet` : ""}
                                    </li>
                                ),
                            )}
                        </ul>
                    ) : null}
                </>
            ) : null}
            {chime.available ? (
                <>
                    <p className="train-panel-kicker">Stressed chime</p>
                    <p className="text-[0.72rem] leading-relaxed opacity-80">
                        {chime.n_links} assonance / consonance / internal-rhyme marks
                        {typeof chime.share_on_stress === "number"
                            ? ` · ${asPct(chime.share_on_stress)} stronger on stressed syllables`
                            : ""}
                        {typeof chime.share_with_substitution === "number"
                            ? ` · ${asPct(chime.share_with_substitution)} sit with a foot variation`
                            : ""}
                        .
                    </p>
                    {chime.verdict ? (
                        <p className="text-[0.72rem] leading-relaxed opacity-70">{chime.verdict}</p>
                    ) : null}
                </>
            ) : null}
            {features.available ? (
                <>
                    <p className="train-panel-kicker">Prosody features — can they rank a mark?</p>
                    <p className="text-[0.72rem] leading-relaxed opacity-80">
                        End-rhyme, in-line sound (assonance, consonance, internal rhyme
                        equally), and desk meter vs treating every CMU spondee as a
                        variation. Partner first of {features.n_queries ?? "—"} marked
                        pairs (cap 40).
                    </p>
                    {features.by_policy ? (
                        <ul className="text-[0.72rem] leading-relaxed opacity-75 space-y-0.5">
                            {(
                                [
                                    ["end", "End-rhyme only"],
                                    ["inline", "In-line sound only"],
                                    ["meter_desk", "Desk meter (your spondees)"],
                                    ["meter_cmu", "CMU meter (every spondee)"],
                                    ["joint", "All three together"],
                                ] as const
                            ).map(([key, label]) => {
                                const row = features.by_policy[key] || {};
                                return (
                                    <li key={key}>
                                        {label}: {asPct(row.partner_first)}
                                        {typeof row.on_inline_marks === "number"
                                            ? ` · on in-line marks ${asPct(row.on_inline_marks)}`
                                            : ""}
                                        {typeof row.on_end_marks === "number"
                                            ? ` · on end-rhyme marks ${asPct(row.on_end_marks)}`
                                            : ""}
                                    </li>
                                );
                            })}
                        </ul>
                    ) : null}
                    {features.verdict ? (
                        <p className="text-[0.72rem] leading-relaxed opacity-70">{features.verdict}</p>
                    ) : null}
                </>
            ) : null}
            {kin.available ? (
                <>
                    <p className="train-panel-kicker">Work kinship</p>
                    <p className="text-[0.72rem] leading-relaxed opacity-80">
                        Same work {asPct(buckets.same_work?.mean)}
                        {typeof buckets.other_couplet_work?.mean === "number"
                            ? ` · other couplet works ${asPct(buckets.other_couplet_work.mean)}`
                            : ""}
                        {typeof buckets.couplet_vs_blank?.mean === "number"
                            ? ` · couplet vs blank ${asPct(buckets.couplet_vs_blank.mean)}`
                            : ""}
                        {typeof buckets.tangential_internal?.mean === "number"
                            ? ` · internal across forms ${asPct(buckets.tangential_internal.mean)}`
                            : ""}
                        .
                    </p>
                    {kin.verdict ? (
                        <p className="text-[0.72rem] leading-relaxed opacity-70">{kin.verdict}</p>
                    ) : null}
                </>
            ) : null}
        </div>
    );
}

function UploadPlain({ report }: { report: Record<string, any> }) {
    const inv = report.inventory || report;
    const sound = inv.sound_links_used_for_calibration ?? 0;
    const poems = inv.n_poems ?? Object.keys(inv.poems || {}).length;
    const isDry = report.kind === "dry";
    const quiz = report.sound_eval;
    const scansion = report.scansion_eval;
    const weights = quiz?.would_be_weights;
    const nTest = quiz?.split?.n_test_positives ?? quiz?.split?.n_test;
    const nQueries = quiz?.split?.n_test_queries;
    const policy = quiz?.split?.policy;
    const rows: QuizRow[] = quiz?.headline?.ranked_by_MRR || [];
    const byPoem: PoemQuiz[] = quiz?.by_poem || [];
    const kinds = inv.rhyme_kind_proposals;
    const mixFrom = quiz?.split?.mix_from;
    const quizOnly = quiz?.split?.quiz_only;

    return (
        <div className="space-y-2 pt-2 border-t border-[rgba(30,176,185,0.15)]">
            <p className="train-panel-kicker">{isDry ? "Quiz — not saved" : "Count — not saved"}</p>
            {kinds?.n ? (
                <p className="text-[0.72rem] leading-relaxed opacity-80">
                    CMU would rename {kinds.n} end-rhyme mark(s). Download proposed kinds
                    writes a new file; this upload stays as marked.
                </p>
            ) : null}
            {sound === 0 ? (
                <p className="text-[0.72rem] leading-relaxed opacity-75">
                    No sound pairs. Mark end-rhyme or internal rhyme in Create Data, then
                    export again.
                </p>
            ) : null}
            {isDry && weights ? <MixBars weights={weights} /> : null}
            {isDry && byPoem.length ? (
                <>
                    <MixFromNote mixFrom={mixFrom} quizOnly={quizOnly} />
                    <PoemQuizList poems={byPoem} />
                </>
            ) : isDry ? (
                <>
                    <HoldoutNote policy={policy} nQueries={nQueries} nTest={nTest} />
                    {poems < 2 && sound > 0 && !policy ? (
                        <p className="text-[0.72rem] leading-relaxed opacity-80">
                            One poem. The quiz can still find a couplet on the next line. Add a
                            second poem before you trust the score.
                        </p>
                    ) : null}
                    {rows.length ? <QuizTable rows={rows} nQueries={nQueries} /> : null}
                </>
            ) : null}
            {isDry && quiz?.error ? (
                <p className="text-[0.72rem] text-red-300/90">{quiz.error}</p>
            ) : null}
            {isDry && scansion ? <ScansionExam exam={scansion} /> : null}
            <p className="text-[0.65rem] opacity-50">
                {isDry ? "Research still uses the last saved mix." : "Nothing written."}
            </p>
        </div>
    );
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

function TrainLiveDesk({ live }: { live: string }) {
    return (
        <section className="train-panel" aria-live="polite">
            <div className="flex items-center gap-2">
                <CircularProgress size={14} />
                <p className="text-[0.8rem]" style={{ color: "#e8ecf4" }}>
                    {live || "Saving mix…"}
                </p>
            </div>
        </section>
    );
}

export default function TrainFineTune({
    onBack,
}: {
    onBack: () => void;
    onTryInResearch?: (seed: string) => void;
}) {
    const [, setPrefs] = useState<TrainPrefs>(DEFAULT_PREFS);
    const [mergeParts, setMergeParts] = useState<MergePart[]>([]);
    const [busy, setBusy] = useState<"ingest" | "dry" | "compare" | "kinds" | null>(null);
    const [inspectReport, setInspectReport] = useState<Record<string, any> | null>(null);
    const [compareReport, setCompareReport] = useState<Record<string, any> | null>(null);
    const [kindSummary, setKindSummary] = useState<Record<string, any> | null>(null);
    const [savedRounds, setSavedRounds] = useState<Record<string, any>[]>([]);
    const [ingestError, setIngestError] = useState("");
    const [active, setActive] = useState<ActiveRound | null>(null);
    const [trainLive, setTrainLive] = useState("");
    const fileRef = useRef<HTMLInputElement>(null);

    const mergeStats = useMemo(() => {
        const lines = mergeParts.reduce((n, p) => n + p.lines, 0);
        const links = mergeParts.reduce((n, p) => n + p.links, 0);
        const poems = new Set(mergeParts.flatMap((p) => p.poems));
        const collisions = collidingPoemIds(mergeParts);
        const sound = mergeParts.reduce((n, p) => n + p.sound, 0);
        const enjambment = mergeParts.reduce((n, p) => n + p.enjambment, 0);
        const caesura = mergeParts.reduce((n, p) => n + p.caesura, 0);
        const sense = mergeParts.reduce((n, p) => n + p.sense, 0);
        return {
            lines,
            links,
            poems: poems.size,
            collisions,
            sound,
            enjambment,
            caesura,
            sense,
            syntax: enjambment + caesura,
            types: mergeLinkTypes(mergeParts),
        };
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
                    sound: stats.sound,
                    enjambment: stats.enjambment,
                    caesura: stats.caesura,
                    sense: stats.sense,
                    scanned: stats.scanned,
                    substitutions: stats.substitutions,
                    poems: stats.poems,
                    types: stats.types,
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
        setCompareReport(null);
        setInspectReport(null);
        setKindSummary(null);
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

    const downloadProposedKinds = async () => {
        if (!mergedFile) {
            setIngestError("Add one or more corpus.jsonl exports from Create Dataset.");
            return;
        }
        setBusy("kinds");
        setIngestError("");
        try {
            const body = new FormData();
            body.append("file", mergedFile);
            const res = await fetch("/api/scriblerus/train/rhyme-kinds", {
                method: "POST",
                body,
            });
            const data = await res.json().catch(() => ({}));
            if (!res.ok) {
                throw new Error(
                    typeof data?.detail === "string"
                        ? data.detail
                        : `Request failed (${res.status})`,
                );
            }
            setKindSummary(data.summary || null);
            const blob = new Blob([data.jsonl || ""], { type: "application/jsonl" });
            const url = URL.createObjectURL(blob);
            const a = document.createElement("a");
            a.href = url;
            a.download = data.filename || "corpus.kinds.jsonl";
            a.click();
            URL.revokeObjectURL(url);
        } catch (e: any) {
            setIngestError(e?.message || "Kind backfill failed — is the API running?");
        } finally {
            setBusy(null);
        }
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
        try {
            const origin = window.location.origin;
            const res = await fetch(new URL(API_BASE_URL + "scriblerus/train/rounds", origin));
            const data = await res.json();
            const rows = Array.isArray(data?.rounds) ? data.rounds : [];
            setSavedRounds(rows);
        } catch {
            /* no registry yet */
        }
    };

    useEffect(() => {
        setPrefs(loadTrainPrefs());
        refreshStatus();
    }, []);

    const applyRoundToPrefs = (round: ActiveRound) => {
        const w = round.sound_weights || {};
        setPrefs((prev) => {
            const next: TrainPrefs = {
                ...prev,
                activeRoundId: round.round_id,
                soundWeights: {
                    rhyme: Number(w.rhyme ?? prev.soundWeights.rhyme),
                    internal_rhyme: Number(
                        w.internal_rhyme ?? prev.soundWeights.internal_rhyme ?? 0,
                    ),
                    partial_phone: Number(w.partial_phone ?? prev.soundWeights.partial_phone),
                    meter: Number(w.meter ?? prev.soundWeights.meter),
                },
                exposeInResearch: true,
            };
            return saveTrainPrefs(next);
        });
    };

    const applyProgress = (ev: TrainProgressEvent) => {
        const preview = (ev.preview || "").trim();
        if (preview) setTrainLive(preview);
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
        setTrainLive("Saving mix…");
        try {
            const data = (await streamTrainIngest(mergedFile, applyProgress)) as ActiveRound;
            setActive(data);
            applyRoundToPrefs(data);
            setTrainLive("");
            await refreshStatus();
        } catch (e: any) {
            setIngestError(e?.message || "Ingest failed — is the API running?");
            setTrainLive("");
        } finally {
            setBusy(null);
        }
    };

    const runCompareExports = async () => {
        if (mergeParts.length < 2) {
            setIngestError("Add two JSONL exports (two experts or two passes) to compare.");
            return;
        }
        setBusy("compare");
        setIngestError("");
        try {
            const origin = window.location.origin;
            const body = new FormData();
            body.append(
                "file_a",
                new File([mergeParts[0].text], mergeParts[0].name, {
                    type: "application/jsonl",
                }),
            );
            body.append(
                "file_b",
                new File([mergeParts[1].text], mergeParts[1].name, {
                    type: "application/jsonl",
                }),
            );
            const res = await fetch(
                new URL(API_BASE_URL + "scriblerus/train/compare-exports", origin),
                { method: "POST", body },
            );
            const data = await res.json().catch(() => ({}));
            if (!res.ok) {
                throw new Error(
                    typeof data?.detail === "string"
                        ? data.detail
                        : `Compare failed (${res.status})`,
                );
            }
            setCompareReport(data);
        } catch (e: any) {
            setIngestError(e?.message || "Compare failed — is the API running?");
        } finally {
            setBusy(null);
        }
    };

    const activateSaved = async (roundId: string) => {
        setBusy("ingest");
        setIngestError("");
        try {
            const origin = window.location.origin;
            const res = await fetch(new URL(API_BASE_URL + "scriblerus/train/activate", origin), {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ round_id: roundId }),
            });
            const data = await res.json().catch(() => ({}));
            if (!res.ok) {
                throw new Error(
                    typeof data?.detail === "string" ? data.detail : `Activate failed (${res.status})`,
                );
            }
            setActive(data);
            applyRoundToPrefs(data);
            await refreshStatus();
        } catch (e: any) {
            setIngestError(e?.message || "Activate failed — is the API running?");
        } finally {
            setBusy(null);
        }
    };

    const runDry = async () => {
        if (!mergedFile) {
            setIngestError("Add one or more corpus.jsonl exports from Create Dataset.");
            return;
        }
        setBusy("dry");
        setIngestError("");
        try {
            const body = new FormData();
            body.append("file", mergedFile);
            const res = await fetch("/api/scriblerus/train/dry-run", {
                method: "POST",
                body,
            });
            const data = await res.json().catch(() => ({}));
            if (!res.ok) {
                throw new Error(
                    typeof data?.detail === "string"
                        ? data.detail
                        : `Request failed (${res.status})`,
                );
            }
            setInspectReport({ kind: "dry", ...data });
        } catch (e: any) {
            setIngestError(e?.message || "Quiz failed — is the API running?");
        } finally {
            setBusy(null);
        }
    };

    return (
        <div className="train-shell desk-scroll text-sm">
            <div className="train-shell-nav">
                <button type="button" onClick={onBack}>
                    ← Research
                </button>
                <h1 className="train-shell-title">Calibrate Sound</h1>
            </div>

            <div className="flex flex-col gap-3 max-w-3xl pb-8">
                <section className="train-panel space-y-3">
                    <p className="train-panel-kicker">Your file from Create Data</p>
                    <p className="text-[0.72rem] leading-relaxed opacity-70">
                        The files in this list are enough — one bag download or several
                        poem files. Try quiz runs three exams: Sound retrieval per poem,
                        line scansion (meter template, then desk-gated word variation),
                        and work kinship (same work first, other couplet works second,
                        blank verse only tangentially). Save mix fits the Sound ranker
                        to marked partners and writes the meter-and-words prior.
                        Sense Ask stays MiniLM.
                    </p>
                    <input
                        ref={fileRef}
                        type="file"
                        multiple
                        accept=".jsonl,.json,application/jsonl,application/json"
                        className="block w-full text-xs file:mr-3 file:py-1.5 file:px-3 file:border file:border-[rgba(30,176,185,0.4)] file:bg-transparent file:text-[inherit] file:rounded-sm"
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
                                    style={{ borderColor: "rgba(30,176,185,0.35)" }}
                                >
                                    <div className="min-w-0 flex-1">
                                        <p className="opacity-90 truncate font-mono text-[0.68rem]">
                                            {p.name}
                                        </p>
                                        <p className="opacity-50 mt-0.5">
                                            {p.lines} lines · {p.sound} sound pairs
                                            {p.scanned ? ` · ${p.scanned} scanned` : ""}
                                            {p.poems.length
                                                ? ` · ${p.poems.slice(0, 3).join(", ")}${p.poems.length > 3 ? "…" : ""}`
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
                        <MarksBars types={mergeStats.types} caesura={mergeStats.caesura} />
                    ) : null}
                    {mergeStats.enjambment > mergeStats.sound && mergeStats.enjambment > 0 ? (
                        <p className="text-[0.72rem] leading-relaxed opacity-60">
                            Run-on is the line checkbox. It is not a sound pair and does
                            not enter the quiz.
                        </p>
                    ) : null}
                    {mergeStats.collisions.length > 0 ? (
                        <p className="text-xs text-amber-200/90 leading-snug">
                            Warning: poem_id appears in more than one file (
                            {mergeStats.collisions.join(", ")}). Links may mix across works —
                            remove a duplicate or re-export with distinct ids before running.
                        </p>
                    ) : null}
                    <div className="space-y-3">
                        <div className="flex flex-wrap items-center gap-2">
                            <button
                                type="button"
                                className="train-chip"
                                disabled={busy !== null || !mergedFile}
                                onClick={runDry}
                            >
                                {busy === "dry" ? "Quizzing…" : "Try quiz"}
                            </button>
                            <span className="text-[0.68rem] opacity-55 leading-snug">
                                Scores each poem, line scansion, and kinship. Does not save.
                            </span>
                        </div>
                        {mergeParts.length === 2 && mergeStats.collisions.length > 0 ? (
                            <div className="flex flex-wrap items-center gap-2">
                                <button
                                    type="button"
                                    className="train-chip"
                                    disabled={busy !== null}
                                    onClick={runCompareExports}
                                >
                                    {busy === "compare" ? "Comparing…" : "Compare the two files"}
                                </button>
                                <span className="text-[0.68rem] opacity-55 leading-snug">
                                    Did two passes mark the same pairs?
                                </span>
                            </div>
                        ) : null}
                        <div className="flex flex-wrap items-center gap-2">
                            <button
                                type="button"
                                className="train-save"
                                disabled={busy !== null || !mergedFile}
                                onClick={runIngest}
                            >
                                {busy === "ingest" ? "Saving…" : "Save mix"}
                            </button>
                            <span className="text-[0.68rem] opacity-55 leading-snug">
                                Makes the ranker and meter-and-words prior live in Research Sound.
                            </span>
                        </div>
                        <div className="flex flex-wrap gap-2">
                            <button
                                type="button"
                                className="train-chip"
                                disabled={!mergedFile || busy === "ingest"}
                                onClick={downloadMerged}
                            >
                                Download a copy
                            </button>
                            <button
                                type="button"
                                className="train-chip"
                                disabled={!mergedFile || busy !== null}
                                onClick={downloadProposedKinds}
                                title="Writes a new JSONL. End-rhyme rows CMU can name (identical, feminine, semi, eye, slant) get a finer type. Original type is kept as type_was. Load the new file on the scansion desk to correct guesses."
                            >
                                {busy === "kinds" ? "Proposing…" : "Download proposed kinds"}
                            </button>
                            <button
                                type="button"
                                className="train-chip"
                                disabled={!mergeParts.length || busy === "ingest"}
                                onClick={clearParts}
                            >
                                Clear list
                            </button>
                        </div>
                    </div>
                    {ingestError ? (
                        <p className="text-xs text-red-300/90">{ingestError}</p>
                    ) : null}
                    {kindSummary ? (
                        <p className="text-[0.72rem] leading-relaxed opacity-80">
                            Proposed kinds: {kindSummary.n_applied ?? 0} renamed
                            {kindSummary.applied
                                ? ` (${Object.entries(kindSummary.applied)
                                      .map(([k, n]) => `${k.replace(/_/g, " ")} ${n}`)
                                      .join(", ")})`
                                : ""}
                            . Original type kept as type_was. Load the new file in Create Data
                            to correct guesses — this list is unchanged.
                        </p>
                    ) : null}
                    {inspectReport ? <UploadPlain report={inspectReport} /> : null}
                    {compareReport &&
                    mergeParts.length === 2 &&
                    mergeStats.collisions.length > 0 ? (
                        <div className="space-y-2 pt-2 border-t border-[rgba(30,176,185,0.15)]">
                            <p className="train-panel-kicker">Two-file compare — not saved</p>
                            {compareReport.agreement ? (
                                <p className="text-[0.72rem] leading-relaxed opacity-80">
                                    Lines in both files:{" "}
                                    {compareReport.agreement.shared_lines ?? "—"}. Sound-pair
                                    overlap:{" "}
                                    {asPct(
                                        compareReport.agreement.sound?.jaccard ??
                                            compareReport.agreement.link_set_jaccard,
                                    )}
                                    . Run-on overlap:{" "}
                                    {asPct(compareReport.agreement.syntax?.jaccard)}. 100%
                                    means you marked the same pairs.
                                </p>
                            ) : null}
                        </div>
                    ) : null}
                </section>

                {busy === "ingest" && trainLive ? <TrainLiveDesk live={trainLive} /> : null}

                {active ? (
                    <section className="train-panel space-y-2">
                        <p className="train-panel-kicker">Live in Research Sound</p>
                        <p className="text-[0.72rem] opacity-70">
                            {active.source_filename} · {active.positive_sound_pairs ?? "—"} sound
                            pairs
                        </p>
                        <MixFromNote
                            mixFrom={
                                active.split?.mix_from ||
                                active.eval_sound?.split?.mix_from
                            }
                            quizOnly={
                                active.split?.quiz_only ||
                                active.eval_sound?.split?.quiz_only
                            }
                        />
                        {active.sound_weights ? (
                            <MixBars weights={active.sound_weights as Record<string, number>} />
                        ) : null}
                        {active.eval_sound?.by_poem?.length ? (
                            <PoemQuizList poems={active.eval_sound.by_poem} />
                        ) : (
                            <>
                                <HoldoutNote
                                    policy={
                                        active.split?.policy ||
                                        active.eval_sound?.split?.policy
                                    }
                                    nQueries={
                                        active.eval_sound?.split?.n_test_queries ??
                                        active.eval_sound?.policies?.calibrated?.n_queries
                                    }
                                    nTest={
                                        active.split?.n_test ??
                                        active.eval_sound?.split?.n_test_positives
                                    }
                                />
                                {active.eval_sound?.headline?.ranked_by_MRR?.length ? (
                                    <QuizTable
                                        rows={active.eval_sound.headline.ranked_by_MRR}
                                        nQueries={
                                            active.eval_sound?.split?.n_test_queries ??
                                            active.eval_sound?.policies?.calibrated?.n_queries
                                        }
                                    />
                                ) : null}
                            </>
                        )}
                    </section>
                ) : null}

                {savedRounds.filter((r) => (r.positive_pairs ?? 0) >= 2).length > 0 ? (
                    <section className="train-panel space-y-2">
                        <p className="train-panel-kicker">Earlier mixes</p>
                        <ul className="space-y-1.5">
                            {savedRounds
                                .filter((r) => (r.positive_pairs ?? 0) >= 2)
                                .map((r) => (
                                <li
                                    key={String(r.round_id)}
                                    className="flex items-start gap-2 text-[0.7rem] leading-snug"
                                >
                                    <div className="min-w-0 flex-1">
                                        <p className="font-mono opacity-80 truncate">
                                            {r.round_id}
                                            {r.active ? " · on this page" : ""}
                                        </p>
                                        <p className="opacity-50">
                                            {r.positive_pairs ?? "—"} pairs
                                            {typeof r.chime_beats_nonrhyme === "number"
                                                ? ` · ${
                                                      r.primary_poem
                                                          ? `${prettyPoem(String(r.primary_poem))} `
                                                          : ""
                                                  }chime vs mute ${asPct(r.chime_beats_nonrhyme)}`
                                                : typeof r["Recall@1"] === "number"
                                                ? ` · ${
                                                      r.primary_poem
                                                          ? `${prettyPoem(String(r.primary_poem))} `
                                                          : ""
                                                  }marked partner ${asPct(r["Recall@1"])}`
                                                : ""}
                                            {r.health?.trustworthy === false
                                                ? " · one poem or too few pairs"
                                                : ""}
                                        </p>
                                    </div>
                                    <button
                                        type="button"
                                        className="train-chip shrink-0"
                                        disabled={busy !== null || r.active}
                                        onClick={() => activateSaved(String(r.round_id))}
                                    >
                                        Show this mix
                                    </button>
                                </li>
                            ))}
                        </ul>
                    </section>
                ) : null}
            </div>
        </div>
    );
}
