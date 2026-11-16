"use client";

import { useEffect, useState } from "react";
import { API_BASE_URL } from "../constants";

type PolicyRow = {
    policy?: string;
    MRR?: number;
    "Recall@1"?: number;
    "Recall@3"?: number;
    "Recall@5"?: number;
    "Recall@10"?: number;
};

function brief(text: string, max = 90): string {
    const flat = text.replace(/\s+/g, " ").trim();
    return flat.length > max ? `${flat.slice(0, max).trimEnd()}…` : flat;
}

type ExampleHit = {
    id?: string;
    score?: number;
    text?: string;
};

type QuizLine = {
    seed_id?: string;
    seed_text?: string;
    n_gold?: number;
    gold_ranks?: Record<string, number | null>;
    top3?: ExampleHit[];
};

type PoemRow = {
    poem_id?: string;
    in_mix?: boolean;
    n_queries?: number;
    "Recall@1"?: number;
    "Recall@3"?: number;
    ranked_by_MRR?: PolicyRow[];
};

type LooPolicy = { MRR?: number; "Recall@1"?: number };
type LooTest = { delta?: number; ci95?: [number, number] | null; significant?: boolean; n_poems?: number | null };
type LeaveOut = {
    ok?: boolean;
    n_poems?: number;
    n_queries?: number;
    by_poem?: { poem_id?: string; n_queries?: number; policies?: Record<string, LooPolicy> }[];
    summary?: Record<string, { MRR_pooled_queries?: number; MRR_mean_of_poems?: number }>;
    significance?: Record<string, LooTest>;
};

type EvalSound = {
    leave_one_poem_out?: LeaveOut;
    headline?: { ranked_by_MRR?: PolicyRow[]; verdict?: string };
    policies?: { calibrated?: { examples?: QuizLine[]; n_queries?: number } };
    split?: { n_test_queries?: number; primary_poem?: string };
    by_poem?: PoemRow[];
};

const MIX_LABEL: Record<string, string> = {
    defaults: "Built-in mix",
    equal: "Equal split",
    chicago_couplet_prior: "Couplet guess",
    calibrated: "Fitted ranker",
};

function pct(n: unknown): string {
    if (typeof n !== "number" || Number.isNaN(n)) return "—";
    return `${Math.round(n * 100)}%`;
}

function prettyPoem(id: string): string {
    return id.replace(/_/g, " ");
}

function PolicyTable({ rows }: { rows: PolicyRow[] }) {
    if (!rows.length) return null;
    return (
        <div className="sound-sense-table-wrap">
            <table className="sound-sense-table">
                <thead>
                    <tr>
                        <th>Mix</th>
                        <th>MRR</th>
                        <th>Partner first</th>
                        <th>In first 3</th>
                        <th>In first 5</th>
                    </tr>
                </thead>
                <tbody>
                    {rows.map((row) => (
                        <tr key={row.policy || "row"}>
                            <td>{MIX_LABEL[row.policy || ""] || row.policy}</td>
                            <td>{pct(row.MRR)}</td>
                            <td>{pct(row["Recall@1"])}</td>
                            <td>{pct(row["Recall@3"])}</td>
                            <td>{pct(row["Recall@5"])}</td>
                        </tr>
                    ))}
                </tbody>
            </table>
        </div>
    );
}

export default function SoundAtKFigure() {
    const [status, setStatus] = useState("Loading the saved mix…");
    const [error, setError] = useState("");
    const [evalSound, setEvalSound] = useState<EvalSound | null>(null);
    const [roundId, setRoundId] = useState("");
    const [openLine, setOpenLine] = useState<string | null>(null);
    const [openPoem, setOpenPoem] = useState<string | null>(null);

    useEffect(() => {
        let cancel = false;
        (async () => {
            try {
                const origin = window.location.origin;
                const res = await fetch(
                    new URL(API_BASE_URL + "scriblerus/train/eval", origin).toString()
                );
                const data = (await res.json().catch(() => ({}))) as {
                    ok?: boolean;
                    message?: string;
                    round_id?: string;
                    eval?: EvalSound;
                };
                if (cancel) return;
                if (!res.ok || data.ok === false || !data.eval) {
                    setEvalSound(null);
                    setStatus("");
                    setError(
                        data.message ||
                            "No saved mix yet. Calibrate Sound → Save mix, then open Sound@k again."
                    );
                    return;
                }
                setEvalSound(data.eval);
                setRoundId(String(data.round_id || ""));
                setStatus("");
                setError("");
            } catch (e: unknown) {
                if (cancel) return;
                setStatus("");
                setError(e instanceof Error ? e.message : "Sound@k failed to load.");
            }
        })();
        return () => {
            cancel = true;
        };
    }, []);

    const rows = evalSound?.headline?.ranked_by_MRR || [];
    const lines = evalSound?.policies?.calibrated?.examples || [];
    const poems = (evalSound?.by_poem || []).filter((p) => p.in_mix !== false);
    const nQueries =
        evalSound?.split?.n_test_queries ||
        evalSound?.policies?.calibrated?.n_queries ||
        0;
    const loo = evalSound?.leave_one_poem_out?.ok ? evalSound.leave_one_poem_out : null;
    const looOrder = ["defaults", "equal", "chicago_couplet_prior", "calibrated"];
    const poem = poems.find((p) => p.poem_id === openPoem) || null;

    return (
        <div className="sound-sense">
            <p className="sound-sense-note">
                For each quiz line, the sound ranking should place the line you marked as its
                partner near the top. This page shows where each partner landed. It reads the
                saved Sound mix and does not change how Research orders results.
                {roundId ? ` The saved mix is ${roundId}.` : ""}
                {nQueries ? ` The quiz has ${nQueries} lines.` : ""}
            </p>
            {status ? <p className="sound-sense-status">{status}</p> : null}
            {error ? <p className="sound-sense-error">{error}</p> : null}
            {rows.length ? (
                <section className="sound-sense-section">
                    <h3 className="sound-sense-kicker">Mixes</h3>
                    {evalSound?.headline?.verdict ? (
                        <p className="sound-sense-note">{evalSound.headline.verdict}</p>
                    ) : null}
                    <PolicyTable rows={rows} />
                </section>
            ) : null}
            {loo?.by_poem?.length ? (
                <section className="sound-sense-section">
                    <h3 className="sound-sense-kicker">Each work held out in turn</h3>
                    <p className="sound-sense-note">
                        Each work takes a turn as the quiz. The fitted ranker is refit on the other
                        works only, so it never sees the quiz work. The table shows MRR, where a
                        higher number means the partner ranks nearer the top. It covers{" "}
                        {loo.n_queries} quiz lines across {loo.n_poems} works.
                    </p>
                    <div className="sound-sense-table-wrap">
                        <table className="sound-sense-table">
                            <thead>
                                <tr>
                                    <th>Work held out</th>
                                    {looOrder.map((k) => (
                                        <th key={k}>{MIX_LABEL[k]}</th>
                                    ))}
                                </tr>
                            </thead>
                            <tbody>
                                {loo.by_poem.map((r) => (
                                    <tr key={r.poem_id || "p"}>
                                        <td>{prettyPoem(r.poem_id || "")} ({r.n_queries})</td>
                                        {looOrder.map((k) => (
                                            <td key={k}>{pct(r.policies?.[k]?.MRR)}</td>
                                        ))}
                                    </tr>
                                ))}
                                <tr>
                                    <td>Average of works</td>
                                    {looOrder.map((k) => (
                                        <td key={k}>{pct(loo.summary?.[k]?.MRR_mean_of_poems)}</td>
                                    ))}
                                </tr>
                            </tbody>
                        </table>
                    </div>
                    {Object.entries(loo.significance || {}).map(([k, t]) => (
                        <p key={k} className="sound-sense-note">
                            {k.replace(/_MRR$/, "").replace(/_/g, " ")}:{" "}
                            {typeof t.delta === "number"
                                ? `${t.delta >= 0 ? "+" : ""}${(t.delta * 100).toFixed(1)} points`
                                : "—"}
                            {t.ci95
                                ? ` (${(t.ci95[0] * 100).toFixed(1)} to ${(t.ci95[1] * 100).toFixed(1)}, resampling works)`
                                : ""}
                            {t.significant ? "" : " — within noise"}
                        </p>
                    ))}
                </section>
            ) : null}
            {poems.length ? (
                <section className="sound-sense-section">
                    <h3 className="sound-sense-kicker">Works in the quiz</h3>
                    <div className="sound-sense-table-wrap">
                        <table className="sound-sense-table">
                            <thead>
                                <tr>
                                    <th>Work</th>
                                    <th>Quiz lines</th>
                                    <th>Partner first</th>
                                    <th>In first 3</th>
                                </tr>
                            </thead>
                            <tbody>
                                {poems.map((p) => {
                                    const id = p.poem_id || "";
                                    return (
                                        <tr key={id || "poem"}>
                                            <td>
                                                <button
                                                    type="button"
                                                    className="sound-at-k-open"
                                                    onClick={() =>
                                                        setOpenPoem((cur) =>
                                                            cur === id ? null : id
                                                        )
                                                    }
                                                >
                                                    {prettyPoem(id)}
                                                </button>
                                            </td>
                                            <td>{p.n_queries ?? "—"}</td>
                                            <td>{pct(p["Recall@1"])}</td>
                                            <td>{pct(p["Recall@3"])}</td>
                                        </tr>
                                    );
                                })}
                            </tbody>
                        </table>
                    </div>
                    {poem?.ranked_by_MRR?.length ? (
                        <div className="sound-sense-section">
                            <p className="sound-sense-note">
                                {prettyPoem(poem.poem_id || "")}
                            </p>
                            <PolicyTable rows={poem.ranked_by_MRR} />
                        </div>
                    ) : null}
                </section>
            ) : null}
            {lines.length ? (
                <section className="sound-sense-section">
                    {/* <h3 className="sound-sense-kicker">Quiz lines</h3>
                    <p className="sound-sense-note">
                        Open a line to see where its marked partner ranked and which three lines
                        sounded nearest.
                    </p>
                    {lines.map((line) => {
                        const id = line.seed_id || line.seed_text || "";
                        const ranks = Object.values(line.gold_ranks || {}).filter(
                            (n): n is number => typeof n === "number"
                        );
                        const best = ranks.length ? Math.min(...ranks) : null;
                        const isOpen = openLine === id;
                        return (
                            <article key={id} className="sound-sense-hit">
                                <button
                                    type="button"
                                    className="sound-at-k-open"
                                    aria-expanded={isOpen}
                                    onClick={() =>
                                        setOpenLine((cur) => (cur === id ? null : id))
                                    }
                                >
                                    {brief(line.seed_text || id)}
                                    {best != null ? ` (partner ranked ${best})` : " (partner was not ranked)"}
                                </button>
                                {isOpen && line.top3?.length ? (
                                    <div className="sound-sense-section">
                                        <p className="sound-sense-note">The three lines that sound nearest are:</p>
                                        {line.top3.map((hit, i) => (
                                            <p key={`${hit.id || i}`} className="sound-sense-line">
                                                {i + 1}. {brief(hit.text || hit.id || "")}
                                            </p>
                                        ))}
                                    </div>
                                ) : null}
                            </article>
                        );
                    })} */}
                </section>
            ) : null}
        </div>
    );
}
