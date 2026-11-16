"use client";

import { useEffect, useState } from "react";

type InspectionLine = {
    id: number;
    source: string;
    book: number | null;
    line_number: number | null;
    text: string;
    end_word: string;
    sound: number;
    sense: number | null;
    couplet: { id: number; line_number: number | null; text: string } | null;
};

type CoupletSide = {
    id: number;
    line_number: number | null;
    end_word: string;
    text: string;
};

type Inspection = {
    seed: string;
    found: boolean;
    rhyme: string | null;
    note: string;
    couplets?: {
        poem: string;
        source: string;
        book: number | null;
        left: CoupletSide;
        right: CoupletSide;
    }[];
    lines: InspectionLine[];
};

type ScoredLine = {
    id: number;
    source: string;
    category: string;
    book: number | null;
    line_number: number | null;
    end_word: string;
    text: string;
};

type SeedRow = {
    word: string;
    band: string;
    count: number;
    rhyme: string;
    excluded: number;
    class_size: number;
    hubs?: { word: string; lines: number }[];
    kept: number;
    thin_chain?: boolean;
    scored_lines?: ScoredLine[];
    sense_mean: number | null;
    loose_mean: number | null;
    loose_gap: number | null;
    poem_gap: number | null;
    in_mean: boolean;
};

type Inputs = {
    archive_lines: number;
    draw_seed: number;
    confirm_seed?: number;
    latin_sample?: { id: number; source: string; category: string; line_number: number | null; text: string }[];
    rules: string[];
    poetry?: {
        scored_table?: string;
        poem_nodes_rows?: number;
        verse_lines_scored?: number;
        dropped_footnote_index_remark?: number;
        dropped_latin?: number;
        dropped_annotation?: number;
        iliad_lines?: number;
        iliad_source?: string;
        confirmation?: {
            seed: number;
            lines: number;
            poems: string[];
            seed_words: string[];
            scored: boolean;
        };
        rows_not_used?: number;
        not_scored?: Record<string, number | null>;
    };
    bands: Record<string, { n_eligible: number; count_span: number[] | null }>;
};

type Dist = {
    n: number;
    min: number | null;
    median: number | null;
    mean: number | null;
    max: number | null;
};

type RhymeBlock = {
    n: number;
    mean: number | null;
    p10: number | null;
    p50: number | null;
    p90: number | null;
};

type RhymeReport = {
    status?: string;
    confirmation_scored?: boolean;
    rhyming_couplet: RhymeBlock;
    adjacent_unmatched_sound: RhymeBlock;
    other_poem_unmatched_sound: RhymeBlock;
    rhyme_minus_adjacent: number | null;
    rhyme_minus_other_poem: number | null;
};

type HopSide = {
    end_word: string;
    line_number: number | null;
    text: string;
};

type SoundHops = {
    n: number;
    closest_minus_loosest: number | null;
    sound_sense_rank_corr: number | null;
    bands: {
        band: number;
        label: string;
        n: number;
        sound_mean: number | null;
        sense_mean: number | null;
    }[];
    examples: {
        pair: string;
        sound: number;
        sense: number;
        source: string;
        left: HopSide;
        right: HopSide;
    }[];
};

type ExploratoryDraw = {
    draw: number;
    n: number;
    cosine_gap: number | null;
    percentile: number | null;
    d: number | null;
    p: number | null;
};

type Exploratory = {
    status?: string;
    confirmation_scored?: boolean;
    draws?: ExploratoryDraw[];
    e4?: { empirical_p?: number | null; observed_gap?: number | null; n_null?: number };
    e7?: { gap?: number | null; rhyming_mean?: number | null; adjacent_mean?: number | null };
};

type Diagnostics = {
    n_qualify: number;
    n_band?: number;
    n_rhyme_position?: number;
    n_never_iliad?: number;
    min_n: number;
    minimum_met: boolean;
    n_with_at_least_five_lines: number;
    couplet_span: number[];
    per_couplet_partners: number;
    primary_condition?: string;
    line_draws: number;
    draw_shown: number;
    gap: string;
    cluster_bootstrap?: string;
    pool: Dist;
    scored_lines: Dist;
    families: Dist;
    dropped_annotation: number;
    dropped_latin: number;
    short_end_before?: number;
    short_end_after?: number;
    end_word_d?: number;
    ligature_end_words?: string[];
    aeacides_lines?: number;
    verse_lines: number;
    poem_verse: Record<string, number>;
    poem_scored: Record<string, number>;
    reused_lines?: ReusedLine[];
};

type ReusedLine = {
    id: number;
    seeds: number;
    source: string;
    category: string;
    book: number | null;
    line_number: number | null;
    end_word: string;
    text: string;
};

type DumpLine = {
    condition?: string;
    partner: string;
    pair_count: number;
    couplet_weight?: number;
    from_couplet: string;
    couplet_ids: number[];
    id: number;
    source: string;
    category: string;
    book: number | null;
    line_number: number | null;
    end_word: string;
    text: string;
};

type DumpType = {
    pair: string;
    condition: string;
    weight: number;
    poem: string;
    source: string;
    book: number | null;
    instance_ids: number[][];
    left: { id: number; end_word: string; text: string; line_number: number | null };
    right: { id: number; end_word: string; text: string; line_number: number | null };
};

type DumpSeed = {
    word: string;
    couplets: number;
    distinct_pairs?: number;
    in_iliad?: boolean;
    primary?: boolean;
    types?: DumpType[];
    lines: DumpLine[];
    rhyme_position_lines?: DumpLine[];
};

type StatBlock = {
    n: number;
    mean: number | null;
    d: number | null;
    p: number | null;
    ci_low: number | null;
    ci_high: number | null;
};

type Results = {
    n_seeds_drawn: number;
    n_in_mean: number;
    n_thin_chain?: number;
    loose: StatBlock;
    poem: StatBlock;
    shuffle_loose: number[];
    shuffle_loose_max: number | null;
    shuffle_poem_max: number | null;
    n_shuffle: number;
    without_iliad?: StatBlock;
    kept_by_source?: Record<string, number>;
    class_distribution?: SizeDist;
    neighbor_distribution?: SizeDist;
    partner_distribution?: SizeDist;
    max_class?: number;
    max_neighbor_set?: number;
};

type SizeDist = {
    n: number;
    min: number | null;
    median: number | null;
    mean: number | null;
    max: number | null;
};

type CoupletRow = {
    place: string;
    both: number | null;
    one: number | null;
    neither: number | null;
    gap: number | null;
    ci_low: number | null;
    ci_high: number | null;
    types: number;
    pairs?: number;
    significant: boolean;
};

type CoupletSection = {
    id: string;
    title: string;
    note: string;
    rows: CoupletRow[];
};

type BarPlace = {
    id: string;
    place: string;
    types: number;
    rates: Record<string, number | null>;
    control: Record<string, number | null>;
};

type BarSweep = {
    queries: number;
    couplets: number;
    bars: string[];
    places: BarPlace[];
    crowd: Record<string, number | null>;
    default_bar: string;
    exploratory?: number;
};

type Outcome = {
    holds: boolean;
    bars: { id: string; label: string; ok: boolean }[];
    summary: string;
    couplet_vote: string;
    forms: string;
};

function num(value: number | null | undefined, places = 3): string {
    if (value == null || Number.isNaN(value)) return "—";
    return value.toFixed(places);
}

function show(text: string): string {
    return text.replace(/\s+/g, " ").trim();
}

function hubsOf(row: SeedRow): string {
    const hubs = row.hubs || [];
    if (!hubs.length) return "—";
    return hubs.map((hub) => `${hub.word} ${hub.lines}`).join(" · ");
}

function place(source: string, book: number | null, line: number | null): string {
    const bits = [source || "verse"];
    if (book != null) bits.push(`book ${book}`);
    if (line != null) bits.push(`line ${line}`);
    return bits.join(" · ");
}

type HighSide = {
    source: string;
    category: string;
    book: number | null;
    line_number: number | null;
    end_word: string;
    text: string;
};

type HighPair = {
    score: number;
    shared: number;
    jaccard: number;
    label: string;
    detail?: string;
    words: string;
    left: HighSide[];
    right: HighSide[];
};

type HighReport = {
    floor: number;
    above: number;
    labels: Record<string, number>;
    note: string;
    pairs: HighPair[];
    cross_edition?: HighPair[];
};

function sidePlace(side: HighSide): string {
    const bits = [side.source, side.category];
    if (side.book != null && side.book >= 1 && side.book <= 24) bits.push(`book ${side.book}`);
    if (side.line_number != null) bits.push(`L${side.line_number}`);
    return bits.join(" · ");
}

function HighPairs() {
    const [report, setReport] = useState<HighReport | null>(null);
    const [missing, setMissing] = useState(false);
    useEffect(() => {
        let live = true;
        fetch("/high_couplet_pairs.json")
            .then((res) => (res.ok ? res.json() : Promise.reject(new Error("missing"))))
            .then((data: HighReport) => {
                if (live) setReport(data);
            })
            .catch(() => {
                if (live) setMissing(true);
            });
        return () => {
            live = false;
        };
    }, []);
    if (missing) {
        return (
            <p className="sound-sense-note">
                The highest-pair list is not in the page yet.
            </p>
        );
    }
    if (!report) return null;
    else console.log("REPORT!!! ", report)
    return (
        <section className="sound-sense-section">
            {/* <h3 className="sound-sense-kicker">Highest stored couplet pairs</h3>
            <p className="sound-sense-note">
                {report.above} pairs sit above {report.floor.toFixed(2)}. The rows below are the ones near the top, with a second printing named as a printing and a real repetition named as one. {report.note}
            </p>
            <div className="sound-sense-table-wrap">
                <table className="sound-sense-table sound-sense-pairs">
                    <thead>
                        <tr>
                            <th>Cosine</th>
                            <th>What it is</th>
                            <th>Pair</th>
                            <th>Edition and text</th>
                        </tr>
                    </thead>
                    <tbody>
                        {report.pairs.map((row, index) => (
                            <tr key={`${row.words}-${index}`}>
                                <td>{row.score.toFixed(3)}</td>
                                <td>
                                    {row.label}
                                    {row.detail ? <div className="sound-sense-note">{row.detail}</div> : null}
                                </td>
                                <td>{row.words}</td>
                                <td>
                                    {row.left.map((side) => (
                                        <div key={`${side.source}-${side.line_number}-${side.end_word}`}>
                                            {sidePlace(side)} — {side.end_word}: {side.text}
                                        </div>
                                    ))}
                                    {row.right.map((side) => (
                                        <div key={`r-${side.source}-${side.line_number}-${side.end_word}`}>
                                            {sidePlace(side)} — {side.end_word}: {side.text}
                                        </div>
                                    ))}
                                </td>
                            </tr>
                        ))}
                    </tbody>
                </table>
            </div> */}
        </section>
    );
}

export default function SoundSenseFigure() {
    const [running, setRunning] = useState(false);
    const [status, setStatus] = useState("");
    const [error, setError] = useState("");
    const [inspection, setInspection] = useState<Inspection | null>(null);
    const [inputs, setInputs] = useState<Inputs | null>(null);
    const [outputs, setOutputs] = useState<SeedRow[] | null>(null);
    const [results, setResults] = useState<Results | null>(null);
    const [outcome, setOutcome] = useState<Outcome | null>(null);
    const [diagnostics, setDiagnostics] = useState<Diagnostics | null>(null);
    const [dump, setDump] = useState<DumpSeed[] | null>(null);
    const [rhyme, setRhyme] = useState<RhymeReport | null>(null);
    const [hops, setHops] = useState<SoundHops | null>(null);
    const [exploratory, setExploratory] = useState<Exploratory | null>(null);
    const [coupletSections, setCoupletSections] = useState<CoupletSection[]>([]);
    const [coupletNote, setCoupletNote] = useState("");
    const [barSweep, setBarSweep] = useState<BarSweep | null>(null);

    useEffect(() => {
        console.log("WHAT IS EXPLORATORY: ", exploratory);
    }, [exploratory]);

    async function run(test: "rhyme" | "seed" | "couplet" | "bar") {
        setRunning(true);
        setError("");
        setStatus("Reading verse lines from the archive…");
        setInspection(null);
        setInputs(null);
        setOutputs(null);
        setResults(null);
        setOutcome(null);
        setDiagnostics(null);
        setDump(null);
        setRhyme(null);
        setHops(null);
        setExploratory(null);
        setCoupletSections([]);
        setCoupletNote("");
        setBarSweep(null);
        try {
            const res = await fetch("/api/scriblerus/figures/sound-sense", {
                method: "POST",
                headers: {
                    Accept: "text/event-stream",
                    "Content-Type": "application/json",
                },
                body: JSON.stringify({ test }),
            });
            if (!res.ok || !res.body) {
                setError("The run did not start. Is the API up?");
                setStatus("");
                return;
            }
            const reader = res.body.getReader();
            const decoder = new TextDecoder();
            let buf = "";
            while (true) {
                const { done, value } = await reader.read();
                if (done) break;
                buf += decoder.decode(value, { stream: true });
                const chunks = buf.split("\n\n");
                buf = chunks.pop() || "";
                for (const chunk of chunks) {
                    const data = chunk
                        .split("\n")
                        .filter((line) => line.startsWith("data:"))
                        .map((line) => line.slice(5).trim())
                        .join("");
                    if (!data) continue;
                    let ev: Record<string, unknown>;
                    try {
                        ev = JSON.parse(data);
                    } catch {
                        continue;
                    }
                    if (ev.type === "status" && typeof ev.preview === "string") {
                        setStatus(ev.preview);
                    } else if (ev.type === "inspection") {
                        setInspection(ev.inspection as Inspection);
                    } else if (ev.type === "io") {
                        setInputs(ev.inputs as Inputs);
                        setOutputs(ev.outputs as SeedRow[]);
                    } else if (ev.type === "diagnostics") {
                        setDiagnostics(ev.diagnostics as Diagnostics);
                    } else if (ev.type === "dump") {
                        setDump(ev.dump as DumpSeed[]);
                    } else if (ev.type === "rhyme") {
                        setRhyme(ev.rhyme as RhymeReport);
                    } else if (ev.type === "sound_hops") {
                        setHops(ev.sound_hops as SoundHops);
                        setStatus("");
                    } else if (ev.type === "couplet_section") {
                        const section = ev.section as CoupletSection;
                        setCoupletSections((prev) => [...prev.filter((item) => item.id !== section.id), section]);
                    } else if (ev.type === "bar_sweep") {
                        setBarSweep(ev.bar_sweep as BarSweep);
                        setStatus("");
                    } else if (ev.type === "couplet") {
                        const body = ev.couplet as { sound?: string; question?: string };
                        setCoupletNote([body?.question, body?.sound].filter(Boolean).join(" "));
                        setStatus("");
                    } else if (ev.type === "exploratory") {
                        setExploratory(ev.exploratory as Exploratory);
                        setStatus("");
                    } else if (ev.type === "results") {
                        setResults(ev.results as Results);
                        setOutcome(ev.outcome as Outcome);
                        setStatus("");
                    } else if (ev.type === "error") {
                        setError(String(ev.error || "The run stopped."));
                    }
                }
            }
        } catch {
            setError("The run stopped before the outcome.");
        } finally {
            setRunning(false);
        }
    }

    return (
        <div className="sound-sense">
            <div className="sound-sense-actions">
                <button
                    type="button"
                    className="sound-sense-run"
                    onClick={() => run("bar")}
                    disabled={running}
                >
                    {running ? "Running…" : "Run the bar sweep"}
                </button>
                <button
                    type="button"
                    className="sound-sense-run"
                    onClick={() => run("couplet")}
                    disabled={running}
                >
                    Run the couplet test
                </button>
                <button
                    type="button"
                    className="sound-sense-run"
                    onClick={() => run("rhyme")}
                    disabled={running}
                >
                    Run the rhyme test
                </button>
                <button
                    type="button"
                    className="sound-sense-run"
                    onClick={() => run("seed")}
                    disabled={running}
                >
                    Run the seed test
                </button>
            </div>
            <p className="sound-sense-note">
                The bar sweep asks how often Pope&apos;s other use of a couplet clears the Similar bar, and how crowded that bar is. The couplet test is the cosine table. The list under this note is the thirty highest stored pairs. A cosine near 1.00 there is the same couplet printed again. The Similar bar is a floor, so those lines still clear 0.56 and 0.70. None of this scores the reserved fifth, and none of it changes Search.
            </p>
            <HighPairs />
            {barSweep ? (
                <section className="sound-sense-section">
                    <h3 className="sound-sense-kicker">Similar bar sweep</h3>
                    <p className="sound-sense-note">
                        {barSweep.queries} couplets from Pope&apos;s poems, among {barSweep.couplets} couplets in the exploratory verse. Each cell is the share of those couplets whose other instance clears that bar. The second number is a couplet that shares only one end word.
                    </p>
                    <div className="sound-sense-table-wrap">
                        <table className="sound-sense-table">
                            <thead>
                                <tr>
                                    <th>Where the other couplet sits</th>
                                    <th>Types</th>
                                    {barSweep.bars.map((bar) => (
                                        <th key={bar}>{bar === barSweep.default_bar ? `${bar} default` : bar}</th>
                                    ))}
                                </tr>
                            </thead>
                            <tbody>
                                {barSweep.places.map((row) => (
                                    <tr key={row.id}>
                                        <td>{row.place}</td>
                                        <td>{row.types}</td>
                                        {barSweep.bars.map((bar) => (
                                            <td key={bar}>
                                                {num(row.rates[bar], 2)} / {num(row.control[bar], 2)}
                                            </td>
                                        ))}
                                    </tr>
                                ))}
                                <tr>
                                    <td>Lines that also clear</td>
                                    <td>{barSweep.queries}</td>
                                    {barSweep.bars.map((bar) => (
                                        <td key={bar}>{num(barSweep.crowd[bar], 1)}</td>
                                    ))}
                                </tr>
                            </tbody>
                        </table>
                    </div>
                </section>
            ) : null}
            {coupletNote ? <p className="sound-sense-note">{coupletNote}</p> : null}
            {coupletSections.map((section) => (
                <section key={section.id} className="sound-sense-section">
                    <h3 className="sound-sense-kicker">{section.title}</h3>
                    <p className="sound-sense-note">{section.note}</p>
                    <div className="sound-sense-table-wrap">
                        <table className="sound-sense-table">
                            <thead>
                                <tr>
                                    <th>Where the other couplet sits</th>
                                    <th>Both end words</th>
                                    <th>One end word</th>
                                    <th>Gap</th>
                                    <th>Interval</th>
                                    <th>Types</th>
                                    <th>Pairs</th>
                                </tr>
                            </thead>
                            <tbody>
                                {section.rows.map((row) => (
                                    <tr key={row.place}>
                                        <td>{row.place}{row.significant ? " · above zero" : ""}</td>
                                        <td>{num(row.both)}</td>
                                        <td>{num(row.one)}</td>
                                        <td>{num(row.gap)}</td>
                                        <td>{num(row.ci_low)} to {num(row.ci_high)}</td>
                                        <td>{row.types}</td>
                                        <td>{row.pairs ?? "—"}</td>
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                </section>
            ))}
            {status ? <p className="sound-sense-status">{status}</p> : null}
            {error ? <p className="sound-sense-error">{error}</p> : null}

            {rhyme ? (
                <section className="sound-sense-section">
                    <h3 className="sound-sense-kicker">Rhyming lines</h3>
                    <p className="sound-sense-note">
                        Exploratory poems only. A rhyming couplet is {num(rhyme.rhyme_minus_adjacent)} closer in meaning than the next line whose sound does not match, and {num(rhyme.rhyme_minus_other_poem)} closer than a line in another poem.
                    </p>
                    <div className="sound-sense-table-wrap">
                        <table className="sound-sense-table">
                            <thead>
                                <tr>
                                    <th>Pair</th>
                                    <th>Lines</th>
                                    <th>Mean sense</th>
                                    <th>Median</th>
                                </tr>
                            </thead>
                            <tbody>
                                <tr>
                                    <td>Rhyming couplet</td>
                                    <td>{rhyme.rhyming_couplet.n}</td>
                                    <td>{num(rhyme.rhyming_couplet.mean)}</td>
                                    <td>{num(rhyme.rhyming_couplet.p50)}</td>
                                </tr>
                                <tr>
                                    <td>Next line, sound does not match</td>
                                    <td>{rhyme.adjacent_unmatched_sound.n}</td>
                                    <td>{num(rhyme.adjacent_unmatched_sound.mean)}</td>
                                    <td>{num(rhyme.adjacent_unmatched_sound.p50)}</td>
                                </tr>
                                <tr>
                                    <td>Other poem, sound does not match</td>
                                    <td>{rhyme.other_poem_unmatched_sound.n}</td>
                                    <td>{num(rhyme.other_poem_unmatched_sound.mean)}</td>
                                    <td>{num(rhyme.other_poem_unmatched_sound.p50)}</td>
                                </tr>
                            </tbody>
                        </table>
                    </div>
                </section>
            ) : null}

            {hops ? (
                <section className="sound-sense-section">
                    <h3 className="sound-sense-kicker">Closest sound hops</h3>
                    <p className="sound-sense-note">
                        A sound hop is the step from one line of a rhyming couplet to the other. The bands split those hops by how closely the end words match. Closest minus loosest, in sense, is {num(hops.closest_minus_loosest)}. Rank agreement of sound and sense is {num(hops.sound_sense_rank_corr)}. A number near zero means the tightest rhymes are not also the closer meanings.
                    </p>
                    <div className="sound-sense-table-wrap">
                        <table className="sound-sense-table">
                            <thead>
                                <tr>
                                    <th>Sound match</th>
                                    <th>Hops</th>
                                    <th>Mean sound</th>
                                    <th>Mean sense</th>
                                </tr>
                            </thead>
                            <tbody>
                                {hops.bands.map((band) => (
                                    <tr key={band.label}>
                                        <td>{band.label}</td>
                                        <td>{band.n}</td>
                                        <td>{num(band.sound_mean)}</td>
                                        <td>{num(band.sense_mean)}</td>
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                    {hops.examples.map((row) => (
                        <article key={row.pair} className="sound-sense-hit">
                            <p className="sound-sense-meta">
                                {row.pair} · {row.source} · sound {num(row.sound)} · sense {num(row.sense)}
                            </p>
                            <p className="sound-sense-line">
                                {row.left.line_number != null ? `${row.left.line_number}. ` : ""}
                                {show(row.left.text)}
                            </p>
                            <p className="sound-sense-couplet">
                                {row.right.line_number != null ? `${row.right.line_number}. ` : ""}
                                {show(row.right.text)}
                            </p>
                        </article>
                    ))}
                </section>
            ) : null}

            {exploratory?.draws?.length ? (
                <section className="sound-sense-section">
                    <h3 className="sound-sense-kicker">Seed test</h3>
                    <p className="sound-sense-note">
                        Exploratory poems only. This is the mid-line seed gap, not the rhyme-line comparison above.
                        {exploratory.e7?.gap != null
                            ? ` Rhyming couplets sit ${num(exploratory.e7.gap)} above adjacent lines that do not rhyme.`
                            : ""}
                        {exploratory.e4?.empirical_p != null
                            ? ` Shuffle p is ${num(exploratory.e4.empirical_p, 4)}.`
                            : ""}
                    </p>
                    <div className="sound-sense-table-wrap">
                        <table className="sound-sense-table">
                            <thead>
                                <tr>
                                    <th>Draw</th>
                                    <th>Seeds</th>
                                    <th>Gap</th>
                                    <th>Percentile</th>
                                    <th>d</th>
                                    <th>p</th>
                                </tr>
                            </thead>
                            <tbody>
                                {exploratory.draws.map((draw) => (
                                    <tr key={draw.draw}>
                                        <td>{draw.draw}</td>
                                        <td>{draw.n}</td>
                                        <td>{num(draw.cosine_gap, 4)}</td>
                                        <td>{num(draw.percentile, 2)}</td>
                                        <td>{num(draw.d)}</td>
                                        <td>{num(draw.p, 4)}</td>
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                </section>
            ) : null}

            {diagnostics ? (
                <section className="sound-sense-section">
                    <h3 className="sound-sense-kicker">Diagnostics</h3>
                    <p className="sound-sense-note">
                        Primary test is mid-line. {diagnostics.n_qualify} seeds have{" "}
                        {diagnostics.couplet_span[0]} to {diagnostics.couplet_span[1]} couplets and at least one
                        mid-line partner line. The declared minimum is {diagnostics.min_n}
                        {diagnostics.minimum_met ? ", and that minimum is met." : ", and that minimum is not met."}{" "}
                        {diagnostics.n_with_at_least_five_lines} of them have at least five scored lines.{" "}
                        {diagnostics.n_rhyme_position ?? 0} seeds in that couplet band also have a rhyme-position
                        draw, reported separately. {diagnostics.n_never_iliad ?? 0} primary seeds never occur in the
                        Iliad. No sense gap is computed, so the cluster bootstrap has no standard error to report.
                        Draw {diagnostics.draw_shown} of {diagnostics.line_draws} is shown. At most{" "}
                        {diagnostics.per_couplet_partners} partner words come from each distinct couplet, and a
                        repeated couplet is one weighted draw.
                    </p>
                    <p className="sound-sense-note">
                        Pool size min {diagnostics.pool.min ?? "—"}, median {diagnostics.pool.median ?? "—"}, mean{" "}
                        {num(diagnostics.pool.mean, 1)}, max {diagnostics.pool.max ?? "—"}. Scored lines min{" "}
                        {diagnostics.scored_lines.min ?? "—"}, median {diagnostics.scored_lines.median ?? "—"}, mean{" "}
                        {num(diagnostics.scored_lines.mean, 1)}, max {diagnostics.scored_lines.max ?? "—"}. Distinct
                        couplets among those lines: min {diagnostics.families.min ?? "—"}, median{" "}
                        {diagnostics.families.median ?? "—"}, max {diagnostics.families.max ?? "—"}.
                    </p>
                    <p className="sound-sense-note">
                        {diagnostics.verse_lines} exploratory verse lines. {diagnostics.dropped_annotation} editorial
                        notes dropped. {diagnostics.dropped_latin} Latin lines dropped. Lines whose end word is two
                        letters or fewer: {diagnostics.short_end_before ?? "—"} before apostrophe folding,{" "}
                        {diagnostics.short_end_after ?? "—"} after. End word “d” remains on{" "}
                        {diagnostics.end_word_d ?? "—"} lines. Ligature end words left unfolded:{" "}
                        {(diagnostics.ligature_end_words || []).join(", ") || "none"}. Folded aeacides lines:{" "}
                        {diagnostics.aeacides_lines ?? 0}.
                    </p>
                    {(diagnostics.reused_lines || []).length ? (
                        <p className="sound-sense-note">
                            Most reused scored lines:{" "}
                            {diagnostics.reused_lines!.map(
                                (line) =>
                                    `${line.id} ${line.end_word} ×${line.seeds} seeds (${line.source} ${line.category})`
                            ).join(" · ")}
                        </p>
                    ) : null}
                    <p className="sound-sense-note">
                        Verse lines by poem:{" "}
                        {Object.entries(diagnostics.poem_verse)
                            .map(([name, count]) => `${name} ${count}`)
                            .join(" · ")}
                    </p>
                    <p className="sound-sense-note">
                        Scored lines by poem:{" "}
                        {Object.entries(diagnostics.poem_scored)
                            .map(([name, count]) => `${name} ${count}`)
                            .join(" · ") || "none"}
                    </p>
                </section>
            ) : null}

            {dump ? (
                <section className="sound-sense-section">
                    <h3 className="sound-sense-kicker">Twenty seeds</h3>
                    {dump.map((seed) => (
                        <article key={seed.word} className="sound-sense-hit">
                            <p className="sound-sense-meta">
                                {seed.word} · {seed.couplets} couplets · {seed.distinct_pairs ?? "—"} distinct pairs
                                {seed.in_iliad === false ? " · never in the Iliad" : ""}
                                {seed.primary === false ? " · no mid-line draw" : ""}
                            </p>
                            {(seed.types || []).map((pair) => (
                                <p key={`${pair.condition}-${pair.pair}`} className="sound-sense-line">
                                    {pair.condition} · {pair.pair} · weight {pair.weight} ·{" "}
                                    {pair.instance_ids.map((ids) => ids.join("/")).join(", ")} · {pair.source} ·{" "}
                                    {pair.poem}
                                    {pair.book != null ? ` · book ${pair.book}` : ""} · {show(pair.left.text)} /{" "}
                                    {show(pair.right.text)}
                                </p>
                            ))}
                            {seed.lines.map((line) => (
                                <p key={`mid-${line.from_couplet}-${line.id}`} className="sound-sense-line">
                                    {line.condition || "seed_mid_line"} · from {line.from_couplet} (
                                    {line.couplet_ids.join("/")}) · weight {line.couplet_weight ?? 1} · partner{" "}
                                    {line.partner} ×{line.pair_count} · {line.id} · {line.source} · {line.category}
                                    {line.line_number != null ? ` · line ${line.line_number}` : ""} · {line.end_word} ·{" "}
                                    {show(line.text)}
                                </p>
                            ))}
                            {(seed.rhyme_position_lines || []).map((line) => (
                                <p key={`rhyme-${line.from_couplet}-${line.id}`} className="sound-sense-line">
                                    {line.condition || "seed_in_rhyme_position"} · from {line.from_couplet} (
                                    {line.couplet_ids.join("/")}) · weight {line.couplet_weight ?? 1} · partner{" "}
                                    {line.partner} ×{line.pair_count} · {line.id} · {line.source} · {line.category}
                                    {line.line_number != null ? ` · line ${line.line_number}` : ""} · {line.end_word} ·{" "}
                                    {show(line.text)}
                                </p>
                            ))}
                        </article>
                    ))}
                </section>
            ) : null}

            {inspection ? (
                <section className="sound-sense-section">
                    <h3 className="sound-sense-kicker">Inspection</h3>
                    <p className="sound-sense-note">{inspection.note}</p>
                    {(inspection.couplets || []).map((pair) => (
                        <article key={`${pair.left.id}-${pair.right.id}`} className="sound-sense-hit">
                            <p className="sound-sense-meta">
                                Poem rhyme · {pair.poem}
                                {pair.book != null ? ` · book ${pair.book}` : ""} · {pair.left.end_word}/
                                {pair.right.end_word}
                            </p>
                            <p className="sound-sense-line">{show(pair.left.text)}</p>
                            <p className="sound-sense-couplet">{show(pair.right.text)}</p>
                        </article>
                    ))}
                    {inspection.lines.map((row) => (
                        <article key={row.id} className="sound-sense-hit">
                            <p className="sound-sense-meta">
                                {place(row.source, row.book, row.line_number)}
                                {" · "}
                                last word {row.end_word}
                                {" · "}
                                pairs {num(row.sound, 0)}
                                {" · "}
                                sense {num(row.sense)}
                            </p>
                            <p className="sound-sense-line">{show(row.text)}</p>
                            {row.couplet ? (
                                <p className="sound-sense-couplet">
                                    <span>
                                        {row.couplet.line_number != null
                                            ? `Line ${row.couplet.line_number} · `
                                            : ""}
                                        couplet
                                    </span>
                                    {show(row.couplet.text)}
                                </p>
                            ) : (
                                <p className="sound-sense-couplet">No paired line number beside this one.</p>
                            )}
                        </article>
                    ))}
                </section>
            ) : null}

            {inputs && outputs ? (
                <section className="sound-sense-section">
                    <h3 className="sound-sense-kicker">Input and output</h3>
                    {inputs.poetry ? (
                        <p className="sound-sense-note">
                            Scored table {inputs.poetry.scored_table || "poem_nodes"} ·{" "}
                            {inputs.poetry.verse_lines_scored ?? inputs.archive_lines} verse lines used
                            {inputs.poetry.poem_nodes_rows != null
                                ? ` of ${inputs.poetry.poem_nodes_rows} poem_nodes rows`
                                : ""}
                            {inputs.poetry.dropped_footnote_index_remark != null
                                ? ` · ${inputs.poetry.dropped_footnote_index_remark} footnote, index, or remark rows not used`
                                : ""}
                            {inputs.poetry.dropped_annotation != null
                                ? ` · ${inputs.poetry.dropped_annotation} editorial lines with a line-number prefix not used`
                                : ""}
                            {inputs.poetry.dropped_latin != null
                                ? ` · ${inputs.poetry.dropped_latin} Latin lines not used`
                                : ""}
                            {inputs.poetry.iliad_lines != null
                                ? ` · ${inputs.poetry.iliad_lines} of the scored lines are ${inputs.poetry.iliad_source || "the Iliad"}`
                                : ""}
                            {inputs.poetry.confirmation
                                ? ` · ${inputs.poetry.confirmation.lines} lines in ${inputs.poetry.confirmation.poems.length} poem groups reserved (confirmation seed ${inputs.poetry.confirmation.seed}) and not scored`
                                : ""}
                            . Not scored:{" "}
                            {Object.entries(inputs.poetry.not_scored || {})
                                .map(([name, count]) => `${name} ${count ?? "—"}`)
                                .join(" · ") || "none listed"}
                            .
                        </p>
                    ) : null}
                    <p className="sound-sense-note">
                        {inputs.archive_lines} verse lines. Draw seed {inputs.draw_seed}.{" "}
                        {Object.entries(inputs.bands)
                            .map(([name, band]) => {
                                const span = band.count_span
                                    ? `${band.count_span[0]}–${band.count_span[1]}`
                                    : "empty";
                                return `${name} ${band.n_eligible} eligible (${span})`;
                            })
                            .join(" · ")}
                    </p>
                    <ul className="sound-sense-rules">
                        {inputs.rules.map((rule) => (
                            <li key={rule}>{rule}</li>
                        ))}
                    </ul>
                    <div className="sound-sense-table-wrap">
                        <table className="sound-sense-table">
                            <thead>
                                <tr>
                                    <th>Seed</th>
                                    <th>Band</th>
                                    <th>Count</th>
                                    <th>Lines in class</th>
                                    <th>Kept</th>
                                    <th>Sense</th>
                                    <th>Gap</th>
                                    <th>Same poem</th>
                                </tr>
                            </thead>
                            <tbody>
                                {outputs.map((row) => (
                                    <tr key={row.word}>
                                        <td>{row.word}</td>
                                        <td>{row.band}</td>
                                        <td>{row.count}</td>
                                        <td>{hubsOf(row)}</td>
                                        <td>{row.kept}</td>
                                        <td>{num(row.sense_mean)}</td>
                                        <td>{num(row.loose_gap)}</td>
                                        <td>{num(row.poem_gap)}</td>
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                    {inputs.latin_sample && inputs.latin_sample.length ? (
                        <div className="sound-sense-note">
                            <p>Latin lines left out, first {inputs.latin_sample.length}:</p>
                            {inputs.latin_sample.map((line) => (
                                <p key={String(line.id)} className="sound-sense-line">
                                    {line.id} · {line.source}
                                    {line.category ? ` · ${line.category}` : ""}
                                    {line.line_number != null ? ` · line ${line.line_number}` : ""} · {show(line.text)}
                                </p>
                            ))}
                        </div>
                    ) : null}
                    {inputs.poetry?.confirmation?.seed_words?.length ? (
                        <p className="sound-sense-note">
                            Reserved confirmation seeds, not scored: {inputs.poetry.confirmation.seed_words.join(", ")}.
                        </p>
                    ) : null}
                    {outputs.map((row) => (
                        <article key={`lines-${row.word}`} className="sound-sense-card">
                            <p className="sound-sense-meta">
                                {row.word}
                                {row.thin_chain ? " · fewer than five second-hop lines, not in the mean" : ""}
                            </p>
                            {(row.scored_lines || []).map((line) => (
                                <p key={line.id} className="sound-sense-line">
                                    {line.id} · {line.source}
                                    {line.category ? ` · ${line.category}` : ""}
                                    {line.line_number != null ? ` · line ${line.line_number}` : ""} · {line.end_word} · {show(line.text)}
                                </p>
                            ))}
                            {!(row.scored_lines || []).length ? (
                                <p className="sound-sense-line">No second-hop line.</p>
                            ) : null}
                        </article>
                    ))}
                </section>
            ) : null}

            {results ? (
                <section className="sound-sense-section">
                    <h3 className="sound-sense-kicker">Results</h3>
                    <p className="sound-sense-note">
                        {results.n_in_mean} of {results.n_seeds_drawn} seeds entered the mean.
                        {results.n_thin_chain != null
                            ? ` ${results.n_thin_chain} seeds had fewer than five second-hop lines and stayed out.`
                            : ""}{" "}
                        Loose gap {num(results.loose.mean)}, d {num(results.loose.d, 2)}, sign-flip p{" "}
                        {num(results.loose.p, 4)}, interval {num(results.loose.ci_low)} to{" "}
                        {num(results.loose.ci_high)}. Same-poem gap {num(results.poem.mean)} on{" "}
                        {results.poem.n} seeds. {results.n_shuffle} shuffled maps, largest loose gap{" "}
                        {num(results.shuffle_loose_max)}, largest same-poem gap{" "}
                        {num(results.shuffle_poem_max)}. One-hop couplet lines per seed: min{" "}
                        {results.class_distribution?.min ?? "—"}, median{" "}
                        {results.class_distribution?.median ?? "—"}, mean{" "}
                        {num(results.class_distribution?.mean, 1)}, max{" "}
                        {results.class_distribution?.max ?? "—"}. At most {results.max_class ?? 40} partner words are
                        admitted. Neighbor sets: min {results.neighbor_distribution?.min ?? "—"}, mean{" "}
                        {num(results.neighbor_distribution?.mean, 1)}, max{" "}
                        {results.neighbor_distribution?.max ?? "—"} (limit {results.max_neighbor_set ?? 10} lines, two per
                        last word). Partner words before that cap: min {results.partner_distribution?.min ?? "—"}, median{" "}
                        {results.partner_distribution?.median ?? "—"}, max {results.partner_distribution?.max ?? "—"}.
                        Without the Iliad, gap{" "}
                        {num(results.without_iliad?.mean)} on {results.without_iliad?.n ?? 0} seeds.
                        {results.kept_by_source
                            ? ` Scored lines by poem: ${Object.entries(results.kept_by_source)
                                  .map(([name, count]) => `${name} ${count}`)
                                  .join(" · ")}.`
                            : ""}
                    </p>
                </section>
            ) : null}

            {outcome ? (
                <section className="sound-sense-section">
                    <h3 className="sound-sense-kicker">Outcome</h3>
                    <p className={outcome.holds ? "sound-sense-hold" : "sound-sense-note"}>
                        {outcome.summary}
                    </p>
                    <ul className="sound-sense-bars">
                        {outcome.bars.map((bar) => (
                            <li key={bar.id}>
                                {bar.ok ? "Holds" : "Short"} · {bar.label}
                            </li>
                        ))}
                    </ul>
                    <p className="sound-sense-note">{outcome.couplet_vote}</p>
                    <p className="sound-sense-note">{outcome.forms}</p>
                </section>
            ) : null}
        </div>
    );
}
