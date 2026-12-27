"use client";

import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { AskResult, POST, SearchGlance, SearchHit, SearchHitVariant, SearchProgress, SimilarsProps, type SoundDeskActivity } from "../constants";
import {
    formatLastMixNote,
    loadTrainPrefs,
    markLastMixSeen,
    type LastMixSnapshot,
} from "./trainPrefs";
import HeldAskCharts from "../lab/HeldAskCharts";
import PathsAsideCharts from "../lab/PathsAsideCharts";
import HopTrail from "./HopTrail";
import { lumpTitleForHit, workTitle } from "../literaryWorks";
import { splitCola } from "../splitCola";
import { fetchData } from "../utils/utils";
import {
    currentContraryRunId,
    getBans,
    isContraryPaused,
    onContraryPause,
    pruneDroppedContraryHits,
    trackContraryController,
} from "../utils/hitlContrary";
import { CircularProgress } from "@mui/material";
import {
    rememberSoundHopCandidate,
    rememberSoundHopContext,
} from "./soundHopContext";

export type { SoundDeskActivity };

/** Desk page size when Matches glut and the Ask was not scoped tighter. */
const DESK_MATCH_BATCH = 20;

/** Prefer a complete sentence: stretch past a soft length to the next . ! ? ;.
 *  Skip terminators inside open quotes (Tub dialogue) and common abbreviations.
 *  Straight/curly apostrophes in contractions must NOT toggle quote state —
 *  that left Tub prose hard-cut at 480 chars mid-word ("swingeing fall o…").
 */
function clipToSentenceEnd(text: string, softMax = 480, hardMax = 1200): string {
    const t = text.trim();
    if (!t || t.length <= softMax) return t;

    const stretchMax = Math.max(hardMax * 2, hardMax + 600, 1600);
    const window = t.slice(0, Math.min(t.length, stretchMax));
    const openers = "\"\u201c\u2018";
    const closers = "\"\u201d\u2019";
    // Include dotted Latin (i.e. / e.g.) — token-before-dot alone amputates
    // Warburton lemmas at ``… &c. ] i.e.``.
    const abbrev =
        /(?:Mr|Mrs|Ms|Dr|St|Prof|Rev|Hon|Gen|Col|Sgt|viz|etc|vol|&c|cent|Esq|Jr|Sr|ver|vv|cf|ibid|ib|pp|ll|i\.e|e\.g|a\.d|b\.c|n\.b|q\.v|p\.s)\.$/i;

    const quoteDelta = (ch: string, inQuote: boolean): boolean => {
        // Only paired quotation marks — never ASCII/curly apostrophe alone.
        if (ch === '"') return !inQuote;
        if (!inQuote && ch === "\u201c") return true;
        if (inQuote && ch === "\u201d") return false;
        if (!inQuote && ch === "\u2018") return true;
        if (inQuote && ch === "\u2019") return false;
        return inQuote;
    };

    const scanQuoteUntil = (end: number): boolean => {
        let inQuote = false;
        for (let i = 0; i < end && i < window.length; i++) {
            inQuote = quoteDelta(window[i], inQuote);
        }
        return inQuote;
    };

    const isAbbrevStop = (end: number): boolean => {
        const left = window.slice(Math.max(0, end - 12), end);
        return abbrev.test(left);
    };

    const nextTerminator = (start: number): number | null => {
        let inQuote = scanQuoteUntil(start);
        for (let i = start; i < window.length; i++) {
            const ch = window[i];
            if (openers.includes(ch) || closers.includes(ch)) {
                inQuote = quoteDelta(ch, inQuote);
                continue;
            }
            if (!inQuote && ".!?…;".includes(ch)) {
                let end = i + 1;
                while (end < window.length && "\"\u201c\u201d')\u2019]".includes(window[end])) {
                    end++;
                }
                if (ch === "." && isAbbrevStop(end)) continue;
                return end;
            }
        }
        return null;
    };

    const forward = nextTerminator(softMax);
    if (forward != null) return window.slice(0, forward).trimEnd();

    const floor = Math.floor(softMax / 2);
    let inQuote = false;
    let lastEnd: number | null = null;
    for (let i = 0; i < softMax && i < window.length; i++) {
        const ch = window[i];
        if (openers.includes(ch) || closers.includes(ch)) {
            inQuote = quoteDelta(ch, inQuote);
            continue;
        }
        if (!inQuote && ".!?…;".includes(ch) && i >= floor) {
            let end = i + 1;
            while (end < window.length && "\"\u201c\u201d')\u2019]".includes(window[end])) {
                end++;
            }
            if (ch === "." && isAbbrevStop(end)) continue;
            lastEnd = end;
        }
    }
    if (lastEnd != null) return window.slice(0, lastEnd).trimEnd();
    // No safe stop inside the window — keep the full span rather than a mid-word cut.
    return t;
}

function hitDisplayText(hit: SearchHit | SearchHitVariant): string {
    const match = (hit.match_text || "").trim();
    const full =
        typeof hit.full_text === "string" && hit.full_text
            ? hit.full_text.trim()
            : "";
    const body = (hit.text || "").trim();
    const unit =
        "display_unit" in hit && hit.display_unit && typeof hit.display_unit === "object"
            ? (hit.display_unit as {
                display_kind?: string;
                line_count?: number | null;
                rhyme_unit?: number | null;
            })
            : null;
    // Motif exact / DNB alias: prefer the Motif sentence in match_text over a
    // longer swamp full_text (Utopia→Thomas More was showing Brutus swamp).
    // Never do that to verse — match_text may still be the seed line while
    // full_text is the couplet (Quaker DNB amputate).
    const motifish = Boolean(
        hit.exact_match ||
            hit.lexical_hit ||
            hit.dnb_alias_hold ||
            hit.sense_claim === "exact" ||
            hit.sense_claim === "dnb_alias"
    );
    const verseish =
        unit?.display_kind === "verse" ||
        hit.table === "poem_nodes" ||
        hit.table === "play_nodes";
    let raw = full || body || match;
    if (
        motifish &&
        !verseish &&
        match &&
        raw &&
        match.length < raw.length * 0.85
    ) {
        raw = match;
    } else if (!raw) {
        raw = match;
    }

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
        return lines.slice(0, Math.max(2, n)).join("\n").trim();
    }
    // Play speech: already clipped to one speaker on the backend.
    if (unit?.display_kind === "speech") {
        return (raw || "").trim();
    }
    // Prose: backend focus_prose_unit already chose the sentence — don't re-clip
    // (second pass was cutting Tub quotes / Mr./Dr. abbreviations).
    if (unit?.display_kind === "prose") {
        return (raw || "").trim();
    }
    // Motif-focused span is already a defendable sentence — do not soft-clip
    // at ';' and amputate the Motif.
    if (motifish && match && raw === match) {
        return raw;
    }
    return clipToSentenceEnd(raw || "");
}

/** Verse lines on the card that Find Sound Match may start from. */
function verseHopLines(hit: SearchHit | SearchHitVariant): string[] {
    const unit =
        "display_unit" in hit && hit.display_unit && typeof hit.display_unit === "object"
            ? (hit.display_unit as { display_kind?: string })
            : null;
    const verseish =
        unit?.display_kind === "verse" ||
        hit.table === "poem_nodes" ||
        hit.table === "play_nodes";
    const fallback = (hit.match_text || hit.text || "").split("\n")[0].trim();
    if (!verseish) return fallback ? [fallback] : [];
    const lines = hitDisplayText(hit)
        .split("\n")
        .map((line) => line.trim())
        .filter(Boolean);
    if (lines.length) return lines;
    return fallback ? [fallback] : [];
}

function cardIsVerse(hit: SearchHit | SearchHitVariant): boolean {
    const unit =
        "display_unit" in hit && hit.display_unit && typeof hit.display_unit === "object"
            ? (hit.display_unit as { display_kind?: string })
            : null;
    return (
        unit?.display_kind === "verse" ||
        hit.table === "poem_nodes" ||
        hit.table === "play_nodes"
    );
}

/** Drag units: verse lines, or split_cola clauses on a prose card. */
function hopUnits(hit: SearchHit | SearchHitVariant): string[] {
    if (cardIsVerse(hit)) return verseHopLines(hit);
    const clauses = splitCola(hitDisplayText(hit));
    if (clauses.length) return clauses;
    return verseHopLines(hit);
}

/** Skip ALL-CAPS titles / one-word crumbs when picking a Sound hop seed. */
function hopLineLooksLikeVerse(line: string): boolean {
    const letters = line.replace(/[^A-Za-z]/g, "");
    if (letters.length >= 8 && letters === letters.toUpperCase()) return false;
    const words = line.match(/[a-zA-Z']+/g) || [];
    return words.length >= 2;
}

/** Prefer the unique displayed line that carries the Ask; otherwise first verse line. */
function defaultHopLineIndex(lines: string[], query?: string): number {
    const ask = (query || "").trim().toLowerCase();
    if (ask && lines.length >= 2) {
        const hits: number[] = [];
        for (let i = 0; i < lines.length; i++) {
            if (lines[i].toLowerCase().includes(ask)) hits.push(i);
        }
        if (hits.length === 1) return hits[0];
    }
    const verse = lines.findIndex((line) => hopLineLooksLikeVerse(line));
    return verse >= 0 ? verse : 0;
}

/** Couplet-scale hop query: 2–4 line cells stay whole; longer cards clip around seed. */
function hopQueryWindow(lines: string[], seed: string): string {
    if (!lines.length) return seed;
    if (lines.length <= 4) return lines.join("\n");
    const idx = Math.max(
        0,
        lines.findIndex((line) => line === seed),
    );
    if (idx + 1 < lines.length) return lines.slice(idx, idx + 2).join("\n");
    if (idx > 0) return lines.slice(idx - 1, idx + 1).join("\n");
    return seed || lines[0];
}

/** True when every Match is an exact-token ceiling (lexical blend → 1.0). */
function allExactTokenMatches(hits: SearchHit[]): boolean {
    if (hits.length < 2) return false;
    return hits.every((h) => {
        const s = Number(h.similarity);
        return Number.isFinite(s) && s >= 0.995;
    });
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

function proseColonSpan(hit: SearchHit | SearchHitVariant): string {
    const colon =
        ("colon_span" in hit && typeof hit.colon_span === "string"
            ? hit.colon_span
            : "") ||
        hit.match_text ||
        "";
    return colon.trim();
}

function proseLineInColon(line: string, colon: string): boolean {
    if (!colon) return false;
    if (locateMatch(line, colon) || locateMatch(colon, line)) return true;
    const foldedLine = line.replace(/\s+/g, " ").trim().toLowerCase();
    const foldedColon = colon.replace(/\s+/g, " ").trim().toLowerCase();
    return Boolean(
        foldedLine &&
            foldedColon &&
            (foldedColon.includes(foldedLine) || foldedLine.includes(foldedColon)),
    );
}

function highlightVerseLine(
    line: string,
    hit: SearchHit | SearchHitVariant,
): ReactNode {
    const display = hitDisplayText(hit);
    const match = proseColonSpan(hit) || (hit.match_text || "").trim();
    if (!match) return line;
    if (match === display) {
        return <span className="bg-sky-500/25 text-sky-100">{line}</span>;
    }
    const loc = locateMatch(line, match);
    if (loc) {
        return (
            <>
                <span className="hit-prose-colon-context">{line.slice(0, loc.start)}</span>
                <span className="bg-sky-500/25 text-sky-100 hit-prose-colon-hit">
                    {line.slice(loc.start, loc.end)}
                </span>
                <span className="hit-prose-colon-context">{line.slice(loc.end)}</span>
            </>
        );
    }
    const matchLines = match
        .split("\n")
        .map((part) => part.trim())
        .filter(Boolean);
    if (
        matchLines.some((part) => part === line || line.includes(part) || part.includes(line)) ||
        proseLineInColon(line, match)
    ) {
        return <span className="bg-sky-500/25 text-sky-100 hit-prose-colon-hit">{line}</span>;
    }
    const unit =
        "display_unit" in hit && hit.display_unit && typeof hit.display_unit === "object"
            ? (hit.display_unit as { display_kind?: string })
            : null;
    if (unit?.display_kind === "prose" || ("colon_span" in hit && hit.colon_span)) {
        return <span className="hit-prose-colon-context">{line}</span>;
    }
    return line;
}

function verseCardCanPick(hit: SearchHit): boolean {
    return cardIsVerse(hit);
}

function cardCanPickRange(hit: SearchHit): boolean {
    return hopUnits(hit).length > 0;
}

/** Sky mark only on the scored span — not the whole expanded card. */
function highlightHitText(
    hit: SearchHit | SearchHitVariant,
    opts?: { colonOnly?: boolean },
): ReactNode {
    const display = hitDisplayText(hit);
    const match = proseColonSpan(hit) || (hit.match_text || "").trim();
    if (!display) return null;
    if (opts?.colonOnly && match) {
        return (
            <span className="bg-sky-500/25 text-sky-100 hit-prose-colon-hit">{match}</span>
        );
    }
    if (match && match === display) {
        return (
            <span className="bg-sky-500/25 text-sky-100 hit-prose-colon-hit">{display}</span>
        );
    }
    const loc = match ? locateMatch(display, match) : null;
    if (!loc) return (<span>{display}</span>);
    const proseish =
        ("display_unit" in hit &&
            hit.display_unit &&
            typeof hit.display_unit === "object" &&
            (hit.display_unit as { display_kind?: string }).display_kind === "prose") ||
        Boolean("colon_span" in hit && hit.colon_span);
    const contextClass = proseish ? "hit-prose-colon-context" : undefined;
    return (
        <span>
            <span className={contextClass}>
                {display.slice(0, loc.start).replace("inline", "")}
            </span>
            <span className="bg-sky-500/25 text-sky-100 hit-prose-colon-hit">
                {display.slice(loc.start, loc.end).replace("inline", "")}
            </span>
            <span className={contextClass}>
                {display.slice(loc.end).replace("inline", "")}
            </span>
        </span>
    );
}

/** Similar claim bar — exact Motif locks may sit below this without being a bug. */
const SIMILAR_CLAIM_BAR = 0.4;

function sentenceScore(hit: SearchHit | SearchHitVariant): number | null {
    if (
        "concept_similarity" in hit &&
        typeof hit.concept_similarity === "number"
    ) {
        return hit.concept_similarity;
    }
    if (
        "sentence_similarity" in hit &&
        typeof hit.sentence_similarity === "number"
    ) {
        return hit.sentence_similarity;
    }
    return null;
}

function hitMeta(hit: SearchHit | SearchHitVariant): string {
    const fine =
        ("work_title" in hit && typeof hit.work_title === "string" && hit.work_title.trim()) ||
        "";
    const title =
        fine ||
        workTitle(hit.source, hit.category) ||
        lumpTitleForHit({
            source: hit.source,
            category: "category" in hit ? hit.category : undefined,
            work_title: fine || undefined,
        }) ||
        "Untitled";
    const sim = typeof hit.similarity === "number" ? hit.similarity : null;
    const isSound =
        ("channel" in hit && hit.channel === "sound") ||
        ("role" in hit && hit.role === "sound");
    const concept = sentenceScore(hit);
    const conceptLabel = concept == null ? "" : ` · sentence ${concept.toFixed(2)}`;
    const period =
        "period_relevance" in hit && typeof hit.period_relevance === "number"
            ? hit.period_relevance
            : null;
    // Show period when it beats sentence (even < 0.40), or when it clears the bar.
    const showPeriod =
        period != null &&
        (period >= SIMILAR_CLAIM_BAR ||
            (concept != null && period > concept) ||
            (concept == null && period > 0));
    const periodLabel = showPeriod
        ? ` · period${
              "widen_probe" in hit && hit.widen_probe
                  ? ` “${hit.widen_probe}”`
                  : ""
          } ${period!.toFixed(2)}`
        : "";
    const exactForm =
        ("sense_claim_form" in hit &&
            typeof hit.sense_claim_form === "string" &&
            hit.sense_claim_form.trim()) ||
        "";
    const isExact =
        ("exact_match" in hit && hit.exact_match === true) ||
        ("lexical_hit" in hit && hit.lexical_hit === true) ||
        ("sense_claim" in hit &&
            (hit.sense_claim === "exact" || hit.sense_claim === "composed"));
    // Exact/stem Motif lock below the Ask bar — not a threshold glitch.
    const exactLabel =
        !isSound &&
        isExact &&
        (sim == null || sim < SIMILAR_CLAIM_BAR)
            ? ` · exact “${(exactForm || "match").toLowerCase()}”`
            : "";
    const fitness =
        sim == null
            ? ""
            : isSound
                ? ` · Sound ${sim.toFixed(2)}`
                : ` · Ask ${sim.toFixed(2)}${conceptLabel}${periodLabel}${exactLabel}`;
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
    return `${title}${fitness}${cue}${locus}`;
}

/** Why a Contrary Match is held — opposing concept + quoted evidence, or the honest fallback. */
function contraryNote(hit: SearchHit): { text: string; title?: string } | null {
    const tier = hit.contrary_tier;
    if (!tier) return null;
    if (tier === "dense" || tier === "geometric") {
        return { text: "Embedding-only — no opposing-concept evidence in the line" };
    }
    const concept = (hit.contrary_concept || "").trim();
    if (!concept) return null;
    // if (tier === "association") {
    //     return { text: `Near “${concept}” only — association, not a validated contrary` };
    // }
    if (tier === "semantic") {
        const fit =
            typeof hit.probe_similarity === "number"
                ? ` · concept ${hit.probe_similarity.toFixed(2)}`
                : "";
        return {
            text: `Contrary · other value of “${concept}”${fit}`,
            title: hit.contrary_sense || hit.contrary_rationale || undefined,
        };
    }
    // const relation =
    //     hit.contrary_relation && !["unspecified", "curated"].includes(hit.contrary_relation)
    //         ? ` (${hit.contrary_relation})`
    //         : "";
    const label = tier === "strong" ? "Contrary" : "Interpretive contrary";
    const evidence = (hit.contrary_evidence || []).filter(Boolean);
    const evidenceLabel =
        hit.contrary_evidence_kind === "cues" ? "model-suggested cue words" : "evidence";
    const quoted = evidence.length
        ? ` · ${evidenceLabel}: ${evidence.map((w) => `“${w}”`).join(", ")}`
        : "";
    console.log("QUOTED EVIDENCE: ", quoted);
    const fit =
        typeof hit.probe_similarity === "number" ? ` · concept ${hit.probe_similarity.toFixed(2)}` : "";
    const others = (hit.contrary_concepts || []).filter(
        (c) => c && c.toLowerCase() !== concept.toLowerCase()
    );
    const also = others.length ? ` · also via ${others.map((c) => `“${c}”`).join(", ")}` : "";
    
    const title = [hit.contrary_sense ? `Opposes: ${hit.contrary_sense}` : "", hit.contrary_rationale || ""]
        .filter(Boolean)
        .join(" — ");
    
    console.log("FIT: ", fit);

    const motifOnly = hit.contrary_motif_name_only
        ? " · names the foil"
        : "";

    return {
        text: `${label} · opposes via “${concept}”${motifOnly}

   
        ${also}`,
        title: title || undefined,
    };
}

function foldSoundDisplay(s: string): string {
    return s
        .toLowerCase()
        .replace(/[^a-z0-9\s]/g, "")
        .replace(/\s+/g, " ")
        .trim();
}

/** Strict Sound rank: score desc, drop duplicate display units, stable table/id. */
function rankSoundHits(rows: SearchHit[]): SearchHit[] {
    const sorted = [...rows].sort((a, b) => {
        const sa = Number(a.sound_score ?? a.similarity ?? a.phonetic) || 0;
        const sb = Number(b.sound_score ?? b.similarity ?? b.phonetic) || 0;
        if (sb !== sa) return sb - sa;
        const ta = `${a.table ?? ""}-${a.id ?? 0}`;
        const tb = `${b.table ?? ""}-${b.id ?? 0}`;
        return ta.localeCompare(tb);
    });
    const seen = new Set<string>();
    const unique: SearchHit[] = [];
    for (const r of sorted) {
        const key = foldSoundDisplay(r.text || r.match_text || "");
        if (key && seen.has(key)) continue;
        if (key) seen.add(key);
        unique.push(r);
    }
    return unique.map((r, i) => ({
        ...r,
        channel: "sound" as const,
        role: r.role || "sound",
        rank: i + 1,
        sound_score: Number(r.sound_score ?? r.similarity) || 0,
    }));
}

function soundScoreParts(hit: SearchHit): string {
    const bits: string[] = [];
    if (typeof hit.pass_a === "number") {
        bits.push(`frame ${hit.pass_a.toFixed(2)}`);
    }
    if (typeof hit.inline === "number" && hit.inline > 0) {
        bits.push(`inline ${hit.inline.toFixed(2)}`);
    }
    if (typeof hit.poetic === "number" && hit.poetic > 0) {
        bits.push(`tape ${hit.poetic.toFixed(2)}`);
    }
    if (typeof hit.phonetic === "number" && hit.pass_a == null) {
        bits.push(`ph ${hit.phonetic.toFixed(2)}`);
    }
    if (typeof hit.lexical === "number" && hit.lexical > 0) {
        bits.push(`lex ${hit.lexical.toFixed(2)}`);
    }
    if (typeof hit.name_echo === "number" && hit.name_echo > 0) {
        bits.push(`name ${hit.name_echo.toFixed(2)}`);
    }
    return bits.join(" · ");
}

/** Hide tape labels that fire on most neighbors — they describe the set, not the hit. */
function distinctiveSoundBoxes(
    boxes: string[] | undefined,
    ubiquity: Map<string, number>,
    resultCount: number,
): string[] {
    if (!boxes?.length) return [];
    if (resultCount < 3) return [...boxes];
    const cutoff = Math.max(2, Math.ceil(resultCount * 0.5));
    return boxes.filter((b) => (ubiquity.get(b) || 0) < cutoff);
}

function hopForLine(
    echoHit: SearchHit,
    echoHops: { text: string; label: string; verdict: string; work_title?: string }[],
) {
    const line = (echoHit.match_text || echoHit.text || "")
        .split("\n")[0]
        .trim()
        .toLowerCase();
    return echoHops.find((h) => (h.text || "").trim().toLowerCase() === line);
}

function hopMatchesAxes(
    verdict: string | undefined,
    axes: { similar: boolean; opposite: boolean; orthogonal: boolean },
): boolean {
    if (!verdict) return axes.similar;
    if (verdict === "echo_similar") return axes.similar;
    if (verdict === "echo_contrary") return axes.opposite;
    if (verdict === "echo_contradictory" || verdict === "ironic_sound") {
        return axes.orthogonal;
    }
    return true;
}

function HitCard({
    hit,
    query,
    expanded,
    onToggleVariants,
    soundScope,
    onTuneAsk,
    onDismiss: _onDismiss,
    onSoundEchoes,
    onBridgeSense,
    onSoundActivity,
    compact: _compact = false,
    rootAsk,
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
    ) => void | Promise<void>;
    onSoundActivity?: (activity: SoundDeskActivity | null) => void;
    compact?: boolean;
    rootAsk?: string;
}) {
    void _onDismiss;
    void _compact;
    const variants = hit.variants ?? [];
    const context =
        "context" in hit && hit.context ? hit.context.trim() : "";
    const [soundHits, setSoundHits] = useState<SearchHit[]>(() =>
        (hit.sound_echoes as SearchHit[] | undefined)?.length
            ? rankSoundHits([...(hit.sound_echoes as SearchHit[])])
            : []
    );
    const [soundOpen, setSoundOpen] = useState(false);
    const [loadingSound, setLoadingSound] = useState(false);
    const [soundError, setSoundError] = useState("");
    const [soundBlendNote, setSoundBlendNote] = useState("");
    const [mixNote, setMixNote] = useState("");
    const [passNote, setPassNote] = useState("");
    const [showFrameOrder, setShowFrameOrder] = useState(false);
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
    const [targetGenre, setTargetGenre] = useState<"verse" | "prose">("verse");
    const [usedSeedLines, setUsedSeedLines] = useState<string[]>([]);
    const echo = hit.role === "echo";
    const seedIsVerse = verseCardCanPick(hit);
    const hopLines = hopUnits(hit);
    const seedLine = hopLines[defaultHopLineIndex(hopLines, query)] || "";
    const canPickRange = cardCanPickRange(hit);
    const cardRef = useRef<HTMLDivElement | null>(null);
    const verseRef = useRef<HTMLDivElement | null>(null);
    const dragRef = useRef({
        isDragging: false,
        anchorIdx: 0,
        focusIdx: 0,
    });
    const selectedRangeRef = useRef<[number, number] | null>(null);
    const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
    const [anchorIdx, setAnchorIdx] = useState<number | null>(null);
    const [focusIdx, setFocusIdx] = useState<number | null>(null);
    const [isDragging, setIsDragging] = useState(false);
    const [selectedRange, setSelectedRange] = useState<[number, number] | null>(
        null,
    );
    selectedRangeRef.current = selectedRange;
    const draftRange: [number, number] | null =
        isDragging && anchorIdx != null && focusIdx != null
            ? [Math.min(anchorIdx, focusIdx), Math.max(anchorIdx, focusIdx)]
            : selectedRange;
    const pickedSeedLines =
        selectedRange != null
            ? hopLines.slice(selectedRange[0], selectedRange[1] + 1)
            : [];
    const activeSeedLine = pickedSeedLines[0] || seedLine;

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
    // Highlight only after the reader opened Explore sound — no canned Irony gloss.
    const strongEcho =
        soundOpen && (echo || topSoundSim >= 0.46);

    /** One ranked list. Sense notes annotate; they do not filter neighbors. */
    const visibleSoundHits = soundHits;

    const soundBoxUbiquity = useMemo(() => {
        const counts = new Map<string, number>();
        for (const r of visibleSoundHits) {
            for (const b of r.sound_boxes || []) {
                counts.set(b, (counts.get(b) || 0) + 1);
            }
        }
        return counts;
    }, [visibleSoundHits]);

    const runEchoLens = async (rows: SearchHit[]) => {
        const axes = ["similar", "opposite", "orthogonal", "irony"];
        const runId = currentContraryRunId();
        const controller = new AbortController();
        const untrack = trackContraryController(controller);
        let lens: any;
        try {
        lens = await fetchData("scriblerus/echo-lens", POST, {
            seed_text: activeSeedLine,
            ask: rootAsk || query || "",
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
        }, controller.signal);
        } finally {
            untrack();
        }
        if (controller.signal.aborted || currentContraryRunId() !== runId) return;
        setEchoHops(Array.isArray(lens?.hops) ? lens.hops : []);
    };

    const clearSoundRange = () => {
        dragRef.current.isDragging = false;
        setIsDragging(false);
        setAnchorIdx(null);
        setFocusIdx(null);
        setSelectedRange(null);
    };

    useEffect(() => {
        if (!canPickRange) return;
        const onPointerUp = () => {
            if (!dragRef.current.isDragging) return;
            dragRef.current.isDragging = false;
            setIsDragging(false);
            const start = Math.min(dragRef.current.anchorIdx, dragRef.current.focusIdx);
            const end = Math.max(dragRef.current.anchorIdx, dragRef.current.focusIdx);
            const prev = selectedRangeRef.current;
            if (
                prev &&
                prev[0] === prev[1] &&
                start === end &&
                start === prev[0]
            ) {
                setSelectedRange(null);
                setAnchorIdx(null);
                setFocusIdx(null);
                return;
            }
            setSelectedRange([start, end]);
        };
        const onKey = (event: KeyboardEvent) => {
            if (event.key === "Escape") clearSoundRange();
        };
        const onPointerDown = (event: PointerEvent) => {
            const target = event.target as Node | null;
            if (!target) return;
            if (cardRef.current?.contains(target)) return;
            if (selectedRangeRef.current || dragRef.current.isDragging) {
                clearSoundRange();
            }
        };
        window.addEventListener("pointerup", onPointerUp);
        window.addEventListener("keydown", onKey);
        window.addEventListener("pointerdown", onPointerDown);
        return () => {
            window.removeEventListener("pointerup", onPointerUp);
            window.removeEventListener("keydown", onKey);
            window.removeEventListener("pointerdown", onPointerDown);
        };
    }, [canPickRange]);

    const rangeKey = selectedRange ? `${selectedRange[0]}:${selectedRange[1]}` : "";
    const prevRangeKey = useRef(rangeKey);
    useEffect(() => {
        if (prevRangeKey.current === rangeKey) return;
        prevRangeKey.current = rangeKey;
        setSoundHits([]);
        setSoundOpen(false);
        setSoundError("");
        setUsedSeedLines([]);
    }, [rangeKey]);

    const proseFallbackClauses = (): string[] => {
        if (seedLine) return [seedLine];
        return hopLines[0] ? [hopLines[0]] : [];
    };

    const runSoundSearch = async (genre: "verse" | "prose") => {
        if (loadingSound || !activeSeedLine) return;
        setLoadingSound(true);
        setSoundOpen(true);
        setSoundError("");
        setEchoHops([]);
        onSoundActivity?.({
            phase: "start",
            message: "Find Sound Match · listening from this line…",
            glances: [],
        });
        try {
            const proseSeeds = pickedSeedLines.length
                ? pickedSeedLines
                : proseFallbackClauses();
            const verseQuery = pickedSeedLines.length
                ? pickedSeedLines.join("\n")
                : hopQueryWindow(hopLines, seedLine) || seedLine;
            const res = await fetchData("scriblerus/search-by-sound", POST, {
                query: seedIsVerse
                    ? verseQuery
                    : proseSeeds.join(" "),
                seed_line: activeSeedLine,
                ...(seedIsVerse
                    ? pickedSeedLines.length
                        ? { seed_lines: pickedSeedLines }
                        : {}
                    : { seed_lines: proseSeeds }),
                seed_is_verse: seedIsVerse,
                target_genre: genre,
                tape_floor: 0.25,
                stress_tol: 0.25,
                limit: 8,
                relation: "similar",
                from_line: true,
                exclude_table: hit.table,
                exclude_id: hit.id,
                exclude_source: hit.source,
                ...(soundScope?.sources?.length ? { sources: soundScope.sources } : {}),
                ...(soundScope?.works?.length ? { works: soundScope.works } : {}),
            });
            const usedLines = Array.isArray(res?.used_seed_lines)
                ? res.used_seed_lines
                : [];
            setUsedSeedLines(usedLines);
            rememberSoundHopContext({
                ask: (rootAsk || query || "").trim(),
                seed_line: (usedLines.length
                    ? usedLines
                    : seedIsVerse
                      ? pickedSeedLines.length
                          ? pickedSeedLines
                          : [hopQueryWindow(hopLines, seedLine) || seedLine]
                      : proseSeeds
                ).join(seedIsVerse ? "\n" : " "),
                seed_form: seedIsVerse ? "verse" : "prose",
                candidate_text: "",
                hop: 1,
            });
            const rows = rankSoundHits((res?.results || []) as SearchHit[]);
            setSoundHits(rows);
            setSoundOpen(true);
            if (rows.length) {
                onSoundEchoes?.(hit, rows);
                onSoundActivity?.({
                    phase: "done",
                    message: `Find Sound Match · ${rows.length} ranked neighbor${rows.length === 1 ? "" : "s"}`,
                    glances: rows.slice(0, 12).map((r) => ({
                        text: (r.match_text || r.text || "").split("\n")[0].trim(),
                        similarity: r.sound_score ?? r.similarity,
                        work: r.work_title || r.source,
                        table: r.table,
                        id: r.id,
                        reason: "sound",
                        followed: false,
                    })),
                });
            } else {
                setSoundError("No distinct Sound neighbors for this line.");
                onSoundActivity?.({
                    phase: "done",
                    message: "Find Sound Match · no neighbors",
                    glances: [],
                });
            }
            if (res?.sound_passes) {
                setPassNote(
                    "Pass A admits by frame (end-rhyme · phones · meter); Pass B reorders survivors by in-line chime (~75% frame / ~25% in-line).",
                );
            } else {
                setPassNote("");
            }
            if (res?.sound_ranker_fit) {
                const src = res.sound_weights_source || "active_round";
                setSoundBlendNote(
                    `Sound ridge (${src}${res.sound_weights_round_id ? ` · ${res.sound_weights_round_id}` : ""})`,
                );
            } else if (res?.sound_weights) {
                const w = res.sound_weights;
                const src = res.sound_weights_source || "defaults";
                setSoundBlendNote(
                    `Sound mix (${src}${res.sound_weights_round_id ? ` · ${res.sound_weights_round_id}` : ""}): end-rhyme ${w.rhyme} · internal ${w.internal_rhyme ?? 0} · shared-phone ${w.partial_phone} · rhythm ${w.meter}`,
                );
            } else if (res?.sound_weights_source === "legacy_poetic") {
                setSoundBlendNote("Sound: legacy poetic scorer (phone shape · rhyme · onset)");
            } else {
                setSoundBlendNote("");
            }
            try {
                const mix: LastMixSnapshot | undefined = loadTrainPrefs().lastMix;
                if (mix && !mix.seenInResearch) {
                    setMixNote(formatLastMixNote(mix));
                    markLastMixSeen();
                } else if (mix?.deltas && Object.keys(mix.deltas).length) {
                    setMixNote(formatLastMixNote(mix));
                } else {
                    setMixNote("");
                }
            } catch {
                setMixNote("");
            }
            if (rows.length) {
                try {
                    await runEchoLens(rows);
                } catch (err) {
                    if (!(err instanceof Error && err.name === "AbortError")) {
                        setEchoHops([]);
                    }
                }
            }
        } catch {
            setSoundError("Sound search failed.");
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

    const exploreSound = async () => {
        if (loadingSound || !activeSeedLine) return;
        if (soundHits.length) {
            setSoundOpen((open) => !open);
            return;
        }
        await runSoundSearch(targetGenre);
    };

    const chooseTargetGenre = async (genre: "verse" | "prose") => {
        if (loadingSound || genre === targetGenre) return;
        setTargetGenre(genre);
        if (!soundOpen && !soundHits.length) return;
        setSoundHits([]);
        setSoundError("");
        await runSoundSearch(genre);
    };

    const contrary = contraryNote(hit);

    const highlightHit: ReactNode = highlightHitText(hit);
    

    return (
        <div
            ref={cardRef}
            className={`hit-card rounded border px-3 py-2 ${echo || strongEcho ? "border-sky-500/70" : "border-zinc-700/50"}`}
        >
            <div className="hit-card-top">
                <div className="hit-card-body min-w-0 flex-1">
                    {context ? (
                        <p className="hit-verse hit-verse--variant mb-2 opacity-90">{context}</p>
                    ) : null}
                    {canPickRange ? (
                        <div
                            ref={verseRef}
                            className={[
                                "hit-verse",
                                "hit-verse--range",
                                seedIsVerse ? "" : "hit-prose-cola",
                                isDragging ? "is-dragging select-none" : "",
                            ]
                                .filter(Boolean)
                                .join(" ")}
                            onPointerLeave={() => {
                                if (!dragRef.current.isDragging) setHoveredIdx(null);
                            }}
                        >
                            {hopLines.map((line, i) => {
                                const inDraft =
                                    draftRange != null &&
                                    i >= draftRange[0] &&
                                    i <= draftRange[1];
                                return (
                                    <span
                                        key={`${i}:${line}`}
                                        className={[
                                            "hit-verse-line",
                                            hoveredIdx === i ? "is-hovered" : "",
                                            inDraft ? "is-selected-range" : "",
                                        ]
                                            .filter(Boolean)
                                            .join(" ")}
                                        onPointerDown={(event) => {
                                            if (event.button !== 0) return;
                                            event.preventDefault();
                                            dragRef.current = {
                                                isDragging: true,
                                                anchorIdx: i,
                                                focusIdx: i,
                                            };
                                            setAnchorIdx(i);
                                            setFocusIdx(i);
                                            setIsDragging(true);
                                        }}
                                        onPointerEnter={() => {
                                            setHoveredIdx(i);
                                            if (!dragRef.current.isDragging) return;
                                            dragRef.current.focusIdx = i;
                                            setFocusIdx(i);
                                        }}
                                    >
                                        {highlightVerseLine(line, hit)}
                                        {!seedIsVerse && i < hopLines.length - 1 ? " " : null}
                                    </span>
                                );
                            })}
                        </div>
                    ) : (
                        <p className="hit-verse select-text">
                            {highlightHit}
                        </p>
                    )}
                    {/* INSPECT HERE */}
                    <p className="hit-meta-secondary">
                        {hitMeta(hit)}
                    </p>
                    {/* {lane ? (
                        <p className="vocab-chip vocab-chip--period">{lane}</p>
                    ) : null} */}
                    {contrary ? (
                        <p className="hit-meta-secondary hit-contrary-note" title={contrary.title}>
                            {contrary.text}
                        </p>
                    ) : null}
                </div>
            </div>
            <div className="hit-card-actions">
                <div className="hit-card-actions-main">
                    {activeSeedLine ? (
                        <button
                            type="button"
                            onClick={exploreSound}
                            disabled={loadingSound}
                            aria-busy={loadingSound}
                            title={
                                pickedSeedLines.length
                                    ? `Find Sound Match from: ${pickedSeedLines.join(" / ")}`
                                    : `Find Sound Match from: ${seedLine}`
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
                                ? "Finding Sound Match…"
                                : soundHits.length
                                    ? (soundOpen
                                        ? "Hide sound"
                                        : `Find Sound Match · ${soundHits.length}`)
                                    : pickedSeedLines.length
                                        ? `Find Sound Match · ${pickedSeedLines.length} ${
                                              seedIsVerse
                                                  ? `line${pickedSeedLines.length === 1 ? "" : "s"}`
                                                  : `clause${pickedSeedLines.length === 1 ? "" : "s"}`
                                          }`
                                        : "Find Sound Match"}
                        </button>
                    ) : null}
                    {activeSeedLine ? (
                        <div className="hit-sound-genre-toggle" role="group" aria-label="Sound target genre">
                            {(["verse", "prose"] as const).map((genre) => (
                                <button
                                    key={genre}
                                    type="button"
                                    className={targetGenre === genre ? "is-on" : ""}
                                    disabled={loadingSound}
                                    onClick={() => {
                                        void chooseTargetGenre(genre);
                                    }}
                                >
                                    {genre === "verse" ? "Verse" : "Prose"}
                                </button>
                            ))}
                        </div>
                    ) : null}
                </div>
                {/* {onDismiss ? (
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
                ) : null} */}
            </div>
            {/* {loadingSound || (soundPhase && !soundError) ? (
                        <p className="hit-sound-status" aria-live="polite">
                            {loadingSound ? soundPhase || "Listening…" : soundPhase}
                        </p>
                    ) : null} */}

            {soundError ? (
                <p className="text-xs text-red-400 mt-2">{soundError}</p>
            ) : null}
            {soundOpen && !loadingSound && (soundHits?.length || 0) > 0
                   ? (
                    <>
                        <div className="hit-sound-panel">
                            <div className="hit-sound-panel-head">
                                <p className="hit-sound-panel-title">
                                    {loadingSound && !soundHits.length
                                        ? "Analyzing Sound…"
                                        : `${targetGenre === "prose"
                                            ? "Sound · prose texture"
                                            : !seedIsVerse
                                                ? "Sound · verse texture"
                                                : soundBlendNote.startsWith("Sound ridge")
                                                    ? "Sound · ridge"
                                                    : "Sound · Pass A frame → Pass B in-line"
                                        }${soundHits.length ? ` · ${soundHits.length}` : ""}`}
                                </p>
                            </div>
                            {usedSeedLines.length ? (
                                <p className="hit-sound-seed-window">
                                    Scored window: {usedSeedLines.join(seedIsVerse ? " / " : " ")}
                                </p>
                            ) : null}
                            {passNote ? (
                                <details className="hit-sound-passes" open>
                                    <summary>How ranking works</summary>
                                    <p>{passNote}</p>
                                    <button
                                        type="button"
                                        className="hit-sound-passes-toggle"
                                        onClick={() => setShowFrameOrder((v) => !v)}
                                    >
                                        {showFrameOrder
                                            ? "Hide frame-only order"
                                            : "Show frame-only order (Pass A)"}
                                    </button>
                                </details>
                            ) : null}
                            {mixNote ? (
                                <p className="hit-sound-mix-note" role="status">
                                    {mixNote}
                                    <button
                                        type="button"
                                        className="hit-sound-mix-dismiss"
                                        aria-label="Dismiss mix note"
                                        onClick={() => setMixNote("")}
                                    >
                                        ×
                                    </button>
                                </p>
                            ) : null}
                            {soundBlendNote ? (
                                <p className="hit-sound-blend-note">{soundBlendNote}</p>
                            ) : null}
                            {soundHits.length > 0 ? (
                                <>
                                    {showFrameOrder && visibleSoundHits.some((r) => r.pass_a != null) ? (
                                        <ol className="hit-sound-frame-order">
                                            {[...visibleSoundHits]
                                                .sort(
                                                    (a, b) =>
                                                        (Number(b.pass_a) || 0) - (Number(a.pass_a) || 0),
                                                )
                                                .map((r, i) => (
                                                    <li key={`frame-${r.table}-${r.id}`}>
                                                        <span className="hit-sound-rank">A{i + 1}</span>
                                                        <span className="hit-sound-score-parts">
                                                            frame {(Number(r.pass_a) || 0).toFixed(2)}
                                                            {typeof r.inline === "number"
                                                                ? ` · inline ${r.inline.toFixed(2)}`
                                                                : ""}
                                                        </span>
                                                        <span className="hit-sound-frame-line">
                                                            {(r.match_text || r.text || "")
                                                                .split("\n")[0]
                                                                .trim()}
                                                        </span>
                                                    </li>
                                                ))}
                                        </ol>
                                    ) : null}
                                    {visibleSoundHits.map((echoHit, i) => {
                                        const rank = echoHit.rank ?? i + 1;
                                        return (
                                            <SoundEchoCard
                                                key={`sound-${echoHit.table ?? "t"}-${echoHit.id}-${rank}`}
                                                echoHit={echoHit}
                                                rank={rank}
                                                parentHit={hit}
                                                parentSeedLine={
                                                    usedSeedLines.length
                                                        ? usedSeedLines.join(seedIsVerse ? "\n" : " ")
                                                        : seedLine
                                                }
                                                hopNumber={1}
                                                rootAsk={rootAsk || query || ""}
                                                soundScope={soundScope}
                                                onTuneAsk={onTuneAsk}
                                                onBridgeSense={onBridgeSense}
                                                onSoundActivity={onSoundActivity}
                                                onSoundEchoes={onSoundEchoes}
                                            />
                                        );
                                    })}
                                </>
                            ) : null}
                        </div>
                    </>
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

function workTitleForHit(hit: SearchHit): string {
    return (
        (hit.work_title || "").trim() ||
        workTitle(hit.source, hit.category) ||
        lumpTitleForHit({
            source: hit.source,
            category: hit.category,
            work_title: hit.work_title,
        }) ||
        "Untitled"
    );
}

function SoundEchoCard({
    echoHit,
    rank,
    parentHit,
    parentSeedLine,
    hopNumber,
    rootAsk,
    soundScope,
    onTuneAsk,
    onBridgeSense,
    onSoundActivity,
    onSoundEchoes,
}: {
    echoHit: SearchHit;
    rank: number;
    parentHit: SearchHit;
    parentSeedLine: string;
    hopNumber: number;
    rootAsk: string;
    soundScope?: SimilarsProps["soundScope"];
    onTuneAsk?: (text: string) => void;
    onBridgeSense?: (
        neighbor: SearchHit,
        relation: "similar" | "opposite" | "orthogonal",
        seed?: SearchHit
    ) => void | Promise<void>;
    onSoundActivity?: (activity: SoundDeskActivity | null) => void;
    onSoundEchoes?: (hit: SearchHit, echoes: SearchHit[]) => void;
}) {
    const score = Number(echoHit.sound_score ?? echoHit.similarity) || 0;
    const parts = soundScoreParts(echoHit);
    const seedIsVerse = verseCardCanPick(echoHit);
    const hopLines = hopUnits(echoHit);
    const seedLine =
        hopLines[defaultHopLineIndex(hopLines, echoHit.match_text || echoHit.text)] ||
        "";
    const canPickRange = cardCanPickRange(echoHit);
    const cardRef = useRef<HTMLDivElement | null>(null);
    const dragRef = useRef({
        isDragging: false,
        anchorIdx: 0,
        focusIdx: 0,
    });
    const selectedRangeRef = useRef<[number, number] | null>(null);
    const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
    const [anchorIdx, setAnchorIdx] = useState<number | null>(null);
    const [focusIdx, setFocusIdx] = useState<number | null>(null);
    const [isDragging, setIsDragging] = useState(false);
    const [selectedRange, setSelectedRange] = useState<[number, number] | null>(
        null,
    );
    selectedRangeRef.current = selectedRange;
    const draftRange: [number, number] | null =
        isDragging && anchorIdx != null && focusIdx != null
            ? [Math.min(anchorIdx, focusIdx), Math.max(anchorIdx, focusIdx)]
            : selectedRange;
    const pickedSeedLines =
        selectedRange != null
            ? hopLines.slice(selectedRange[0], selectedRange[1] + 1)
            : [];
    const activeSeedLine = pickedSeedLines[0] || seedLine;
    const [soundHits, setSoundHits] = useState<SearchHit[]>([]);
    const [soundOpen, setSoundOpen] = useState(false);
    const [loadingSound, setLoadingSound] = useState(false);
    const [soundError, setSoundError] = useState("");
    const [usedSeedLines, setUsedSeedLines] = useState<string[]>([]);
    const [targetGenre, setTargetGenre] = useState<"verse" | "prose">("verse");
    const [bridgingKey, setBridgingKey] = useState<string | null>(null);
    const [bridgeError, setBridgeError] = useState("");
    const [colonOnly, setColonOnly] = useState(false);
    const nextHop = hopNumber + 1;
    const colonSpan = proseColonSpan(echoHit);
    const proseEcho =
        echoHit.display_unit?.display_kind === "prose" || Boolean(echoHit.colon_span);

    const clearSoundRange = () => {
        dragRef.current.isDragging = false;
        setIsDragging(false);
        setAnchorIdx(null);
        setFocusIdx(null);
        setSelectedRange(null);
    };

    useEffect(() => {
        if (!canPickRange) return;
        const onPointerUp = () => {
            if (!dragRef.current.isDragging) return;
            dragRef.current.isDragging = false;
            setIsDragging(false);
            const start = Math.min(dragRef.current.anchorIdx, dragRef.current.focusIdx);
            const end = Math.max(dragRef.current.anchorIdx, dragRef.current.focusIdx);
            const prev = selectedRangeRef.current;
            if (prev && prev[0] === prev[1] && start === end && start === prev[0]) {
                setSelectedRange(null);
                setAnchorIdx(null);
                setFocusIdx(null);
                return;
            }
            setSelectedRange([start, end]);
        };
        const onKey = (event: KeyboardEvent) => {
            if (event.key === "Escape") clearSoundRange();
        };
        const onPointerDown = (event: PointerEvent) => {
            const target = event.target as Node | null;
            if (!target) return;
            if (cardRef.current?.contains(target)) return;
            if (selectedRangeRef.current || dragRef.current.isDragging) {
                clearSoundRange();
            }
        };
        window.addEventListener("pointerup", onPointerUp);
        window.addEventListener("keydown", onKey);
        window.addEventListener("pointerdown", onPointerDown);
        return () => {
            window.removeEventListener("pointerup", onPointerUp);
            window.removeEventListener("keydown", onKey);
            window.removeEventListener("pointerdown", onPointerDown);
        };
    }, [canPickRange]);

    const rangeKey = selectedRange ? `${selectedRange[0]}:${selectedRange[1]}` : "";
    const prevRangeKey = useRef(rangeKey);
    useEffect(() => {
        if (prevRangeKey.current === rangeKey) return;
        prevRangeKey.current = rangeKey;
        setSoundHits([]);
        setSoundOpen(false);
        setSoundError("");
        setUsedSeedLines([]);
    }, [rangeKey]);

    const proseFallbackClauses = (): string[] => {
        if (seedLine) return [seedLine];
        return hopLines[0] ? [hopLines[0]] : [];
    };

    const rememberCandidate = () => {
        rememberSoundHopCandidate(
            hitDisplayText(echoHit) || echoHit.match_text || echoHit.text || "",
            seedIsVerse ? "verse" : "prose",
        );
    };

    const runSoundSearch = async (genre: "verse" | "prose") => {
        if (loadingSound || !activeSeedLine) return;
        setLoadingSound(true);
        setSoundOpen(true);
        setSoundError("");
        onSoundActivity?.({
            phase: "start",
            message: `Find Sound Match · hop ${nextHop} from this line…`,
            glances: [],
        });
        try {
            const proseSeeds = pickedSeedLines.length
                ? pickedSeedLines
                : proseFallbackClauses();
            const verseQuery = pickedSeedLines.length
                ? pickedSeedLines.join("\n")
                : hopQueryWindow(hopLines, seedLine) || seedLine;
            const res = await fetchData("scriblerus/search-by-sound", POST, {
                query: seedIsVerse ? verseQuery : proseSeeds.join(" "),
                seed_line: activeSeedLine,
                ...(seedIsVerse
                    ? pickedSeedLines.length
                        ? { seed_lines: pickedSeedLines }
                        : {}
                    : { seed_lines: proseSeeds }),
                seed_is_verse: seedIsVerse,
                target_genre: genre,
                tape_floor: 0.25,
                stress_tol: 0.25,
                limit: 8,
                relation: "similar",
                from_line: true,
                exclude_table: echoHit.table,
                exclude_id: echoHit.id,
                exclude_source: echoHit.source,
                ...(soundScope?.sources?.length ? { sources: soundScope.sources } : {}),
                ...(soundScope?.works?.length ? { works: soundScope.works } : {}),
            });
            const usedLines = Array.isArray(res?.used_seed_lines)
                ? res.used_seed_lines
                : [];
            setUsedSeedLines(usedLines);
            rememberSoundHopContext({
                ask: rootAsk.trim(),
                seed_line: (usedLines.length
                    ? usedLines
                    : seedIsVerse
                      ? pickedSeedLines.length
                          ? pickedSeedLines
                          : [verseQuery]
                      : proseSeeds
                ).join(seedIsVerse ? "\n" : " "),
                seed_form: seedIsVerse ? "verse" : "prose",
                candidate_text: "",
                hop: nextHop,
            });
            const rows = rankSoundHits((res?.results || []) as SearchHit[]);
            setSoundHits(rows);
            setSoundOpen(true);
            if (rows.length) {
                onSoundEchoes?.(echoHit, rows);
                onSoundActivity?.({
                    phase: "done",
                    message: `Find Sound Match · hop ${nextHop} · ${rows.length} ranked neighbor${rows.length === 1 ? "" : "s"}`,
                    glances: rows.slice(0, 12).map((r) => ({
                        text: (r.match_text || r.text || "").split("\n")[0].trim(),
                        similarity: r.sound_score ?? r.similarity,
                        work: r.work_title || r.source,
                        table: r.table,
                        id: r.id,
                        reason: "sound",
                        followed: false,
                    })),
                });
            } else {
                setSoundError("No distinct Sound neighbors for this line.");
                onSoundActivity?.({
                    phase: "done",
                    message: "Find Sound Match · no neighbors",
                    glances: [],
                });
            }
        } catch {
            setSoundError("Sound search failed.");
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

    const exploreSound = async () => {
        if (loadingSound || !activeSeedLine) return;
        if (soundHits.length) {
            setSoundOpen((open) => !open);
            return;
        }
        await runSoundSearch(targetGenre);
    };

    const chooseTargetGenre = async (genre: "verse" | "prose") => {
        if (loadingSound || genre === targetGenre) return;
        setTargetGenre(genre);
        if (!soundOpen && !soundHits.length) return;
        setSoundHits([]);
        setSoundError("");
        await runSoundSearch(genre);
    };

    const closeNestedHop = () => {
        setSoundOpen(false);
    };

    return (
        <div
            ref={cardRef}
            className="hit-sound-match"
            onClick={(event) => {
                const target = event.target as HTMLElement | null;
                if (target?.closest(".hit-sound-panel")) return;
                rememberCandidate();
            }}
        >
            <div className="hit-sound-match-rankrow">
                <span
                    className={rank === 1 ? "hit-sound-rank is-top" : "hit-sound-rank"}
                    title="Strict Sound rank (prosody score descending)"
                >
                    #{rank}
                </span>
                <span
                    className="hit-sound-score"
                    title={
                        parts ? `Sound score · ${parts}` : "Blended Sound / prosody score"
                    }
                >
                    {score.toFixed(2)}
                </span>
                {parts ? <span className="hit-sound-score-parts">{parts}</span> : null}
                {proseEcho && colonSpan ? (
                    <button
                        type="button"
                        className="hit-sound-colon-toggle"
                        onClick={(event) => {
                            event.stopPropagation();
                            setColonOnly((prev) => !prev);
                        }}
                    >
                        {colonOnly ? "Show paragraph" : "Winning colon"}
                    </button>
                ) : null}
            </div>
            {colonOnly && proseEcho && colonSpan ? (
                <p className="hit-verse hit-verse--echo">
                    {highlightHitText(echoHit, { colonOnly: true })}
                </p>
            ) : canPickRange ? (
                <div
                    className={[
                        "hit-verse",
                        "hit-verse--range",
                        "hit-verse--echo",
                        seedIsVerse ? "" : "hit-prose-cola",
                        isDragging ? "is-dragging select-none" : "",
                    ]
                        .filter(Boolean)
                        .join(" ")}
                    onPointerLeave={() => {
                        if (!dragRef.current.isDragging) setHoveredIdx(null);
                    }}
                >
                    {hopLines.map((line, i) => {
                        const inDraft =
                            draftRange != null &&
                            i >= draftRange[0] &&
                            i <= draftRange[1];
                        const inColon =
                            proseEcho && colonSpan
                                ? proseLineInColon(line, colonSpan)
                                : true;
                        return (
                            <span
                                key={`${i}:${line}`}
                                className={[
                                    "hit-verse-line",
                                    hoveredIdx === i ? "is-hovered" : "",
                                    inDraft ? "is-selected-range" : "",
                                    proseEcho && colonSpan && inColon
                                        ? "is-winning-colon"
                                        : "",
                                    proseEcho && colonSpan && !inColon
                                        ? "is-colon-context"
                                        : "",
                                ]
                                    .filter(Boolean)
                                    .join(" ")}
                                onPointerDown={(event) => {
                                    if (event.button !== 0) return;
                                    event.preventDefault();
                                    dragRef.current = {
                                        isDragging: true,
                                        anchorIdx: i,
                                        focusIdx: i,
                                    };
                                    setAnchorIdx(i);
                                    setFocusIdx(i);
                                    setIsDragging(true);
                                }}
                                onPointerEnter={() => {
                                    setHoveredIdx(i);
                                    if (!dragRef.current.isDragging) return;
                                    dragRef.current.focusIdx = i;
                                    setFocusIdx(i);
                                }}
                            >
                                {highlightVerseLine(line, echoHit)}
                                {!seedIsVerse && i < hopLines.length - 1 ? " " : null}
                            </span>
                        );
                    })}
                </div>
            ) : (
                <p
                    className="hit-verse hit-verse--echo"
                    title={onTuneAsk ? "Click to use this line as Ask" : undefined}
                    onClick={
                        onTuneAsk
                            ? () =>
                                  onTuneAsk(
                                      (echoHit.match_text || echoHit.text || "")
                                          .split("\n")[0]
                                          .trim(),
                                  )
                            : undefined
                    }
                    style={onTuneAsk ? { cursor: "pointer" } : undefined}
                >
                    {highlightHitText(echoHit)}
                </p>
            )}
            <p className="hit-sound-match-meta">{hitMeta(echoHit)}</p>
            <div className="hit-card-actions">
                <div className="hit-card-actions-main">
                    {activeSeedLine ? (
                        <button
                            type="button"
                            onClick={(event) => {
                                event.stopPropagation();
                                void exploreSound();
                            }}
                            disabled={loadingSound}
                            aria-busy={loadingSound}
                            title={
                                pickedSeedLines.length
                                    ? `Find Sound Match from: ${pickedSeedLines.join(" / ")}`
                                    : `Find Sound Match from: ${seedLine}`
                            }
                            className={[
                                "hit-sound-btn",
                                loadingSound ? "is-loading" : "",
                                soundOpen && soundHits.length ? "is-open" : "",
                            ]
                                .filter(Boolean)
                                .join(" ")}
                        >
                            {loadingSound ? (
                                <CircularProgress size={12} sx={{ color: "#e0f2fe" }} />
                            ) : null}
                            {loadingSound
                                ? "Finding Sound Match…"
                                : soundHits.length
                                  ? soundOpen
                                      ? "Hide sound"
                                      : `Find Sound Match · ${soundHits.length}`
                                  : pickedSeedLines.length
                                    ? `Find Sound Match · ${pickedSeedLines.length} ${
                                          seedIsVerse
                                              ? `line${pickedSeedLines.length === 1 ? "" : "s"}`
                                              : `clause${pickedSeedLines.length === 1 ? "" : "s"}`
                                      }`
                                    : "Find Sound Match"}
                        </button>
                    ) : null}
                    {activeSeedLine ? (
                        <div
                            className="hit-sound-genre-toggle"
                            role="group"
                            aria-label="Sound target genre"
                        >
                            {(["verse", "prose"] as const).map((genre) => (
                                <button
                                    key={genre}
                                    type="button"
                                    className={targetGenre === genre ? "is-on" : ""}
                                    disabled={loadingSound}
                                    onClick={(event) => {
                                        event.stopPropagation();
                                        void chooseTargetGenre(genre);
                                    }}
                                >
                                    {genre === "verse" ? "Verse" : "Prose"}
                                </button>
                            ))}
                        </div>
                    ) : null}
                </div>
            </div>
            {onBridgeSense ? (
                <div className="hit-sound-bridge-row">
                    {(
                        [
                            ["similar", "Sense · same"],
                            ["opposite", "Sense · contrary"],
                            ["orthogonal", "Sense · neither"],
                        ] as const
                    ).map(([rel, label]) => {
                        const pendingKey = `${echoHit.table ?? "t"}-${echoHit.id}-${rank}:${rel}`;
                        return (
                            <button
                                key={rel}
                                type="button"
                                disabled={bridgingKey != null}
                                className="hit-sound-bridge-btn"
                                title="New Ask from this Sound line’s meaning (same / contrary / neither). Parent Motif stays on the hop trail — not wiped."
                                onClick={async (event) => {
                                    event.stopPropagation();
                                    rememberCandidate();
                                    setBridgingKey(pendingKey);
                                    setBridgeError("");
                                    try {
                                        await onBridgeSense(echoHit, rel, {
                                            ...parentHit,
                                            match_text: parentSeedLine,
                                            text: parentSeedLine,
                                        });
                                    } catch {
                                        setBridgeError("Sense hop failed. Try again.");
                                    } finally {
                                        setBridgingKey(null);
                                    }
                                }}
                            >
                                {bridgingKey === pendingKey ? "Sense…" : label}
                            </button>
                        );
                    })}
                </div>
            ) : null}
            {bridgeError ? (
                <p className="text-xs text-red-400 mt-1">{bridgeError}</p>
            ) : null}
            {soundError ? (
                <p className="text-xs text-red-400 mt-2">{soundError}</p>
            ) : null}
            {soundOpen ? (
                <div
                    className="hit-sound-panel hit-sound-panel--nested"
                    onClick={(event) => event.stopPropagation()}
                >
                    {nextHop >= 2 ? (
                        <div className="hit-sound-hop-crumb">
                            <p className="hit-sound-hop-crumb-label">
                                Hop {nextHop} · Seed: {workTitleForHit(echoHit)}
                            </p>
                            <div className="hit-sound-hop-crumb-actions">
                                <button
                                    type="button"
                                    className="hit-sound-hop-crumb-btn"
                                    onClick={(event) => {
                                        event.stopPropagation();
                                        closeNestedHop();
                                    }}
                                >
                                    Back to Hop {hopNumber}
                                </button>
                                <button
                                    type="button"
                                    className="hit-sound-hop-crumb-btn"
                                    onClick={(event) => {
                                        event.stopPropagation();
                                        closeNestedHop();
                                    }}
                                >
                                    Close
                                </button>
                            </div>
                        </div>
                    ) : null}
                    <div className="hit-sound-panel-head">
                        <p className="hit-sound-panel-title">
                            {loadingSound && !soundHits.length
                                ? "Analyzing Sound…"
                                : `${
                                      targetGenre === "prose"
                                          ? "Sound · prose texture"
                                          : !seedIsVerse
                                            ? "Sound · verse texture"
                                            : "Sound · ridge"
                                  }${soundHits.length ? ` · ${soundHits.length}` : ""}`}
                        </p>
                    </div>
                    {usedSeedLines.length ? (
                        <p className="hit-sound-seed-window">
                            Scored window: {usedSeedLines.join(seedIsVerse ? " / " : " ")}
                        </p>
                    ) : null}
                    {soundHits.map((nestedHit, i) => {
                        const nestedRank = nestedHit.rank ?? i + 1;
                        return (
                            <SoundEchoCard
                                key={`sound-${nestedHit.table ?? "t"}-${nestedHit.id}-${nestedRank}`}
                                echoHit={nestedHit}
                                rank={nestedRank}
                                parentHit={echoHit}
                                parentSeedLine={
                                    usedSeedLines.length
                                        ? usedSeedLines.join(seedIsVerse ? "\n" : " ")
                                        : activeSeedLine
                                }
                                hopNumber={nextHop}
                                rootAsk={rootAsk}
                                soundScope={soundScope}
                                onTuneAsk={onTuneAsk}
                                onBridgeSense={onBridgeSense}
                                onSoundActivity={onSoundActivity}
                                onSoundEchoes={onSoundEchoes}
                            />
                        );
                    })}
                </div>
            ) : null}
        </div>
    );
}

const PHASES = [
    "intent",
    "search",
    "search_plays",
    "search_short",
    "search_prose",
    "language",
    "topic",
    "echo",
    "reassess",
    "brief",
] as const;

const PHASE_LABELS: Record<string, string> = {
    intent: "Read your Ask",
    search: "Scan verse",
    search_plays: "Scan plays",
    search_short: "Scan short prose",
    search_prose: "Scan prose",
    language: "Check the wording",
    topic: "Sign the lines",
    echo: "Listen for echoes",
    reassess: "Decide next step",
    widen: "Widen the net",
    bear_down: "Zoom in",
    brief: "Set the list",
    guide: "Ready for you",
};

/** Alias late / loop phases onto the strip without collapsing the Sense scan. */
const PHASE_STRIP_ALIAS: Record<string, (typeof PHASES)[number]> = {
    search_wide: "search",
    search_hit: "search",
    widen: "reassess",
    bear_down: "reassess",
    guide: "brief",
    done: "brief",
    need_focus: "brief",
    narrow: "brief",
};

/** Stable pastel per work title — same color on Matches chip + pie slice. */
function workAccent(title: string): string {
    const palette = [
        "#1EB0B9",
        "#233b74",
        "#6b8cae",
        "#a67c8a",
        "#7a9e6e",
        "#4d6a9e",
        "#8b7bb8",
        "#5a9a9a",
    ];
    let h = 0;
    for (let i = 0; i < title.length; i++) h = (h * 31 + title.charCodeAt(i)) >>> 0;
    return palette[h % palette.length];
}

/** Source-lump title for Matches-by-work strip + filter (features roll up). */
function hitWorkTitle(hit: SearchHit | SearchGlance): string {
    return lumpTitleForHit({
        source: "source" in hit ? hit.source : undefined,
        work_title: "work_title" in hit ? hit.work_title : undefined,
        work: "work" in hit ? (hit as SearchGlance).work : undefined,
    });
}

function MatchWorksStrip({
    hits,
    asides = [],
    activeWork = null,
    onFilterWork,
}: {
    hits: SearchHit[];
    asides?: SearchGlance[];
    /** When set, that work’s bar is active (results list is filtered). */
    activeWork?: string | null;
    onFilterWork?: (workTitle: string | null) => void;
}) {
    const { shown, more, maxN } = (() => {
        const matchCounts = new Map<string, { n: number; best: number }>();
        for (const h of hits) {
            const title = hitWorkTitle(h);
            const sim = Number(h.similarity) || 0;
            const prev = matchCounts.get(title);
            if (!prev) matchCounts.set(title, { n: 1, best: sim });
            else matchCounts.set(title, { n: prev.n + 1, best: Math.max(prev.best, sim) });
        }
        const asideCounts = new Map<string, number>();
        for (const g of asides) {
            const title = hitWorkTitle(g);
            asideCounts.set(title, (asideCounts.get(title) || 0) + 1);
        }
        const rows = [...matchCounts.entries()]
            .map(([title, v]) => ({
                title,
                n: v.n,
                best: v.best,
                aside: asideCounts.get(title) || 0,
                color: workAccent(title),
            }))
            .sort((a, b) => b.n - a.n || b.best - a.best);
        const shown = rows.slice(0, 6);
        return {
            shown,
            more: Math.max(0, rows.length - 6),
            maxN: Math.max(1, ...shown.map((r) => r.n)),
        };
    })();
    if (shown.length < 1) return null;
    return (
        <div
            className="match-works-strip"
        // aria-label="Matches by work"
        >
            {/* <div className="match-works-strip-head">
                <span className="research-ui-label">Matches by work</span>
            </div> */}
            <div className="match-works-bars" role="list">
                {shown.map((r) => {
                    const isActive = activeWork === r.title;
                    return (
                        <button
                            key={r.title}
                            type="button"
                            className={
                                isActive
                                    ? "match-works-bar-row is-active"
                                    : "match-works-bar-row"
                            }
                            aria-pressed={isActive}
                            title={
                                isActive
                                    ? `Showing only ${r.title} — click again or All works to clear`
                                    : r.aside
                                        ? `${r.n} Match${r.n === 1 ? "" : "es"} · ${r.aside} also in Not followed · best ${r.best.toFixed(2)} · filter Matches to this work`
                                        : `${r.n} Match${r.n === 1 ? "" : "es"} · best ${r.best.toFixed(2)} · filter Matches to this work`
                            }
                            onClick={() =>
                                onFilterWork?.(isActive ? null : r.title)
                            }
                        >
                            <span className="match-works-bar-label" title={r.title}>
                                {r.title}
                            </span>
                            <span className="match-works-bar-track" aria-hidden>
                                <span
                                    className="match-works-bar-fill"
                                    style={{
                                        width: `${Math.max(8, (r.n / maxN) * 100)}%`,
                                        background: r.color,
                                    }}
                                />
                            </span>
                            <span className="match-works-bar-n">{r.n}</span>
                            {r.aside > 0 ? (
                                <span className="match-works-chip-aside" title="Also in Not followed">
                                    ·{r.aside}
                                </span>
                            ) : (
                                <span className="match-works-bar-aside-spacer" aria-hidden />
                            )}
                        </button>
                    );
                })}
                {more > 0 ? <span className="match-works-more">+{more} more</span> : null}
            </div>
            {/* {asideOnly.length > 0 ? (
                <p className="match-works-aside-only">
                    Aside-only ·{" "}
                    {asideOnly.map(([t, n], i) => (
                        <button
                            key={t}
                            type="button"
                            className="match-works-aside-link"
                            onClick={() => onTuneAsk?.(t)}
                        >
                            {t} ({n})
                            {i < asideOnly.length - 1 ? ", " : ""}
                        </button>
                    ))}
                </p>
            ) : null} */}
        </div>
    );
}

function phaseIndex(phase?: string): number {
    const raw = (phase || "").trim();
    const mapped =
        PHASE_STRIP_ALIAS[raw] ||
        (PHASES.includes(raw as (typeof PHASES)[number])
            ? (raw as (typeof PHASES)[number])
            : null);
    if (!mapped) return 0;
    return PHASES.indexOf(mapped);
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
    if (!p) return "Assessing search needs";
    if (!sense) return p;
    // console.log("sense??? ", sense);
    const folded = foldAsk(sense);
    // Strip trailing · "query" / for 'query' echoes from backend previews
    const cleaned = p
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
    onTuneAsk: _onTuneAsk,
}: {
    ask: string;
    glances: SearchGlance[];
    onTuneAsk?: (text: string) => void;
}) {
    void _onTuneAsk;
    const [motifs, setMotifs] = useState<string[]>([]);
    const [available, setAvailable] = useState<boolean | null>(null);
    const [enabled] = useState(() => {
        try {
            const raw = localStorage.getItem("scribler:train:prefs");
            if (!raw) return false;
            const prefs = JSON.parse(raw);
            return typeof prefs.ollamaMotifHud === "boolean"
                ? prefs.ollamaMotifHud
                : false;
        } catch {
            return false;
        }
    });
    const lastKey = useRef("");
    const glancesKey = useMemo(
        () =>
            glances
                .map((g) => (g.text || "").trim())
                .filter(Boolean)
                .slice(0, 8)
                .join("¦"),
        [glances]
    );

    useEffect(() => {
        if (!enabled || isContraryPaused()) return;
        const texts = glancesKey ? glancesKey.split("¦") : [];
        const key = `${ask}|${glancesKey}`;
        if (!texts.length || key === lastKey.current) return;
        lastKey.current = key;
        let cancelled = false;
        const runId = currentContraryRunId();
        const controller = new AbortController();
        const untrack = trackContraryController(controller);
        const t = window.setTimeout(async () => {
            try {
                const res = await fetchData("scriblerus/motifs/suggest", POST, {
                    ask: ask || "",
                    glances: texts,
                    limit: 4,
                }, controller.signal);
                if (
                    cancelled ||
                    controller.signal.aborted ||
                    currentContraryRunId() !== runId
                ) return;
                setAvailable(Boolean(res?.ollama));
                setMotifs(Array.isArray(res?.motifs) ? res.motifs.slice(0, 4) : []);
            } catch {
                if (!cancelled && !controller.signal.aborted) {
                    setAvailable(false);
                    setMotifs([]);
                }
            } finally {
                untrack();
            }
        }, 900);
        return () => {
            cancelled = true;
            window.clearTimeout(t);
            controller.abort();
            untrack();
        };
    }, [ask, enabled, glancesKey]);

    if (!enabled || available === false) return null;
    if (!motifs.length) return null;

    return (
        <div className="not-followed-motifs" aria-label="Motif suggestions">
            {/* <p className="not-followed-motifs-label">Nearby motifs</p>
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
            </div> */}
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
    /** One full rotation then pause until the aside set changes — stops the
     * same Not Followed lines spinning forever during a long reassess. */
    const [cyclePaused, setCyclePaused] = useState(false);
    const asideSig = `${unique.length}|${unique[0]?.key || ""}`;
    const [asideSigPrev, setAsideSigPrev] = useState(asideSig);
    if (asideSig !== asideSigPrev) {
        setAsideSigPrev(asideSig);
        setCursor(0);
        setCyclePaused(false);
    }

    useEffect(() => {
        if (!live || cyclePaused || unique.length <= windowSize) return;
        const id = window.setInterval(() => {
            setCursor((c) => {
                const next = (c + 1) % unique.length;
                if (next === 0) setCyclePaused(true);
                return next;
            });
        }, Math.max(700, paceMs));
        return () => window.clearInterval(id);
    }, [live, cyclePaused, unique.length, windowSize, paceMs]);

    const listRef = useRef<HTMLUListElement>(null);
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
        return (
            <div className="not-followed-feed not-followed-feed--empty">
                <p className="research-ui-label">Not followed</p>
                <p className="research-aside-hint" style={{ margin: 0, fontSize: "0.68rem", opacity: 0.65 }}>
                    Every scored line was kept as a Match,
                    or Sense search returned too few edges to list.
                </p>
            </div>
        );
    }

    const title =
        mode === "scoring"
            ? "Under consideration"
            : mode === "sound"
                ? "Sound listening"
                : "Not followed";

    const reasonLabel = (r?: string) => {
        if (!r || r === "scoring") return "";
        if (r === "not_held" || r === "not_held 1" || r === "not_held 2") return "not held";
        if (r === "below_floor" || (r || "").startsWith("below_floor")) return "below consideration floor";
        if (r === "below_match") return "below Match bar";
        if (r === "lone_word") return "one Ask word only";
        if (r === "thin_sentence") return "sentence too thin";
        if (r === "kinship_leak") return "kinship leak";
        if (r === "not_contrary") return "Ask cosine too high";
        if (r === "below_claim") return "below claim";
        if (r === "fragment") return "fragment";
        if (r === "illegible") return "illegible";
        if (r === "unsigned") return "unsigned";
        return r.replace(/_/g, " ");
    };

    return (
        <>
            {unique.length > 0 &&
                <div
                    className={
                        mode === "scoring" || mode === "sound"
                            ? "not-followed-feed not-followed-feed--scoring"
                            : live
                              ? "not-followed-feed not-followed-feed--live"
                              : "not-followed-feed"
                    }
                    onClick={() => listRef.current?.focus()}
                >
                    <>
                        <button
                            type="button"
                            className="not-followed-feed-head"
                            onClick={() => listRef.current?.focus()}
                        >
                            <p className="not-followed-feed-title">
                                {title}
                                {unique.length > 0 ? ` · ${unique.length}` : ""}
                                {live ? " · live" : ""}
                            </p>
                        </button>

                        {rows.length ? (
                            <ul
                                ref={listRef}
                                className="not-followed-feed-list"
                                tabIndex={0}
                                aria-label={title}
                            >
                                {rows.map((g) => (
                                    <li key={`${g.key}-${cursor}`} className="not-followed-row-enter">
                                        <button
                                            type="button"
                                            onClick={() => onTuneAsk?.(g.text)}
                                            className="not-followed-row-btn"
                                            title="Search from this line"
                                        >
                                            <p
                                                className="not-followed-row-text"
                                                title={g.text}
                                            >
                                                {g.text}
                                            </p>
                                            <p className="not-followed-row-meta">
                                                {typeof g.similarity === "number"
                                                    ? `Ask ${Number(g.similarity).toFixed(2)} · `
                                                    : ""}
                                                {typeof g.concept_similarity === "number" ||
                                                    typeof g.sentence_similarity === "number"
                                                    ? `sentence ${Math.max(
                                                        Number(g.concept_similarity) || 0,
                                                        Number(g.sentence_similarity) || 0,
                                                    ).toFixed(2)} · `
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
                    </>
                    {/* <></> */}
                </div>
            }
        </>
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
    onOpenFigures: _onOpenFigures,
    onDismissHit,
    onSoundEchoes,
    onBridgeSense,
    onSoundActivity,
    hopStack,
    hopIndex,
    onHopSelect,
    stallHint = null,
    onRetryAsk,
    deskRelation,
    soundMode = false,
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
    onOpenFigures?: () => void;
    onDismissHit?: (hit: SearchHit) => void;
    onSoundEchoes?: (hit: SearchHit, echoes: SearchHit[]) => void;
    onBridgeSense?: (
        neighbor: SearchHit,
        relation: "similar" | "opposite" | "orthogonal",
        seed?: SearchHit
    ) => void | Promise<void>;
    onSoundActivity?: (activity: SoundDeskActivity | null) => void;
    hopStack?: import("../constants").HopFrame[];
    hopIndex?: number;
    onHopSelect?: (index: number) => void;
    /** Soft stall while live — same banner band as stream-cut errors. */
    stallHint?: string | null;
    onRetryAsk?: () => void;
    /** Sense relation from the desk select (updates before Ask finishes). */
    deskRelation?: "similar" | "opposite" | "orthogonal";
    soundMode?: boolean;
}) {
    void _onOpenFigures;
    const [expandedKeys, setExpandedKeys] = useState<Set<string>>(new Set());
    const [workFilter, setWorkFilter] = useState<string | null>(null);
    /** Desk paging for a Matches glut — not a retrieval top-k. */
    const [matchPage, setMatchPage] = useState(0);
    const [matchListExpanded, setMatchListExpanded] = useState(false);
    /** Strip never retreats within one Ask — widen/bear-down re-enter Sense at verse. */
    const [stripHigh, setStripHigh] = useState(0);
    const [resultsSigPrev, setResultsSigPrev] = useState("");
    const [workFilterPrev, setWorkFilterPrev] = useState<string | null>(null);
    const [sensePrev, setSensePrev] = useState("");
    const askLabel =
        progress?.research_interest ||
        askResult?.research_interest ||
        query ||
        "";
    const rootAsk = hopStack?.[0]?.askText || askLabel;
    const probeRaw = (progress?.sense_query || "").trim();
    const probeLive =
        live &&
            probeRaw &&
            askLabel &&
            !isSameAsk(probeRaw, askLabel) &&
            probeRaw.length <= 64
            ? probeRaw
            : "";
    const sense = askLabel;
    const resultsSig = `${sense}|${results.length}|${results[0]?.id ?? ""}|${results[results.length - 1]?.id ?? ""}`;
    // Reset desk filters when the Ask/results signature changes (render-time).
    if (resultsSig !== resultsSigPrev) {
        setResultsSigPrev(resultsSig);
        setWorkFilter(null);
        setMatchPage(0);
        setMatchListExpanded(false);
    }
    if (workFilter !== workFilterPrev) {
        setWorkFilterPrev(workFilter);
        setMatchPage(0);
        setMatchListExpanded(false);
    }
    const livePhase = phaseIndex(progress?.phase);
    if (sense !== sensePrev) {
        setSensePrev(sense);
        setStripHigh(0);
    }
    const stripHighLive = live ? Math.max(stripHigh, livePhase) : 0;
    if (live && stripHighLive !== stripHigh) {
        setStripHigh(stripHighLive);
    }
    if (!live && stripHigh !== 0) {
        setStripHigh(0);
    }
    const [, setContraryRevision] = useState(0);
    useEffect(
        () => onContraryPause(() => setContraryRevision((n) => n + 1)),
        []
    );
    const contraryDesk =
        !soundMode &&
        (deskRelation || progress?.relation || askResult?.relation) === "opposite";
    const deskBans = contraryDesk
        ? getBans(askResult?.research_interest || progress?.research_interest || query || "")
        : [];
    const deskHits = deskBans.length
        ? pruneDroppedContraryHits(results, deskBans)
        : results;
    const visibleResults = workFilter
        ? deskHits.filter((h) => hitWorkTitle(h) === workFilter)
        : deskHits;
    // Keep Sense rank order — do not bucket Works / Warburton / Couplets.
    const matchTotal = visibleResults.length;
    const needsMatchBatch = matchTotal > DESK_MATCH_BATCH;
    const matchPageCount = Math.max(1, Math.ceil(matchTotal / DESK_MATCH_BATCH));
    const safeMatchPage = Math.min(matchPage, matchPageCount - 1);
    const pagedVisible = matchListExpanded
        ? visibleResults
        : visibleResults.slice(
              safeMatchPage * DESK_MATCH_BATCH,
              (safeMatchPage + 1) * DESK_MATCH_BATCH
          );
    const batchFrom = matchListExpanded
        ? 1
        : matchTotal === 0
          ? 0
          : safeMatchPage * DESK_MATCH_BATCH + 1;
    const batchTo = matchListExpanded
        ? matchTotal
        : Math.min(matchTotal, (safeMatchPage + 1) * DESK_MATCH_BATCH);

    const renderLiveHit = (hit: SearchHit) => {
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
                rootAsk={rootAsk}
            />
        );
    };
    const settledUnfollowed = askResult?.unfollowed || [];
    const lookingAt =
        live && progress?.looking_at?.length
            ? progress.looking_at
            : [];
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
    const statusLine = live ? statusWithoutAsk(preview, sense) : "";
    const phaseKey = (() => {
        const raw = (progress?.phase || "").trim();
        return PHASE_STRIP_ALIAS[raw] || raw;
    })();
    const phaseLabel = PHASE_LABELS[phaseKey] || progress?.phase || "Working";
    const relation =
        deskRelation ||
        progress?.relation ||
        askResult?.relation ||
        "similar";
    const greimasLabel =
        relation === "opposite"
            ? "contrary"
            : relation === "orthogonal"
                ? "orthogonal"
                : "similar";
    const stripPhase = live ? Math.max(stripHigh, livePhase) : livePhase;
    // Prefer high-water for the “current” tick so a mid-search phase rewind
    // (e.g. ranking mapped back to search) does not yank the highlight left.
    const neighborPass =
        live && typeof progress?.loop === "number" && progress.loop > 0
            ? progress.loop
            : 0;
    if (settledUnfollowed?.length > 0) {
        console.log("SHIT!! SETTLED UNFOLLOW: ", settledUnfollowed);
    }

    if (lookingAt && lookingAt?.length && Object.values(lookingAt).length > 0) {
        console.log("looking at...", lookingAt);
    }

    return (
        <div
            className={
                compact
                    ? "research-live-desk flex flex-col w-full"
                    : "research-live-desk flex flex-col h-full w-full min-h-0 overflow-y-auto"
            }
        >
            <div className="px-3 pt-2.5 pb-2 border-b border-zinc-700/45 space-y-2 bg-[rgba(255,255,255,0.08)]">
                {hopStack && hopStack.length > 1 && onHopSelect != null && hopIndex != null ? (
                    <HopTrail stack={hopStack} index={hopIndex} onSelect={onHopSelect} />
                ) : null}
                {hopStack &&
                    hopIndex != null &&
                    hopStack[hopIndex]?.kind === "bridge" ? (
                    <p className="research-motif-refine-hint">
                        New Ask from this Sound line’s meaning — Motif{" "}
                        <em>
                            {(hopStack[0]?.askText || sense || "").trim() || "Ask1"}
                        </em>{" "}
                        stays on the trail above (not wiped).
                    </p>
                ) : null}
                <div className="flex items-start gap-2">
                    {live ? (
                        <CircularProgress size={16} className="mt-1" aria-label={statusLine || "Searching…"} />
                    ) : null}
                    <div className="min-w-0 flex-1">
                        <p className="research-ui-label">
                            {soundMode
                                ? live
                                    ? "Searching Sound"
                                    : "Direct Sound matches"
                                : live
                                ? neighborPass > 0
                                    ? `Searching ${greimasLabel} · neighbor pass ${neighborPass}`
                                    : `Searching  ${greimasLabel}`
                                : "Matches under Search"}
                        </p>
                        <p className="research-live-status" aria-live="polite">
                            {soundMode && live
                                ? "Comparing cadence, rhyme, and phonetic shape…"
                                : live
                                ? (
                                    <>
                                        {statusLine}
                                        {typeof progress?.approved_n === "number" && progress.approved_n > 0
                                            ? ` · ${progress.approved_n} matches`
                                            : ""}
                                        {relation === "similar" &&
                                        progress?.retrieval?.floor != null
                                            ? ` · floor ${progress.retrieval.floor.toFixed(2)}`
                                            : ""}
                                        {/* {relation === "opposite"
                                            ? progress?.retrieval?.pole_min != null
                                                ? ` · foils ${progress.retrieval.pole_min}`
                                                : " · contrary"
                                            : ""} */}
                                        {progress?.retrieval?.mean_sim != null &&
                                            (progress?.retrieval?.held_n || 0) > 0
                                            ? ` · mean Ask ${progress.retrieval.mean_sim.toFixed(2)}`
                                            : ""}
                                    </>
                                )
                                : (
                                    <>
                                        {results.length} match{results.length === 1 ? "" : "es"}
                                        {settledUnfollowed.length && relation !== "opposite"
                                            ? ` · ${settledUnfollowed.length} not followed`
                                            : ""}
                                        {askResult?.retrieval?.mean_sim != null
                                            ? ` · mean Ask ${askResult.retrieval.mean_sim.toFixed(2)}`
                                            : ""}
                                        {relation === "similar" &&
                                            askResult?.retrieval?.claim_sim != null
                                            ? ` · floor ≥ ${Number(
                                                askResult.retrieval.claim_sim,
                                            ).toFixed(2)} · Consider ≥ ${Number(
                                                askResult.retrieval.claim_sim,
                                            ).toFixed(2)}`
                                            : ""}
                                        {relation === "similar" &&
                                            askResult?.retrieval?.floor != null
                                            ? ` · collect ≥ ${Number(
                                                askResult.retrieval.floor,
                                            ).toFixed(2)}`
                                            : ""}
                                        {/* {relation === "opposite"
                                            ? askResult?.retrieval?.pole_min != null
                                                ? ` · foils ${askResult.retrieval.pole_min}`
                                                : " · contrary"
                                            : ""} */}
                                    </>
                                )}
                        </p>
                        {sense ? (
                            <p className="research-live-ask">
                                {soundMode ? "Sound query" : "Search Term"} ·{" "}
                                <span className="italic">“{sense}”</span>
                                {probeLive ? (
                                    <span className="research-live-probe">
                                        {" "}
                                        · probing “{probeLive}”
                                    </span>
                                ) : null}
                            </p>
                        ) : null}
                        {/* {(results.length > 0 || settledUnfollowed.length > 0) && onOpenFigures ? (
                            <div className="flex flex-wrap gap-2">
                                <button
                                    type="button"
                                    className="research-live-figures-btn"
                                    onClick={() => onOpenFigures("held")}
                                >
                                    Open figures →
                                </button>
                            </div>
                        ) : null} */}
                        {/* {motiveUseful ? (
                            <p className="research-live-motive">{progress?.motive}</p>
                        ) : null} */}
                        {live && progress?.scope ? (
                            <p className="research-live-scope">{progress.scope}</p>
                        ) : null}
                    </div>
                </div>

                {live && !soundMode ? (
                    <div
                        className="flex gap-0.5"
                        aria-hidden
                        title={
                            neighborPass > 0
                                ? `${phaseLabel} · neighbor pass ${neighborPass} (strip holds peak)`
                                : phaseLabel
                        }
                    >
                        {PHASES.map((p, i) => {
                            const on = i <= stripPhase;
                            const current = i === stripPhase;
                            return (
                                <div
                                    key={p}
                                    className={`h-1 flex-1 rounded-sm ${on
                                            ? current
                                                ? "bg-teal-400"
                                                : "bg-teal-500/80"
                                            : "bg-zinc-700/60"
                                        }`}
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
                    <div className="match-works-strip" aria-label="Still scoring by work">
                        <div className="match-works-strip-head">
                            <span className="research-ui-label">
                                Still scoring
                                {/* · · not Matches yet */}
                            </span>
                        </div>
                        {/* <div className="match-works-bars" role="list">
                            {lookingAt.map((w) => (
                                <button
                                    key={w.title}
                                    type="button"
                                    className="match-works-bar-row match-works-bar-row--scoring"
                                    role="listitem"
                                    title={`${w.n} line${w.n === 1 ? "" : "s"} still scoring · load into Ask`}
                                    onClick={() => onTuneAsk?.(w.title)}
                                >
                                    <span className="match-works-bar-label" title={w.title}>
                                        {w.title}
                                    </span>
                                    <span className="match-works-bar-track" aria-hidden>
                                        <span
                                            className="match-works-bar-fill"
                                            style={{
                                                width: `${Math.max(8, (w.n / maxLook) * 100)}%`,
                                                background: "rgba(148, 163, 184, 0.55)",
                                            }}
                                        />
                                    </span>
                                    <span className="match-works-bar-n">{w.n}</span>
                                </button>
                            ))}
                        </div> */}
                    </div>
                ) : null}

                {/* {logLines.length > 0 ? (
                    <details className="research-pass-log">
                        <summary className="research-pass-log-summary">
                            Pass log
                            {logLines.length ? ` · ${logLines.length}` : ""}
                        </summary>
                        <ol className="space-y-0.5 max-h-24 overflow-y-auto mt-1 pl-0">
                            {logLines.map((entry) => (
                                <li key={entry.key} className="research-live-logline">
                                    {entry.preview}
                                </li>
                            ))}
                        </ol>
                    </details>
                ) : null} */}

            </div>

            {askResult?.error || (live && stallHint) ? (
                <div
                    className="ask-status-banner"
                    role={askResult?.error ? "alert" : "status"}
                >
                    <p className="ask-status-banner-text">
                        {askResult?.error || stallHint}
                    </p>
                    {onRetryAsk ? (
                        <button
                            type="button"
                            className="ask-status-retry"
                            onClick={onRetryAsk}
                        >
                            Re-run
                        </button>
                    ) : null}
                </div>
            ) : null}

            <div className="px-3 py-2 space-y-2">
                {!live && askResult?.answer && results.length === 0 ? (
                    <div className="rounded border border-teal-800/60 px-3 py-2 space-y-2">
                        <p className="text-sm leading-relaxed whitespace-pre-wrap">{askResult.answer}</p>
                        {relation !== "opposite" && (askResult.sense_forks?.length ?? 0) > 0 ? (
                            <div className="sense-forks" aria-label="Period Sense forks">
                                <p className="research-ui-label">Period Sense — choose one</p>
                                <div className="sense-forks-chips">
                                    {askResult.sense_forks!.map((fork) => (
                                        <button
                                            key={fork}
                                            type="button"
                                            className="sense-fork-chip"
                                            title="Load into Ask — then Search"
                                            onClick={() => onTuneAsk?.(fork)}
                                        >
                                            {fork}
                                        </button>
                                    ))}
                                </div>
                            </div>
                        ) : null}
                    </div>
                ) : null}
                {!live &&
                    !askResult?.answer &&
                    results.length === 0 &&
                    relation !== "opposite" &&
                    (askResult?.sense_forks?.length ?? 0) > 0 ? (
                    <div className="sense-forks px-1" aria-label="Period Sense forks">
                        <p className="research-ui-label">Period Sense — choose one</p>
                        <div className="sense-forks-chips">
                            {askResult!.sense_forks!.map((fork) => (
                                <button
                                    key={fork}
                                    type="button"
                                    className="sense-fork-chip"
                                    title="Load into Ask — then Search"
                                    onClick={() => onTuneAsk?.(fork)}
                                >
                                    {fork}
                                </button>
                            ))}
                        </div>
                    </div>
                ) : null}
                {results.length > 0 ? (
                    <>
                        <div className="space-y-1.5">
                            <p className="research-ui-label match-works-filter-line">
                                <span>
                                    {soundMode
                                        ? "Sound matches"
                                        : live
                                          ? "Matches so far"
                                          : "Matches"}
                                    {` · ${visibleResults.length}`}
                                    {workFilter ? ` of ${results.length}` : ""}
                                    {needsMatchBatch && !matchListExpanded
                                        ? ` · ${batchFrom}–${batchTo}`
                                        : ""}
                                    {soundMode
                                        ? " · prosodic rank"
                                        : relation === "opposite"
                                        ? " · lowest Ask cosine first (contrary)"
                                        : relation === "orthogonal"
                                            ? " · Ask cosine nearest zero first"
                                            : " · highest Ask score first"}
                                </span>
                                {workFilter ? (
                                    <button
                                        type="button"
                                        className="match-works-clear-filter"
                                        onClick={() => setWorkFilter(null)}
                                        title="Show Matches from every work again"
                                    >
                                        All works
                                    </button>
                                ) : null}
                            </p>
                            {needsMatchBatch ? (
                                <div
                                    className="desk-match-batch"
                                    role="navigation"
                                    aria-label="Matches pages"
                                >
                                    <span className="desk-match-batch-range">
                                        {matchListExpanded
                                            ? `All ${matchTotal}`
                                            : `${batchFrom}–${batchTo} of ${matchTotal}`}
                                    </span>
                                    {!matchListExpanded ? (
                                        <>
                                            <button
                                                type="button"
                                                className="desk-match-batch-btn"
                                                disabled={safeMatchPage <= 0}
                                                onClick={() =>
                                                    setMatchPage((p) => Math.max(0, p - 1))
                                                }
                                                aria-label="Previous Matches page"
                                            >
                                                ←
                                            </button>
                                            <span className="desk-match-batch-page">
                                                {safeMatchPage + 1}/{matchPageCount}
                                            </span>
                                            <button
                                                type="button"
                                                className="desk-match-batch-btn"
                                                disabled={safeMatchPage >= matchPageCount - 1}
                                                onClick={() =>
                                                    setMatchPage((p) =>
                                                        Math.min(matchPageCount - 1, p + 1)
                                                    )
                                                }
                                                aria-label="Next Matches page"
                                            >
                                                →
                                            </button>
                                        </>
                                    ) : null}
                                    <button
                                        type="button"
                                        className="desk-match-batch-expand"
                                        onClick={() => {
                                            setMatchListExpanded((v) => !v);
                                            if (matchListExpanded) setMatchPage(0);
                                        }}
                                    >
                                        {matchListExpanded
                                            ? "Show pages"
                                            : "Expand list"}
                                    </button>
                                </div>
                            ) : null}
                            {relation === "similar" &&
                                allExactTokenMatches(results) ? (
                                <p className="research-motif-refine-hint">
                                    All Matches are exact-token hits (1.0). Add a
                                    word to refine the Motif if you want meaning
                                    neighbors — or keep reading this lexical list.
                                </p>
                            ) : null}
                            <MatchWorksStrip
                                hits={results}
                                asides={settledUnfollowed}
                                activeWork={workFilter}
                                onFilterWork={setWorkFilter}
                            />
                            {!live && visibleResults.length > 0 ? (
                                <div className="research-inline-nearness">
                                    <HeldAskCharts
                                        hits={visibleResults}
                                        unfollowed={settledUnfollowed}
                                        query={sense}
                                        relation={relation}
                                        claimSim={
                                            askResult?.retrieval?.claim_sim != null
                                                ? Number(askResult.retrieval.claim_sim)
                                                : undefined
                                        }
                                        compact
                                    />
                                    {trail.length > 1 ? (
                                        <div style={{ marginTop: "0.55rem" }}>
                                            <PathsAsideCharts
                                                unfollowed={settledUnfollowed}
                                                held={visibleResults}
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
                        {pagedVisible.map(renderLiveHit)}
                        {needsMatchBatch && !matchListExpanded ? (
                            <div
                                className="desk-match-batch desk-match-batch--foot"
                                role="navigation"
                                aria-label="Matches pages"
                            >
                                <button
                                    type="button"
                                    className="desk-match-batch-btn"
                                    disabled={safeMatchPage <= 0}
                                    onClick={() =>
                                        setMatchPage((p) => Math.max(0, p - 1))
                                    }
                                    aria-label="Previous Matches page"
                                >
                                    ← Prev
                                </button>
                                <span className="desk-match-batch-page">
                                    {safeMatchPage + 1}/{matchPageCount}
                                </span>
                                <button
                                    type="button"
                                    className="desk-match-batch-btn"
                                    disabled={safeMatchPage >= matchPageCount - 1}
                                    onClick={() =>
                                        setMatchPage((p) =>
                                            Math.min(matchPageCount - 1, p + 1)
                                        )
                                    }
                                    aria-label="Next Matches page"
                                >
                                    Next →
                                </button>
                                <button
                                    type="button"
                                    className="desk-match-batch-expand"
                                    onClick={() => setMatchListExpanded(true)}
                                >
                                    Expand list
                                </button>
                            </div>
                        ) : null}
                    </>
                ) : null }
                {/* live ? (
                    <p className="text-[11px] opacity-45 px-1 pt-1">
                        {progress?.motive
                            || (preview ? preview : "No matches yet.")}
                    </p>
                ) : null} */}
            </div>
        </div>
    );
}

export default function SimilarsArea(props: SimilarsProps) {
    const { results, query, showSpinner, askResult, soundScope, onTuneAsk } = props;
    const [expandedKeys, setExpandedKeys] = useState<Set<string>>(new Set());
    const unfollowed = askResult?.unfollowed || [];
    const relation = askResult?.relation || "similar";
    const preferOrtho =
        relation === "orthogonal" || relation === "opposite";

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
                            {preferOrtho ? ` · ${relation}` : ""}
                        </>
                    )}
            </div>
            <div className="flex-1 overflow-y-auto px-3 pb-3 space-y-3">
                {askResult?.error ? (
                    <div className="ask-status-banner" role="alert">
                        <p className="ask-status-banner-text">{askResult.error}</p>
                    </div>
                ) : null}
                {showDirect && !results.length ? (
                    <div className="rounded border border-teal-800/60 px-3 py-2">
                        <p className="text-sm leading-relaxed whitespace-pre-wrap">{askResult?.answer}</p>
                    </div>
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
                            rootAsk={askResult?.research_interest || query}
                        />
                    );
                })}
            </div>
        </div>
    );
}
