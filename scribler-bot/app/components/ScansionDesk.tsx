import { useState, useEffect, useLayoutEffect, useMemo, useRef, Fragment } from "react";
import { dictionary as CMU_DICT } from "cmu-pronouncing-dictionary";

const FOOT_TYPES: any = {
  2: { "01": "iamb", "10": "trochee", "11": "spondee", "00": "pyrrhic" },
  3: { "001": "anapest", "100": "dactyl", "010": "amphibrach", "111": "molossus", "000": "tribrach" },
};

const REVERSE_FOOT_TYPES: any = {};
Object.entries(FOOT_TYPES).forEach(([size, table]: any) => {
  REVERSE_FOOT_TYPES[size] = {};
  Object.entries(table).forEach(([pattern, name]: any) => {
    REVERSE_FOOT_TYPES[size][name] = pattern;
  });
});

// size-independent name -> pattern / name -> syllable-count lookups. A specific foot's
// size is no longer tied to the poem's base meter: an iambic line can have one foot
// realized as a 3-syllable anapest or dactyl substitution, so "what pattern does this
// foot name imply" and "how many syllables does it consume" both need to work per-foot,
// not per-poem.
const NAME_TO_PATTERN: any = {};
Object.entries(FOOT_TYPES).forEach(([, table]: any) => {
  Object.entries(table).forEach(([pattern, name]: any) => {
    NAME_TO_PATTERN[name] = pattern;
  });
});
const FOOT_NAME_TO_SIZE: any = {};
Object.entries(NAME_TO_PATTERN).forEach(([name, pattern]: any) => {
  FOOT_NAME_TO_SIZE[name] = (pattern as string).length;
});

// explicit, human-chosen ordering for the click-to-cycle list — plain object key order
// silently scrambles this (numeric-looking string keys like "10"/"11"/"100" sort before
// "01"/"00"/"001" in JS), which is why the cycle order looked broken before.
const NAMED_FOOT_ORDER = ["iamb", "trochee", "spondee", "pyrrhic", "anapest", "dactyl", "amphibrach", "molossus", "tribrach"];
const FOOT_CYCLE_ORDER = [...NAMED_FOOT_ORDER, "irregular", "catalectic", "hypermetric"];

// foot size is fully determined by the chosen meter — iamb/trochee are always duple,
// anapest/dactyl are always triple. There's no reason a person should ever have to set
// this separately (and doing so was the source of a real bug: pick "iamb" but leave a
// stale "triple" setting and every guess in the line comes out wrong).
const FOOT_SIZE_FOR_METER: any = { iamb: 2, trochee: 2, anapest: 3, dactyl: 3 };

// special, non-pattern-derived foot classifications a person can apply by hand
const SPECIAL_FOOT_STATES = ["irregular", "catalectic", "hypermetric", "removed"];

const END_RHYME_FAMILY = new Set([
  "end_rhyme",
  "rhyme",
  "eye_rhyme",
  "identical_rhyme",
  "slant_rhyme",
  "feminine_rhyme",
  "semi_rhyme",
]);

const LINK_TYPE_OPTIONS: { value: string; label: string }[] = [
  { value: "end_rhyme", label: "end rhyme" },
  { value: "internal_rhyme", label: "internal rhyme" },
  { value: "feminine_rhyme", label: "feminine rhyme (double)" },
  { value: "semi_rhyme", label: "semi-rhyme" },
  { value: "slant_rhyme", label: "slant rhyme" },
  { value: "eye_rhyme", label: "eye rhyme" },
  { value: "identical_rhyme", label: "identical rhyme" },
  { value: "echo", label: "echo" },
  { value: "assonance", label: "assonance" },
  { value: "consonance", label: "consonance" },
];

const LINK_TYPE_LABEL: Record<string, string> = Object.fromEntries(
  LINK_TYPE_OPTIONS.map((o) => [o.value, o.label]),
);

function linkTypeLabel(t: string) {
  return LINK_TYPE_LABEL[t] || String(t || "").replace(/_/g, " ");
}

function footTypeLabel(t: string) {
  if (t === "hypermetric") return "hypermetric (fem. ending)";
  return t;
}

const METER_FULL_NAME:any = { iamb: "iambic", trochee: "trochaic", anapest: "anapestic", dactyl: "dactylic" };
const METER_CODE_FROM_FULL:any = { iambic: "iamb", trochaic: "trochee", anapestic: "anapest", dactylic: "dactyl" };
const METER_LENGTH_MAP:any = { 3: "trimeter", 4: "tetrameter", 5: "pentameter", 6: "hexameter", 7: "heptameter", 8: "octameter" };
const STORAGE_PREFIX:any = "scansion:";
/** Shared hand-marked Sound corpus (repo root + public/ copy, like sense_pad.jsonl). */
const SHARED_CORPUS_URL = "/sound_corpus.jsonl";

const LINE_ESTIMATE = 220;
const LINE_OVERSCAN = 8;
const VIRTUALIZE_AFTER = 36;

function offsetOfLine(heights: number[], index: number) {
  let y = 0;
  for (let i = 0; i < index; i++) y += heights[i] || LINE_ESTIMATE;
  return y;
}

function lineAtOffset(heights: number[], count: number, px: number) {
  let y = 0;
  for (let i = 0; i < count; i++) {
    const h = heights[i] || LINE_ESTIMATE;
    if (y + h >= px) return i;
    y += h;
  }
  return Math.max(0, count - 1);
}

function useVisibleLines(lineCount: number) {
  const anchorRef = useRef<HTMLDivElement | null>(null);
  const heightsRef = useRef<number[]>([]);
  const [win, setWin] = useState({ start: 0, end: Math.min(lineCount, 28) });

  const recompute = () => {
    const n = lineCount;
    if (n <= VIRTUALIZE_AFTER) {
      setWin({ start: 0, end: n });
      return;
    }
    const anchor = anchorRef.current;
    const scroller = anchor?.closest(".desk-scroll") as HTMLElement | null;
    if (!anchor || !scroller) {
      setWin({ start: 0, end: Math.min(n, 28) });
      return;
    }
    const sRect = scroller.getBoundingClientRect();
    const aRect = anchor.getBoundingClientRect();
    const startPx = Math.max(0, sRect.top - aRect.top);
    const endPx = startPx + sRect.height;
    const heights = heightsRef.current;
    const start = Math.max(0, lineAtOffset(heights, n, startPx) - LINE_OVERSCAN);
    const end = Math.min(n, lineAtOffset(heights, n, endPx) + 1 + LINE_OVERSCAN);
    setWin((prev) => (prev.start === start && prev.end === end ? prev : { start, end }));
  };

  useLayoutEffect(() => {
    heightsRef.current = Array.from({ length: lineCount }, (_, i) => heightsRef.current[i] || LINE_ESTIMATE);
    recompute();
    const scroller = anchorRef.current?.closest(".desk-scroll") as HTMLElement | null;
    if (!scroller) return;
    const onScroll = () => recompute();
    scroller.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onScroll);
    return () => {
      scroller.removeEventListener("scroll", onScroll);
      window.removeEventListener("resize", onScroll);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lineCount]);

  const measure = (index: number, el: HTMLDivElement | null) => {
    if (!el) return;
    const h = el.offsetHeight;
    if (!h) return;
    if (Math.abs((heightsRef.current[index] || 0) - h) > 2) {
      heightsRef.current[index] = h;
    }
  };

  const topPad = offsetOfLine(heightsRef.current, win.start);
  const bottomPad =
    offsetOfLine(heightsRef.current, lineCount) - offsetOfLine(heightsRef.current, win.end);

  return { anchorRef, win, topPad, bottomPad, measure, virtual: lineCount > VIRTUALIZE_AFTER };
}

// Line-level emphasis contour. This is deliberately NOT syllable metadata:
// rising / falling compare first and last feet; arch peaks on one word
// (rise to it, then fall). Split is two of those shapes at a caesura.
const LINE_CONTOUR_CYCLE = ["level", "rising", "falling"];
const SPLIT_CONTOUR_CYCLE = ["level", "rising", "falling"];
const CONTOUR_EMPTY = {
  type: "whole",
  value: "level",
  cutoff: null,
  before: "level",
  after: "level",
  peak_word: null,
  peak_text: null,
  carries: false,
  punctuated: false,
  chime_aligned: false,
};

function normalizeContour(line: any) {
  const raw = line?.contour ?? line?.line_contour ?? "level";
  if (!raw || typeof raw !== "object") {
    return { ...CONTOUR_EMPTY, value: raw || "level" };
  }
  const type = raw.type === "split" ? "split" : raw.type === "arch" ? "arch" : "whole";
  const nWords = Array.isArray(line?.words) ? line.words.length : null;
  let peak_word = typeof raw.peak_word === "number" ? raw.peak_word : null;
  if (peak_word != null && nWords != null && (peak_word < 0 || peak_word >= nWords)) {
    peak_word = null;
  }
  const word = peak_word != null ? line?.words?.[peak_word] : null;
  const peak_text = word
    ? String(word.raw || raw.peak_text || "")
    : raw.peak_text || null;
  if (type === "arch" && peak_word == null) {
    return { ...CONTOUR_EMPTY };
  }
  return {
    type,
    value: type === "arch" ? "arch" : raw.value || "level",
    cutoff: typeof raw.cutoff === "number" ? raw.cutoff : null,
    before: raw.before || "level",
    after: raw.after || "level",
    peak_word: type === "arch" ? peak_word : null,
    peak_text: type === "arch" ? peak_text : null,
    carries: Boolean(raw.carries),
    punctuated: Boolean(raw.punctuated),
    chime_aligned: Boolean(raw.chime_aligned),
  };
}

function contourLabel(v: any) {
  if (v === "rising") return "↗ rising";
  if (v === "falling") return "↘ falling";
  if (v === "arch") return "∧ arch";
  return "↔ level";
}

function peakWordLabel(line: any, contour: any) {
  if (contour?.type !== "arch" || contour.peak_word == null) return "";
  const word = line?.words?.[contour.peak_word];
  const raw = word?.raw || contour.peak_text || "";
  return String(raw).replace(/[^\w''-]+/g, "") || raw || "that word";
}

function lastWordIndexOf(line: any) {
  const n = Array.isArray(line?.words) ? line.words.length : 0;
  return n ? n - 1 : null;
}

function lastFlatIndexOf(line: any) {
  let n = 0;
  for (const w of line?.words || []) n += (w.syllables || []).length;
  return n ? n - 1 : null;
}

function hasLastWordEndRhyme(line: any, links: any[]) {
  const lastFlat = lastFlatIndexOf(line);
  if (lastFlat == null) return false;
  return (links || []).some((l: any) => {
    const t = String(l.type || "").toLowerCase();
    if (!END_RHYME_FAMILY.has(t)) return false;
    return (l.spans || []).some(
      (s: any) => s.line_id === line.id && (s.position == null || s.position === lastFlat),
    );
  });
}

function contourIsMarked(c: any) {
  if (!c) return false;
  if (c.punctuated || c.carries) return true;
  if (c.type === "arch") return true;
  if (c.type === "split") {
    return (c.before && c.before !== "level") || (c.after && c.after !== "level");
  }
  return c.value === "rising" || c.value === "falling";
}

function contourChipLabel(line: any, c: any) {
  const extra = [
    c.carries ? "→" : "",
    c.punctuated ? "!" : "",
  ].filter(Boolean).join("");
  let core = "";
  if (c.type === "arch") {
    const name = peakWordLabel(line, c);
    core = name ? `∧ ${name}` : "∧ arch";
  } else if (c.type === "split") {
    const bits = [];
    if (c.before && c.before !== "level") bits.push(contourLabel(c.before));
    if (c.after && c.after !== "level") bits.push(contourLabel(c.after));
    core = bits.length ? bits.join(" / ") : "split";
  } else {
    core = contourLabel(c.value);
  }
  return extra ? `${core} ${extra}` : core;
}

function contourChimeAligned(line: any, c: any, links: any[]) {
  const lastWi = lastWordIndexOf(line);
  if (c.type === "arch" && lastWi != null && c.peak_word === lastWi) return true;
  if (c.type === "whole" && c.value === "rising" && hasLastWordEndRhyme(line, links)) return true;
  return false;
}

function contourStompNote(line: any, c: any, links: any[]) {
  const lastWi = lastWordIndexOf(line);
  const chimed = hasLastWordEndRhyme(line, links);
  // if (c.type === "arch" && lastWi != null && c.peak_word === lastWi) {
  //   return chimed
  //     ? "Peak is the last word — that is the couplet chime. Click an earlier word if the crest is inside the line."
  //     : "Peak is the last word. If that close is just the rhyme, leave level or arch a mid-line word.";
  // }
  // if (c.type === "whole" && c.value === "rising" && chimed) {
  //   return "Rising on a chiming line is usually the couplet echo. Leave level unless the close is louder than the rhyme, or arch a mid-line word.";
  // }
  return "";
}

function lineHasBang(line: any) {
  const t = [line?.text, ...(line?.words || []).map((w: any) => w.raw)]
    .filter(Boolean)
    .join(" ");
  return /!/.test(String(t));
}

// suggested (not exhaustive) figurative-language techniques, offered via a datalist
// so free text is still allowed
const FIGURE_TECHNIQUE_SUGGESTIONS = [
  "metaphor", "simile", "personification", "metonymy", "synecdoche", "hyperbole",
  "litotes", "irony", "oxymoron", "paradox", "apostrophe", "synesthesia", "zeugma",
  "pun", "allusion", "symbol", "conceit",
];

function estimateSyllables(rawWord: string) {
  const word = rawWord;
  const lower = word.toLowerCase();
  const matches = [...lower.matchAll(/[aeiouy]+/g)];
  if (matches.length <= 1) return [word];
  const syllables = [];
  let prevEnd = 0;
  for (let i = 0; i < matches.length; i++) {
    const m = matches[i];
    let end;
    if (i === matches.length - 1) {
      end = word.length;
    } else {
      const nextStart = matches[i + 1].index;
      const consonants = nextStart - (m.index + m[0].length);
      end = m.index + m[0].length + Math.ceil(consonants / 2);
    }
    syllables.push(word.slice(prevEnd, end));
    prevEnd = end;
  }
  const lastClean = syllables[syllables.length - 1].replace(/[^a-zA-Z]/g, "").toLowerCase();
  if (syllables.length > 1 && /^e[sd]?$/.test(lastClean)) {
    const wordClean = word.replace(/[^a-zA-Z]/g, "").toLowerCase();
    const sibilantEs = /(?:s|z|x|ch|sh|ge|ce|dge)es$/.test(wordClean);
    const syllabicEd = /(?:t|d)ed$/.test(wordClean);
    const keepSeparate = (lastClean === "es" && sibilantEs) || (lastClean === "ed" && syllabicEd);
    if (!keepSeparate) {
      const last = syllables.pop();
      syllables[syllables.length - 1] += last;
    }
  }
  return syllables;
}

function tokenizeLine(text: string) {
  const words = text.trim().split(/\s+/).filter(Boolean);
  return words.map((w: any) => {
    const clean = w.replace(/[^a-zA-Z']/g, "");
    const trail = w.slice(clean.length).match(/[^a-zA-Z']*$/)[0];
    const lead = w.match(/^[^a-zA-Z']*/)[0];
    const core = w.slice(lead.length, w.length - trail.length || undefined);
    const sylTexts = core.length ? estimateSyllables(core) : [core];
    return {
      raw: w,
      lead,
      trail,
      syllables: sylTexts.map((s) => ({ text: s, stressed: false, confirmed: false })),
    };
  });
}

function expectedPattern(footSize: any, dominantMeter: any) {
  const patternStr = REVERSE_FOOT_TYPES[footSize]?.[dominantMeter];
  if (patternStr) return patternStr.split("").map((c:any) => c === "1");
  return footSize === 2 ? [false, true] : [false, false, true];
}

function applyMeterGuess(words: any, footSize: number, dominantMeter: any) {
  const pattern = expectedPattern(footSize, dominantMeter);
  let flatIndex = 0;
  words.forEach((w: any) => {
    w.syllables.forEach((s:any) => {
      s.stressed = pattern[flatIndex % footSize];
      s.confirmed = false;
      flatIndex++;
    });
  });
}

// Move a syllable boundary by one character. This changes only the word's
// syllabification; meter/stress is deliberately re-guessed separately so the
// annotator can reshape a word first and then decide whether the whole line
// should be re-guessed.
function shiftSyllableBoundaryInWord(word: any, boundaryIndex: number, delta: number) {
  const syls = word.syllables || [];
  if (boundaryIndex < 0 || boundaryIndex >= syls.length - 1) return false;
  const left = syls[boundaryIndex].text || "";
  const right = syls[boundaryIndex + 1].text || "";
  const boundary = left.length + delta;
  if (boundary <= 0 || boundary >= left.length + right.length) return false;
  const joined = left + right;
  syls[boundaryIndex].text = joined.slice(0, boundary);
  syls[boundaryIndex + 1].text = joined.slice(boundary);
  return true;
}

function mergeSyllablesInWord(word: any, boundaryIndex: number) {
  const syls = word.syllables || [];
  if (boundaryIndex < 0 || boundaryIndex >= syls.length - 1) return false;
  syls[boundaryIndex].text = (syls[boundaryIndex].text || "") + (syls[boundaryIndex + 1].text || "");
  syls[boundaryIndex].stressed = syls[boundaryIndex].stressed || syls[boundaryIndex + 1].stressed;
  syls[boundaryIndex].confirmed = false;
  syls.splice(boundaryIndex + 1, 1);
  return true;
}

// Rebuild a line's words from an exported record. If the record carries the actual
// per-word syllable breakdown, use it verbatim so manual reshaping survives export/import;
// only fall back to fresh tokenization for older exports without it. Legacy contour objects
// are accepted for compatibility, but contour is now restored from the line record.
function wordsFromExportRecord(r: any) {
  if (Array.isArray(r.words) && r.words.length) {
    return r.words.map((rw: any) => {
      const raw = rw.raw ?? "";
      const clean = raw.replace(/[^a-zA-Z']/g, "");
      const trailMatch = raw.slice(clean.length).match(/[^a-zA-Z']*$/);
      const leadMatch = raw.match(/^[^a-zA-Z']*/);
      const trail = trailMatch ? trailMatch[0] : "";
      const lead = leadMatch ? leadMatch[0] : "";
      const sylTexts = Array.isArray(rw.syllables) && rw.syllables.length ? rw.syllables : [raw];
      return {
        raw,
        lead,
        trail,
        syllables: sylTexts.map((t: any) => ({
          text: t && typeof t === "object" ? (t.text ?? "") : t,
          stressed: false,
          confirmed: false,
        })),
        ...(rw.edited ? { syllableEdited: true } : {}),
      };
    });
  }
  return tokenizeLine(r.text);
}

function guessEndPunct(text:string) {
  const m = text.trim().match(/[.,;:!?—-]+$/);
  return m ? m[0] : null;
}

function flatSyllables(line:any) {
  const flat:any = [];
  line.words.forEach((w: any, wi: any) => {
    w.syllables.forEach((s:any, si:any) => flat.push({ word: w, wi, si, syl: s }));
  });
  return flat;
}

// ---- elision: two (or a run of) adjacent syllables collapsing into one metrical beat ----
function elisionGroups(line: any) {
  const flat = flatSyllables(line);
  const elidedAfter = new Set((line.elisions || []).map((e: any) => e.after));
  const groups: any = [];
  if (flat.length) {
    let current: any = [0];
    for (let i = 1; i < flat.length; i++) {
      if (elidedAfter.has(i - 1)) current.push(i);
      else {
        groups.push(current);
        current = [i];
      }
    }
    groups.push(current);
  }
  const map: any = {};
  groups.forEach((g: any) => g.forEach((i: any) => { map[i] = g; }));
  return { flat, groups, map };
}

function metricalUnits(line: any) {
  const { flat, groups } = elisionGroups(line);
  return groups.map((g: any) => {
    const items = g.map((i: any) => flat[i]);
    return {
      items,
      startFlatIndex: g[0],
      endFlatIndex: g[g.length - 1],
      stressed: items.some((it: any) => it.syl.stressed),
      confirmed: items.every((it: any) => it.syl.confirmed),
    };
  });
}

function computeFeet(line: any, footSize: number, dominantMeter: any) {
  const units = metricalUnits(line);
  const feet = [];
  let i = 0;
  let key = 0;
  while (i < units.length) {
    const override = line.footOverrides[key];
    // a real foot-name override (e.g. "anapest") carries its own syllable count;
    // a classification like "irregular"/"catalectic"/"removed" doesn't, so those
    // fall back to the poem's base foot size
    const chunkSize = (override && FOOT_NAME_TO_SIZE[override]) || footSize;
    const chunk = units.slice(i, i + chunkSize);
    const table = FOOT_TYPES[chunk.length] || {};
    const pattern = chunk.map((u: any) => (u.stressed ? "1" : "0")).join("");
    const isPartial = chunk.length < chunkSize;
    const footType = override || (isPartial ? "irregular" : (table[pattern] || "irregular"));
    const removed = footType === "removed";
    const hypermetric = footType === "hypermetric";
    const catalectic = footType === "catalectic";
    const untouchedPartial = isPartial && !override;
    const substitution = !removed && !hypermetric && !catalectic && !untouchedPartial && footType !== dominantMeter;
    const reviewed = chunk.every((u: any) => u.confirmed);
    // a named override (spondee, anapest, ...) is a specific claim about the stress
    // bits — if the marks underneath don't actually match that claim, the label and
    // the visible marks have drifted apart with nothing showing it
    const namedPattern = override ? NAME_TO_PATTERN[override] : null;
    const labelMismatch = !!namedPattern && !isPartial && pattern !== namedPattern;
    feet.push({
      index: key,
      units: chunk,
      footType,
      substitution,
      reviewed,
      removed,
      hypermetric,
      catalectic,
      partial: untouchedPartial,
      labelMismatch,
    });
    i += chunk.length || 1; // guard against a zero-length chunk if units ran out mid-loop
    key++;
  }
  return feet;
}

// Paints a named foot type's canonical stress pattern onto whichever units currently
// occupy that foot position, and marks them confirmed. Called both when a foot's label
// is changed (so a fresh "spondee" click doesn't leave stale marks sitting underneath
// it) and when explicitly re-syncing an already-mismatched foot.
function paintFootPattern(line: any, footSize: number, footIndex: number, footType: string) {
  const pattern = NAME_TO_PATTERN[footType];
  if (!pattern) return; // irregular/catalectic/hypermetric/removed aren't a specific stress claim
  const units = metricalUnits(line);
  let i = 0;
  let key = 0;
  while (i < units.length) {
    const ov = line.footOverrides[key];
    const chunkSize = (ov && FOOT_NAME_TO_SIZE[ov]) || footSize;
    if (key === footIndex) {
      const chunk = units.slice(i, i + chunkSize);
      chunk.forEach((u: any, bitIdx: number) => {
        if (bitIdx >= pattern.length) return;
        const bit = pattern[bitIdx] === "1";
        u.items.forEach((it: any) => { it.syl.stressed = bit; it.syl.confirmed = true; });
      });
      return;
    }
    i += chunkSize;
    key++;
  }
}

function cloneLine(line: any) {
  return JSON.parse(JSON.stringify(line));
}

function cleanWord(w:any) {
  return w.replace(/[^a-zA-Z']/g, "").toLowerCase();
}

function phonemesForWord(rawWord: any) {
  const key = cleanWord(rawWord);
  if (!key) return { phones: [], oov: false };
  const entry = CMU_DICT[key];
  if (entry) return { phones: entry.split(" "), oov: false };
  return { phones: [], oov: true };
}

function computedPhonemesForLine(line:any) {
  let phones:any = [];
  const oov:any = [];
  line.words.forEach((w:any) => {
    const r = phonemesForWord(w.raw);
    if (r.oov) oov.push(cleanWord(w.raw));
    phones = phones.concat(r.phones);
  });
  return { computed_phonemes: phones.join(" "), oov_words: oov };
}

// Parses the single-line comparison shorthand typed into the figurative-language bar:
//   "grief > storm"                -> a plain A > B mapping
//   "grief > storm || calm > sea"  -> an extended/parallel A>A' alongside B>B'
//   "vanity"                       -> just a content note, no explicit mapping
//   "" / whitespace only           -> no comparison given
// This keeps entry down to one field while still exporting a structured comparison.
function parseComparisonShorthand(text: string) {
  const empty = { a: "", b: "", aPrime: "", bPrime: "" };
  if (!text || !text.trim()) return empty;
  const parts = text.split("||").map((p) => p.trim()).filter(Boolean);
  const parseSide = (p: string) => {
    if (!p) return { left: "", right: "" };
    const i = p.indexOf(">");
    if (i === -1) return { left: p.trim(), right: "" };
    return { left: p.slice(0, i).trim(), right: p.slice(i + 1).trim() };
  };
  const first = parseSide(parts[0] || "");
  const second = parseSide(parts[1] || "");
  return { a: first.left, b: first.right, aPrime: second.left, bPrime: second.right };
}

function extractJsonObjects(text: string): { results: any[]; errors: { message: string; preview: string }[] } {
  const results: any[] = [];
  const errors: any[] = [];
  let depth = 0, start = -1, inString = false, escapeNext = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inString) {
      if (escapeNext) escapeNext = false;
      else if (ch === "\\") escapeNext = true;
      else if (ch === '"') inString = false;
      continue;
    }
    if (ch === '"') { inString = true; continue; }
    if (ch === "{") {
      if (depth === 0) start = i;
      depth++;
    } else if (ch === "}") {
      depth--;
      if (depth === 0 && start !== -1) {
        const chunk = text.slice(start, i + 1);
        try { results.push(JSON.parse(chunk)); }
        catch (e: any) { errors.push({ message: e.message, preview: chunk.slice(0, 80) }); }
        start = -1;
      }
    }
  }
  return { results, errors };
}

export default function ScansionDesk({
  onGoCalibrate,
}: {
  onGoCalibrate?: () => void;
} = {}) {
  const [poemIdInput, setPoemIdInput] = useState("");
  const [poemTextInput, setPoemTextInput] = useState("");
  const [dominantMeter, setDominantMeter] = useState("iamb");
  const footSize = FOOT_SIZE_FOR_METER[dominantMeter] || 2;

  const [poemId, setPoemId] = useState<string>("");
  const [lines, setLines] = useState<any>([]);
  const [links, setLinks] = useState<any>([]);
  const [mode, setMode] = useState<any>("stress");
  const [linkSelection, setLinkSelection] = useState<any>([]);
  const [linkType, setLinkType] = useState<string>("end_rhyme");
  const [linkSound, setLinkSound] = useState<string>("");
  const [corpus, setCorpus] = useState<Record<string, any[]>>({});
  const [savedKeys, setSavedKeys] = useState<any>([]);
  const [selectedSaved, setSelectedSaved] = useState<string>("");
  const [loadStatus, setLoadStatus] = useState<string>("");
  const [saveStatus, setSaveStatus] = useState<string>("");
  const [corpusStatus, setCorpusStatus] = useState<string>("");
  const [importText, setImportText] = useState<string>("");
  const [importStatus, setImportStatus] = useState<string>("");
  const [importWarnings, setImportWarnings] = useState<any>([]);
  const [jsonView, setJsonView] = useState<string | null>(null);

  // ---- figurative language: selection + entry form state ----
  // Deliberately just two fields: a technique label, and one free-form comparison
  // field using the same shorthand as everywhere else in this note ("grief > storm",
  // or "grief > storm || calm > sea" for a parallel/extended mapping). Parsed into
  // structured a/b/a'/b' on commit — see parseComparisonShorthand — so the export
  // stays structured even though entry is a single line of typing.
  const [figures, setFigures] = useState<any>([]);
  const [figureSelection, setFigureSelection] = useState<any>([]);
  const [figureTechnique, setFigureTechnique] = useState<string>("");
  const [figureComparison, setFigureComparison] = useState<string>("");

  useEffect(() => {
    let initial: Record<string, any[]> = {};
    let neverInitialised = false;
    try {
      const raw = localStorage.getItem(STORAGE_PREFIX + "corpus:master");
      neverInitialised = raw === null;
      initial = raw ? JSON.parse(raw) : {};
      setCorpus(initial);
    } catch (e) {
      setCorpus({});
    }
    refreshSavedKeys();
    // First visit in this browser: start from the shared hand-marked corpus.
    // Once the bag key exists (even emptied on purpose) it is never re-seeded.
    if (neverInitialised) void loadSharedCorpus(initial, true);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  /**
   * Add the shared corpus poems the bag does not already have. Poems you have
   * marked in this browser always win; nothing local is overwritten.
   */
  async function loadSharedCorpus(current: Record<string, any[]>, auto = false) {
    try {
      setCorpusStatus("Loading shared corpus…");
      const res = await fetch(SHARED_CORPUS_URL, { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const { results } = extractJsonObjects(await res.text());
      const poemOfLine: Record<string, string> = {};
      results.forEach((r: any) => {
        if (r?.record_type === "line" && r.id) poemOfLine[r.id] = r.poem_id;
      });
      const shared: Record<string, any[]> = {};
      results.forEach((r: any) => {
        const pid =
          r?.record_type === "line" ? r.poem_id : poemOfLine[r?.spans?.[0]?.line_id];
        if (!pid) return;
        (shared[pid] = shared[pid] || []).push(r);
      });
      const added = Object.keys(shared).filter((pid) => !(pid in current));
      const next = { ...shared, ...current };
      setCorpus(next);
      localStorage.setItem(STORAGE_PREFIX + "corpus:master", JSON.stringify(next));
      setCorpusStatus(
        added.length
          ? `${auto ? "Started from" : "Loaded"} the shared corpus: ${added.length} poem(s) added; your own marks were kept.`
          : "Shared corpus already in your bag."
      );
    } catch (e) {
      setCorpusStatus(
        "Could not load the shared corpus (public/sound_corpus.jsonl). Use the file picker instead."
      );
    }
  }

  /** Open one bag poem on the desk (same path as importing its JSONL). */
  function openBagPoem(pid: string) {
    const recs = corpus[pid];
    if (!Array.isArray(recs) || !recs.length) return;
    importJsonl(recs.map((r: any) => JSON.stringify(r)).join("\n"));
  }

  function refreshSavedKeys() {
    const keys:any = Object.keys(localStorage).filter((k) => k.startsWith(STORAGE_PREFIX + "poem:"));
    setSavedKeys(keys.map((k:any) => k.replace(STORAGE_PREFIX, "")));
  }

  function updateLine(lineId:any, mutator:any) {
    setLines((prev:any) =>
      prev.map((l:any) => {
        if (l.id !== lineId) return l;
        const next = cloneLine(l);
        mutator(next);
        return next;
      })
    );
  }

  function loadPoem() {
    const id = poemIdInput.trim() || "untitled_" + Date.now();
    const rawLines = poemTextInput.split("\n");
    let pos = 0;
    let prevId:any = null;
    const created:any = [];
    rawLines.forEach((lineText) => {
      if (!lineText.trim()) return;
      pos += 1;
      const lid = id + "_l" + String(pos).padStart(3, "0");
      const words = tokenizeLine(lineText);
      applyMeterGuess(words, footSize, dominantMeter);
      const endPunct = guessEndPunct(lineText);
      created.push({
        id: lid,
        poemId: id,
        positionInStanza: pos,
        prevLineId: prevId,
        nextLineId: null,
        text: lineText.trim(),
        words,
        caesura: [],
        elisions: [],
        syntheticFeet: [],
        enjambment: !endPunct,
        phenomena: [],
        footOverrides: {},
        contour: "level",
        importMismatch: null,
      });
      if (prevId) {
        const p = created.find((l:any) => l.id === prevId);
        p.nextLineId = lid;
      }
      prevId = lid;
    });
    setPoemId(id);
    setLines(created);
    setLinks([]);
    setFigures([]);
    setLoadStatus(created.length + " lines loaded, pre-marked to " + METER_FULL_NAME[dominantMeter] + ".");
  }

  function viewCurrentJson(){
    const all = normalizeCorpusExport(Object.values(corpus).flat());
    if (!all.length) {
      setJsonView(null);
      setCorpusStatus("Bag is empty. Add a poem, then View JSON.");
      return;
    }
    setCorpusStatus("");
    setJsonView(all.map((row) => JSON.stringify(row)).join("\n"));
  }

  function reGuessLine(lineId:any) {
    updateLine(lineId, (line:any) => {
      applyMeterGuess(line.words, footSize, dominantMeter);
      line.footOverrides = {};
      line.elisions = [];
      line.importMismatch = null;
    });
  }

  function shiftBoundary(lineId:any, wi:any, boundaryIndex:any, delta:any) {
    updateLine(lineId, (line:any) => {
      const word = line.words[wi];
      if (!word || !shiftSyllableBoundaryInWord(word, boundaryIndex, delta)) return;
      word.syllableEdited = true;
      line.footOverrides = {};
      line.elisions = [];
    });
  }

  function mergeBoundary(lineId:any, wi:any, boundaryIndex:any) {
    updateLine(lineId, (line:any) => {
      const word = line.words[wi];
      if (!word || !mergeSyllablesInWord(word, boundaryIndex)) return;
      word.syllableEdited = true;
      line.footOverrides = {};
      line.elisions = [];
    });
  }

  function editWordSyllables(lineId:any, wi:any) {
    const targetLine = lines.find((l:any) => l.id === lineId);
    const word = targetLine?.words?.[wi];
    if (!word) return;
    const current = word.syllables.map((s:any) => s.text).join("-");
    const edited = window.prompt("Edit syllable breaks (use - between syllables):", current);
    if (edited == null) return;
    const newTexts = edited.split("-").map((t:string) => t.trim()).filter(Boolean);
    if (!newTexts.length) return;
    updateLine(lineId, (line:any) => {
      const w = line.words[wi];
      w.syllables = newTexts.map((t:string) => ({ text:t, stressed:false, confirmed:false }));
      w.syllableEdited = true;
      line.footOverrides = {};
      line.elisions = [];
    });
  }

  function cycleLineContour(lineId:any) {
    updateLine(lineId, (line:any) => {
      const c = normalizeContour(line);
      const kept = { carries: Boolean(c.carries), punctuated: Boolean(c.punctuated) };
      if (c.type === "arch") {
        line.contour = { ...CONTOUR_EMPTY, ...kept };
        return;
      }
      const i = LINE_CONTOUR_CYCLE.indexOf(c.value);
      line.contour = {
        ...CONTOUR_EMPTY,
        ...kept,
        type: "whole",
        value: LINE_CONTOUR_CYCLE[(i + 1) % LINE_CONTOUR_CYCLE.length],
      };
    });
  }

  function setArchPeak(lineId:any, wordIndex:any) {
    updateLine(lineId, (line:any) => {
      const word = line.words[wordIndex];
      if (!word) return;
      const c = normalizeContour(line);
      const kept = { carries: Boolean(c.carries), punctuated: Boolean(c.punctuated) };
      if (c.type === "arch" && c.peak_word === wordIndex) {
        line.contour = { ...CONTOUR_EMPTY, ...kept };
        return;
      }
      line.contour = {
        ...CONTOUR_EMPTY,
        ...kept,
        type: "arch",
        value: "arch",
        peak_word: wordIndex,
        peak_text: word.raw || "",
      };
    });
  }

  function toggleContourFlag(lineId:any, key:"carries"|"punctuated") {
    updateLine(lineId, (line:any) => {
      const c = normalizeContour(line);
      line.contour = { ...c, [key]: !c[key] };
    });
  }

  function toggleContourCutoff(lineId:any, gapAfterIndex:any) {
    updateLine(lineId, (line:any) => {
      const caesura = (line.caesura || []).find((c:any) => c.after === gapAfterIndex);
      if (!caesura) return;
      const c = normalizeContour(line);
      const kept = { carries: Boolean(c.carries), punctuated: Boolean(c.punctuated) };
      if (c.type === "split" && c.cutoff === gapAfterIndex) {
        line.contour = { ...CONTOUR_EMPTY, ...kept, value: c.value === "arch" ? "level" : c.value || "level" };
      } else {
        line.contour = {
          ...CONTOUR_EMPTY,
          ...kept,
          type: "split",
          value: "level",
          cutoff: gapAfterIndex,
          before: c.type === "split" ? c.before : "level",
          after: c.type === "split" ? c.after : "level",
        };
      }
    });
  }

  function cycleSplitContour(lineId:any, side:"before"|"after") {
    updateLine(lineId, (line:any) => {
      const c = normalizeContour(line);
      if (c.type !== "split" || c.cutoff == null) return;
      const cur = c[side] || "level";
      const i = SPLIT_CONTOUR_CYCLE.indexOf(cur);
      line.contour = { ...c, [side]: SPLIT_CONTOUR_CYCLE[(i + 1) % SPLIT_CONTOUR_CYCLE.length] };
    });
  }

  function toggleFigureSelection(lineId:any, flatIndex:any) {
    setFigureSelection((prev:any) => {
      const exists = prev.some((s:any) => s.lineId === lineId && s.flatIndex === flatIndex);
      return exists
        ? prev.filter((s:any) => !(s.lineId === lineId && s.flatIndex === flatIndex))
        : [...prev, { lineId, flatIndex }];
    });
  }

  function handleSylClick(lineId:any, flatIndex:any) {
    if (mode === "stress") {
      updateLine(lineId, (line:any) => {
        const { flat, map } = elisionGroups(line);
        const group = map[flatIndex] || [flatIndex];
        const newVal = !flat[flatIndex].syl.stressed;
        group.forEach((i: any) => {
          flat[i].syl.stressed = newVal;
          flat[i].syl.confirmed = true;
        });
      });
    } else if (mode === "contour") {
      const targetLine = lines.find((l: any) => l.id === lineId);
      if (!targetLine) return;
      const target = flatSyllables(targetLine)[flatIndex];
      if (!target) return;
      setArchPeak(lineId, target.wi);
    } else if (mode === "link") {
      // one unified selection mechanism for rhyme, echo, consonance, and assonance —
      // click any number of syllables, in one line or scattered across several, then
      // commit them together below as a single N-point sound link
      setLinkSelection((prev: any) => {
        const exists = prev.find((s:any) => s.lineId === lineId && s.flatIndex === flatIndex);
        if (exists) return prev.filter((s:any) => !(s.lineId === lineId && s.flatIndex === flatIndex));
        return [...prev, { lineId, flatIndex }];
      });
    } else if (mode === "figure") {
      toggleFigureSelection(lineId, flatIndex);
    } else if (mode === "reshape" || mode === "split") {
      const targetLine = lines.find((l: any) => l.id === lineId);
      if (!targetLine) return;
      const flatT = flatSyllables(targetLine);
      const target = flatT[flatIndex];
      if (!target) return;
      editWordSyllables(lineId, target.wi);
    }
  }

  function toggleCaesura(lineId:any, gapAfterIndex:any) {
    if (mode !== "caesura") return;
    updateLine(lineId, (line:any) => {
      const existing = line.caesura.find((c:any) => c.after === gapAfterIndex);
      const order = [null, "weak", "medial", "strong"];
      const i = order.indexOf(existing ? existing.strength : null);
      const next = order[(i + 1) % order.length];
      line.caesura = line.caesura.filter((c:any) => c.after !== gapAfterIndex);
      if (next) line.caesura.push({ after: gapAfterIndex, strength: next });
    });
  }

  function toggleElision(lineId:any, gapAfterIndex:any) {
    if (mode !== "elide") return;
    updateLine(lineId, (line:any) => {
      const existing = (line.elisions || []).some((e:any) => e.after === gapAfterIndex);
      if (existing) {
        line.elisions = line.elisions.filter((e:any) => e.after !== gapAfterIndex);
      } else {
        line.elisions = [...(line.elisions || []), { after: gapAfterIndex }];
      }
      line.footOverrides = {};
    });
  }

  function handleGapClick(lineId:any, gapAfterIndex:any) {
    if (mode === "caesura") return toggleCaesura(lineId, gapAfterIndex);
    if (mode === "elide") return toggleElision(lineId, gapAfterIndex);
    if (mode === "contour") return toggleContourCutoff(lineId, gapAfterIndex);
  }

  function toggleEnjambment(lineId:any, val:any) {
    updateLine(lineId, (line:any) => {
      line.enjambment = val;
    });
  }

  // bulk-confirm (or un-confirm) every syllable in the line at once. This is the shortcut
  // for lines where the auto-guess was already right and there was simply nothing to click —
  // without it, correctly-guessed syllables never pick up "confirmed" and so never bold.
  function markLineReviewed(lineId:any, val:any) {
    updateLine(lineId, (line:any) => {
      line.words.forEach((w:any) => w.syllables.forEach((s:any) => { s.confirmed = val; }));
    });
  }

  // dir: +1 forward, -1 back — long cycle is costly if you can only go one way
  function setFootType(lineId:any, footIndex:any, next: string) {
    if (next === "removed") return;
    updateLine(lineId, (line:any) => {
      line.footOverrides[footIndex] = next;
      paintFootPattern(line, footSize, footIndex, next);
    });
  }

  function overrideFoot(lineId:any, footIndex:any, currentFootType:any, dir: 1 | -1 = 1) {
    if (currentFootType === "removed") return; // use the dedicated remove/restore toggle instead
    const cur = FOOT_CYCLE_ORDER.indexOf(currentFootType);
    const start = cur < 0 ? 0 : cur;
    const next = FOOT_CYCLE_ORDER[(start + dir + FOOT_CYCLE_ORDER.length) % FOOT_CYCLE_ORDER.length];
    setFootType(lineId, footIndex, next);
  }

  // one-click fixes for a foot whose label and marks have drifted apart (mainly from
  // data set before paintFootPattern existed, or from later editing an individual
  // syllable's stress by hand after the label was already set)
  function repaintFootToLabel(lineId:any, footIndex:any, currentFootType:any) {
    updateLine(lineId, (line:any) => {
      paintFootPattern(line, footSize, footIndex, currentFootType);
    });
  }
  function clearFootOverride(lineId:any, footIndex:any) {
    updateLine(lineId, (line:any) => {
      delete line.footOverrides[footIndex];
    });
  }

  // dedicated, single-click remove/restore — separate from the naming cycle above so
  // it doesn't get buried at the end of a long list of foot names
  function toggleFootRemoved(lineId:any, footIndex:any, currentFootType:any) {
    updateLine(lineId, (line:any) => {
      if (currentFootType === "removed") {
        delete line.footOverrides[footIndex];
      } else {
        line.footOverrides[footIndex] = "removed";
      }
    });
  }

  function addSyntheticFoot(lineId:any) {
    updateLine(lineId, (line:any) => {
      const id = "synth_" + Date.now() + "_" + Math.floor(Math.random() * 1000);
      line.syntheticFeet = [...(line.syntheticFeet || []), { id, footType: dominantMeter }];
    });
  }

  function cycleSyntheticFoot(lineId:any, id:any, dir: 1 | -1 = 1) {
    updateLine(lineId, (line:any) => {
      line.syntheticFeet = (line.syntheticFeet || []).map((sf:any) => {
        if (sf.id !== id) return sf;
        const cur = NAMED_FOOT_ORDER.indexOf(sf.footType);
        const start = cur < 0 ? 0 : cur;
        return {
          ...sf,
          footType: NAMED_FOOT_ORDER[(start + dir + NAMED_FOOT_ORDER.length) % NAMED_FOOT_ORDER.length],
        };
      });
    });
  }

  function removeSyntheticFoot(lineId:any, id:any) {
    updateLine(lineId, (line:any) => {
      line.syntheticFeet = (line.syntheticFeet || []).filter((sf:any) => sf.id !== id);
    });
  }

  function clearImportMismatch(lineId:any) {
    updateLine(lineId, (line:any) => {
      line.importMismatch = null;
    });
  }

  function removePhenomenon(lineId:any, idx:any) {
    updateLine(lineId, (line:any) => {
      line.phenomena.splice(idx, 1);
    });
  }

  function nextLinkId(existing: any[] = links) {
    const used = new Set((existing || []).map((l: any) => String(l.id || "")));
    let n = existing.length + 1;
    for (const l of existing || []) {
      const m = String(l.id || "").match(/link_(\d+)$/);
      if (m) n = Math.max(n, parseInt(m[1], 10) + 1);
    }
    let id = "link_" + String(n).padStart(3, "0");
    while (used.has(id)) {
      n += 1;
      id = "link_" + String(n).padStart(3, "0");
    }
    return id;
  }

  function commitLink() {
    if (linkSelection.length < 2) return;
    const lineIndexOf = (id:any) => lines.findIndex((l:any) => l.id === id);
    const indices = linkSelection.map((s:any) => lineIndexOf(s.lineId));
    const distance = Math.max(...indices) - Math.min(...indices);
    setLinks((prev:any) => [
      ...prev,
      {
        id: nextLinkId(prev),
        type: linkType,
        spans: linkSelection.map((s:any) => ({ line_id: s.lineId, position: s.flatIndex, sound: linkSound })),
        distance_lines: distance,
      },
    ]);
    setLinkSelection([]);
    setLinkSound("");
  }

  function removeLink(idx:any) {
    setLinks((prev:any) => prev.filter((_:any, i:any) => i !== idx));
  }

  function isSoundLink(l: any) {
    return l && l.type && !String(l.type).toLowerCase().includes("enjamb");
  }

  function linksTouchingLine(lineId: string) {
    return links
      .map((l: any, idx: number) => ({ l, idx }))
      .filter(({ l }: any) => isSoundLink(l) && (l.spans || []).some((s: any) => s.line_id === lineId));
  }

  function syllableAlreadyLinked(lineId: string, flatIndex: number) {
    return links.some(
      (l: any) =>
        isSoundLink(l) &&
        (l.spans || []).some((s: any) => s.line_id === lineId && s.position === flatIndex),
    );
  }

  function alreadyEndRhymes(aId: string, bId: string) {
    return links.some((l: any) => {
      if (!isSoundLink(l)) return false;
      const t = String(l.type || "").toLowerCase();
      if (!END_RHYME_FAMILY.has(t)) return false;
      const ids = new Set((l.spans || []).map((s: any) => s.line_id));
      return ids.has(aId) && ids.has(bId);
    });
  }

  /** One couplet mark: last syllable of this line ↔ last syllable of the next. */
  function endRhymeWithNext(line: any) {
    const next = lines.find((l: any) => l.id === line.nextLineId);
    if (!next) return;
    const aFlat = flatSyllables(line);
    const bFlat = flatSyllables(next);
    if (!aFlat.length || !bFlat.length) return;
    if (alreadyEndRhymes(line.id, next.id)) return;
    const kind = END_RHYME_FAMILY.has(linkType) ? linkType : "end_rhyme";
    setLinks((prev: any) => [
      ...prev,
      {
        id: nextLinkId(prev),
        type: kind,
        spans: [
          { line_id: line.id, position: aFlat.length - 1, sound: linkSound },
          { line_id: next.id, position: bFlat.length - 1, sound: linkSound },
        ],
        distance_lines: 1,
      },
    ]);
    setLinkSound("");
  }

  function hasFeminineEnding(line: any) {
    return (line.phenomena || []).some(
      (p: any) => String(p?.type || "").toLowerCase() === "feminine_ending",
    );
  }

  /** Extra unstressed syllable after the last ictus — a line fact, not a pair. */
  function markFeminineEnding(line: any) {
    if (hasFeminineEnding(line)) return;
    const aFlat = flatSyllables(line);
    if (!aFlat.length) return;
    updateLine(line.id, (ln: any) => {
      ln.phenomena = [
        ...(ln.phenomena || []),
        {
          type: "feminine_ending",
          positions: [aFlat.length - 1],
          detail: { note: "extra unstressed after last ictus" },
        },
      ];
    });
  }

  // commits the currently selected span(s) as one figurative-language entry. Only the
  // technique label is required — the comparison text and the span are both optional
  // (a figure can be logged before its exact text or mapping is pinned down), and when
  // present the span can cover any number of words across one or several lines, exactly
  // like a sound link's selection.
  function commitFigure() {
    if (!figureTechnique.trim()) return;
    const { a, b, aPrime, bPrime } = parseComparisonShorthand(figureComparison);
    const lineIndexOf = (id:any) => lines.findIndex((l:any) => l.id === id);
    const indices = figureSelection.map((s:any) => lineIndexOf(s.lineId));
    const distance = indices.length ? Math.max(...indices) - Math.min(...indices) : 0;
    setFigures((prev:any) => [
      ...prev,
      {
        id: "figure_" + String(prev.length + 1).padStart(3, "0"),
        technique: figureTechnique.trim(),
        a, b, aPrime, bPrime,
        spans: figureSelection.map((s:any) => ({ line_id: s.lineId, position: s.flatIndex })),
        distance_lines: distance,
      },
    ]);
    setFigureSelection([]);
    setFigureTechnique("");
    setFigureComparison("");
  }

  function removeFigure(idx:any) {
    setFigures((prev:any) => prev.filter((_:any, i:any) => i !== idx));
  }

  /** Desk link/figure spans are 0-based; JSONL (like feet / enjambment) is 1-based. */
  function spansToExport(spans: any[]) {
    return (spans || []).map((s: any) => {
      const pos = Number(s?.position);
      return {
        ...s,
        position: Number.isFinite(pos) ? pos + 1 : s?.position,
      };
    });
  }

  /** Import: 1-based JSONL → 0-based desk. Old bags with position 0 stay as-is. */
  function spansToDesk(spans: any[]) {
    const list = spans || [];
    const alreadyZero = list.some((s: any) => Number(s?.position) === 0);
    return list.map((s: any) => {
      const pos = Number(s?.position);
      if (!Number.isFinite(pos)) return s;
      return { ...s, position: alreadyZero ? pos : Math.max(0, pos - 1) };
    });
  }

  function uniqueExportLinkId(rawId: any, poemHint: string, used: Set<string>) {
    let id = String(rawId || "");
    const m = id.match(/^link_(\d+)$/);
    if (m) id = `link_${poemHint || "poem"}_${m[1]}`;
    if (!id) id = `link_${poemHint || "poem"}_x`;
    let final = id;
    let n = 2;
    while (used.has(final)) {
      final = `${id}__${n++}`;
    }
    used.add(final);
    return final;
  }

  /** Heal bag rows already stored in export shape (may still be 0-based / bare ids). */
  function normalizeCorpusExport(records: any[]) {
    const syl = new Map<string, number>();
    const poemOf = new Map<string, string>();
    for (const r of records || []) {
      if (r?.record_type !== "line") continue;
      const n = (r.words || []).reduce(
        (a: number, w: any) => a + (Array.isArray(w?.syllables) && w.syllables.length ? w.syllables.length : 1),
        0,
      );
      syl.set(r.id, n);
      poemOf.set(r.id, r.poem_id || "poem");
    }
    const isEnj = (r: any) => String(r?.type || "").toLowerCase().includes("enjamb");
    let fileZeroBased = false;
    for (const r of records || []) {
      if (r?.record_type === "figurative_language" || (r?.record_type === "link" && !isEnj(r))) {
        if ((r.spans || []).some((s: any) => s?.position === 0)) {
          fileZeroBased = true;
          break;
        }
      }
    }
    const used = new Set<string>();
    return (records || []).map((r: any) => {
      if (r?.record_type !== "link" && r?.record_type !== "figurative_language") return r;
      const spansIn = r.spans || [];
      const lift =
        fileZeroBased &&
        (r.record_type === "figurative_language" || !isEnj(r));
      const poemHint = poemOf.get(spansIn[0]?.line_id) || "poem";
      const spans = spansIn.map((s: any) => {
        let pos = Number(s?.position);
        if (!Number.isFinite(pos)) return s;
        if (lift) pos += 1;
        const n = syl.get(s.line_id);
        if (n && pos > n) pos = n;
        if (pos < 1) pos = 1;
        return { ...s, position: pos };
      });
      const id =
        r.record_type === "link"
          ? uniqueExportLinkId(r.id, poemHint, used)
          : (() => {
              const fid = String(r.id || `figure_${poemHint}`);
              used.add(fid);
              return fid;
            })();
      return { ...r, id, spans };
    });
  }

  function buildExportObjects() {
    const out:any = [];
    const usedLinkIds = new Set<string>();
    lines.forEach((line:any) => {
      const realFeet = computeFeet(line, footSize, dominantMeter);
      const syntheticFeet = (line.syntheticFeet || []).map((sf:any) => ({
        footType: sf.footType,
        substitution: sf.footType !== dominantMeter,
        removed: false,
        hypermetric: false,
        catalectic: false,
        synthetic: true,
      }));
      const allFeet = [...realFeet, ...syntheticFeet];
      const feet = allFeet.map((f:any, i:number) => ({
        position: i + 1,
        foot_type: f.footType,
        substitution: f.substitution,
        ...(f.removed ? { removed: true } : {}),
        ...(f.hypermetric ? { hypermetric: true } : {}),
        ...(f.catalectic ? { catalectic: true } : {}),
        ...(f.synthetic ? { synthetic: true } : {}),
      }));
      const footCount = allFeet.filter((f:any) => !f.removed && !f.hypermetric).length;

      const { groups: metricalGroups } = elisionGroups(line);
      const elisionPhenomena = metricalGroups
        .filter((g:any) => g.length > 1)
        .map((g:any) => ({ type: "elision", positions: g.map((x:any) => x + 1), detail: {} }));

      const phenomena = line.phenomena.map((p:any) => ({
        type: p.type,
        positions: p.positions.map((x:any) => x + 1),
        detail: p.detail,
      }));
      const syllableCount = flatSyllables(line).length;
      const { computed_phonemes, oov_words } = computedPhonemesForLine(line);
      out.push({
        record_type: "line",
        id: line.id,
        poem_id: line.poemId,
        position_in_stanza: line.positionInStanza,
        prev_line_id: line.prevLineId,
        next_line_id: line.nextLineId,
        text: line.text,
        // the actual current syllable breakdown per word — without this, manual
        // reshaping never survives export/import. Contour is line-level metadata,
        // so syllables remain plain strings here.
        words: line.words.map((w: any) => ({
          raw: w.raw,
          syllables: w.syllables.map((s: any) => s.text),
          ...(w.syllableEdited ? { edited: true } : {}),
        })),
        contour: (() => {
          const c = normalizeContour(line);
          return { ...c, chime_aligned: contourChimeAligned(line, c, links) };
        })(),
        meter: METER_FULL_NAME[dominantMeter],
        meter_length: METER_LENGTH_MAP[footCount] || "irregular",
        feet,
        phenomena: [
          ...phenomena,
          ...elisionPhenomena,
          ...line.caesura.map((c:any) => ({ type: "caesura", positions: [c.after + 1], detail: { strength: c.strength } })),
        ],
        source: "original",
        computed_phonemes,
        oov_words,
      });
      if (line.enjambment && line.nextLineId) {
        const enjId = "link_enj_" + line.id;
        usedLinkIds.add(enjId);
        out.push({
          record_type: "link",
          id: enjId,
          type: "enjambment",
          spans: [
            { line_id: line.id, position: syllableCount, sound: null },
            { line_id: line.nextLineId, position: 1, sound: null },
          ],
          distance_lines: 1,
        });
      }
    });
    links.forEach((l: any) => {
      const poemHint =
        lines.find((ln: any) => ln.id === l?.spans?.[0]?.line_id)?.poemId || poemId || "poem";
      out.push({
        record_type: "link",
        ...l,
        id: uniqueExportLinkId(l.id, poemHint, usedLinkIds),
        spans: spansToExport(l.spans),
      });
    });
    // figurative-language entries: technique label plus an optional comparison —
    // a simple A > B mapping, or a parallel/extended A > A' || B > B' structure —
    // and the span(s) of text the figure covers.
    figures.forEach((f:any) => out.push({
      record_type: "figurative_language",
      id: f.id,
      technique: f.technique,
      comparison: {
        a: f.a || null,
        b: f.b || null,
        a_prime: f.aPrime || null,
        b_prime: f.bPrime || null,
      },
      spans: spansToExport(f.spans),
      distance_lines: f.distance_lines,
    }));
    return out;
  }

  function downloadJsonl(objects:any, filename:any) {
    // =========================================================================
    // TRAINING PIPELINE — Step 0 output (Create Dataset)
    // Next:
    //   1. python annotate_prosody.py <this>.jsonl <this>.annotated.jsonl
    //   2. python -m training.pipeline build <this>.annotated.jsonl --out training/out/
    //   3. Train → Calibrate Sound → upload JSONL → active_round Sound weights
    // Do NOT run Ollama over this file to invent motifs/tags — gold labels only.
    // Ollama belongs in the research HUD (Not-followed suggestions), not here.
    // Full map: training/pipeline.py module docstring.
    // =========================================================================
    const text = objects.map((r:any) => JSON.stringify(r)).join("\n");
    const blob = new Blob([text], { type: "application/jsonl" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }

  function exportLoaded() {
    downloadJsonl(buildExportObjects(), (poemId || "export") + ".jsonl");
  }

  function saveToBrowser() {
    if (!poemId) return;
    try {
      const payload = JSON.stringify({ poemId, dominantMeter, lines, links, figures });
      localStorage.setItem(STORAGE_PREFIX + "poem:" + poemId, payload);
      setSaveStatus("Saved.");
      refreshSavedKeys();
    } catch (e) {
      setSaveStatus("Save error.");
    }
  }

  function loadSaved() {
    if (!selectedSaved) return;
    try {
      const raw = localStorage.getItem(STORAGE_PREFIX + selectedSaved);
      if (!raw) {
        setSaveStatus("Not found.");
        return;
      }
      const data = JSON.parse(raw);
      setPoemId(data.poemId);
      setDominantMeter(data.dominantMeter);
      setLines(data.lines);
      setLinks(data.links);
      setFigures(data.figures || []);
      setPoemIdInput(data.poemId);
      setSaveStatus("Loaded " + data.poemId + ".");
    } catch (e) {
      setSaveStatus("Load error.");
    }
  }

  // ---- import an existing jsonl (recovery / resume / merge external work) ----
  function importJsonl(text: any) {
    const { results: parsed, errors: parseErrors } = extractJsonObjects(text);
    const parseWarnings: any = parseErrors.map(
      (e) => `${e.message} — "${e.preview}${e.preview.length >= 80 ? "…" : ""}"`
    );

    const lineRecords = parsed.filter((r: any) => r.record_type === "line");
    const linkRecords = parsed.filter((r: any) => r.record_type === "link");
    const figureRecords = parsed.filter((r: any) => r.record_type === "figurative_language");
    if (!lineRecords.length) {
      setImportStatus(parsed.length ? "Parsed some rows, but none were record_type 'line'." : "No line records found in that file.");
      setImportWarnings(parseWarnings);
      return;
    }

    const meterCounts:any = {};
    lineRecords.forEach((r:any) => {
      meterCounts[r.meter] = (meterCounts[r.meter] || 0) + 1;
    });
    const majorityMeterFull = Object.entries(meterCounts).sort((a:any, b:any) => b[1] - a[1])[0]?.[0];
    const inferredMeter = METER_CODE_FROM_FULL[majorityMeterFull] || dominantMeter;
    const inferredFootSize = FOOT_SIZE_FOR_METER[inferredMeter] || 2;

    const enjambedFromLinks = new Set(
      linkRecords.filter((l:any) => l.type === "enjambment").map((l:any) => l.spans[0].line_id)
    );
    const warnings:any = [...parseWarnings];

    const newLines = lineRecords.map((r:any) => {
      // prefer the saved syllable breakdown so reshaping/elision edits survive
      // a round trip; only fall back to re-tokenizing raw text for older exports that
      // predate this field
      const words = wordsFromExportRecord(r);
      applyMeterGuess(words, inferredFootSize, inferredMeter);

      const elisions: any[] = [];
      (r.phenomena || []).filter((p: any) => p.type === "elision").forEach((p: any) => {
        const positions = p.positions || [];
        for (let i = 0; i < positions.length - 1; i++) {
          elisions.push({ after: positions[i] - 1 });
        }
      });

      const units = metricalUnits({ words, elisions });
      const realFootRecords = (r.feet || []).filter((f: any) => !f.synthetic);
      const syntheticFootRecords = (r.feet || []).filter((f: any) => f.synthetic);

      // best-effort, NOT all-or-nothing: apply as many real feet as line up, stop the
      // moment one doesn't, and only guess-fill what's left rather than nuking the
      // whole line's already-good stress data over one bad foot.
      let unitIdx = 0;
      let stoppedAt: string | null = null;
      for (const foot of realFootRecords) {
        const pattern = NAME_TO_PATTERN[foot.foot_type];
        if (!pattern) {
          stoppedAt = `foot ${foot.position} ("${foot.foot_type}") has no fixed stress pattern to restore`;
          break;
        }
        if (unitIdx + pattern.length > units.length) {
          stoppedAt = `ran out of syllables at foot ${foot.position}`;
          break;
        }
        for (const bit of pattern) {
          units[unitIdx].items.forEach((it: any) => { it.syl.stressed = bit === "1"; it.syl.confirmed = true; });
          unitIdx++;
        }
      }
      const fullyOverlaid = !stoppedAt && unitIdx === units.length && realFootRecords.length > 0;
      let mismatchNote: string | null = null;
      if (!fullyOverlaid) {
        const patternBits = expectedPattern(inferredFootSize, inferredMeter);
        for (let i = unitIdx; i < units.length; i++) {
          units[i].items.forEach((it: any) => { it.syl.stressed = patternBits[i % inferredFootSize]; it.syl.confirmed = false; });
        }
        mismatchNote = stoppedAt
          ? `stress only partly restored — ${stoppedAt}; rest reset to meter guess`
          : `stored feet didn't fully line up with re-split syllables; tail reset to meter guess`;
        warnings.push(`${r.id}: ${mismatchNote}`);
      }

      // classification metadata (removed / catalectic / hypermetric / synthetic) is
      // recoverable directly from position + foot_type regardless of whether the
      // stress overlay above succeeded, so restore it unconditionally
      // Every foot_type from the export is restored as an override, not just the four
      // classification states. A plain "iamb"/"trochee"/etc label is harmless to store
      // this way (any mismatch against the marks would just show up as a visible
      // labelMismatch, fixable with one click), but a substitution like "anapest"/
      // "dactyl" MUST be restored, since its size (3 syllables, not the poem's base 2)
      // has to survive the round trip or every foot after it in the line misaligns.
      const footOverrides: any = {};
      realFootRecords.forEach((f: any, idx: number) => {
        if (f.foot_type) {
          footOverrides[idx] = f.foot_type;
        }
      });
      const syntheticFeet = syntheticFootRecords.map((f: any, i: number) => ({
        id: "synth_import_" + r.id + "_" + i,
        footType: f.foot_type,
      }));

      const caesura = (r.phenomena || [])
        .filter((p:any) => p.type === "caesura")
        .map((p:any) => ({ after: (p.positions?.[0] ?? 1) - 1, strength: p.detail?.strength || "medial" }));
      const otherPhenomena = (r.phenomena || [])
        .filter((p:any) => p.type !== "caesura" && p.type !== "elision")
        .map((p:any) => ({ type: p.type, positions: (p.positions || []).map((x:any) => x - 1), detail: p.detail || {} }));

      return {
        id: r.id,
        poemId: r.poem_id,
        positionInStanza: r.position_in_stanza,
        prevLineId: r.prev_line_id,
        nextLineId: r.next_line_id,
        text: r.text,
        words,
        caesura,
        elisions,
        syntheticFeet,
        enjambment: enjambedFromLinks.has(r.id),
        phenomena: otherPhenomena,
        footOverrides,
        contour: normalizeContour({ ...r, words }),
        importMismatch: mismatchNote,
      };
    });

    const nonEnjLinks = linkRecords
      .filter((l: any) => l.type !== "enjambment")
      .map((l: any) => ({ ...l, spans: spansToDesk(l.spans || []) }));
    const importedFigures = figureRecords.map((f:any) => ({
      id: f.id,
      technique: f.technique || "",
      a: f.comparison?.a || "",
      b: f.comparison?.b || "",
      aPrime: f.comparison?.a_prime || "",
      bPrime: f.comparison?.b_prime || "",
      spans: spansToDesk(f.spans || []),
      distance_lines: f.distance_lines || 0,
    }));

    setLines(newLines);
    setLinks(nonEnjLinks);
    setFigures(importedFigures);
    setDominantMeter(inferredMeter);
    const firstPoemId = lineRecords[0].poem_id || "";
    setPoemId(firstPoemId);
    setPoemIdInput(firstPoemId);
    setImportWarnings(warnings);
    setImportStatus(
      `Imported ${newLines.length} line(s), ${nonEnjLinks.length} link(s), ${importedFigures.length} figure(s), inferred ${METER_FULL_NAME[inferredMeter]}.` +
        (warnings.length ? ` ${warnings.length} item(s) flagged — also shown inline on the affected line(s), fixable with the ± foot controls.` : "")
    );
  }

  function handleImportFile(e:any) {
    const file = e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (ev:any) => importJsonl(ev.target.result);
    reader.readAsText(file);
  }

  function poemIdForRecord(rec:any) {
    if (rec.record_type === "line") return rec.poem_id;
    const l:any = lines.find((l:any) => l.id === rec.spans?.[0]?.line_id);
    return l ? l.poemId : poemId;
  }

  function addToCorpus() {
    if (!lines.length) {
      setCorpusStatus("Load a poem first.");
      return;
    }
    const objs = buildExportObjects();
    const byPoem:any = {};
    objs.forEach((o:any) => {
      const pid = poemIdForRecord(o) || "untitled";
      byPoem[pid] = byPoem[pid] || [];
      byPoem[pid].push(o);
    });
    const next = { ...corpus, ...byPoem };
    setCorpus(next);
    try {
      localStorage.setItem(STORAGE_PREFIX + "corpus:master", JSON.stringify(next));
      setCorpusStatus("Added " + Object.keys(byPoem).join(", ") + ".");
    } catch (e) {
      setCorpusStatus("Save error.");
    }
  }

  function removeFromBag(pid: string) {
    const next = { ...corpus };
    delete next[pid];
    setCorpus(next);
    try {
      localStorage.setItem(STORAGE_PREFIX + "corpus:master", JSON.stringify(next));
      setCorpusStatus("Removed " + pid + ".");
    } catch (e) {
      setCorpusStatus("Save error.");
    }
  }

  function exportCorpus() {
    const all = normalizeCorpusExport(Object.values(corpus).flat());
    if (!all.length) {
      setCorpusStatus("Corpus is empty — add a poem first.");
      return;
    }
    downloadJsonl(all, "corpus.jsonl");
    setCorpusStatus("Downloaded corpus.jsonl (1-based spans, unique link ids).");
  }

  const corpusPoemCount: number = Object.keys(corpus).length;
  const corpusRecordCount: number = Object.values(corpus).reduce(
    (sum: number, arr: any[]) => sum + arr.length,
    0
  );
  const { anchorRef, win, topPad, bottomPad, measure, virtual } = useVisibleLines(lines.length);
  const linkedByLine = useMemo(() => {
    const m = new Map<string, { l: any; idx: number }[]>();
    links.forEach((l: any, idx: number) => {
      if (!l?.type || String(l.type).toLowerCase().includes("enjamb")) return;
      const seen = new Set<string>();
      for (const s of l.spans || []) {
        const id = String(s.line_id || "");
        if (!id || seen.has(id)) continue;
        seen.add(id);
        const arr = m.get(id) || [];
        arr.push({ l, idx });
        m.set(id, arr);
      }
    });
    return m;
  }, [links]);
  const linkedSyl = useMemo(() => {
    const set = new Set<string>();
    links.forEach((l: any) => {
      if (!l?.type || String(l.type).toLowerCase().includes("enjamb")) return;
      for (const sp of l.spans || []) {
        if (sp.line_id != null && sp.position != null) set.add(`${sp.line_id}:${sp.position}`);
      }
    });
    return set;
  }, [links]);
  const intensityTally = useMemo(() => {
    let rising = 0;
    let falling = 0;
    let arch = 0;
    let stamped = 0;
    for (const line of lines) {
      const c = normalizeContour(line);
      if (contourIsMarked(c)) stamped += 1;
      if (c.type === "arch") arch += 1;
      else if (c.value === "rising") rising += 1;
      else if (c.value === "falling") falling += 1;
    }
    return { rising, falling, arch, stamped, n: lines.length };
  }, [lines]);
  const MODE_HINTS: any = {
    stress: "Every syllable starts pre-marked to the dominant meter. Click one only to flip it — that both corrects it and marks it as human-reviewed (shown solid instead of faded). If it's part of an elided pair, both syllables flip together. If a whole line's guess is already right, check \"line OK as marked\" below it instead of clicking every syllable.",
    caesura: "Click the small gap between two syllables to cycle: none \u2192 weak \u2192 medial \u2192 strong.",
    elide: "Click the gap between two syllables (even across a word boundary) to mark them as eliding into a single metrical beat — e.g. synalepha. Click the same gap again to undo. Elided syllables still both appear in the text; they just count as one beat when feet are built.",
    contour: "Intensity is line-level, not a second stress mark. Default is level — only mark the exception. Cycle first-foot ↔ last-foot (rising / falling). Click a word to arch on that word. A last-word peak or rising-to-the-rhyme is the couplet chime, not the line. Tick “carries” if the emphasis runs into the next line; tick “shout” only if punctuation or onomatopoeia is the intensity.",
    // link: "Click a syllable here, then its partner — one Add link covers both. For a couplet, use “end-rhyme with next” on the first line (uses the type in the bar). Feminine ending is the extra unstressed syllable after the last beat (same fact as a hypermetric last foot); feminine rhyme is when that extra syllable chimes (motion/ocean). Semi-rhyme: one partner has the extra syllable (end/ending). Eye: spelling rhymes, sound does not. Identical: same word or homophone. Slant: near rhyme.",
    link: "",
    reshape: "Edit syllable boundaries without changing the printed word. Use ←/→ at a boundary to shift one letter, Merge to collapse two syllables (e.g. Al-pes → Alpes), or click a syllable to edit the breaks directly. Then use Re-guess line when you want meter/stress regenerated from the new syllable count.",
    figure: "Click any number of syllables — in one line or scattered across several — to mark the span a figure of speech covers, then name the technique below. Comparison is optional and one line of shorthand: \"grief > storm\", or \"grief > storm || calm > sea\" for a parallel/extended mapping. The technique label alone is enough to log a figure; spans and comparison can both be left blank.",
  };

  return (
    <div style={styles.wrap} className="create-data-pane">
      {lines.length > 0 && (
        <div style={styles.panelFixed}>

          <div style={styles.modeBar}>
            {["stress", 
            "caesura", 
            // "elide", 
            "contour",
            "reshape", "link", "figure"].map((m) => (
              <button
                key={m}
                style={mode === m ? styles.modeBtnActive : styles.modeBtn}
                onClick={() => {
                  setMode(m);
                  setLinkSelection([]);
                  setFigureSelection([]);
                }}
              >
                {m === "link" ? "Link sound" : m === "reshape" ? "Syllables" : m === "contour" ? "Intensity" : m === "figure" ? "Figures" : m.charAt(0).toUpperCase() + m.slice(1)}
              </button>
            ))}
          </div>
          {/* <p style={styles.modeHint}>{MODE_HINTS[mode]}</p> */}
          {/* {intensityTally.n > 0 ? (
            <p style={styles.contourTally}>
              Intensity marked {intensityTally.stamped} of {intensityTally.n}
              {intensityTally.rising ? ` · ↗ ${intensityTally.rising}` : ""}
              {intensityTally.falling ? ` · ↘ ${intensityTally.falling}` : ""}
              {intensityTally.arch ? ` · ∧ ${intensityTally.arch}` : ""}
              {intensityTally.n >= 8 && intensityTally.stamped / intensityTally.n > 0.35
                ? " · most lines are marked — default is level; only mark the exception"
                : ""}
              .
            </p>
          ) : null} */}
        </div>
      )}

      <style>{CSS_VARS}</style>
      {/* <h1 style={styles.h1}>Scansion desk</h1> */}
      <p style={styles.subhead}>
        {corpusPoemCount > 0 ? (
          <>
            {/* Bag has {corpusPoemCount} poem
            {corpusPoemCount === 1 ? "" : "s"}
            {Object.keys(corpus).length
              ? ` (${Object.keys(corpus).join(", ")})`
              : ""}
            . Download corpus.jsonl for Calibrate — you do not need a poem open
            here unless you are marking another one. */}
          </>
        ) : (
          <>
            Load a poem, mark feet and sound links, add it to the bag, then the
            next. When the bag is ready, download corpus.jsonl once for Calibrate.
          </>
        )}
      </p>
      <div className="desk-export-strip" role="region" aria-label="Export to Calibrate">
        <span className="desk-export-strip-status">
          Bag · {corpusPoemCount} poem{corpusPoemCount === 1 ? "" : "s"}
        </span>
        <button
          type="button"
          className="desk-export-strip-btn desk-export-strip-btn--go"
          onClick={addToCorpus}
          disabled={!lines.length}
          title={
            lines.length
              ? "Add the poem currently on the desk (with your marks) into the corpus bag"
              : "Load a poem first"
          }
        >
          Add loaded poem to bag
        </button>
        <button
          type="button"
          className="desk-export-strip-btn"
          onClick={exportCorpus}
          disabled={!corpusPoemCount}
          title="Downloads corpus.jsonl"
        >
          Download corpus.jsonl
        </button>
        {onGoCalibrate ? (
          <button
            type="button"
            className="desk-export-strip-btn"
            onClick={onGoCalibrate}
          >
            Calibrate Sound →
          </button>
        ) : null}
        <button
          type="button"
          className="desk-export-strip-btn desk-export-strip-btn--quiet"
          onClick={viewCurrentJson}
        >
          View JSON
        </button>
      </div>
      {jsonView != null ? (
        <div className="desk-json-view" role="region" aria-label="Corpus JSON">
          <div className="desk-json-view-bar">
            <span>corpus.jsonl</span>
            <button type="button" className="desk-export-strip-btn" onClick={() => setJsonView(null)}>
              Close
            </button>
          </div>
          <pre className="desk-json-view-body">{jsonView}</pre>
        </div>
      ) : null}

      <div className="desk-load-panels" aria-label="Load poem sources">
        <div style={styles.panel} className="desk-load-panel">
          <p style={styles.panelTitle}>New poem</p>
          {/* <p style={styles.modeHint}>
            Paste the verse. One printed line per row — blank rows are skipped. Give it a
            short name, pick the meter you expect, then Load poem. That replaces whatever
            is already on the desk. Feet are a guess; flip only the ones that break the meter.
          </p> */}
          <div style={styles.row}>
            <div style={styles.field}>
              <label style={styles.label}>Short name</label>
              <input
                style={styles.input}
                type="text"
                value={poemIdInput}
                onChange={(e) => setPoemIdInput(e.target.value)}
                placeholder="e.g. author_title"
              />
            </div>
            <div style={styles.field}>
              <label style={styles.label}>Expected meter</label>
              <select style={styles.input} value={dominantMeter} onChange={(e) => setDominantMeter(e.target.value)}>
                <option value="iamb">Iambic (duple)</option>
                <option value="trochee">Trochaic (duple)</option>
                <option value="anapest">Anapestic (triple)</option>
                <option value="dactyl">Dactylic (triple)</option>
              </select>
            </div>
          </div>
          <label style={styles.label}>Verse (one line per row)</label>
          <textarea
            style={styles.textarea}
            value={poemTextInput}
            onChange={(e) => setPoemTextInput(e.target.value)}
            placeholder={"The curfew tolls the knell of parting day,\nThe lowing herd wind slowly o'er the lea,"}
          />
          <div style={styles.btnRow}>
            <button style={styles.button} onClick={loadPoem}>Load poem</button>
            <span style={styles.status}>{loadStatus}</span>
          </div>
        </div>

        <div style={styles.panel} className="desk-load-panel">
          <p style={styles.panelTitle}>Already marked</p>
          {/* <p style={styles.modeHint}>
            Choose a .jsonl you downloaded from this desk (or paste that file). Marks come
            back with the lines. Poems stashed in this browser are at the bottom of the page.
          </p> */}
          <div style={styles.btnRow}>
            <input type="file" accept=".jsonl,.txt" style={{background: "black", color: "white", padding: "8px 6px", cursor: "pointer"}} onChange={handleImportFile} />
          </div>
          <textarea
            style={{ ...styles.textarea, minHeight: 80, marginTop: 10 }}
            value={importText}
            onChange={(e) => setImportText(e.target.value)}
            placeholder="Paste the .jsonl here if you are not choosing a file"
          />
          <div style={styles.btnRow}>
            <button style={styles.buttonSecondary} onClick={() => importText.trim() && importJsonl(importText)}>
              Load pasted file
            </button>
            <span style={styles.status}>{importStatus}</span>
          </div>
          {importWarnings.length > 0 && (
            <div style={{ marginTop: 10, display: "none" }}>
              {importWarnings.map((w:any, i:any) => (
                <div key={i} style={styles.warningLine}>{w}</div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* {lines.length > 0 && (
        <div style={styles.panel}>
          <p style={styles.panelTitle}>Annotation mode — click syllables or gaps below</p>
          <div style={styles.modeBar}>
            {["stress", "caesura", "elide", "reshape", "link"].map((m) => (
              <button
                key={m}
                style={mode === m ? styles.modeBtnActive : styles.modeBtn}
                onClick={() => {
                  setMode(m);
                  setLinkSelection([]);
                }}
              >
                {m === "link" ? "Link sound" : m === "reshape" ? "Syllables" : m.charAt(0).toUpperCase() + m.slice(1)}
              </button>
            ))}
          </div>
          <p style={styles.modeHint}>{MODE_HINTS[mode]}</p>
        </div>
      )} */}

      {lines.length === 0 && (
        <div style={styles.empty}>
          {corpusPoemCount > 0
            ? "Nothing on the desk. The bag below still has your poems."
            : "No poem loaded yet."}
        </div>
      )}

      {lines.length > 0 ? (
        <div ref={anchorRef}>
          {virtual ? <div style={{ height: topPad }} aria-hidden="true" /> : null}
          {lines.slice(win.start, win.end).map((line: any, localI: number) => {
            const lineIndex = win.start + localI;
        const flat = flatSyllables(line);
        const feet = computeFeet(line, footSize, dominantMeter);
        const lineReviewed = flat.length > 0 && flat.every((item:any) => item.syl.confirmed);
        return (
          <div
            key={line.id}
            ref={(el) => measure(lineIndex, el)}
            style={styles.lineBlock}
          >
            <div style={styles.lineMeta}>
              <span>#{line.positionInStanza}</span>
              <span style={styles.lineMetaRight}>
                {(() => {
                  const c = normalizeContour(line);
                  if (!contourIsMarked(c)) return null;
                  return (
                    <button
                      type="button"
                      style={styles.contourChip}
                      title="Intensity on this line — click to edit"
                      onClick={() => setMode("contour")}
                    >
                      {contourChipLabel(line, c)}
                    </button>
                  );
                })()}
                <span>{line.id}</span>
              </span>
            </div>

            {line.importMismatch && (
              <div style={styles.lineWarning}>
                ⚠ {line.importMismatch}
                <button style={styles.chipX} onClick={() => clearImportMismatch(line.id)}>✕</button>
              </div>
            )}

            <div style={styles.verse}>
              {(() => {
                const nodes:any = [];
                let currentWi:any = null;
                let wordBuffer:any = [];
                const lineContour = normalizeContour(line);
                const flush = () => {
                  if (wordBuffer.length) {
                    if (nodes.length > 0) nodes.push(" ");
                    const isArchPeak =
                      lineContour.type === "arch" && lineContour.peak_word === currentWi;
                    nodes.push(
                      <span
                        key={"wg-" + currentWi}
                        style={{
                          ...styles.wordGroup,
                          ...(isArchPeak ? styles.archPeakWord : {}),
                        }}
                        title={
                          isArchPeak
                            ? "Intensity arch peaks on this word"
                            : mode === "contour"
                              ? "Click to place the arch peak on this word"
                              : undefined
                        }
                      >
                        {wordBuffer}
                      </span>
                    );
                    wordBuffer = [];
                  }
                };
                flat.forEach((item:any, idx:any) => {
                  if (currentWi !== item.wi) {
                    flush();
                    currentWi = item.wi;
                  }
                  if (item.si === 0 && item.word.lead) {
                    wordBuffer.push(<span key={"lead-" + idx}>{item.word.lead}</span>);
                  }
                  if (idx > 0) {
                    const gapAfter = idx - 1;
                    const caesuraHere:any = line.caesura.find((c:any) => c.after === gapAfter);
                    const elisionHere:boolean = (line.elisions || []).some((e:any) => e.after === gapAfter);
                    const contourCutoff = mode === "contour" && normalizeContour(line).type === "split" && normalizeContour(line).cutoff === gapAfter;
                    wordBuffer.push(
                      <span key={"gap-" + idx} style={{ ...styles.gap, ...(contourCutoff ? styles.contourCutoffGap : {}) }} onClick={() => handleGapClick(line.id, gapAfter)}>
                        <span style={tickStyle(caesuraHere ? caesuraHere.strength : null)} />
                        {elisionHere && <span style={styles.elisionTie}>{"\u203F"}</span>}
                      </span>
                    );
                  }
                  const isLinkSelected = linkSelection.some((s:any) => s.lineId === line.id && s.flatIndex === idx);
                  const isFigureSelected = figureSelection.some((s:any) => s.lineId === line.id && s.flatIndex === idx);
                  const isCommittedLink = linkedSyl.has(`${line.id}:${idx}`);
                  const highlightColor = isLinkSelected
                    ? "rgba(30, 176, 185, 0.38)"
                    : isFigureSelected
                      ? "rgba(30, 176, 185, 0.38)"
                      : isCommittedLink
                        ? "rgba(30, 176, 185, 0.18)"
                        : "transparent";
                  const reshapeWord = mode === "reshape";
                  wordBuffer.push(
                    <span
                      key={"syl-" + idx}
                      style={
                        reshapeWord
                          ? styles.reshapeWord
                          : { ...sylStyle(item.syl, highlightColor), ...(isFigureSelected ? styles.figureSelectedSyl : {}) }
                      }
                      onClick={() => mode === "figure" ? toggleFigureSelection(line.id, idx) : handleSylClick(line.id, idx)}
                      aria-pressed={mode === "figure" ? isFigureSelected : undefined}
                      title={
                        mode === "figure"
                          ? (isFigureSelected ? "Selected for figurative-language annotation — click to remove" : "Select this syllable for figurative-language annotation")
                          : mode === "contour"
                            ? "Place the intensity arch peak on this word"
                            : undefined
                      }
                    >
                      <span style={markStyle(item.syl)}>{markSymbol(item.syl.stressed)}</span>
                      {item.syl.text}
                    </span>
                  );
                  if (reshapeWord && item.si < item.word.syllables.length - 1) {
                    const boundaryIndex = item.si;
                    wordBuffer.push(
                      <span key={"rb-" + idx} style={styles.reshapeBoundary}>
                        <button title="shift one letter into the previous syllable" style={styles.reshapeBtn} onClick={(e) => { e.stopPropagation(); shiftBoundary(line.id, item.wi, boundaryIndex, +1); }}>→</button>
                        <button title="shift one letter into the next syllable" style={styles.reshapeBtn} onClick={(e) => { e.stopPropagation(); shiftBoundary(line.id, item.wi, boundaryIndex, -1); }}>←</button>
                        <button title="merge these two syllables" style={styles.reshapeBtn} onClick={(e) => { e.stopPropagation(); mergeBoundary(line.id, item.wi, boundaryIndex); }}>×</button>
                      </span>
                    );
                  }
                  if (item.si === item.word.syllables.length - 1 && item.word.trail) {
                    wordBuffer.push(<span key={"trail-" + idx}>{item.word.trail}</span>);
                  }
                });
                flush();
                return nodes;
              })()}
            </div>

            {mode === "contour" && (() => {
              const contour = normalizeContour(line);
              const cutoffCaesura = contour.type === "split"
                ? (line.caesura || []).find((c:any) => c.after === contour.cutoff)
                : null;
              const peakName = peakWordLabel(line, contour);
              return (
                <div style={styles.contourBar}>
                  {contour.type === "arch" ? (
                    <>
                      <button
                        type="button"
                        style={styles.contourBtn}
                        onClick={() => cycleLineContour(line.id)}
                        title="Clear the word peak and return to level"
                      >
                        ∧ arch on {peakName || "a word"}
                      </button>
                      <span style={styles.contourHint}>
                        the line rises to this word, then falls. Click the word again to
                        clear, or another word to move the peak. Not a stress mark.
                      </span>
                    </>
                  ) : contour.type !== "split" ? (
                    <>
                      <button
                        type="button"
                        style={styles.contourBtn}
                        onClick={() => cycleLineContour(line.id)}
                        title="Cycle whole-line emphasis: level → rising (last foot more emphasized) → falling (first foot more emphasized)"
                      >
                        whole line: {contourLabel(contour.value)}
                      </button>
                      {/* <span style={styles.contourHint}>
                        first foot ↔ last foot across {feet.length} foot{feet.length === 1 ? "" : "s"};
                        click a word for an arch peak; click a marked caesura to split
                      </span> */}
                    </>
                  ) : (
                    <>
                      <button
                        type="button"
                        style={styles.contourBtn}
                        onClick={() => cycleSplitContour(line.id, "before")}
                        title="Cycle intensity before the cutoff"
                      >
                        before cutoff: {contourLabel(contour.before)}
                      </button>
                      <button
                        type="button"
                        style={styles.contourBtn}
                        onClick={() => cycleSplitContour(line.id, "after")}
                        title="Cycle intensity after the cutoff"
                      >
                        after cutoff: {contourLabel(contour.after)}
                      </button>
                      <button
                        type="button"
                        style={styles.contourBtnSecondary}
                        onClick={() => contour.cutoff != null && toggleContourCutoff(line.id, contour.cutoff)}
                        title="Remove the intensity cutoff and return to whole-line intensity"
                      >
                        remove split
                      </button>
                      <span style={styles.contourHint}>
                        {cutoffCaesura ? `split at caesura after syllable ${contour.cutoff + 1}` : "split cutoff is no longer a marked caesura"}
                      </span>
                    </>
                  )}
                  <label style={styles.toggle} title="Emphasis runs into the next line — a sentence span, not a new line shape">
                    <input
                      type="checkbox"
                      checked={Boolean(contour.carries)}
                      onChange={() => toggleContourFlag(line.id, "carries")}
                    />
                    carries
                  </label>
                  <label
                    style={styles.toggle}
                    title="Punctuation or onomatopoeia is the intensity. Not auto-set from !."
                  >
                    <input
                      type="checkbox"
                      checked={Boolean(contour.punctuated)}
                      onChange={() => toggleContourFlag(line.id, "punctuated")}
                    />
                    shout
                  </label>
                  {lineHasBang(line) && !contour.punctuated ? (
                    <span style={styles.contourHint}>this line has ! — tick shout only if that mark is the intensity</span>
                  ) : null}
                </div>
              );
            })()}
            {(() => {
              const c = normalizeContour(line);
              const note = contourStompNote(line, c, links);
              if (!note) return null;
              return <p style={styles.contourStomp}>{note}</p>;
            })()}

            {mode !== "link" && mode !== "figure" ? (
            <div style={styles.feetRow}>
              {feet.map((f, i) => (
                <Fragment key={f.index}>
                  {i > 0 ? <span style={styles.footBreak} aria-hidden="true" /> : null}
                <span style={styles.footChipGroup}>
                  <button
                    type="button"
                    style={styles.footStepBtn}
                    title="previous foot"
                    disabled={f.removed}
                    onClick={(e) => {
                      e.stopPropagation();
                      overrideFoot(line.id, f.index, f.footType, -1);
                    }}
                  >
                    ◀
                  </button>
                  <select
                    style={{
                      ...(
                        f.labelMismatch ? styles.footChipMismatch :
                        f.removed ? styles.footChipRemoved :
                        f.hypermetric ? styles.footChipHyper :
                        f.catalectic ? styles.footChipCatalectic :
                        f.substitution ? styles.footChipSub :
                        f.partial ? styles.footChipPartial :
                        f.reviewed ? styles.footChip : styles.footChipGuess
                      ),
                      width: `calc(${String(f.footType).length}ch + 1.15em)`,
                      overflow: "visible",
                      cursor: f.removed ? "default" : "pointer",
                      appearance: "none",
                      WebkitAppearance: "none",
                    } as any}
                    value={f.footType}
                    disabled={f.removed}
                    title={
                      f.labelMismatch
                        ? "the marks under this foot don't actually match this label anymore — use ▶mark or ◀label to resync"
                        : f.removed
                          ? "excluded from foot count — use the restore button to bring it back"
                          : "pick a foot — ◀ / ▶ step one"
                    }
                    onChange={(e) => {
                      e.stopPropagation();
                      setFootType(line.id, f.index, e.target.value);
                    }}
                  >
                    {!FOOT_CYCLE_ORDER.includes(f.footType) ? (
                      <option value={f.footType}>{f.labelMismatch ? "⚠ " : ""}{f.footType}</option>
                    ) : null}
                    {FOOT_CYCLE_ORDER.map((t) => (
                      <option key={t} value={t}>{footTypeLabel(t)}</option>
                    ))}
                  </select>
                  <button
                    type="button"
                    style={styles.footStepBtn}
                    title="next foot"
                    disabled={f.removed}
                    onClick={(e) => {
                      e.stopPropagation();
                      overrideFoot(line.id, f.index, f.footType, 1);
                    }}
                  >
                    ▶
                  </button>
                  {f.labelMismatch && (
                    <>
                      <button
                        style={styles.footSyncBtn}
                        title="repaint the marks to match this label"
                        onClick={(e) => { e.stopPropagation(); repaintFootToLabel(line.id, f.index, f.footType); }}
                      >
                        ▶mark
                      </button>
                      <button
                        style={styles.footSyncBtn}
                        title="drop this label and let it re-derive from the current marks instead"
                        onClick={(e) => { e.stopPropagation(); clearFootOverride(line.id, f.index); }}
                      >
                        ◀label
                      </button>
                    </>
                  )}
                  <button
                    style={f.removed ? styles.footRestoreBtn : styles.footRemoveBtn}
                    title={f.removed ? "restore this foot to the count" : "exclude this foot from the count"}
                    onClick={(e) => { e.stopPropagation(); toggleFootRemoved(line.id, f.index, f.footType); }}
                  >
                    {f.removed ? "↺" : "−"}
                  </button>
                </span>
                </Fragment>
              ))}
              {(line.syntheticFeet || []).map((sf:any, i:number) => (
                <Fragment key={sf.id}>
                  {(feet.length > 0 || i > 0) ? <span style={styles.footBreak} aria-hidden="true" /> : null}
                <span
                  style={styles.footChipGroup}
                  title="synthetic foot"
                >
                  <button
                    type="button"
                    style={styles.footStepBtn}
                    onClick={(e) => { e.stopPropagation(); cycleSyntheticFoot(line.id, sf.id, -1); }}
                  >
                    ◀
                  </button>
                  <span style={styles.footChipSynthetic}>+ {sf.footType}</span>
                  <button
                    type="button"
                    style={styles.footStepBtn}
                    onClick={(e) => { e.stopPropagation(); cycleSyntheticFoot(line.id, sf.id, 1); }}
                  >
                    ▶
                  </button>
                  <button style={styles.chipX} onClick={(e) => { e.stopPropagation(); removeSyntheticFoot(line.id, sf.id); }}>✕</button>
                </span>
                </Fragment>
              ))}
              <button style={styles.addFootBtn} onClick={() => addSyntheticFoot(line.id)}>+ add foot</button>
            </div>
            ) : null}

            <div style={styles.lineControls}>
              <label style={styles.toggle}>
                <input
                  type="checkbox"
                  checked={line.enjambment}
                  onChange={(e) => toggleEnjambment(line.id, e.target.checked)}
                />
                enjambed to next line
              </label>
              <label style={styles.toggle}>
                <input
                  type="checkbox"
                  checked={lineReviewed}
                  onChange={(e) => markLineReviewed(line.id, e.target.checked)}
                />
                line OK as marked
              </label>
              <button
                style={styles.buttonSecondary}
                onClick={() => reGuessLine(line.id)}
                title="Reapply the selected meter pattern from the line's current syllable structure"
              >
                re-guess line
              </button>
              {mode === "link" && line.nextLineId ? (
                <button
                  style={styles.buttonSecondary}
                  onClick={() => endRhymeWithNext(line)}
                  disabled={alreadyEndRhymes(line.id, line.nextLineId)}
                  title="One end-chime link: last syllable of this line and the next. Uses the type in the bar if it is a rhyme kind."
                >
                  {(END_RHYME_FAMILY.has(linkType) ? linkTypeLabel(linkType) : "end rhyme")} with next
                </button>
              ) : null}
              {mode === "link" ? (
                <button
                  style={styles.buttonSecondary}
                  onClick={() => markFeminineEnding(line)}
                  disabled={hasFeminineEnding(line)}
                  title="Line fact: extra unstressed syllable after the last ictus. Same as cycling the last foot to hypermetric. Use feminine rhyme in the bar when the extra syllable also chimes with a partner."
                >
                  feminine ending
                </button>
              ) : null}
            </div>

            {(linkedByLine.get(line.id) || []).length > 0 && (
              <div style={styles.phenomList}>
                {(linkedByLine.get(line.id) || []).map(({ l, idx: li }: any) => (
                  <span key={`${line.id}-${l.id}-${li}`} style={styles.chip}>
                    {linkTypeLabel(l.type)}
                    {l.spans?.[0]?.sound ? ` "${l.spans[0].sound}"` : ""}
                    {" · "}
                    {(l.spans || []).map((s: any) => s.line_id).join(" ↔ ")}
                    <button style={styles.chipX} onClick={() => removeLink(li)}>✕</button>
                  </span>
                ))}
              </div>
            )}

            {line.phenomena.length > 0 && (
              <div style={styles.phenomList}>
                {line.phenomena.map((p:any, pi:any) => (
                  <span key={pi} style={styles.chip}>
                    {String(p.type) === "feminine_ending" ? "feminine ending" : p.type} · {p.detail?.sound || ""}
                    <button style={styles.chipX} onClick={() => removePhenomenon(line.id, pi)}>✕</button>
                  </span>
                ))}
              </div>
            )}
          </div>
        );
          })}
          {virtual ? <div style={{ height: Math.max(0, bottomPad) }} aria-hidden="true" /> : null}
        </div>
      ) : null}

      {mode === "link" && (
        <div style={styles.linkBar}>
          <span>
            {linkSelection.length} syllable{linkSelection.length === 1 ? "" : "s"} selected
            {linkSelection.length === 1 ? " — pick the partner (other line is fine)" : ""}
            {linkSelection.length >= 2 ? " — one Add link covers every selected line" : ""}
          </span>
          <select style={styles.linkBarSelect} value={linkType} onChange={(e) => setLinkType(e.target.value)}>
            {LINK_TYPE_OPTIONS.map((o) => (
              <option key={o.value} value={o.value}>{o.label}</option>
            ))}
          </select>
          <input
            style={styles.linkBarInput}
            placeholder='sound e.g. "eh-l" or "k"'
            value={linkSound}
            onChange={(e) => setLinkSound(e.target.value)}
          />
          <button style={styles.linkBarBtn} onClick={commitLink} disabled={linkSelection.length < 2}>Add link</button>
          <button style={styles.linkBarBtnSecondary} onClick={() => setLinkSelection([])}>Clear</button>
        </div>
      )}

      {mode === "figure" && (
        <div style={styles.linkBar}>
          <span>
            {figureSelection.length} syllable{figureSelection.length === 1 ? "" : "s"} selected
          </span>
          <input
            style={styles.linkBarInput}
            placeholder="technique e.g. metaphor"
            list="figure-technique-options"
            value={figureTechnique}
            onChange={(e) => setFigureTechnique(e.target.value)}
          />
          <datalist id="figure-technique-options">
            {FIGURE_TECHNIQUE_SUGGESTIONS.map((t) => <option key={t} value={t} />)}
          </datalist>
          <input
            style={styles.linkBarInputWide}
            placeholder='comparison, optional — "grief > storm" or "grief > storm || calm > sea"'
            value={figureComparison}
            onChange={(e) => setFigureComparison(e.target.value)}
          />
          <button style={styles.linkBarBtn} onClick={commitFigure} disabled={!figureTechnique.trim()}>Add figure</button>
          <button style={styles.linkBarBtnSecondary} onClick={() => setFigureSelection([])}>Clear selection</button>
        </div>
      )}

      {links.length > 0 && (
        <div style={styles.panel}>
          <p style={styles.panelTitle}>Sound links (each chip is one pair — shown on both lines)</p>
          {links.map((l:any, li:any) => (
            <span key={`${l.id}-${li}`} style={{ ...styles.chip, marginRight: 6 }}>
              {linkTypeLabel(l.type)}{l.spans[0]?.sound ? ` "${l.spans[0].sound}"` : ""}: {l.spans.map((s:any) => s.line_id).join(" → ")}
              <button style={styles.chipX} onClick={() => removeLink(li)}>✕</button>
            </span>
          ))}
        </div>
      )}

      {figures.length > 0 && (
        <div style={styles.panel}>
          <p style={styles.panelTitle}>Figures</p>
          {figures.map((f:any, fi:any) => (
            <span key={f.id} style={{ ...styles.chip, marginRight: 6, marginBottom: 6 }}>
              {f.technique}
              {(f.a || f.b) ? `: ${f.a || "?"} \u203A ${f.b || "?"}` : ""}
              {(f.aPrime || f.bPrime) ? ` ‖ ${f.aPrime || "?"} \u203A ${f.bPrime || "?"}` : ""}
              {f.spans.length ? ` (${f.spans.map((s:any) => s.line_id).join(", ")})` : ""}
              <button style={styles.chipX} onClick={() => removeFigure(fi)}>✕</button>
            </span>
          ))}
        </div>
      )}

      {lines.length > 0 && (
        <div style={styles.footerPanel}>
          <p style={styles.panelTitle}>This poem (session)</p>
          <div style={styles.btnRow}>
            <button
              style={styles.button}
              onClick={exportLoaded}
              title="Downloads a .jsonl file to your Downloads folder"
            >
              Download this poem as JSONL
            </button>
            <button style={styles.buttonSecondary} onClick={saveToBrowser}>
              Stash in this browser
            </button>
            <select style={styles.savedSelect} value={selectedSaved} onChange={(e) => setSelectedSaved(e.target.value)}>
              <option value="">— stashed poems —</option>
              {savedKeys.map((k:any) => (
                <option key={k} value={k}>{k.replace("poem:", "")}</option>
              ))}
            </select>
            <button style={styles.buttonSecondary} onClick={loadSaved}>Reload stash</button>
            <span style={styles.status}>{saveStatus}</span>
          </div>
        </div>
      )}

      <div style={styles.footerPanel}>
        <p style={styles.panelTitle}>Corpus bag</p>
        {corpusPoemCount > 0 ? (
          <p style={styles.modeHint}>
            Poems below are in the bag. Download corpus.jsonl for Calibrate.
          </p>
        ) : (
          <p style={styles.modeHint}>
            Mark links, add this poem to the bag, then load the next (bag keeps;
            open poem clears). Download corpus.jsonl when ready for Calibrate.
          </p>
        )}
        {corpusPoemCount > 0 ? (
          <ul style={{ margin: "8px 0 4px", padding: 0, listStyle: "none", width: "100%" }}>
            {Object.entries(corpus).map(([pid, recs]) => (
              <li
                key={pid}
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 8,
                  fontSize: 12,
                  marginBottom: 6,
                  width: "100%",
                }}
              >
                <span style={{ flex: 1, opacity: 0.85, minWidth: 0 }}>
                  {pid}
                  <span style={{ opacity: 0.5 }}>
                    {" "}
                    · {Array.isArray(recs) ? recs.length : 0} records
                  </span>
                </span>
                <button
                  type="button"
                  style={styles.buttonSecondary}
                  onClick={() => openBagPoem(pid)}
                  title="Open this poem on the desk"
                >
                  Open
                </button>
                <button
                  type="button"
                  style={styles.buttonSecondary}
                  onClick={() => removeFromBag(pid)}
                >
                  Remove
                </button>
              </li>
            ))}
          </ul>
        ) : null}
        <div style={{ ...styles.btnRow, width: "100%" }}>
          <button
            style={styles.button}
            onClick={addToCorpus}
            disabled={!lines.length}
            title={
              lines.length
                ? "Add the poem currently on the desk into the corpus bag"
                : "Load a poem first"
            }
          >
            Add loaded poem to corpus bag
          </button>
          <button
            style={styles.buttonSecondary}
            onClick={() => loadSharedCorpus(corpus)}
            title="Add the shared hand-marked corpus (sound_corpus.jsonl). Poems you already have are kept as they are."
          >
            Load shared corpus
          </button>
          <button
            style={styles.buttonSecondary}
            onClick={exportCorpus}
            title="Downloads corpus.jsonl to your Downloads folder"
            disabled={!corpusPoemCount}
          >
            Download corpus.jsonl
          </button>
          <span style={styles.status}>
            {corpusStatus ? `${corpusStatus} · ` : ""}{corpusPoemCount} poem(s) · {corpusRecordCount} record(s) in bag
          </span>
        </div>
      </div>

      {lines.length > 0 && (
        <div style={styles.stickySave}>
          <button
            style={styles.button}
            onClick={addToCorpus}
            title="Add the poem currently on the desk into the corpus bag"
          >
            Add to bag
          </button>
          <button style={styles.buttonSecondary} onClick={exportLoaded}>
            Download JSONL
          </button>
          <button style={styles.buttonSecondary} onClick={saveToBrowser}>
            Stash
          </button>
          <span style={styles.status}>{saveStatus || corpusStatus}</span>
        </div>
      )}
    </div>
  );
}

function markSymbol(stressed:any) {
  return stressed ? "\u02CA" : "\u02D8";
}

function markStyle(syl:any): any {
  const solid = syl.confirmed;
  return {
    position: "absolute",
    top: -15,
    left: "50%",
    transform: "translateX(-50%)",
    fontSize: 23,
    color: syl.stressed ? "#e8a0a0" : "#9aa8a4",
    fontWeight: syl.stressed && solid ? 600 : 400,
    opacity: solid ? 1 : 0.4,
  };
}


function sylStyle(syl:any, highlightColor:any):any {
  return {
    position: "relative",
    cursor: "pointer",
    padding: "0 1px",
    borderRadius: 2,
    fontWeight: syl.stressed && syl.confirmed ? 600 : 400,
    background: highlightColor || "transparent",
  };
}

function tickStyle(strength:any): any {
  const heights:any = { weak: 8, medial: 15, strong: 22 };
  return {
    position: "absolute",
    left: "50%",
    bottom: 2,
    transform: "translateX(-50%)",
    width: strength === "strong" ? 3 : 2,
    height: strength ? heights[strength] : 0,
    // background: "#233b74",
    background:  "#e8a0a0",
  };
}

// No fonts.googleapis.com — a blocked Google request was hanging the tab.
const CSS_VARS = ``;

const styles:any = {
  wrap: { overflow: "visible", maxWidth: "56rem", width: "100%", margin: "0 auto", boxSizing: "border-box", fontFamily: "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace", fontSize: 14, color: "#e8ecf4", padding: "12px 0 88px", background: "#0c1220", colorScheme: "dark" },
  h1: { fontFamily: "Georgia, 'Times New Roman', serif", fontWeight: 600, fontSize: 26, margin: "0 0 4px", color: "#1EB0B9" },
  subhead: { color: "rgba(232, 236, 244, 0.72)", fontSize: 13, margin: "0 0 28px", maxWidth: "62ch" },
  panel: { border: "1px solid rgba(30, 176, 185, 0.28)", borderTop: "2px solid #233b74", padding: "18px 20px", marginBottom: 20, background: "rgba(18, 26, 43, 0.72)" },
  panelFixed: {
    position: "sticky",
    top: -8,
    zIndex: 30,
    background: "#0c1220",
    borderBottom: "1px solid rgba(30, 176, 185, 0.25)",
    // padding: "10px 0 12px",
    margin: "0 0 16px",
  },
  panelTitle: { fontSize: 11, textTransform: "uppercase", letterSpacing: "0.08em", color: "#1EB0B9", margin: "0 0 14px", borderBottom: "1px solid rgba(30, 176, 185, 0.25)", paddingBottom: 8 },
  row: { display: "flex", gap: 14, marginBottom: 12, flexWrap: "wrap" },
  field: { flex: 1, minWidth: 150 },
  label: { display: "block", fontSize: 12, color: "rgba(232, 236, 244, 0.72)", marginBottom: 4 },
  input: { width: "100%", fontFamily: "'IBM Plex Mono', monospace", fontSize: 13, padding: "7px 9px", border: "1px solid rgba(30, 176, 185, 0.28)", background: "#121a2b", color: "#e8ecf4", borderRadius: 2 },
  textarea: { width: "100%", minHeight: 130, fontFamily: "'IBM Plex Mono', monospace", fontSize: 13, padding: "7px 9px", border: "1px solid rgba(30, 176, 185, 0.28)", background: "#121a2b", color: "#e8ecf4", borderRadius: 2, lineHeight: 1.6 },
  btnRow: { display: "flex", gap: 8, flexWrap: "wrap", marginTop: 10, alignItems: "center" },
  button: { fontFamily: "'IBM Plex Mono', monospace", fontSize: 12, padding: "8px 14px", background: "#233b74", color: "#f4f7fb", border: "none", borderRadius: 2, cursor: "pointer" },
  buttonSecondary: { fontFamily: "'IBM Plex Mono', monospace", fontSize: 12, padding: "8px 14px", background: "transparent", color: "#e8ecf4", border: "1px solid rgba(30, 176, 185, 0.45)", borderRadius: 2, cursor: "pointer" },
  status: { fontSize: 11.5, color: "rgba(232, 236, 244, 0.72)" },
  warningLine: { fontSize: 11, color: "#e8a0a0", padding: "3px 0" },
  lineWarning: { fontSize: 11, color: "#e8a0a0", background: "rgba(122, 46, 46, 0.28)", border: "1px solid rgba(232, 160, 160, 0.4)", borderRadius: 3, padding: "4px 8px", margin: "4px 0 8px", display: "flex", alignItems: "center", gap: 6, justifyContent: "space-between" },
  modeBar: { display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 10 },
  modeBtn: { background: "transparent", color: "rgba(232, 236, 244, 0.72)", border: "1px solid rgba(30, 176, 185, 0.28)", fontSize: 11, padding: "6px 11px", borderRadius: 2, cursor: "pointer", fontFamily: "'IBM Plex Mono', monospace" },
  modeBtnActive: { background: "#1EB0B9", color: "#0c1220", border: "1px solid #1EB0B9", fontSize: 11, padding: "6px 11px", borderRadius: 2, cursor: "pointer", fontFamily: "'IBM Plex Mono', monospace" },
  modeHint: { fontSize: 11.5, color: "rgba(232, 236, 244, 0.72)", fontStyle: "italic", margin: 0 },
  empty: { color: "rgba(232, 236, 244, 0.72)", fontStyle: "italic", fontSize: 13, padding: "30px 0", textAlign: "center" },
  lineBlock: { padding: "16px 4px 22px", borderBottom: "1px dashed rgba(30, 176, 185, 0.22)" },
  lineMeta: { display: "flex", justifyContent: "space-between", fontSize: 11, color: "rgba(232, 236, 244, 0.55)", marginBottom: 6, gap: 8, alignItems: "center" },
  lineMetaRight: { display: "inline-flex", alignItems: "center", gap: 8, minWidth: 0 },
  contourChip: {
    fontFamily: "'IBM Plex Mono', monospace",
    fontSize: 10,
    padding: "1px 6px",
    border: "1px solid rgba(201, 162, 39, 0.55)",
    borderRadius: 8,
    background: "rgba(201, 162, 39, 0.14)",
    color: "#e8d5a3",
    cursor: "pointer",
    maxWidth: 140,
    overflow: "hidden",
    textOverflow: "ellipsis",
    whiteSpace: "nowrap",
  },
  contourTally: { fontSize: 11, color: "rgba(232, 236, 244, 0.62)", margin: "6px 0 0" },
  contourStomp: { fontSize: 11, color: "#e8c090", margin: "6px 0 0", maxWidth: "42em" },
  verse: { fontFamily: "'Lora', serif", fontSize: 19, lineHeight: 2.5, display: "flex", flexWrap: "wrap", alignItems: "flex-end", color: "#e8ecf4" },
  wordGroup: { display: "inline-flex", alignItems: "flex-end", marginRight: "0.45em" },
  archPeakWord: {
    boxShadow: "inset 0 -2px 0 #c9a227",
    background: "rgba(201, 162, 39, 0.16)",
    borderRadius: 2,
    padding: "0 1px",
  },
  gap: { display: "inline-block", width: 9, height: 26, cursor: "pointer", position: "relative", margin: "0 -1px" },
  contourCutoffGap: { borderLeft: "2px solid #1EB0B9", borderRight: "2px solid #1EB0B9", borderRadius: 2, background: "rgba(30, 176, 185, 0.16)" },
  reshapeBoundary: { display: "inline-flex", alignItems: "center", gap: 1, margin: "0 1px", verticalAlign: "middle" },
  reshapeBtn: { fontFamily: "'IBM Plex Mono', monospace", fontSize: 9, lineHeight: 1, padding: "2px 3px", border: "1px solid rgba(30, 176, 185, 0.35)", background: "#121a2b", color: "rgba(232, 236, 244, 0.8)", borderRadius: 2, cursor: "pointer" },
  reshapeWord: { display: "inline-flex", alignItems: "flex-end", marginRight: "0.45em", borderBottom: "1px dotted #1EB0B9" },
  elisionTie: { position: "absolute", top: -6, left: "50%", transform: "translateX(-50%)", fontSize: 13, color: "#7eb8b0", lineHeight: 1, pointerEvents: "none" },
  contourBar: { display: "flex", alignItems: "center", gap: 8, marginTop: 8, marginBottom: 3, flexWrap: "wrap" },
  contourBtn: { fontFamily: "'IBM Plex Mono', monospace", fontSize: 10.5, padding: "4px 8px", border: "1px solid #1EB0B9", borderRadius: 10, background: "rgba(30, 176, 185, 0.16)", color: "#f4f7fb", cursor: "pointer" },
  contourBtnSecondary: { fontFamily: "'IBM Plex Mono', monospace", fontSize: 10.5, padding: "4px 8px", border: "1px solid rgba(30, 176, 185, 0.35)", borderRadius: 10, background: "transparent", color: "rgba(232, 236, 244, 0.72)", cursor: "pointer" },
  contourHint: { fontSize: 10.5, color: "rgba(232, 236, 244, 0.72)" },
  feetRow: { display: "flex", columnGap: 12, rowGap: 10, marginTop: 8, flexWrap: "wrap", alignItems: "center", justifyContent: "flex-start" },
  footChipGroup: { display: "inline-flex", alignItems: "center", gap: 3, flex: "0 0 auto", padding: "3px 6px", background: "rgba(18, 26, 43, 0.85)", border: "1px solid rgba(30, 176, 185, 0.28)", borderRadius: 5 },
  footBreak: { width: 1, height: 22, background: "rgba(30, 176, 185, 0.35)", flex: "0 0 auto", alignSelf: "center" },
  footStepBtn: { fontSize: 9, lineHeight: 1, padding: "2px 3px", border: "1px solid rgba(30, 176, 185, 0.35)", borderRadius: 4, background: "transparent", color: "rgba(232, 236, 244, 0.8)", cursor: "pointer", flex: "0 0 auto" },
  footRemoveBtn: { fontSize: 10, lineHeight: 1, padding: "2px 5px", border: "1px solid rgba(30, 176, 185, 0.35)", borderRadius: 4, background: "transparent", color: "rgba(232, 236, 244, 0.8)", cursor: "pointer" },
  footRestoreBtn: { fontSize: 10, lineHeight: 1, padding: "2px 5px", border: "1px solid #1EB0B9", borderRadius: 4, background: "rgba(30, 176, 185, 0.16)", color: "#f4f7fb", cursor: "pointer" },
  footChipMismatch: { fontFamily: "'IBM Plex Mono', ui-monospace, monospace", fontSize: 10, lineHeight: 1.3, padding: "2px 7px", border: "2px solid #1EB0B9", borderRadius: 4, color: "#1EB0B9", cursor: "pointer", background: "rgba(30, 176, 185, 0.14)", fontWeight: 600, boxSizing: "border-box", flex: "0 0 auto" },
  footSyncBtn: { fontSize: 9.5, lineHeight: 1, padding: "2px 5px", border: "1px solid #1EB0B9", borderRadius: 4, background: "rgba(30, 176, 185, 0.14)", color: "#1EB0B9", cursor: "pointer" },
  footChip: { fontFamily: "'IBM Plex Mono', ui-monospace, monospace", fontSize: 10, lineHeight: 1.3, padding: "2px 7px", border: "1px solid rgba(30, 176, 185, 0.35)", borderRadius: 4, color: "#e8ecf4", cursor: "pointer", background: "#121a2b", boxSizing: "border-box", flex: "0 0 auto" },
  footChipSub: { fontFamily: "'IBM Plex Mono', ui-monospace, monospace", fontSize: 10, lineHeight: 1.3, padding: "2px 7px", border: "1px solid #e8a0a0", borderRadius: 4, color: "#e8a0a0", cursor: "pointer", background: "rgba(122, 46, 46, 0.28)", boxSizing: "border-box", flex: "0 0 auto" },
  footChipGuess: { fontFamily: "'IBM Plex Mono', ui-monospace, monospace", fontSize: 10, lineHeight: 1.3, padding: "2px 7px", border: "1px dashed rgba(232, 236, 244, 0.28)", borderRadius: 4, color: "rgba(232, 236, 244, 0.55)", cursor: "pointer", background: "transparent", boxSizing: "border-box", flex: "0 0 auto" },
  footChipPartial: { fontFamily: "'IBM Plex Mono', ui-monospace, monospace", fontSize: 10, lineHeight: 1.3, padding: "2px 7px", border: "1px dashed #1EB0B9", borderRadius: 4, color: "#1EB0B9", cursor: "pointer", background: "transparent", boxSizing: "border-box", flex: "0 0 auto" },
  footChipCatalectic: { fontFamily: "'IBM Plex Mono', ui-monospace, monospace", fontSize: 10, lineHeight: 1.3, padding: "2px 7px", border: "1px dashed #7eb8b0", borderRadius: 4, color: "#f4f7fb", cursor: "pointer", background: "rgba(30, 176, 185, 0.14)", boxSizing: "border-box", flex: "0 0 auto" },
  footChipHyper: { fontFamily: "'IBM Plex Mono', ui-monospace, monospace", fontSize: 10, lineHeight: 1.3, padding: "2px 7px", border: "1px solid #1EB0B9", borderRadius: 4, color: "#1EB0B9", cursor: "pointer", background: "rgba(30, 176, 185, 0.12)", boxSizing: "border-box", flex: "0 0 auto" },
  footChipRemoved: { fontFamily: "'IBM Plex Mono', ui-monospace, monospace", fontSize: 10, lineHeight: 1.3, padding: "2px 7px", border: "1px solid rgba(232, 236, 244, 0.28)", borderRadius: 4, color: "rgba(232, 236, 244, 0.45)", cursor: "pointer", background: "rgba(232, 236, 244, 0.06)", textDecoration: "line-through", boxSizing: "border-box", flex: "0 0 auto" },
  footChipSynthetic: { fontFamily: "'IBM Plex Mono', ui-monospace, monospace", fontSize: 10, lineHeight: 1.3, padding: "1px 4px", border: "1px dashed rgba(232, 236, 244, 0.45)", borderRadius: 4, color: "#e8ecf4", cursor: "pointer", background: "transparent", display: "inline-flex", alignItems: "center", gap: 4, flex: "0 0 auto" },
  addFootBtn: { fontSize: 10.5, padding: "2px 8px", border: "1px dashed rgba(232, 236, 244, 0.45)", borderRadius: 10, color: "rgba(232, 236, 244, 0.72)", cursor: "pointer", background: "transparent" },
  lineControls: { display: "flex", gap: 14, alignItems: "center", marginTop: 10, flexWrap: "wrap" },
  toggle: { fontSize: 11, color: "rgba(232, 236, 244, 0.72)", cursor: "pointer", display: "flex", alignItems: "center", gap: 5 },
  phenomList: { display: "flex", gap: 6, flexWrap: "wrap", marginTop: 8 },
  chip: { fontSize: 10.5, padding: "2px 8px", borderRadius: 10, background: "rgba(30, 176, 185, 0.14)", color: "#1EB0B9", display: "inline-flex", alignItems: "center", gap: 5 },
  chipX: { background: "none", border: "none", color: "rgba(232, 236, 244, 0.72)", padding: 0, fontSize: 12, cursor: "pointer" },
  linkBar: { position: "fixed", bottom: 16, left: "50%", transform: "translateX(-50%)", background: "#121a2b", color: "#e8ecf4", padding: "8px 12px", borderRadius: 4, display: "flex", gap: 8, alignItems: "center", fontFamily: "'IBM Plex Mono', monospace", fontSize: 12, zIndex: 100, flexWrap: "wrap", maxWidth: "92vw", justifyContent: "center", border: "1px solid rgba(30, 176, 185, 0.35)" },
  linkBarSelect: { width: "auto", padding: "4px 6px", background: "#0c1220", color: "#e8ecf4", border: "1px solid rgba(30, 176, 185, 0.35)" },
  linkBarInput: { width: 110, padding: "4px 6px", background: "#0c1220", color: "#e8ecf4", border: "1px solid rgba(30, 176, 185, 0.35)" },
  linkBarInputWide: { width: 280, padding: "4px 6px", background: "#0c1220", color: "#e8ecf4", border: "1px solid rgba(30, 176, 185, 0.35)" },
  figureSelectedSyl: { background: "rgba(30, 176, 185, 0.38)", boxShadow: "inset 0 -2px 0 #1EB0B9", borderRadius: 2 },
  linkBarBtn: { padding: "4px 10px", background: "#233b74", color: "#f4f7fb", border: "none", borderRadius: 2, cursor: "pointer" },
  linkBarBtnSecondary: { padding: "4px 10px", background: "transparent", border: "1px solid rgba(232, 236, 244, 0.45)", color: "#e8ecf4", borderRadius: 2, cursor: "pointer" },
  stickySave: {
    position: "sticky",
    bottom: 0,
    zIndex: 25,
    display: "flex",
    gap: 8,
    alignItems: "center",
    flexWrap: "wrap",
    background: "#0c1220",
    borderTop: "1px solid rgba(30, 176, 185, 0.25)",
    padding: "10px 0 8px",
    marginTop: 12,
  },
  footerPanel: {
    display: "flex",
    flexDirection: "column",
    alignItems: "stretch",
    gap: 8,
    border: "1px solid rgba(30, 176, 185, 0.28)",
    borderTop: "2px solid #233b74",
    padding: "18px 20px",
    marginBottom: 20,
    background: "rgba(18, 26, 43, 0.72)",
  },
  savedSelect: { flex: 1, minWidth: 140, fontFamily: "'IBM Plex Mono', monospace", fontSize: 13, padding: "7px 9px", border: "1px solid rgba(30, 176, 185, 0.28)", background: "#121a2b", color: "#e8ecf4", borderRadius: 2 },
};