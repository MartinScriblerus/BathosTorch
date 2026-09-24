import { useState, useEffect } from "react";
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

const METER_FULL_NAME:any = { iamb: "iambic", trochee: "trochaic", anapest: "anapestic", dactyl: "dactylic" };
const METER_CODE_FROM_FULL:any = { iambic: "iamb", trochaic: "trochee", anapestic: "anapest", dactylic: "dactyl" };
const METER_LENGTH_MAP:any = { 3: "trimeter", 4: "tetrameter", 5: "pentameter", 6: "hexameter", 7: "heptameter", 8: "octameter" };
const STORAGE_PREFIX:any = "scansion:";

// Line-level emphasis contour. This is deliberately NOT syllable metadata:
// it records the relative emphasis of the line's first and last metrical feet.
// rising = last foot more emphasized than first; falling = first more emphasized;
// level = no endpoint difference asserted.
const LINE_CONTOUR_CYCLE = ["level", "rising", "falling"];
const SPLIT_CONTOUR_CYCLE = ["level", "rising", "falling"];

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

export default function ScansionDesk() {
  const [poemIdInput, setPoemIdInput] = useState("");
  const [poemTextInput, setPoemTextInput] = useState("");
  const [dominantMeter, setDominantMeter] = useState("iamb");
  const footSize = FOOT_SIZE_FOR_METER[dominantMeter] || 2;

  const [poemId, setPoemId] = useState<string>("");
  /** Optional Sense motif for this poem — exports Ask↔line stubs (channel:sense), not Sound links. */
  const [senseMotif, setSenseMotif] = useState<string>("");
  const [authorTag, setAuthorTag] = useState<string>("");
  const [corpusScope, setCorpusScope] = useState<"primary" | "external">("external");
  const [lines, setLines] = useState<any>([]);
  const [links, setLinks] = useState<any>([]);
  const [mode, setMode] = useState<any>("stress");
  const [linkSelection, setLinkSelection] = useState<any>([]);
  const [linkType, setLinkType] = useState<string>("internal_rhyme");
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
    try {
      const raw = localStorage.getItem(STORAGE_PREFIX + "corpus:master");
      setCorpus(raw ? JSON.parse(raw) : {});
    } catch (e) {
      setCorpus({});
    }
    refreshSavedKeys();
  }, []);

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
    const json = Object.values(corpus);
    console.log("GOT JSON? ", json);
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

  // Contour is line-level. A line can have either one contour, or two contours
  // separated by a marked caesura. In split mode, `cutoff` is the syllable index
  // immediately before the caesura; `before` and `after` describe the emphasis
  // movement on the two sides independently.
  function normalizeContour(line:any) {
    if (line.contour && typeof line.contour === "object") {
      return {
        type: line.contour.type === "split" ? "split" : "whole",
        value: line.contour.value || "level",
        cutoff: typeof line.contour.cutoff === "number" ? line.contour.cutoff : null,
        before: line.contour.before || "level",
        after: line.contour.after || "level",
      };
    }
    const legacy = line.contour || "level";
    return { type: "whole", value: legacy, cutoff: null, before: "level", after: "level" };
  }

  function cycleLineContour(lineId:any) {
    updateLine(lineId, (line:any) => {
      const c = normalizeContour(line);
      const i = LINE_CONTOUR_CYCLE.indexOf(c.value);
      line.contour = { ...c, type: "whole", value: LINE_CONTOUR_CYCLE[(i + 1) % LINE_CONTOUR_CYCLE.length], cutoff: null };
    });
  }

  function toggleContourCutoff(lineId:any, gapAfterIndex:any) {
    updateLine(lineId, (line:any) => {
      const caesura = (line.caesura || []).find((c:any) => c.after === gapAfterIndex);
      if (!caesura) return;
      const c = normalizeContour(line);
      if (c.type === "split" && c.cutoff === gapAfterIndex) {
        line.contour = { ...c, type: "whole", cutoff: null };
      } else {
        line.contour = {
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
      // Contour is line-level, so syllable clicks do nothing here. The line control
      // below changes the contour; a marked caesura gap sets the split cutoff.
      return;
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
  function overrideFoot(lineId:any, footIndex:any, currentFootType:any, dir: 1 | -1 = 1) {
    if (currentFootType === "removed") return; // use the dedicated remove/restore toggle instead
    updateLine(lineId, (line:any) => {
      const cur = FOOT_CYCLE_ORDER.indexOf(currentFootType);
      const start = cur < 0 ? 0 : cur;
      const next = FOOT_CYCLE_ORDER[(start + dir + FOOT_CYCLE_ORDER.length) % FOOT_CYCLE_ORDER.length];
      line.footOverrides[footIndex] = next;
      // repaint immediately so a freshly-chosen label never sits on top of stale
      // marks — this is what was missing before: a label change never touched the
      // actual stress bits underneath it
      paintFootPattern(line, footSize, footIndex, next);
    });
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

  function commitLink() {
    if (linkSelection.length < 2) return;
    const lineIndexOf = (id:any) => lines.findIndex((l:any) => l.id === id);
    const indices = linkSelection.map((s:any) => lineIndexOf(s.lineId));
    const distance = Math.max(...indices) - Math.min(...indices);
    setLinks((prev:any) => [
      ...prev,
      {
        id: "link_" + String(prev.length + 1).padStart(3, "0"),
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

  function buildExportObjects() {
    const out:any = [];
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
        contour: normalizeContour(line),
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
        out.push({
          record_type: "link",
          id: "link_enj_" + line.id,
          type: "enjambment",
          spans: [
            { line_id: line.id, position: syllableCount, sound: null },
            { line_id: line.nextLineId, position: 1, sound: null },
          ],
          distance_lines: 1,
        });
      }
    });
    links.forEach((l:any) => out.push({ record_type: "link", ...l }));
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
      spans: f.spans,
      distance_lines: f.distance_lines,
    }));
    // Sense gold stubs — separate channel from Sound links; human motif only.
    const motif = (senseMotif || "").trim();
    if (motif) {
      lines.forEach((line: any) => {
        const text = (line.text || "").trim();
        if (!text) return;
        out.push({
          record_type: "sense_pair",
          pair_type: "positive",
          channel: "sense",
          relation: "similar",
          motif,
          line_text: text,
          poem_id: line.poemId || poemId,
          line_id: line.id,
          author: (authorTag || "").trim() || null,
          corpus: corpusScope,
          work: poemId || null,
        });
      });
    }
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
        contour: (() => {
          const c = r.contour || r.line_contour || "level";
          if (typeof c === "object") return {
            type: c.type === "split" ? "split" : "whole",
            value: c.value || "level",
            cutoff: typeof c.cutoff === "number" ? c.cutoff : null,
            before: c.before || "level",
            after: c.after || "level",
          };
          return c;
        })(),
        importMismatch: mismatchNote,
      };
    });

    const nonEnjLinks = linkRecords.filter((l:any) => l.type !== "enjambment");
    const importedFigures = figureRecords.map((f:any) => ({
      id: f.id,
      technique: f.technique || "",
      a: f.comparison?.a || "",
      b: f.comparison?.b || "",
      aPrime: f.comparison?.a_prime || "",
      bPrime: f.comparison?.b_prime || "",
      spans: f.spans || [],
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
      setCorpusStatus("Added " + Object.keys(byPoem).length + " poem(s).");
    } catch (e) {
      setCorpusStatus("Save error.");
    }
  }

  function exportCorpus() {
    const all = Object.values(corpus).flat();
    if (!all.length) {
      setCorpusStatus("Corpus is empty — add a poem first.");
      return;
    }
    downloadJsonl(all, "corpus.jsonl");
  }

  const corpusPoemCount: number = Object.keys(corpus).length;
  const corpusRecordCount: number = Object.values(corpus).reduce(
    (sum: number, arr: any[]) => sum + arr.length,
    0
  );
  const MODE_HINTS: any = {
    stress: "Every syllable starts pre-marked to the dominant meter. Click one only to flip it — that both corrects it and marks it as human-reviewed (shown solid instead of faded). If it's part of an elided pair, both syllables flip together. If a whole line's guess is already right, check \"line OK as marked\" below it instead of clicking every syllable.",
    caesura: "Click the small gap between two syllables to cycle: none \u2192 weak \u2192 medial \u2192 strong.",
    elide: "Click the gap between two syllables (even across a word boundary) to mark them as eliding into a single metrical beat — e.g. synalepha. Click the same gap again to undo. Elided syllables still both appear in the text; they just count as one beat when feet are built.",
    contour: "Contour is line-level. Use the line control for whole-line emphasis. For a mid-line turn, first mark a caesura, then click that caesura gap in Contour mode to make it the cutoff. The two sides can then be marked independently as rising, falling, or level.",
    link: "Click any number of syllables — in one line or scattered across several (a couplet, an internal echo, a consonance or assonance chain running through the passage) — then name the shared sound below and add the link. Same mechanism for rhyme, echo, consonance, and assonance; only the type and how many points you pick differ.",
    reshape: "Edit syllable boundaries without changing the printed word. Use ←/→ at a boundary to shift one letter, Merge to collapse two syllables (e.g. Al-pes → Alpes), or click a syllable to edit the breaks directly. Then use Re-guess line when you want meter/stress regenerated from the new syllable count.",
    figure: "Click any number of syllables — in one line or scattered across several — to mark the span a figure of speech covers, then name the technique below. Comparison is optional and one line of shorthand: \"grief > storm\", or \"grief > storm || calm > sea\" for a parallel/extended mapping. The technique label alone is enough to log a figure; spans and comparison can both be left blank.",
  };

  return (
    <div style={styles.wrap}>
      {lines.length > 0 && (
        <div style={styles.panelFixed}>
          <p >Annotation mode 
            {/* — click syllables or gaps below */}
            </p>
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
                {m === "link" ? "Link sound" : m === "reshape" ? "Syllables" : m === "figure" ? "Figurative lang." : m.charAt(0).toUpperCase() + m.slice(1)}
              </button>
            ))}
          </div>
          <p style={styles.modeHint}>{MODE_HINTS[mode]}</p>
        </div>
      )}

      <style>{CSS_VARS}</style>
      <h1 style={styles.h1}>Scansion desk</h1>
      <button style={{background: "black", color: "white", fontSize: 11, padding: "8px 12px", cursor: "pointer"}} onClick={viewCurrentJson}>View Curr JSON</button>
      {/* <p style={styles.subhead}>
        Paste a poem — every syllable pre-marks to the dominant meter as a low-confidence guess. Click only the
        syllables that are actual substitutions; regular feet need no clicks at all — or check "line OK as marked"
        on a line whose whole guess is already right. Faded marks = still just a guess; solid marks = reviewed.
        Foot chips cycle through detected type \u2192 irregular \u2192 catalectic \u2192 hypermetric \u2192 removed; use
        "+ add foot" for a line that's short a whole foot. Switch to Elide to mark two syllables collapsing into
        one metrical beat.
      </p> */}

      <div style={styles.panel}>
        <p style={styles.panelTitle}>Load a poem</p>
        <div style={styles.row}>
          <div style={styles.field}>
            <label style={styles.label}>Poem id (slug, no spaces)</label>
            <input
              style={styles.input}
              type="text"
              value={poemIdInput}
              onChange={(e) => setPoemIdInput(e.target.value)}
              placeholder="e.g. addison_campaign"
            />
          </div>
          <div style={styles.field}>
            <label style={styles.label}>Dominant meter</label>
            <select style={styles.input} value={dominantMeter} onChange={(e) => setDominantMeter(e.target.value)}>
              <option value="iamb">Iambic (duple)</option>
              <option value="trochee">Trochaic (duple)</option>
              <option value="anapest">Anapestic (triple)</option>
              <option value="dactyl">Dactylic (triple)</option>
            </select>
          </div>
        </div>
        <label style={styles.label}>Lines (one verse line per line; blank line = stanza break)</label>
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
        <div style={{ ...styles.row, marginTop: 10 }}>
          <div style={styles.field}>
            <label style={styles.label}>Sense motif (optional)</label>
            <input
              style={styles.input}
              type="text"
              value={senseMotif}
              onChange={(e) => setSenseMotif(e.target.value)}
              placeholder="e.g. pride — tags every line as Sense gold on export"
            />
          </div>
          <div style={styles.field}>
            <label style={styles.label}>Author tag</label>
            <input
              style={styles.input}
              type="text"
              value={authorTag}
              onChange={(e) => setAuthorTag(e.target.value)}
              placeholder="e.g. Pope"
            />
          </div>
          <div style={styles.field}>
            <label style={styles.label}>Sense corpus scope</label>
            <select
              style={styles.input}
              value={corpusScope}
              onChange={(e) =>
                setCorpusScope(e.target.value === "primary" ? "primary" : "external")
              }
            >
              <option value="external">external (not in Ask dump)</option>
              <option value="primary">primary (searchable corpus)</option>
            </select>
          </div>
        </div>
        <p style={styles.modeHint}>
          Sense motifs export as channel:sense pairs — separate from Sound rhyme/echo links.
          Prefer primary only when lines exist in the Research Postgres dump.
        </p>
      </div>

      <div style={styles.panel}>
        <p style={styles.panelTitle}>Import existing jsonl</p>
        <p style={styles.modeHint}>
          Feed in a file this tool exported earlier (or one shaped like it) to resume work or recover from a stuck
          session. Text is re-tokenized fresh; stored feet are overlaid as far as they line up, and only the part
          that doesn't gets reset to the meter guess — flagged on the line itself, fixable with the ± foot controls.
          Catalectic/hypermetric/removed/synthetic foot classifications, elisions, line-level contour, and figurative
          language entries are always restored.
        </p>
        <div style={styles.btnRow}>
          <input type="file" accept=".jsonl,.txt" style={{background: "black", color: "white", padding: "8px 6px", cursor: "pointer"}} onChange={handleImportFile} />
        </div>
        <textarea
          style={{ ...styles.textarea, minHeight: 80, marginTop: 10 }}
          value={importText}
          onChange={(e) => setImportText(e.target.value)}
          placeholder="…or paste jsonl content directly here"
        />
        <div style={styles.btnRow}>
          <button style={styles.buttonSecondary} onClick={() => importText.trim() && importJsonl(importText)}>
            Import pasted text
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

      {lines.length === 0 && <div style={styles.empty}>No poem loaded yet.</div>}

      {lines.map((line: any) => {
        const flat = flatSyllables(line);
        const feet = computeFeet(line, footSize, dominantMeter);
        const lineReviewed = flat.length > 0 && flat.every((item:any) => item.syl.confirmed);
        return (
          <div key={line.id} style={styles.lineBlock}>
            <div style={styles.lineMeta}>
              <span>#{line.positionInStanza}</span>
              <span>{line.id}</span>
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
                const flush = () => {
                  if (wordBuffer.length) {
                    if (nodes.length > 0) nodes.push(" ");
                    nodes.push(
                      <span key={"wg-" + currentWi} style={styles.wordGroup}>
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
                  const highlightColor = isLinkSelected ? "#E3CFA0" : isFigureSelected ? "#CFE0EE" : "transparent";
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
                      title={mode === "figure" ? (isFigureSelected ? "Selected for figurative-language annotation — click to remove" : "Select this syllable for figurative-language annotation") : undefined}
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
              const contourLabel = (v:any) => v === "rising" ? "↗ rising" : v === "falling" ? "↘ falling" : "↔ level";
              const cutoffCaesura = contour.type === "split"
                ? (line.caesura || []).find((c:any) => c.after === contour.cutoff)
                : null;
              return (
                <div style={styles.contourBar}>
                  {contour.type !== "split" ? (
                    <>
                      <button
                        type="button"
                        style={styles.contourBtn}
                        onClick={() => cycleLineContour(line.id)}
                        title="Cycle whole-line emphasis: level → rising (last foot more emphasized) → falling (first foot more emphasized)"
                      >
                        whole line: {contourLabel(contour.value)}
                      </button>
                      <span style={styles.contourHint}>
                        first foot ↔ last foot across {feet.length} foot{feet.length === 1 ? "" : "s"}; click a marked caesura to split
                      </span>
                    </>
                  ) : (
                    <>
                      <button
                        type="button"
                        style={styles.contourBtn}
                        onClick={() => cycleSplitContour(line.id, "before")}
                        title="Cycle the contour before the cutoff"
                      >
                        before cutoff: {contourLabel(contour.before)}
                      </button>
                      <button
                        type="button"
                        style={styles.contourBtn}
                        onClick={() => cycleSplitContour(line.id, "after")}
                        title="Cycle the contour after the cutoff"
                      >
                        after cutoff: {contourLabel(contour.after)}
                      </button>
                      <button
                        type="button"
                        style={styles.contourBtnSecondary}
                        onClick={() => contour.cutoff != null && toggleContourCutoff(line.id, contour.cutoff)}
                        title="Remove the contour cutoff and return to whole-line contour"
                      >
                        remove split
                      </button>
                      <span style={styles.contourHint}>
                        {cutoffCaesura ? `split at caesura after syllable ${contour.cutoff + 1}` : "split cutoff is no longer a marked caesura"}
                      </span>
                    </>
                  )}
                </div>
              );
            })()}

            <div style={styles.feetRow}>
              {feet.map((f) => (
                <span key={f.index} style={styles.footChipGroup}>
                  <span
                    style={
                      f.labelMismatch ? styles.footChipMismatch :
                      f.removed ? styles.footChipRemoved :
                      f.hypermetric ? styles.footChipHyper :
                      f.catalectic ? styles.footChipCatalectic :
                      f.substitution ? styles.footChipSub :
                      f.partial ? styles.footChipPartial :
                      f.reviewed ? styles.footChip : styles.footChipGuess
                    }
                    title={
                      f.labelMismatch ? "the marks under this foot don't actually match this label anymore — use ▶mark or ◀label to resync" :
                      f.removed ? "excluded from foot count — use the restore button to bring it back" :
                      f.hypermetric ? "extrametrical — click forward · shift/right-click back" :
                      f.catalectic ? "truncated foot — click forward · shift/right-click back" :
                      f.partial ? "short of a full foot — click to mark catalectic or hypermetric, or leave irregular" :
                      f.reviewed
                        ? "click → next foot · shift-click / right-click → previous (no full wrap penalty)"
                        : "still a guess — click a syllable above to review"
                    }
                    onClick={(e) =>
                      overrideFoot(line.id, f.index, f.footType, e.shiftKey ? -1 : 1)
                    }
                    onContextMenu={(e) => {
                      e.preventDefault();
                      overrideFoot(line.id, f.index, f.footType, -1);
                    }}
                  >
                    {f.labelMismatch ? "⚠ " : ""}{f.footType}
                  </span>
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
              ))}
              {(line.syntheticFeet || []).map((sf:any) => (
                <span
                  key={sf.id}
                  style={styles.footChipSynthetic}
                  title="synthetic foot — click → next · shift/right-click → previous"
                >
                  <span
                    onClick={(e) => cycleSyntheticFoot(line.id, sf.id, e.shiftKey ? -1 : 1)}
                    onContextMenu={(e) => {
                      e.preventDefault();
                      cycleSyntheticFoot(line.id, sf.id, -1);
                    }}
                  >
                    + {sf.footType}
                  </span>
                  <button style={styles.chipX} onClick={(e) => { e.stopPropagation(); removeSyntheticFoot(line.id, sf.id); }}>✕</button>
                </span>
              ))}
              <button style={styles.addFootBtn} onClick={() => addSyntheticFoot(line.id)}>+ add foot</button>
            </div>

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
            </div>

            {line.phenomena.length > 0 && (
              <div style={styles.phenomList}>
                {line.phenomena.map((p:any, pi:any) => (
                  <span key={pi} style={styles.chip}>
                    {p.type} · {p.detail?.sound || ""}
                    <button style={styles.chipX} onClick={() => removePhenomenon(line.id, pi)}>✕</button>
                  </span>
                ))}
              </div>
            )}
          </div>
        );
      })}

      {mode === "link" && linkSelection.length > 0 && (
        <div style={styles.linkBar}>
          <span>
            {linkSelection.length} syllable{linkSelection.length === 1 ? "" : "s"} selected
            {linkSelection.length === 1 ? " — pick at least one more" : ""}
          </span>
          <select style={styles.linkBarSelect} value={linkType} onChange={(e) => setLinkType(e.target.value)}>
            <option value="internal_rhyme">internal rhyme</option>
            <option value="echo">echo</option>
            <option value="consonance">consonance</option>
            <option value="assonance">assonance</option>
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
          <p style={styles.panelTitle}>Sound links (rhyme, echo, consonance, assonance)</p>
          {links.map((l:any, li:any) => (
            <span key={l.id} style={{ ...styles.chip, marginRight: 6 }}>
              {l.type}{l.spans[0]?.sound ? ` "${l.spans[0].sound}"` : ""}: {l.spans.map((s:any) => s.line_id).join(" → ")}
              <button style={styles.chipX} onClick={() => removeLink(li)}>✕</button>
            </span>
          ))}
        </div>
      )}

      {figures.length > 0 && (
        <div style={styles.panel}>
          <p style={styles.panelTitle}>Figurative language</p>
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
          <p style={styles.modeHint}>
            Mark stress, feet, caesura, and sound links above. Download JSONL, then open
            Train → Calibrate Sound → upload the file → Run calibration (API runs annotate +
            pair build + Sound blend). Smoke-test Sound there before you rely on Explore sound.
          </p>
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
        <p style={styles.panelTitle}>Corpus bag (many poems → one file)</p>
        <p style={styles.modeHint}>
          Add several poems, download one corpus.jsonl, then feed that file in Calibrate
          Sound (not a separate CLI step unless you prefer the command line).
        </p>
        <div style={styles.btnRow}>
          <button style={styles.button} onClick={addToCorpus}>
            Add loaded poem to corpus bag
          </button>
          <button
            style={styles.buttonSecondary}
            onClick={exportCorpus}
            title="Downloads corpus.jsonl to your Downloads folder"
          >
            Download corpus.jsonl
          </button>
          <span style={styles.status}>
            {corpusStatus ? `${corpusStatus} · ` : ""}{corpusPoemCount} poem(s) · {corpusRecordCount} record(s) in bag
          </span>
        </div>
      </div>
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
    fontSize: 13,
    color: syl.stressed ? "#7A2E2E" : "#55605B",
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
    background: "#A87B2E",
  };
}

const CSS_VARS = `
  @import url('https://fonts.googleapis.com/css2?family=Lora:ital,wght@0,400;0,500;0,600;1,400&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
`;

const styles:any = {
  wrap: { overflow: "visible", maxWidth: 760, margin: "0 auto", fontFamily: "'IBM Plex Mono', monospace", fontSize: 14, color: "#2B2620", padding: "24px 20px 80px", background: "#F1ECDE" },
  h1: { fontFamily: "'Lora', serif", fontWeight: 600, fontSize: 26, margin: "0 0 4px" },
  subhead: { color: "#6B6455", fontSize: 13, margin: "0 0 28px", maxWidth: "62ch" },
  panel: { border: "1px solid #E6DFCB", borderTop: "2px solid #2B2620", padding: "18px 20px", marginBottom: 20, background: "rgba(255,255,255,0.25)" },
  panelFixed: { position: "fixed", top: "0px", left: "78vw", background: "black", border: "1px solid #E6DFCB", borderTop: "2px solid #2B2620", padding: "24px", marginBottom: 20 },
  panelTitle: { fontSize: 11, textTransform: "uppercase", letterSpacing: "0.08em", color: "#6B6455", margin: "0 0 14px", borderBottom: "1px solid #E6DFCB", paddingBottom: 8 },
  row: { display: "flex", gap: 14, marginBottom: 12, flexWrap: "wrap" },
  field: { flex: 1, minWidth: 150 },
  label: { display: "block", fontSize: 12, color: "#6B6455", marginBottom: 4 },
  input: { width: "100%", fontFamily: "'IBM Plex Mono', monospace", fontSize: 13, padding: "7px 9px", border: "1px solid #E6DFCB", background: "#FBF9F2", color: "#2B2620", borderRadius: 2 },
  textarea: { width: "100%", minHeight: 130, fontFamily: "'IBM Plex Mono', monospace", fontSize: 13, padding: "7px 9px", border: "1px solid #E6DFCB", background: "#FBF9F2", color: "#2B2620", borderRadius: 2, lineHeight: 1.6 },
  btnRow: { display: "flex", gap: 8, flexWrap: "wrap", marginTop: 10, alignItems: "center" },
  button: { fontFamily: "'IBM Plex Mono', monospace", fontSize: 12, padding: "8px 14px", background: "#2B2620", color: "#F1ECDE", border: "none", borderRadius: 2, cursor: "pointer" },
  buttonSecondary: { fontFamily: "'IBM Plex Mono', monospace", fontSize: 12, padding: "8px 14px", background: "transparent", color: "#2B2620", border: "1px solid #6B6455", borderRadius: 2, cursor: "pointer" },
  status: { fontSize: 11.5, color: "#6B6455" },
  warningLine: { fontSize: 11, color: "#7A2E2E", padding: "3px 0" },
  lineWarning: { fontSize: 11, color: "#7A2E2E", background: "#F7ECEC", border: "1px solid #E7C9C9", borderRadius: 3, padding: "4px 8px", margin: "4px 0 8px", display: "flex", alignItems: "center", gap: 6, justifyContent: "space-between" },
  modeBar: { display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 10 },
  modeBtn: { background: "transparent", color: "#6B6455", border: "1px solid #E6DFCB", fontSize: 11, padding: "6px 11px", borderRadius: 2, cursor: "pointer", fontFamily: "'IBM Plex Mono', monospace" },
  modeBtnActive: { background: "#2B2620", color: "#F1ECDE", border: "1px solid #2B2620", fontSize: 11, padding: "6px 11px", borderRadius: 2, cursor: "pointer", fontFamily: "'IBM Plex Mono', monospace" },
  modeHint: { fontSize: 11.5, color: "#6B6455", fontStyle: "italic", margin: 0 },
  empty: { color: "#6B6455", fontStyle: "italic", fontSize: 13, padding: "30px 0", textAlign: "center" },
  lineBlock: { padding: "16px 4px 22px", borderBottom: "1px dashed #E6DFCB" },
  lineMeta: { display: "flex", justifyContent: "space-between", fontSize: 11, color: "#6B6455", marginBottom: 6 },
  verse: { fontFamily: "'Lora', serif", fontSize: 19, lineHeight: 2.5, display: "flex", flexWrap: "wrap", alignItems: "flex-end" },
  wordGroup: { display: "inline-flex", alignItems: "flex-end", marginRight: "0.45em" },
  gap: { display: "inline-block", width: 9, height: 26, cursor: "pointer", position: "relative", margin: "0 -1px" },
  contourCutoffGap: { borderLeft: "2px solid #35556E", borderRight: "2px solid #35556E", borderRadius: 2, background: "rgba(74,107,138,0.10)" },
  reshapeBoundary: { display: "inline-flex", alignItems: "center", gap: 1, margin: "0 1px", verticalAlign: "middle" },
  reshapeBtn: { fontFamily: "'IBM Plex Mono', monospace", fontSize: 9, lineHeight: 1, padding: "2px 3px", border: "1px solid #C6CFC8", background: "#FBF9F2", color: "#6B6455", borderRadius: 2, cursor: "pointer" },
  reshapeWord: { display: "inline-flex", alignItems: "flex-end", marginRight: "0.45em", borderBottom: "1px dotted #A87B2E" },
  elisionTie: { position: "absolute", top: -6, left: "50%", transform: "translateX(-50%)", fontSize: 13, color: "#4A6B8A", lineHeight: 1, pointerEvents: "none" },
  contourBar: { display: "flex", alignItems: "center", gap: 8, marginTop: 8, marginBottom: 3, flexWrap: "wrap" },
  contourBtn: { fontFamily: "'IBM Plex Mono', monospace", fontSize: 10.5, padding: "4px 8px", border: "1px solid #4A6B8A", borderRadius: 10, background: "#EAF0F5", color: "#35556E", cursor: "pointer" },
  contourBtnSecondary: { fontFamily: "'IBM Plex Mono', monospace", fontSize: 10.5, padding: "4px 8px", border: "1px solid #C6CFC8", borderRadius: 10, background: "transparent", color: "#6B6455", cursor: "pointer" },
  contourHint: { fontSize: 10.5, color: "#6B6455" },
  feetRow: { display: "flex", gap: 3, marginTop: 8, flexWrap: "wrap", alignItems: "center" },
  footChipGroup: { display: "inline-flex", alignItems: "center", gap: 2 },
  footRemoveBtn: { fontSize: 10, lineHeight: 1, padding: "2px 5px", border: "1px solid #C6CFC8", borderRadius: 8, background: "transparent", color: "#6B6455", cursor: "pointer" },
  footRestoreBtn: { fontSize: 10, lineHeight: 1, padding: "2px 5px", border: "1px solid #4A6B8A", borderRadius: 8, background: "#EAF0F5", color: "#4A6B8A", cursor: "pointer" },
  footChipMismatch: { fontSize: 10.5, padding: "2px 7px", border: "2px solid #B8860B", borderRadius: 10, color: "#8A6300", cursor: "pointer", background: "#FCF3D9", fontWeight: 600 },
  footSyncBtn: { fontSize: 9.5, lineHeight: 1, padding: "2px 5px", border: "1px solid #B8860B", borderRadius: 8, background: "#FCF3D9", color: "#8A6300", cursor: "pointer" },
  footChip: { fontSize: 10.5, padding: "2px 7px", border: "1px solid #C6CFC8", borderRadius: 10, color: "#55605B", cursor: "pointer", background: "#FBF9F2" },
  footChipSub: { fontSize: 10.5, padding: "2px 7px", border: "1px solid #7A2E2E", borderRadius: 10, color: "#7A2E2E", cursor: "pointer", background: "#F7ECEC" },
  footChipGuess: { fontSize: 10.5, padding: "2px 7px", border: "1px dashed #C6CFC8", borderRadius: 10, color: "#A39C89", cursor: "pointer", background: "transparent" },
  footChipPartial: { fontSize: 10.5, padding: "2px 7px", border: "1px dashed #A87B2E", borderRadius: 10, color: "#A87B2E", cursor: "pointer", background: "transparent" },
  footChipCatalectic: { fontSize: 10.5, padding: "2px 7px", border: "1px dashed #4A6B8A", borderRadius: 10, color: "#4A6B8A", cursor: "pointer", background: "#EAF0F5" },
  footChipHyper: { fontSize: 10.5, padding: "2px 7px", border: "1px solid #A87B2E", borderRadius: 10, color: "#A87B2E", cursor: "pointer", background: "#F7EEDD" },
  footChipRemoved: { fontSize: 10.5, padding: "2px 7px", border: "1px solid #A39C89", borderRadius: 10, color: "#A39C89", cursor: "pointer", background: "#EFEAE0", textDecoration: "line-through" },
  footChipSynthetic: { fontSize: 10.5, padding: "2px 4px 2px 7px", border: "1px dashed #55605B", borderRadius: 10, color: "#55605B", cursor: "pointer", background: "transparent", display: "inline-flex", alignItems: "center", gap: 4 },
  addFootBtn: { fontSize: 10.5, padding: "2px 8px", border: "1px dashed #6B6455", borderRadius: 10, color: "#6B6455", cursor: "pointer", background: "transparent" },
  lineControls: { display: "flex", gap: 14, alignItems: "center", marginTop: 10, flexWrap: "wrap" },
  toggle: { fontSize: 11, color: "#6B6455", cursor: "pointer", display: "flex", alignItems: "center", gap: 5 },
  phenomList: { display: "flex", gap: 6, flexWrap: "wrap", marginTop: 8 },
  chip: { fontSize: 10.5, padding: "2px 8px", borderRadius: 10, background: "#EFE6D2", color: "#6B6455", display: "inline-flex", alignItems: "center", gap: 5 },
  chipX: { background: "none", border: "none", color: "#6B6455", padding: 0, fontSize: 12, cursor: "pointer" },
  linkBar: { position: "fixed", bottom: 16, left: "50%", transform: "translateX(-50%)", background: "#2B2620", color: "#F1ECDE", padding: "8px 12px", borderRadius: 4, display: "flex", gap: 8, alignItems: "center", fontFamily: "'IBM Plex Mono', monospace", fontSize: 12, zIndex: 100, flexWrap: "wrap", maxWidth: "92vw", justifyContent: "center" },
  linkBarSelect: { width: "auto", padding: "4px 6px" },
  linkBarInput: { width: 110, padding: "4px 6px" },
  linkBarInputWide: { width: 280, padding: "4px 6px" },
  figureSelectedSyl: { background: "#CFE0EE", boxShadow: "inset 0 -2px 0 #4A6B8A", borderRadius: 2 },
  linkBarBtn: { padding: "4px 10px", background: "#F1ECDE", color: "#2B2620", border: "none", borderRadius: 2, cursor: "pointer" },
  linkBarBtnSecondary: { padding: "4px 10px", background: "transparent", border: "1px solid #F1ECDE", color: "#F1ECDE", borderRadius: 2, cursor: "pointer" },
  footerPanel: { display: "flex", gap: 10, flexWrap: "wrap", alignItems: "center", border: "1px solid #E6DFCB", borderTop: "2px solid #2B2620", padding: "18px 20px", marginBottom: 20, background: "rgba(255,255,255,0.25)" },
  savedSelect: { flex: 1, minWidth: 140, fontFamily: "'IBM Plex Mono', monospace", fontSize: 13, padding: "7px 9px", border: "1px solid #E6DFCB", background: "#FBF9F2", color: "#2B2620", borderRadius: 2 },
};