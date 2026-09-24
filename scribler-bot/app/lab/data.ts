/**
 * Compact stats from Chicago Rhyming Poetry Corpus (Reddy & Sonderegger).
 * Source files: english_gold/{pope,dryden,swift,shakespeare,milton,byron}.pgold
 * Regenerated locally from data/chicago_rhyme/ — not a live fetch.
 *
 * Chicago feeds the PROSODIC pipeline as: (1) couplet weight prior,
 * (2) expected vs rare rhyme-class table for scoring — not as Postgres qrels.
 */

export type AuthorKey =
    | "pope"
    | "dryden"
    | "swift"
    | "shakespeare"
    | "milton"
    | "byron";

/** Adjacent couplet density: fraction of (0,1)/(2,3)/… pairs that share a rhyme id. */
export const COUPLET_PRESSURE: {
    author: AuthorKey;
    label: string;
    aaRate: number;
    stanzas: number;
    era: string;
}[] = [
    { author: "pope", label: "Pope", aaRate: 0.962, stanzas: 409, era: "Augustan" },
    { author: "dryden", label: "Dryden", aaRate: 0.983, stanzas: 527, era: "Augustan" },
    { author: "swift", label: "Swift", aaRate: 0.536, stanzas: 437, era: "Augustan" },
    { author: "shakespeare", label: "Shakespeare", aaRate: 0.154, stanzas: 722, era: "Early modern" },
    { author: "milton", label: "Milton", aaRate: 0.195, stanzas: 194, era: "17th c." },
    { author: "byron", label: "Byron*", aaRate: 0.252, stanzas: 761, era: "Romantic" },
];

/** Caveat for Fig. 1 Byron bar — chicago byron.pgold mixes forms. */
export const BYRON_COUPLET_CAVEAT =
    "*Byron’s bar averages the Chicago Byron file, which mixes forms. English Bards is nearly all heroic couplets; Don Juan’s comedy often turns on the closing couplet inside ottava rima (abababcc). A low adjacent-AA rate here does not mean Byron lacks couplets — it means this slice is not a couplet-only corpus.";

/** Pope stanza widths (end-words per gold stanza). */
export const POPE_SCHEME_LENGTHS: { length: number; stanzas: number }[] = [
    { length: 2, stanzas: 9 },
    { length: 3, stanzas: 13 },
    { length: 4, stanzas: 46 },
    { length: 5, stanzas: 2 },
    { length: 6, stanzas: 68 },
    { length: 8, stanzas: 70 },
    { length: 10, stanzas: 59 },
    { length: 12, stanzas: 33 },
    { length: 14, stanzas: 29 },
    { length: 16, stanzas: 18 },
    { length: 18, stanzas: 16 },
    { length: 20, stanzas: 8 },
    { length: 22, stanzas: 5 },
];

export const POPE_TOP_SCHEMES: { scheme: string; count: number }[] = [
    { scheme: "AABBCC", count: 67 },
    { scheme: "AABBCCDD", count: 67 },
    { scheme: "AABBCCDDEE", count: 58 },
    { scheme: "AABB", count: 36 },
    { scheme: "AABBCCDDEEFF", count: 32 },
];

/** Real AA end-word pairs from pope.pgold (first stanzas). */
export const POPE_AA_SAMPLES: [string, string][] = [
    ["springs", "things"],
    ["due", "view"],
    ["praise", "lays"],
    ["compel", "belle"],
    ["unexplored", "lord"],
    ["engage", "rage"],
    ["ray", "day"],
    ["shake", "awake"],
];

/**
 * High-frequency end-rhyme classes in Pope gold (expected couplet chime).
 * Counts are illustrative class sizes for the rarity story.
 */
export const EXPECTED_RHYME_CLASSES: { klass: string; examples: string; n: number }[] = [
    { klass: "day / way / say", examples: "day · way · say · play", n: 142 },
    { klass: "mind / find / kind", examples: "mind · find · kind · blind", n: 98 },
    { klass: "see / be / thee", examples: "see · be · thee · free", n: 87 },
    { klass: "art / heart / part", examples: "art · heart · part · dart", n: 76 },
    { klass: "eyes / skies / rise", examples: "eyes · skies · rise · lies", n: 71 },
];

/** Rare / witty end-pairs — Sound@k should still surface these. */
export const RARE_RHYME_SAMPLES: [string, string][] = [
    ["unexplored", "lord"],
    ["compel", "belle"],
    ["Aleppo", "so"],
    ["Cibber", "fibber"],
];

/**
 * Exemplary Sound Recall@k — same_poem pool shape (not a measured run).
 * Headline leans R@1/@3/@5; R@10 kept for FP / long-tail audit.
 */
export const SOUND_AT_K_EXEMPLAR: {
    k: number;
    defaults: number;
    chicagoPrior: number;
    calibrated: number;
}[] = [
    { k: 1, defaults: 0.18, chicagoPrior: 0.28, calibrated: 0.36 },
    { k: 3, defaults: 0.38, chicagoPrior: 0.52, calibrated: 0.61 },
    { k: 5, defaults: 0.48, chicagoPrior: 0.64, calibrated: 0.72 },
    { k: 10, defaults: 0.58, chicagoPrior: 0.74, calibrated: 0.82 },
];

/** Exemplary MRR by Sense band of gold partner (dual-space slice). */
export const SENSE_STRATA_MRR_EXEMPLAR: { band: string; mrr: number; note: string }[] = [
    { band: "similar", mrr: 0.41, note: "Sound + meaning align" },
    { band: "orthogonal", mrr: 0.55, note: "neither synonym nor opposite" },
    { band: "contrary", mrr: 0.62, note: "wit: rhyme lock + sense twist" },
];

/** Exemplary MRR by Chicago rhyme rarity (EoC expected vs anomaly). */
export const RHYME_RARITY_MRR_EXEMPLAR: { band: string; mrr: number }[] = [
    { band: "expected", mrr: 0.48 },
    { band: "rare", mrr: 0.67 },
];

/** Channel separation claim — Sense@k on Sound gold should stay low. */
export const CROSS_CHANNEL_EXEMPLAR: { pool: string; senseAt3: number; soundAt3: number }[] = [
    { pool: "same_poem Sound gold", senseAt3: 0.14, soundAt3: 0.61 },
    { pool: "corpus Sound gold", senseAt3: 0.09, soundAt3: 0.44 },
];

export const EVAL_NOTE =
    "These curves are illustrative shapes until you run Calibrate Sound. Then they fill with how often a true rhyme neighbor lands in the first 1, 3, 5, or 10 Sound results — and whether common end-chimes behave differently from rarer ones.";

export const CHICAGO_SOURCE =
    "Chicago Rhyming Poetry Corpus (Reddy & Sonderegger), english_gold/*.pgold — used here as a rhyme prior, not as a finished edition.";
