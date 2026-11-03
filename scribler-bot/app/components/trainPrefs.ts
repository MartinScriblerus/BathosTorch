/**
 * Calibrate / Research prefs in localStorage — kept separate so UI modules
 * can share Save-mix feedback without circular imports.
 */

export type TrainChannel = "sense" | "sound" | "both";

export type SoundWeightKey =
    | "rhyme"
    | "internal_rhyme"
    | "partial_phone"
    | "meter";

export type SoundWeights = Record<SoundWeightKey, number>;

/** Snapshot after Save mix — Research Explore can show which cues moved. */
export type LastMixSnapshot = {
    roundId: string;
    savedAt: string;
    weights: SoundWeights;
    previousWeights?: SoundWeights;
    /** Deltas (new − previous) for the four Save-mix families. */
    deltas?: Partial<SoundWeights>;
    seenInResearch?: boolean;
};

export type TrainPrefs = {
    channel: TrainChannel;
    axes: Record<string, boolean>;
    soundWeights: SoundWeights;
    exposeInResearch: boolean;
    ollamaMotifHud: boolean;
    /** Last ingested round id from the API */
    activeRoundId?: string;
    lastUpdated?: string;
    /** Most recent Save mix — for Explore feedback. */
    lastMix?: LastMixSnapshot;
};

export const TRAIN_PREFS_KEY = "scribler:train:prefs";

/** Legacy axis keys may still sit in localStorage; UI no longer edits them here. */
const DEFAULT_PREFS: TrainPrefs = {
    channel: "sound",
    axes: {},
    soundWeights: { rhyme: 40, internal_rhyme: 25, partial_phone: 20, meter: 15 },
    exposeInResearch: true,
    ollamaMotifHud: false,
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
            lastMix: parsed.lastMix || undefined,
        };
    } catch {
        return DEFAULT_PREFS;
    }
}

export function saveTrainPrefs(prefs: TrainPrefs) {
    const next = { ...prefs, lastUpdated: new Date().toISOString() };
    localStorage.setItem(TRAIN_PREFS_KEY, JSON.stringify(next));
    return next;
}

const WEIGHT_KEYS: SoundWeightKey[] = [
    "rhyme",
    "internal_rhyme",
    "partial_phone",
    "meter",
];

/** Persist Save-mix deltas so Research Explore can surface them. */
export function recordLastMix(
    weights: Partial<SoundWeights>,
    roundId: string,
): TrainPrefs {
    const prev = loadTrainPrefs();
    const nextWeights: SoundWeights = {
        rhyme: Number(weights.rhyme ?? prev.soundWeights.rhyme),
        internal_rhyme: Number(
            weights.internal_rhyme ?? prev.soundWeights.internal_rhyme ?? 0,
        ),
        partial_phone: Number(
            weights.partial_phone ?? prev.soundWeights.partial_phone,
        ),
        meter: Number(weights.meter ?? prev.soundWeights.meter),
    };
    const deltas: Partial<SoundWeights> = {};
    for (const k of WEIGHT_KEYS) {
        const d = nextWeights[k] - Number(prev.soundWeights[k] ?? 0);
        if (Math.abs(d) >= 0.5) deltas[k] = Math.round(d * 10) / 10;
    }
    return saveTrainPrefs({
        ...prev,
        activeRoundId: roundId || prev.activeRoundId,
        soundWeights: nextWeights,
        exposeInResearch: true,
        lastMix: {
            roundId: roundId || prev.activeRoundId || "active",
            savedAt: new Date().toISOString(),
            weights: nextWeights,
            previousWeights: { ...prev.soundWeights },
            deltas,
            seenInResearch: false,
        },
    });
}

/** Mark mix feedback as seen (after Explore or dismiss). */
export function markLastMixSeen(): void {
    const prev = loadTrainPrefs();
    if (!prev.lastMix || prev.lastMix.seenInResearch) return;
    saveTrainPrefs({
        ...prev,
        lastMix: { ...prev.lastMix, seenInResearch: true },
    });
}

const MIX_LABELS: Record<SoundWeightKey, string> = {
    rhyme: "end-rhyme",
    internal_rhyme: "in-line",
    partial_phone: "shared-phone",
    meter: "rhythm",
};

/** One-line summary of Save-mix track moves for Research. */
export function formatLastMixNote(mix?: LastMixSnapshot | null): string {
    if (!mix) return "";
    const parts: string[] = [];
    const deltas = mix.deltas || {};
    for (const k of WEIGHT_KEYS) {
        const d = deltas[k];
        if (d == null || d === 0) continue;
        const sign = d > 0 ? "+" : "";
        parts.push(`${MIX_LABELS[k]} ${sign}${d}`);
    }
    const head = parts.length
        ? `Your mix moved · ${parts.join(" · ")}`
        : `Your mix is live`;
    return `${head}${mix.roundId ? ` · ${mix.roundId}` : ""}`;
}
