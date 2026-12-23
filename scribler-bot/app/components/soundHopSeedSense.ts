/** In-memory Sound-card seed_sense. Not persisted; Paired Review reads it on save. */

export type SoundHopSeedSense =
    | "echoes_seed"
    | "contrasts_seed"
    | "different_theme"
    | null;

const byCandidate = new Map<string, Exclude<SoundHopSeedSense, null>>();

function keyOf(seedWindow: string, candidate: string): string {
    return `${seedWindow.trim()}::${candidate.trim()}`;
}

export function rememberSoundHopSeedSense(
    seedWindow: string,
    candidate: string,
    value: SoundHopSeedSense,
): void {
    const key = keyOf(seedWindow, candidate);
    if (!key.endsWith("::") && value) byCandidate.set(key, value);
    else byCandidate.delete(key);
}

export function recalledSoundHopSeedSense(
    seedWindow: string,
    candidate: string,
): SoundHopSeedSense {
    return byCandidate.get(keyOf(seedWindow, candidate)) ?? null;
}
