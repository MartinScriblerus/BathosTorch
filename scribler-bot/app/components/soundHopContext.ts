/** In-memory last Sound hop. Paired Review reads it; never writes localStorage. */

export type SoundHopForm = "verse" | "prose";

export type SoundHopContext = {
    ask: string;
    seed_line: string;
    seed_form: SoundHopForm;
    candidate_text: string;
    candidate_form: SoundHopForm;
    origin: "hot_sound";
    hop: number;
};

const WINDOW_KEY = "__scriblerSoundHopContext";

function readHop(): SoundHopContext | null {
    if (typeof window === "undefined") return lastHop;
    const stored = (window as Window & { [WINDOW_KEY]?: SoundHopContext | null })[
        WINDOW_KEY
    ];
    return stored ?? lastHop;
}

function writeHop(next: SoundHopContext | null): void {
    lastHop = next;
    if (typeof window === "undefined") return;
    (window as Window & { [WINDOW_KEY]?: SoundHopContext | null })[WINDOW_KEY] =
        next;
}

let lastHop: SoundHopContext | null = null;

export function rememberSoundHopContext(next: Partial<SoundHopContext> & {
    ask: string;
    seed_line: string;
    seed_form: SoundHopForm;
    hop: number;
}): void {
    const prev = readHop();
    writeHop({
        ask: (next.ask || prev?.ask || "").trim(),
        seed_line: next.seed_line.trim(),
        seed_form: next.seed_form,
        candidate_text: (
            next.candidate_text !== undefined
                ? next.candidate_text
                : prev?.candidate_text || ""
        ).trim(),
        candidate_form:
            next.candidate_form || prev?.candidate_form || "verse",
        origin: "hot_sound",
        hop: next.hop,
    });
}

export function rememberSoundHopCandidate(
    candidate_text: string,
    candidate_form: SoundHopForm,
): void {
    const prev = readHop();
    if (!prev) return;
    writeHop({
        ...prev,
        candidate_text: candidate_text.trim(),
        candidate_form,
    });
}

export function recalledSoundHopContext(): SoundHopContext | null {
    return readHop();
}
