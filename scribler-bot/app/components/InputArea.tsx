import { useEffect, useRef, useState } from "react";
import { InputAreaProps, SenseQuery, SoundQuery } from "../constants";
import { estimateSyllables, buildSearchScope } from "../utils/utils";

const DEFAULT_LIMIT = 20;
type SearchMode = "sense" | "sound";
type RelationMode = "similar" | "opposite" | "orthogonal";

export default function InputArea(props: InputAreaProps) {
    const {
        currentSenseText,
        currentSoundText,
        availableSources,
        selectedWorks,
        handleSoundText,
        handleSenseText,
        getBySense,
        getBySound,
        startSpinner,
    } = props;

    const [mode, setMode] = useState<SearchMode>("sense");
    const textRef = useRef<HTMLTextAreaElement>(null);
    const estimatedSyllables = estimateSyllables(currentSoundText);
    const [maxLengthOverride, setMaxLengthOverride] = useState<number | null>(null);
    const [minLengthOverride, setMinLengthOverride] = useState<number | null>(null);
    const [relation, setRelation] = useState<RelationMode>("similar");

    const scope = buildSearchScope(availableSources, selectedWorks);
    const isSense = mode === "sense";

    useEffect(() => {
        textRef.current?.focus();
    }, [mode]);

    const focusTextarea = () => {
        textRef.current?.focus();
    };

    const runSense = () => {
        console.log("RUN SENSE ??>> ", currentSenseText.trim());
        const query = currentSenseText.trim();
        if (!query) return;
        startSpinner();
        const data: SenseQuery = {
            query,
            limit: DEFAULT_LIMIT,
            relation,
            ...scope,
        };
        getBySense(data);
    };

    const runSound = () => {
        const query = currentSoundText.trim();
        if (!query) return;
        startSpinner();
        const data: SoundQuery = {
            query,
            limit: DEFAULT_LIMIT,
            relation,
            ...scope,
            ...(minLengthOverride ? { min_syllables: minLengthOverride } : {}),
            ...(maxLengthOverride ? { max_syllables: maxLengthOverride } : {}),
        };
        getBySound(data);
    };

    return (
        <div
            className="flex flex-col w-full shrink-0"
            onMouseDown={(e) => {
                // Click empty panel chrome → focus the box; leave real controls alone.
                const tag = (e.target as HTMLElement).tagName;
                if (
                    tag === "TEXTAREA" ||
                    tag === "INPUT" ||
                    tag === "SELECT" ||
                    tag === "BUTTON" ||
                    tag === "OPTION"
                ) {
                    return;
                }
                requestAnimationFrame(focusTextarea);
            }}
        >
            <div className="flex w-[100%] mt-2 overflow-hidden rounded border border-zinc-500">
                <button
                    type="button"
                    className="flex-1 min-h-[32px] text-sm"
                    style={{
                        background: isSense ? "purple" : "transparent",
                        color: isSense ? "rgba(255,255,255,.92)" : "inherit",
                        cursor: "pointer",
                    }}
                    onClick={() => setMode("sense")}
                >
                    Sense
                </button>
                <button
                    type="button"
                    className="flex-1 min-h-[32px] text-sm"
                    style={{
                        background: !isSense ? "royalblue" : "transparent",
                        color: !isSense ? "rgba(255,255,255,.92)" : "inherit",
                        cursor: "pointer",
                    }}
                    onClick={() => setMode("sound")}
                >
                    Sound
                </button>
            </div>
            <label className="flex items-center gap-2 text-xs mt-2">
                <span>Compare</span>
                <select
                    className="text-xs border border-zinc-500 rounded px-1 py-1 bg-transparent"
                    value={relation}
                    onChange={(e) => setRelation(e.target.value as RelationMode)}
                >
                    <option value="similar">Similar</option>
                    <option value="opposite">Opposite</option>
                    <option value="orthogonal">Orthogonal</option>
                </select>
            </label>
            {!isSense ? (
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs mt-2">
                <label className="flex items-center gap-2">
                    <span>Min length</span>
                    <input
                        type="number"
                        min={1}
                        className="w-14 text-xs"
                        value={minLengthOverride ?? ""}
                        placeholder={
                            estimatedSyllables >= 4
                                ? String(Math.max(1, estimatedSyllables - 2))
                                : "auto"
                        }
                        onChange={(e) => {
                            if (e.target.value === "") {
                                setMinLengthOverride(null);
                                return;
                            }
                            setMinLengthOverride(Number(e.target.value));
                        }}
                    />
                </label>
                <label className="flex items-center gap-2">
                    <span>Max length</span>
                    <input
                        type="number"
                        min={1}
                        className="w-14 text-xs"
                        value={maxLengthOverride ?? ""}
                        placeholder={estimatedSyllables ? String(estimatedSyllables + 2) : "auto"}
                        onChange={(e) => {
                            if (e.target.value === "") {
                                setMaxLengthOverride(null);
                                return;
                            }
                            setMaxLengthOverride(Number(e.target.value));
                        }}
                    />
                </label>
                <span className="opacity-70">
                    {minLengthOverride === null && maxLengthOverride === null
                        ? estimatedSyllables
                            ? `auto ~${Math.max(1, estimatedSyllables - 2)}–${estimatedSyllables + 2} syllables`
                            : "auto from your line"
                        : "custom syllable band"}
                </span>
            </div>
            ) : null}

            {isSense ? (
                <>
                    <textarea
                        ref={textRef}
                        className="min-h-[128px] mt-2"
                        placeholder="Search by sense"
                        value={currentSenseText}
                        onChange={(e) => handleSenseText(e.target.value)}
                        onKeyDown={(e) => {
                            if (e.key === "Enter" && !e.shiftKey) {
                                e.preventDefault();
                                runSense();
                            }
                        }}
                    ></textarea>
                    <button
                        className="px-2 min-h-[32px] mb-2 mt-2"
                        style={{
                            background: "purple",
                            color: "rgba(255,255,255,.92)",
                            cursor: "pointer",
                        }}
                        onClick={runSense}
                    >
                        Get By Sense
                    </button>
                </>
            ) : (
                <>
                    <textarea
                        ref={textRef}
                        className="min-h-[128px] mt-2"
                        placeholder="Search by sound"
                        value={currentSoundText}
                        onChange={(e) => handleSoundText(e.target.value)}
                        onKeyDown={(e) => {
                            if (e.key === "Enter" && !e.shiftKey) {
                                e.preventDefault();
                                runSound();
                            }
                        }}
                    ></textarea>
                    <button
                        className="px-2 min-h-[32px] mb-2 mt-2"
                        style={{
                            background: "royalblue",
                            color: "rgba(255,255,255,.92)",
                            cursor: "pointer",
                        }}
                        onClick={runSound}
                    >
                        Get By Sound
                    </button>
                </>
            )}
        </div>
    )
}
