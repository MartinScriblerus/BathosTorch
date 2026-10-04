"use client";

const MARK_ORDER = [
    ["end_rhyme", "End rhyme"],
    ["feminine_rhyme", "Feminine rhyme"],
    ["semi_rhyme", "Semi-rhyme"],
    ["slant_rhyme", "Slant"],
    ["eye_rhyme", "Eye rhyme"],
    ["identical_rhyme", "Identical"],
    ["internal_rhyme", "Internal rhyme"],
    ["rhyme", "Rhyme"],
    ["echo", "Echo"],
    ["assonance", "Assonance"],
    ["consonance", "Consonance"],
    ["enjambment", "Run-on (checkbox)"],
    ["caesura", "Caesura"],
    ["feminine_ending", "Feminine ending"],
] as const;

const MIX_PARTS: { key: string; label: string }[] = [
    { key: "rhyme", label: "End rhyme" },
    { key: "internal_rhyme", label: "In-line sound" },
    { key: "partial_phone", label: "Shared phone" },
    { key: "meter", label: "Unique rhythm" },
];

function NumList({
    title,
    rows,
    suffix = "",
}: {
    title: string;
    rows: { label: string; n: number }[];
    suffix?: string;
}) {
    if (!rows.length) return null;
    return (
        <div>
            <p className="train-panel-kicker">{title}</p>
            <ul className="text-[0.72rem] leading-relaxed opacity-85">
                {rows.map((r) => (
                    <li key={r.label} className="flex justify-between gap-4 max-w-xs">
                        <span className="opacity-70">{r.label}</span>
                        <span>
                            {r.n}
                            {suffix}
                        </span>
                    </li>
                ))}
            </ul>
        </div>
    );
}

export function MarksBars({
    types,
    caesura = 0,
}: {
    types: Record<string, number>;
    caesura?: number;
}) {
    const bag = { ...types };
    if (caesura) bag.caesura = (bag.caesura || 0) + caesura;
    const rows = MARK_ORDER.map(([key, label]) => ({
        label,
        n: bag[key] || 0,
    })).filter((r) => r.n > 0);
    return <NumList title="Marks in this file" rows={rows} />;
}

export function MixBars({
    weights,
    title = "Sound mix",
}: {
    weights?: Record<string, number> | null;
    title?: string;
}) {
    if (!weights) return null;
    const rows = MIX_PARTS.map((p) => ({
        label: p.label,
        n: Math.round(Number(weights[p.key]) || 0),
    })).filter((r) => r.n > 0);
    return <NumList title={title} rows={rows} suffix="%" />;
}

export function mergeLinkTypes(parts: { types?: Record<string, number> }[]) {
    const out: Record<string, number> = {};
    for (const p of parts) {
        for (const [k, n] of Object.entries(p.types || {})) {
            out[k] = (out[k] || 0) + n;
        }
    }
    return out;
}
