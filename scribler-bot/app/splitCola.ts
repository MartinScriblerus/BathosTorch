/** Clause-segment prose for Sound drag windows. Mirrors backend split_cola. */

const STRONG = /(?<=[;:.!?])\s+|(?<=—)\s*|(?<=--)\s+/;
const PIVOT = /(?<=,)(?=\s+(?:and|but|or|nor|yet|for|while|whereas)\b)/i;
const LIST_PREFIX =
    /^(?:\d+(?:st|nd|rd|th|dly)\.?|(?:firstly|secondly|thirdly|fourthly|fifthly|first|second|third|fourth|fifth)\s*[,.]|chap(?:ter)?\.?)\s+/i;

function colaWordCount(text: string): number {
    return (text.match(/[A-Za-z']+/g) || []).length;
}

function stripColaListPrefix(text: string): string {
    let raw = (text || "").trim();
    let prev = "";
    while (raw && raw !== prev) {
        prev = raw;
        const next = raw.replace(LIST_PREFIX, "").trim();
        if (!next) return raw;
        raw = next;
    }
    return raw;
}

export function splitCola(text: string): string[] {
    const raw = (text || "").replace(/\s+/g, " ").trim();
    if (!raw) return [];
    const parts = raw
        .split(STRONG)
        .map((part) => part.trim())
        .filter(Boolean);
    const expanded: string[] = [];
    for (const part of parts) {
        if (colaWordCount(part) > 14) {
            const bits = part
                .split(PIVOT)
                .map((bit) => bit.trim())
                .filter(Boolean);
            expanded.push(...(bits.length ? bits : [part]));
        } else {
            expanded.push(part);
        }
    }
    const merged: string[] = [];
    let carry = "";
    for (const part of expanded) {
        const piece = carry ? `${carry} ${part}`.trim() : part;
        if (colaWordCount(piece) < 4) {
            carry = piece;
            continue;
        }
        merged.push(piece);
        carry = "";
    }
    if (carry) {
        if (merged.length) merged[merged.length - 1] = `${merged[merged.length - 1]} ${carry}`.trim();
        else merged.push(carry);
    }
    return merged
        .map((part) => stripColaListPrefix(part) || part)
        .filter(Boolean);
}
