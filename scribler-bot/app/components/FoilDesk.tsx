"use client";

/**
 * Contrary foil steering: one row per foil, with a connected Keep | Drop toggle.
 *
 * Nothing here pauses the search. Rows appear as `contrary_fan` streams in.
 * Act on them or ignore them; ignoring leaves the run exactly as it was.
 *
 * - Keep: pins the foil. A running search picks it up at its next roster step;
 *   a re-run searches it as given.
 * - Drop: bans the foil for THIS Ask (whole phrase), hides its lines now, and
 *   stops the running search from spending verify / retrieve time on it.
 * - Rows never disappear once seen. Order: Kept, then Open, then Dropped.
 * - Click the lit side again to undo. Neither lit = undecided = untouched.
 * - Every decision is logged (append-only). A reason is optional and can be
 *   typed later; it never blocks the search.
 *
 * Contrary only. The parent must not render this for Similar.
 * Styles: `.foil-desk*` in globals.css.
 */

import { useEffect, useMemo, useRef, useState } from "react";
import type { ContraryFanPath, CorpusAnchorLine } from "../constants";
import {
    addBan,
    annotateHitlEvent,
    clearBans,
    getBans,
    hitlAskKey,
    logHitlEvent,
    pushSteer,
    removeBan,
} from "../utils/hitlContrary";

/** Annotation labels offered after a Drop. Free strings; the pipeline never reads them. */
const REASON_CHIPS = [
    "off-axis",
    "too like the Ask",
    "not period",
    "not a word",
    "too general",
    "other",
];

type Props = {
    ask: string;
    paths: ContraryFanPath[];
    /** Candidates the system dropped. Keep rescues one; Drop confirms it. */
    rejected?: string[];
    /** Why the search rejected each of those, by lower-cased name. */
    rejectedWhy?: Record<string, string>;
    /** Soft Motif-name-only dominance watch (walk-back hint). */
    watch?: string | null;
    /** Archive lines invent used to ground this Ask's sense. */
    anchors?: CorpusAnchorLine[] | null;
    foilsTarget: number;
    threadId?: string;
    /** Called after any ban change so the parent can hide that foil's lines. */
    onBansChange?: (banned: string[]) => void;
    /** Search again for this Ask with these foils pinned. */
    onRerun: (locked: string[]) => void;
};

type Decision = "keep" | "drop" | null;

const norm = (s: string) => s.trim().replace(/[_\-/]+/g, " ").replace(/\s+/g, " ").toLowerCase();

/** Survive FoilDesk remount mid-Ask so Keep pins are not wiped to []. */
const lockedByAsk = new Map<string, string[]>();

export default function FoilDesk(props: Props) {
    const {
        ask,
        paths,
        rejected = [],
        rejectedWhy = {},
        watch = null,
        anchors = null,
        foilsTarget,
        threadId,
        onBansChange,
        onRerun,
    } = props;
    const askKey = hitlAskKey(ask);

    const [banned, setBanned] = useState<string[]>([]);
    const [locked, setLocked] = useState<string[]>(() => lockedByAsk.get(askKey) || []);
    const [dirty, setDirty] = useState(false);
    const [reasonFor, setReasonFor] = useState<string | null>(null);
    const [reasonText, setReasonText] = useState("");
    const eventIds = useRef<Record<string, string | null>>({});
    const firstSeen = useRef<Record<string, number>>({});

    // Remount mid-Ask restores Keep pins; a brand-new AskKey starts empty.
    useEffect(() => {
        const bans = getBans(ask);
        const pins = lockedByAsk.get(askKey) || [];
        setBanned(bans);
        setLocked(pins);
        setDirty(pins.length > 0);
        setReasonFor(null);
        onBansChange?.(bans);
        pushSteer(ask, bans, pins);
        eventIds.current = {};
        firstSeen.current = {};
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [askKey]);

    useEffect(() => {
        lockedByAsk.set(askKey, locked);
    }, [askKey, locked]);

    const bannedSet = useMemo(() => new Set(banned.map(norm)), [banned]);
    const lockedSet = useMemo(() => new Set(locked.map(norm)), [locked]);

    // Every foil seen for this Ask stays listed, so the desk never loses a
    // row when a later event carries a shorter roster. Seated beats rejected.
    const seenRows = useRef<Map<string, ContraryFanPath>>(new Map());
    const seenFor = useRef("");
    if (seenFor.current !== askKey) {
        seenFor.current = askKey;
        seenRows.current = new Map();
    }
    for (const p of paths) {
        if (p.pole) seenRows.current.set(norm(p.pole), p);
    }
    for (const w of rejected) {
        const k = norm(w);
        if (k && !seenRows.current.has(k)) {
            seenRows.current.set(k, {
                pole: w,
                factor: "",
                cap: null,
                held: 0,
                capped: false,
                origin: "system_rejected",
            });
        }
    }
    for (const w of banned) {
        const k = norm(w);
        if (k && !seenRows.current.has(k)) {
            seenRows.current.set(k, { pole: w, factor: "", cap: null, held: 0, capped: false });
        }
    }
    const rows = Array.from(seenRows.current.values());

    if (!rows.length) return null;

    const decisionOf = (p: ContraryFanPath): Decision =>
        bannedSet.has(norm(p.pole)) ? "drop" : lockedSet.has(norm(p.pole)) ? "keep" : null;

    const base = (p: ContraryFanPath) => {
        const k = norm(p.pole);
        if (!firstSeen.current[k]) firstSeen.current[k] = Date.now();
        return {
            ask,
            thread_id: threadId,
            concept: p.pole,
            contrast_axis: p.contrast_axis ?? null,
            rationale: p.contrast_sentence ?? null,
            cues: p.cues ?? [],
            source: p.origin ?? null,
            via: p.via ?? null,
            period_from: p.period_from ?? null,
            foils_target: foilsTarget,
            held_count: p.held,
            slot_index: Math.max(0, paths.findIndex((x) => norm(x.pole) === k)),
            decide_ms: Date.now() - firstSeen.current[k],
        };
    };

    const decide = async (p: ContraryFanPath, next: Decision) => {
        const k = norm(p.pole);
        const was = decisionOf(p);
        const nextBanned = next === "drop" ? addBan(ask, p.pole) : was === "drop" ? removeBan(ask, p.pole) : banned;
        const nextLocked =
            next === "keep"
                ? [...locked.filter((w) => norm(w) !== k), p.pole]
                : locked.filter((w) => norm(w) !== k);
        setBanned(nextBanned);
        setLocked(nextLocked);
        setDirty(true);
        pushSteer(ask, nextBanned, nextLocked, true);
        onBansChange?.(nextBanned);
        setReasonFor(next === "drop" ? p.pole : reasonFor && norm(reasonFor) === k ? null : reasonFor);
        setReasonText("");
        if (next === null) {
            // Taking a click back retracts it, so a mis-click leaves no label.
            if (was) {
                void logHitlEvent({
                    ...base(p),
                    action: "undo",
                    ref_event_id: eventIds.current[k] ?? undefined,
                    banned_foils_snapshot: nextBanned,
                    locked_foils_snapshot: nextLocked,
                });
            }
            return;
        }
        const id = await logHitlEvent({
            ...base(p),
            action: next === "keep" ? "lock_in" : "kick_out",
            banned_foils_snapshot: nextBanned,
            locked_foils_snapshot: nextLocked,
        });
        eventIds.current[k] = id;
    };

    const sendReason = async (tag?: string) => {
        if (!reasonFor) return;
        const id = eventIds.current[norm(reasonFor)];
        const text = reasonText.trim();
        if (id && (tag || text)) await annotateHitlEvent(id, ask, text, tag ? [tag] : []);
        if (tag || text) setReasonFor(null);
    };

    const resetAll = () => {
        clearBans(ask);
        setBanned([]);
        setDirty(true);
        onBansChange?.([]);
        pushSteer(ask, [], locked);
    };

    const keptRows = rows.filter((p) => decisionOf(p) === "keep");
    const droppedRows = rows.filter((p) => decisionOf(p) === "drop");
    // Open: seated foils (most lines first), then candidates the system dropped.
    const openRows = rows
        .filter((p) => decisionOf(p) === null)
        .sort(
            (a, b) =>
                Number(a.origin === "system_rejected") - Number(b.origin === "system_rejected") ||
                b.held - a.held
        );
    // Foils=N: Open (still seated) + explicit Keep. Dropped never count.
    // Human Keep of a system-rejected rescue still counts — that is a Keep.
    // Unkept system-rejected candidates stay out of the counter.
    const filledN = rows.filter((p) => {
        const d = decisionOf(p);
        if (d === "drop") return false;
        if (d === "keep") return true;
        if (p.origin === "system_rejected") return false;
        return true;
    }).length;
    const groups: Array<{ key: string; label: string; items: ContraryFanPath[] }> = [
        { key: "kept", label: "Kept", items: keptRows },
        { key: "open", label: "Open", items: openRows },
        { key: "dropped", label: "Dropped", items: droppedRows },
    ].filter((g) => g.items.length > 0);

    const renderRow = (p: ContraryFanPath) => {
        const d = decisionOf(p);
        const rejectedByRun = p.origin === "system_rejected";
        // One short reason, only when there is something to explain.
        const note = rejectedByRun
            ? rejectedWhy[p.pole.toLowerCase()] || "Rejected before search"
            : p.held === 0 && (p.flag || p.why)
              ? [p.flag, p.why ? `No lines held. ${p.why}` : ""].filter(Boolean).join(". ")
              : p.flag || "";
        const tip = [p.contrast_axis, p.origin, p.via, p.period_from ? `period of ${p.period_from}` : null]
            .filter(Boolean)
            .join(" · ");
        return (
            <tr
                key={norm(p.pole)}
                className={`foil-desk__row${d === "drop" ? " is-dropped" : ""}${rejectedByRun ? " is-rejected" : ""}`}
            >
                <td className="foil-desk__pole" title={tip || undefined}>
                    <span className="foil-desk__word">{p.pole}</span>
                    {note ? <span className="foil-desk__note">{note}</span> : null}
                </td>
                <td className="foil-desk__act">
                    <span className="foil-desk__seg" role="group" aria-label={`Keep or drop ${p.pole}`}>
                        <button
                            className={`foil-desk__opt foil-desk__opt--keep${d === "keep" ? " is-on" : ""}`}
                            aria-pressed={d === "keep"}
                            onClick={() => decide(p, d === "keep" ? null : "keep")}
                        >
                            Keep
                        </button>
                        <button
                            className={`foil-desk__opt foil-desk__opt--drop${d === "drop" ? " is-on" : ""}`}
                            aria-pressed={d === "drop"}
                            onClick={() => decide(p, d === "drop" ? null : "drop")}
                        >
                            Drop
                        </button>
                    </span>
                </td>
            </tr>
        );
    };

    return (
        <section className="foil-desk" aria-label={`Contrary foils for ${ask}`}>
            <header className="foil-desk__head">
                <span className="foil-desk__label">Foils</span>
                <span className="foil-desk__ask" title={ask}>
                    {ask}
                </span>
                <span
                    className="foil-desk__count"
                    title="Seated Motif foils (Open + Kept) of the number you asked for"
                >
                    {filledN}/{foilsTarget}
                </span>
                {banned.length > 1 ? (
                    <button className="foil-desk__link" onClick={resetAll}>
                        clear drops
                    </button>
                ) : null}
                {dirty ? (
                    <button className="foil-desk__go" onClick={() => onRerun(locked)}>
                        {locked.length ? `Search ${locked.length} kept only` : "Search again"}
                    </button>
                ) : null}
            </header>

            {watch ? (
                <p className="foil-desk__watch" role="status">
                    {watch}
                </p>
            ) : null}

            {anchors && anchors.length ? (
                <ol className="foil-desk__anchors" aria-label="Archive lines for this Ask">
                    {anchors.slice(0, 3).map((row, i) => (
                        <li key={`${i}-${row.text}`}>{row.text}</li>
                    ))}
                </ol>
            ) : null}

            <div className="foil-desk__scroll">
                <table className="foil-desk__table">
                    <thead>
                        <tr>
                            <th scope="col">Foil</th>
                            <th scope="col">Decide</th>
                        </tr>
                    </thead>
                    {groups.map((g) => (
                        <tbody key={g.key}>
                            <tr className="foil-desk__group">
                                <th colSpan={2} scope="rowgroup">
                                    {g.label} · {g.items.length}
                                </th>
                            </tr>
                            {g.items.map(renderRow)}
                        </tbody>
                    ))}
                </table>
            </div>

            {reasonFor ? (
                <div className="foil-desk__why">
                    <span className="foil-desk__whylabel">Why drop “{reasonFor}”?</span>
                    {REASON_CHIPS.map((c) => (
                        <button key={c} className="foil-desk__chip" onClick={() => sendReason(c)}>
                            {c}
                        </button>
                    ))}
                    <input
                        className="foil-desk__input"
                        value={reasonText}
                        onChange={(e) => setReasonText(e.target.value)}
                        onKeyDown={(e) => {
                            if (e.key === "Enter") void sendReason();
                        }}
                        placeholder="note"
                        aria-label="Reason note"
                    />
                    <button className="foil-desk__link" onClick={() => setReasonFor(null)}>
                        skip
                    </button>
                </div>
            ) : null}
        </section>
    );
}
