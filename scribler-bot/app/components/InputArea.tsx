import { useEffect, useRef, useState } from "react";
import {
    InputAreaProps,
    AskQuery,
    SoundQuery,
    SearchHit,
    SearchGlance,
    type CorpusAnchorLine,
    type SoundDeskActivity,
} from "../constants";
import { buildSearchScope } from "../utils/utils";
import SourcesArea from "./SourcesArea";
import FoilDesk from "./FoilDesk";
import { getBans } from "../utils/hitlContrary";
import { MotifHud, NotFollowedFeed, ResearchLiveDesk } from "./SimilarsArea";

type RelationMode = "similar" | "opposite" | "orthogonal";

const SIMILAR_DEFAULT = 0.40;
/** Motif foils Contrary aims to seat — matches backend `_CONTRARY_POLE_MIN`. */
const FOILS_DEFAULT = 3;

const RELATION_LABEL: Record<RelationMode, string> = {
    similar: "Similar",
    opposite: "Contrary",
    orthogonal: "Orthogonal",
};

/** Tab target after a search. Orthogonal offers Similar; the other two swap. */
function ghostRelation(from: RelationMode): RelationMode {
    if (from === "opposite") return "similar";
    if (from === "similar") return "opposite";
    return "similar";
}

export default function InputArea(props: InputAreaProps) {
    const tuneRef = useRef<HTMLDetailsElement>(null);
    const {
        currentAskText,
        availableSources,
        selectedWorks,
        handleAskText,
        getByAsk,
        getBySound,
        searchMode = "sense",
        soundQuery = "",
        soundError = null,
        soundMeta = null,
        onReturnToSense,
        showSpinner = false,
        searchPreview = "",
        searchProgress = null,
        askResult = null,
        liveResults = [],
        updateAvailableSources,
        updateSelectedWorks,
        onOpenFigures,
        onDismissHit,
        onSoundEchoes,
        onBridgeSense,
        hopStack,
        hopIndex,
        onHopSelect,
        askStallHint = null,
    } = props;

    const textRef = useRef<HTMLInputElement>(null);
    const [relation, setRelation] = useState<RelationMode>("similar");
    const [similarMin, setSimilarMin] = useState(SIMILAR_DEFAULT);
    const [foilMin, setFoilMin] = useState(FOILS_DEFAULT);
    /** Foils dropped for the current Ask (Contrary). Owned by FoilDesk. */
    const [bannedFoils, setBannedFoils] = useState<string[]>([]);
    const [resultLimit, setResultLimit] = useState(0);
    /** Last submitted Ask. Shown in the empty box until a character replaces it. */
    const [pendingAsk, setPendingAsk] = useState<{
        text: string;
        relation: RelationMode;
    } | null>(null);
    const [soundActivity, setSoundActivity] = useState<SoundDeskActivity | null>(null);
    /** Reader-selected corpus anchor (Contrary desk). */
    const [anchorIndex, setAnchorIndex] = useState(0);
    /** Foldable about — closed by default so it does not eat the desk; auto-folds on Search. */
    const [aboutOpen, setAboutOpen] = useState(false);
    const scope = buildSearchScope(availableSources, selectedWorks);
    const soundMode = searchMode === "sound";

    const askPlaceholder = "Search by keyword, phrase, or quotation…";
    const senseSearching = showSpinner && !soundMode;
    const askButton = senseSearching
        ? currentAskText.trim()
            ? "Search now"
            : "Searching…"
        : "Search";

    const liveSearching = Boolean(showSpinner || searchProgress);
    /** Exclude Matches by table+id when possible, else full first-line text. */
    const followedKeys = (() => {
        const hits = liveSearching
            ? liveResults
            : liveResults.length > 0
              ? liveResults
              : (askResult?.citations as SearchHit[] | undefined) || [];
        const ids = new Set<string>();
        const lines = new Set<string>();
        for (const h of hits) {
            if (h.table != null && h.id != null) ids.add(`${h.table}-${h.id}`);
            const line = (h.match_text || h.text || "").split("\n")[0].trim().toLowerCase();
            if (line) lines.add(line);
        }
        return { ids, lines };
    })();
    /** Live: true asides when present; else mid-search scoring pool (not drops). */
    const asideGlances = (
        liveSearching ? searchProgress?.glances || [] : askResult?.unfollowed || []
    ).filter((g) => {
        const text = (g?.text || "").trim();
        if (!text) return false;
        if (g.followed === true) return false;
        if (g.table != null && g.id != null && followedKeys.ids.has(`${g.table}-${g.id}`)) {
            return false;
        }
        return !followedKeys.lines.has(text.toLowerCase());
    });
    const scoringGlances = liveSearching
        ? (searchProgress?.scoring || []).filter((g) => {
              const text = (g?.text || "").trim();
              if (!text) return false;
              if (g.table != null && g.id != null && followedKeys.ids.has(`${g.table}-${g.id}`)) {
                  return false;
              }
              return !followedKeys.lines.has(text.toLowerCase());
          })
        : [];
    const feedMode: "aside" | "scoring" | "sound" = soundActivity
        ? "sound"
        : asideGlances.length > 0 || !liveSearching
          ? "aside"
          : "scoring";
    const feedGlances: SearchGlance[] =
        feedMode === "sound"
            ? soundActivity?.glances || []
            : feedMode === "aside"
              ? asideGlances
              : scoringGlances;
    const showNotFollowedPane =
        liveSearching ||
        Boolean(askResult) ||
        asideGlances.length > 0 ||
        scoringGlances.length > 0 ||
        Boolean(soundActivity);
    const asideSense =
        searchProgress?.sense_query ||
        askResult?.research_interest ||
        currentAskText ||
        "";

    const [showSpinnerPrev, setShowSpinnerPrev] = useState(showSpinner);
    if (showSpinner !== showSpinnerPrev) {
        setShowSpinnerPrev(showSpinner);
        if (showSpinner) setSoundActivity(null);
    }
    const [liveSearchingPrev, setLiveSearchingPrev] = useState(liveSearching);
    if (liveSearching !== liveSearchingPrev) {
        setLiveSearchingPrev(liveSearching);
        if (liveSearching) setAboutOpen(false);
    }

    useEffect(() => {
        textRef.current?.focus();
    }, []);

    useEffect(() => {
        if (currentAskText.trim()) {
            requestAnimationFrame(() => textRef.current?.focus());
        }
    }, [currentAskText]);

    const focusTextarea = () => {
        textRef.current?.focus();
    };

    const sourcesPane = (
        <div className="research-desk-sources">
            <SourcesArea
                availableSources={availableSources}
                selectedWorks={selectedWorks}
                updateAvailableSources={updateAvailableSources}
                updateSelectedWorks={updateSelectedWorks}
                sourcesLoadState={props.sourcesLoadState}
                sourcesLoadError={props.sourcesLoadError}
                onRetrySources={props.onRetrySources}
            />
        </div>
    );

    const ghost =
        pendingAsk && !currentAskText
            ? {
                  text: pendingAsk.text,
                  relation: ghostRelation(pendingAsk.relation),
              }
            : null;

    const acceptGhost = (next: RelationMode) => {
        if (!pendingAsk) return;
        setRelation(next);
        setPendingAsk(null);
        handleAskText(pendingAsk.text);
    };

    const testNoDoubleAsk = useRef(false);

    const runAsk = (
        overrideQuestion?: string,
        overrideRelation?: RelationMode,
        lockedPoles?: string[],
        opts?: { anchorIndex?: number }
    ) => {
        // Do not pass runAsk directly to onClick — React would send the event
        // as overrideQuestion (.trim is not a function).
        const raw =
            typeof overrideQuestion === "string" ? overrideQuestion : currentAskText;
        const question = String(raw ?? "").trim();
        if (!question) return;
        const rel = overrideRelation ?? relation;
        const nextAnchor =
            typeof opts?.anchorIndex === "number" ? opts.anchorIndex : anchorIndex;
        setAnchorIndex(nextAnchor);
        setPendingAsk({ text: question, relation: rel });
        handleAskText("");
        const data: AskQuery = {
            question,
            sense_query: question,
            relation: rel,
            similar_min: similarMin,
            contrary_pole_min: foilMin,
            result_limit: resultLimit > 0 ? resultLimit : null,
            sources: scope.sources,
            works: scope.works,
            // Always a new Search — never continue the prior thread (no stale holds).
            continue_thread: false,
            // Foils the reader kept: searched as given, not re-invented.
            ...(rel === "opposite" && lockedPoles?.length
                ? { contrary_poles: lockedPoles, contrary_fill: true }
                : {}),
            ...(rel === "opposite"
                ? { contrary_anchor_index: nextAnchor }
                : {}),
        };
        if (testNoDoubleAsk.current === false) {
            console.log("getting by ask!")
            testNoDoubleAsk.current = true;
            Promise.all([getByAsk(data)]).then(() => testNoDoubleAsk.current = false);
        } else {
            // getByAsk(data);
            console.log("NOT getting by ask");
        }
        requestAnimationFrame(focusTextarea);
    };

    const runSound = async () => {
        const query = currentAskText.trim();
        if (!query) return;
        const data: SoundQuery = {
            query,
            sources: scope.sources,
            works: scope.works,
            thorough: true,
            ...(resultLimit > 0 ? { limit: resultLimit } : {}),
        };
        await getBySound(data);
        requestAnimationFrame(focusTextarea);
    };

    /** Banner Re-run — restore cleared Ask box from pending / last result. */
    const retryAsk = () => {
        const question = (
            pendingAsk?.text ||
            askResult?.research_interest ||
            askResult?.sense_query ||
            currentAskText
        )?.toString().trim();
        if (!question) return;
        const rel =
            pendingAsk?.relation ||
            (askResult?.relation === "opposite" ||
            askResult?.relation === "orthogonal"
                ? askResult.relation
                : "similar");
        setRelation(rel);
        runAsk(question, rel);
    };

    // ---- Contrary foil steering (never rendered or applied for Similar) ----
    const deskRel = soundMode ? "similar" : pendingAsk?.relation || relation;
    const foilAsk = (
        pendingAsk?.text ||
        askResult?.research_interest ||
        searchProgress?.research_interest ||
        ""
    )
        .toString()
        .trim();
    const foilFan =
        deskRel === "opposite" && foilAsk
            ? (searchProgress?.contrary_fan ?? askResult?.contrary_fan) ?? null
            : null;
    const foilPaths = foilFan?.paths ?? [];
    // Keep FoilDesk mounted once this Ask has shown foils — a brief empty
    // fan used to unmount and wipe mid-Ask Keep pins.
    const foilDeskAskRef = useRef("");
    if (deskRel !== "opposite" || !foilAsk) {
        foilDeskAskRef.current = "";
    } else if (foilPaths.length > 0 || (foilFan?.dropped?.length ?? 0) > 0) {
        foilDeskAskRef.current = foilAsk;
    } else if (foilDeskAskRef.current && foilDeskAskRef.current !== foilAsk) {
        // Switched Ask text before the new fan arrived — hide old desk.
        foilDeskAskRef.current = "";
    }
    // Read this Ask's own bans each render (bannedFoils only triggers the
    // re-render), so a previous Ask's bans can never hide this Ask's lines.
    void bannedFoils;
    const bannedKeys = new Set(
        (deskRel === "opposite" && foilAsk ? getBans(foilAsk) : []).map((w) =>
            w.trim().replace(/[_\-/]+/g, " ").replace(/\s+/g, " ").toLowerCase()
        )
    );
    const poleKey = (w: unknown) =>
        String(w ?? "").trim().replace(/[_\-/]+/g, " ").replace(/\s+/g, " ").toLowerCase();
    /** Hide lines whose only foils were dropped. Whole-phrase match, Contrary only. */
    const hideBanned = (hits: SearchHit[]): SearchHit[] => {
        if (deskRel !== "opposite" || !bannedKeys.size) return hits;
        return hits.filter((h) => {
            const hh = h as unknown as {
                contrary_concepts?: unknown[];
                contrary_concept?: unknown;
                probe_query?: unknown;
            };
            const poles = [
                ...(Array.isArray(hh.contrary_concepts) ? hh.contrary_concepts : []),
                hh.contrary_concept,
            ]
                .map(poleKey)
                .filter(Boolean);
            const names = poles.length ? poles : [poleKey(hh.probe_query)].filter(Boolean);
            return !(names.length && names.every((n) => bannedKeys.has(n)));
        });
    };
    const showFoilDesk =
        deskRel === "opposite" && !!foilAsk && foilDeskAskRef.current === foilAsk;
    const liveAnchorLines: CorpusAnchorLine[] = (
        (searchProgress?.anchor_lines as CorpusAnchorLine[] | undefined) ||
        (askResult?.anchor_lines as CorpusAnchorLine[] | undefined) ||
        []
    ).filter((a) => a && String(a.text || "").trim());
    const activeAnchorIdx = Math.max(
        0,
        Math.min(
            anchorIndex,
            Math.max(0, liveAnchorLines.length - 1)
        )
    );
    const activeAnchor = liveAnchorLines[activeAnchorIdx] || null;
    const selectAnchor = (i: number) => {
        if (!foilAsk || i === activeAnchorIdx) {
            setAnchorIndex(i);
            return;
        }
        setAnchorIndex(i);
        // Re-trigger Contrary invent grounded on the newly selected sense.
        runAsk(foilAsk, "opposite", undefined, { anchorIndex: i });
    };
    const searchAnchorProsody = async () => {
        const line = String(activeAnchor?.text || "").trim();
        if (!line) return;
        const data: SoundQuery = {
            query: line,
            sources: scope.sources,
            works: scope.works,
            thorough: false,
            ...(resultLimit > 0 ? { limit: resultLimit } : {}),
        };
        await getBySound(data);
    };
    const foilDesk = showFoilDesk ? (
            <>
                {liveAnchorLines.length > 0 ? (
                    <div className="corpus-anchor" aria-label="Corpus anchor line">
                        <div className="corpus-anchor__head">
                            <span className="corpus-anchor__label">Corpus anchor</span>
                            <div className="corpus-anchor__tabs" role="tablist">
                                {liveAnchorLines.slice(0, 3).map((_, i) => (
                                    <button
                                        key={i}
                                        type="button"
                                        role="tab"
                                        aria-selected={i === activeAnchorIdx}
                                        className={
                                            i === activeAnchorIdx
                                                ? "corpus-anchor__tab is-on"
                                                : "corpus-anchor__tab"
                                        }
                                        onClick={() => selectAnchor(i)}
                                    >
                                        Anchor {i + 1}
                                    </button>
                                ))}
                            </div>
                            <button
                                type="button"
                                className="corpus-anchor__prosody"
                                onClick={() => void searchAnchorProsody()}
                                disabled={!activeAnchor?.text}
                                title="Search Sound / Prosody on this line"
                            >
                                Search Prosody / Sound
                            </button>
                        </div>
                        {activeAnchor ? (
                            <p className="corpus-anchor__line">
                                {activeAnchor.text}
                                {activeAnchor.work ? (
                                    <span className="corpus-anchor__work">
                                        {" "}
                                        · {activeAnchor.work}
                                    </span>
                                ) : null}
                            </p>
                        ) : null}
                    </div>
                ) : null}
                <FoilDesk
                    ask={foilAsk}
                    paths={foilPaths}
                    rejected={foilFan?.dropped ?? []}
                    rejectedWhy={foilFan?.dropped_why ?? {}}
                    watch={foilFan?.watch ?? null}
                    foilsTarget={foilMin}
                    threadId={askResult?.thread_id}
                    onBansChange={setBannedFoils}
                    onRerun={(locked) => runAsk(foilAsk, "opposite", locked)}
                />
            </>
        ) : null;
    const deskResults = hideBanned(
        liveResults.length ? liveResults : ((askResult?.citations as SearchHit[] | undefined) || [])
    );

    const sendEmail = () => {
        window.location.href = "mailto:matthewfreilly@gmail.com";
    }

    return (
        <div
            className="flex flex-col w-full shrink-0 px-4 pb-3"
            onMouseDown={(e) => {
                const el = e.target as HTMLElement;
                // Don't steal focus while selecting/copying held lines or using the aside.
                if (
                    el.closest(
                        "textarea, input, select, button, option, a, summary, .ask-tune, .research-live-desk, .foil-desk, .research-desk-sources, .research-desk-works, .research-desk-rail, .research-about"
                    )
                ) {
                    return;
                }
                requestAnimationFrame(focusTextarea);
            }}
        >
            <details
                className="research-about"
                open={aboutOpen}
                onToggle={(e) => {
                    setAboutOpen((e.target as HTMLDetailsElement).open);
                }}
            >
                <summary className="research-about-toggle">
                    {aboutOpen ? "Hide about" : "About"}
                </summary>
                <div className="research-lede" id="textbar-instructions">
                    <p>
                        Echo to the Sense is a tool for human researchers. It is a Small Language Model 
                        trained on web-scraped text written by pre-eminent eighteenth-century satirists 
                        who collaborated in the Scriblerus Club. The site stacks unconventional search 
                        methods with better-known counterparts, enabling contrary search for investigating
                        couplets and prosodic search for exploring irony and parallelism. It includes links
                        for internal self-analysis and connection to external elaborations. The fan-out of a 
                        greater project is underway, but the foundation is here. 
                        <br></br>
                        <br></br>
                        <button style={{
                            background: "transparent",
                            color: "rgb(30, 176, 185)",
                            cursor: "pointer",
                            textDecoration: "underline"
                        }} onClick={sendEmail}>Contact me</button> for further information and inqueries.
                    </p>
                </div>
            </details>

            <div
                className={
                    showNotFollowedPane
                        ? "research-desk has-aside-feed"
                        : "research-desk"
                }
            >
                <div className="research-desk-ask">
                    <div className="research-desk-ask-row">
                        <div className="research-ask-field">
                            <input
                                ref={textRef}
                                type="text"
                                value={currentAskText}
                                onChange={(e) => {
                                    const next = e.target.value;
                                    if (pendingAsk && next.length > 0) {
                                        setPendingAsk(null);
                                    }
                                    handleAskText(next);
                                }}
                                onKeyDown={(e) => {
                                    if (
                                        e.key === "Tab" &&
                                        ghost &&
                                        !e.shiftKey
                                    ) {
                                        e.preventDefault();
                                        acceptGhost(ghost.relation);
                                        return;
                                    }
                                    if (e.key === "Enter" && !e.shiftKey) {
                                        e.preventDefault();
                                        runAsk();
                                    }
                                }}
                                placeholder={ghost ? "" : askPlaceholder}
                                aria-describedby={ghost ? "ask-ghost" : undefined}
                                className="
                                    research-ask-input
                                    rounded-sm
                                    border border-zinc-600/50
                                    bg-zinc-950/50
                                    px-4
                                    py-4
                                    caret-teal-200
                                    focus:outline-none
                                    focus:ring-1
                                    focus:ring-teal-700/60
                                    focus:border-teal-700/40
                                "
                            />
                            {ghost ? (
                                <span id="ask-ghost" className="research-ask-ghost">
                                    <span className="research-ask-ghost-text">
                                        {ghost.text}
                                    </span>
                                    <span className="research-ask-ghost-hint">
                                        Press <kbd>Tab</kbd> for {RELATION_LABEL[ghost.relation]}
                                    </span>
                                </span>
                            ) : null}
                        </div>
                        <div className="research-desk-actions ui">
                            <label className="research-desk-relation shrink-0">
                                <span className="sr-only">Sense relation</span>
                                <select
                                    className="research-ui-select"
                                    value={relation}
                                    onChange={(e) => {
                                        const next = e.target.value as RelationMode;
                                        if (pendingAsk && !currentAskText) {
                                            acceptGhost(next);
                                            return;
                                        }
                                        setRelation(next);
                                    }}
                                    aria-label="Sense relation"
                                >
                                    <option value="similar">
                                        Similar — near your query
                                    </option>
                                    <option value="opposite">
                                        Contrary — antithesis of the motif
                                    </option>
                                </select>
                            </label>
                            <details className="ask-tune" ref={tuneRef}>
                                <summary
                                    className={
                                        "ask-tune-summary" +
                                        (relation === "similar" &&
                                        similarMin !== SIMILAR_DEFAULT
                                            ? " ask-tune-summary-set"
                                            : relation === "opposite" &&
                                                foilMin !== FOILS_DEFAULT
                                              ? " ask-tune-summary-set"
                                              : "")
                                    }
                                >
                                    {relation === "opposite"
                                        ? `Foils ${foilMin}`
                                        : relation === "orthogonal"
                                          ? "Tune"
                                          : `Floor ${similarMin.toFixed(2)}`}
                                </summary>
                                <div className="ask-tune-panel">
                                    <p className="ask-tune-note">
                                        {relation === "opposite"
                                            ? "How many Motif foils Contrary aims to seat before the desk is full. Default 3. Mean Ask on the status line is diagnostic shape — Motif naming is the claim path."
                                            : relation === "orthogonal"
                                              ? "Orthogonal ignores both bars."
                                              : "This search uses the Similar bar as a floor. A line at 0.99 still clears 0.40 or 0.70. An exact wording still counts."}
                                    </p>
                                    {relation === "similar" || relation === "orthogonal" ? (
                                        <label className="ask-tune-row">
                                            <span>Similar bar</span>
                                            <input
                                                type="range"
                                                min={0.25}
                                                max={0.7}
                                                step={0.01}
                                                value={similarMin}
                                                aria-label="Similar bar"
                                                onChange={(e) => setSimilarMin(Number(e.target.value))}
                                            />
                                            <span className="ask-tune-value">{similarMin.toFixed(2)}</span>
                                        </label>
                                    ) : (
                                        <label className="ask-tune-row">
                                            <span>Motif foils</span>
                                            <input
                                                type="range"
                                                min={2}
                                                max={6}
                                                step={1}
                                                value={foilMin}
                                                aria-label="Motif foils"
                                                onChange={(e) => setFoilMin(Number(e.target.value))}
                                            />
                                            <span className="ask-tune-value">{foilMin}</span>
                                        </label>
                                    )}
                                    <label className="ask-tune-row">
                                        <span>Max results</span>
                                        <input
                                            type="range"
                                            min={0}
                                            max={80}
                                            step={4}
                                            value={resultLimit}
                                            aria-label="Max results"
                                            onChange={(e) => setResultLimit(Number(e.target.value))}
                                        />
                                        <span className="ask-tune-value">
                                            {resultLimit > 0 ? resultLimit : "No max"}
                                        </span>
                                    </label>
                                    <button
                                        type="button"
                                        className="ask-tune-set"
                                        style={{
                                            marginRight: "8px",
                                            cursor: "pointer"
                                        }}
                                        onClick={() => {
                                            if (tuneRef.current) tuneRef.current.open = false;
                                        }}
                                    >
                                        {relation === "opposite" ? "Set foils" : "Set floor"}
                                    </button>
                                    <button
                                        type="button"
                                        className="ask-tune-reset"
                                        onClick={() => {
                                            setSimilarMin(SIMILAR_DEFAULT);
                                            setFoilMin(FOILS_DEFAULT);
                                            setResultLimit(0);
                                        }}
                                    >
                                        {relation === "opposite"
                                            ? "Reset to 3 foils, no max"
                                            : "Reset to 0.40, no max"}
                                    </button>
                                </div>
                            </details>
                            <button
                                type="button"
                                className="research-ask-btn shrink-0"
                                disabled={senseSearching && !currentAskText.trim()}
                                onClick={() => runAsk()}
                            >
                                {askButton}
                            </button>
                            <button
                                id="research-sound-btn"
                                type="button"
                                className="research-sound-btn shrink-0"
                                disabled={!currentAskText.trim() || showSpinner}
                                onClick={() => void runSound()}
                            >
                                {soundMode && showSpinner ? "Scoring…" : "Sound Search"}
                            </button>
                        </div>
                    </div>

                    {/* {soundMode ? (
                        <div className="research-sound-context" role="status">
                            <span>
                                Sound mode · direct prosodic search
                                {soundQuery ? ` for “${soundQuery}”` : ""}
                            </span>
                            <button
                                type="button"
                                className="research-sound-return"
                                onClick={onReturnToSense}
                            >
                                Return to prior Sense
                            </button>
                        </div>
                    ) : null} */}
                    {soundError ? (
                        <p className="ask-status-banner" role="alert">
                            {soundError}
                        </p>
                    ) : null}
                    {soundMode ? (
                        <p className="research-sound-tier" role="status">
                            {showSpinner
                                ? "Thorough Sound Search · scoring every eligible verse line"
                                : soundMeta?.search_tier === "hop"
                                  ? "Explore hop · 2,500 shortlist"
                                  : soundMeta?.search_tier === "shortlist"
                                    ? `Sense-card Sound · 2,500 shortlist${
                                          soundMeta.examined_count
                                              ? ` · scored ${soundMeta.examined_count}`
                                              : ""
                                      }`
                                    : `Thorough Sound Search · every eligible verse line${
                                          soundMeta?.examined_count
                                              ? ` · scored ${soundMeta.examined_count}`
                                              : ""
                                      }`}
                        </p>
                    ) : (
                        <p className="research-sound-tier research-sound-tier--idle">
                            Sound Search scores every eligible verse line and can take about a minute. Explore sound on a Sense card stays on the 2,500 shortlist.
                        </p>
                    )}

                    {soundMode ||
                    showSpinner ||
                    searchProgress ||
                    liveResults.length > 0 ||
                    Boolean(askResult?.answer) ||
                    Boolean(askResult?.error) ||
                    (askResult?.citations?.length ?? 0) > 0 ||
                    (askResult?.unfollowed?.length ?? 0) > 0 ? (
                        <ResearchLiveDesk
                            compact
                            live={liveSearching}
                            progress={searchProgress}
                            preview={searchPreview || ""}
                            results={deskResults}
                            query={
                                soundMode
                                    ? soundQuery || currentAskText
                                    : searchProgress?.sense_query ||
                                      askResult?.research_interest ||
                                      currentAskText ||
                                      ""
                            }
                            soundMode={soundMode}
                            soundScope={scope}
                            onTuneAsk={handleAskText}
                            askResult={askResult}
                            onOpenFigures={onOpenFigures}
                            onDismissHit={onDismissHit}
                            onSoundEchoes={onSoundEchoes}
                            onBridgeSense={onBridgeSense}
                            onSoundActivity={setSoundActivity}
                            hopStack={hopStack}
                            hopIndex={hopIndex}
                            onHopSelect={onHopSelect}
                            stallHint={askStallHint}
                            onRetryAsk={retryAsk}
                            deskRelation={pendingAsk?.relation || relation}
                        />
                    ) : null}
                </div>

                {showNotFollowedPane ? (
                    <aside className="research-desk-rail" aria-label="Works and not followed">
                        {sourcesPane}
                        {/* Foils sit outside aside-feed — narrow CSS hides that
                            pane (Not Followed), which was swallowing FoilDesk. */}
                        {foilDesk ? (
                            <div className="research-desk-foils">{foilDesk}</div>
                        ) : null}
                        <div className="research-desk-works">
                            <div className="research-desk-aside-feed">
                                {deskRel !== "opposite" ? (
                                    <NotFollowedFeed
                                        glances={feedGlances}
                                        onTuneAsk={handleAskText}
                                        paceMs={
                                            feedMode === "sound"
                                                ? 900
                                                : liveSearching
                                                  ? 1200
                                                  : 2000
                                        }
                                        windowSize={
                                            liveSearching || feedMode === "sound" ? 5 : 8
                                        }
                                        live={liveSearching || feedMode === "sound"}
                                        mode={feedMode}
                                    />
                                ) : null}
                                {liveSearching || feedMode === "sound" ? (
                                    <MotifHud
                                        ask={asideSense}
                                        glances={
                                            feedMode === "sound" &&
                                            soundActivity?.glances?.length
                                                ? soundActivity.glances
                                                : asideGlances.length
                                                  ? asideGlances
                                                  : scoringGlances
                                        }
                                        onTuneAsk={handleAskText}
                                    />
                                ) : null}
                            </div>
                        </div>
                    </aside>
                ) : (
                    <>
                        {sourcesPane}
                        {foilDesk ? (
                            <div className="research-desk-foils">{foilDesk}</div>
                        ) : null}
                    </>
                )}
            </div>
        </div>
    );
}
