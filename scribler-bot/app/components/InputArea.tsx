import { useEffect, useRef, useState } from "react";
import {
    InputAreaProps,
    AskQuery,
    SearchHit,
    SearchGlance,
    type SoundDeskActivity,
} from "../constants";
import { buildSearchScope } from "../utils/utils";
import SourcesArea from "./SourcesArea";
import { MotifHud, NotFollowedFeed, ResearchLiveDesk } from "./SimilarsArea";

const DEFAULT_LIMIT = 20;
type RelationMode = "similar" | "opposite" | "orthogonal";

export default function InputArea(props: InputAreaProps) {
    const {
        currentAskText,
        availableSources,
        selectedWorks,
        handleAskText,
        getByAsk,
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
    } = props;

    const textRef = useRef<HTMLInputElement>(null);
    const [relation, setRelation] = useState<RelationMode>("similar");
    const [soundActivity, setSoundActivity] = useState<SoundDeskActivity | null>(null);
    /** Foldable about — closed by default so it does not eat the desk; auto-folds on Search. */
    const [aboutOpen, setAboutOpen] = useState(false);
    const scope = buildSearchScope(availableSources, selectedWorks);

    const askPlaceholder = "Search by keyword, phrase, or quotation…";
    const askButton = showSpinner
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

    useEffect(() => {
        if (showSpinner) setSoundActivity(null);
    }, [showSpinner]);

    useEffect(() => {
        if (liveSearching) {
            setAboutOpen(false);
        }
    }, [liveSearching]);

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
            />
        </div>
    );

    const runAsk = () => {
        const question = currentAskText.trim();
        if (!question) return;
        handleAskText("");
        const data: AskQuery = {
            question,
            sense_query: question,
            relation,
            limit: DEFAULT_LIMIT,
            sources: scope.sources,
            works: scope.works,
            // Always a new Search — never continue the prior thread (no stale holds).
            continue_thread: false,
        };
        getByAsk(data);
        requestAnimationFrame(focusTextarea);
    };

    return (
        <div
            className="flex flex-col w-full shrink-0 px-4 pb-3"
            onMouseDown={(e) => {
                const el = e.target as HTMLElement;
                // Don't steal focus while selecting/copying held lines or using the aside.
                if (
                    el.closest(
                        "textarea, input, select, button, option, a, .research-live-desk, .research-desk-sources, .research-desk-works, .research-desk-rail, .research-about"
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
                        Echo to the Sense is a Mini Language Model trained on web-scraped text
                        written by members of the eighteenth-century Scriblerus Club. The site
                        serves as the testbed for an affiliated research project (under
                        construction). It allows search across axes: &quot;Sense&quot; queries
                        meaning on the basis of similarity, opposition, and orthogonality.
                        &quot;Sound&quot; fan-outs from selected lines of poetry as well as hops
                        between sense and sound.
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
                        <input
                            ref={textRef}
                            type="text"
                            value={currentAskText}
                            onChange={(e) => handleAskText(e.target.value)}
                            onKeyDown={(e) => {
                                if (e.key === "Enter" && !e.shiftKey) {
                                    e.preventDefault();
                                    runAsk();
                                }
                            }}
                            placeholder={askPlaceholder}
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
                        <div className="research-desk-actions ui">
                            <label className="research-desk-relation shrink-0">
                                <span className="sr-only">Sense relation</span>
                                <select
                                    className="research-ui-select"
                                    value={relation}
                                    onChange={(e) =>
                                        setRelation(e.target.value as RelationMode)
                                    }
                                    aria-label="Sense relation"
                                >
                                    <option value="similar">
                                        Similar — near your query
                                    </option>
                                    <option value="opposite">
                                        Contrary — antithesis of the motif
                                    </option>
                                    <option value="orthogonal">
                                        Orthogonal — neither motif nor antithesis
                                    </option>
                                </select>
                            </label>
                            <button
                                type="button"
                                className="research-ask-btn px-4 min-h-[34px] shrink-0"
                                disabled={showSpinner && !currentAskText.trim()}
                                onClick={runAsk}
                            >
                                {askButton}
                            </button>
                        </div>
                    </div>

                    {showSpinner ||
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
                            results={
                                liveResults.length
                                    ? liveResults
                                    : (askResult?.citations as SearchHit[] | undefined) || []
                            }
                            query={
                                searchProgress?.sense_query ||
                                askResult?.research_interest ||
                                currentAskText ||
                                ""
                            }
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
                        />
                    ) : null}
                </div>

                {showNotFollowedPane ? (
                    <aside className="research-desk-rail" aria-label="Works and not followed">
                        {sourcesPane}
                        <div className="research-desk-works">
                            <div className="research-desk-aside-feed">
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
                    sourcesPane
                )}
            </div>
        </div>
    );
}
