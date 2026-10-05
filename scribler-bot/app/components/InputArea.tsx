import { useEffect, useRef, useState } from "react";
import Link from "next/link";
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

/** Greimas square — ResearchGate figure the desk was designed around (client-loaded; do not `import` https). */
const GREIMAS_SQUARE_SRC =
    "https://www.researchgate.net/profile/Eirini-Papadaki-8/publication/359891843/figure/fig1/AS:11431281090206508@1665993650760/The-Greimas-semiotic-square.png";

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
            className="flex flex-col w-full shrink-0 p-4"
            onMouseDown={(e) => {
                const el = e.target as HTMLElement;
                // Don't steal focus while selecting/copying held lines or using the aside.
                if (
                    el.closest(
                        "textarea, input, select, button, option, a, .research-live-desk, .research-desk-sources, .research-desk-works, .research-about"
                    )
                ) {
                    return;
                }
                requestAnimationFrame(focusTextarea);
            }}
        >
            <details className="research-about">
                <summary className="research-about-toggle">
                    <span className="research-about-title">About this instrument</span>
                    <span className="research-about-chevron" aria-hidden>
                        ▾
                    </span>
                </summary>

                    <div className="research-static">
                        <div className="research-lede" id="textbar-instructions">
                            <p>
                                Echo to the Sense is an early research instrument for reading a corpus of works written
                                by members of the famous eighteenth-century Scriblerus Club (chiefly Pope, Swift, and Gay). 
                                The site uses two engines to analyze the works, yet it also keeps them separate.
                              
                                The initial Search Ask gathers text by Sense (similarity, opposition, orthogonality). 
                                Sound fans out from those hits without mixing the two scores. Sense searches retrieves from 
                                scraped text using MiniLM. Sound search uses CMUdict and a user-trainable prosody desk.
                                The Sense score does not become a Sound score, and the two are not averaged into one rank.
                            </p>
                            <p>
                                Note that this site is neither a chatbot nor a scholarly edition. Web-scraped texts are
                                a deliberate tradeoff: one query surface across works rarely indexed together, at the cost of 
                                textual uncertainty. The point is methodological — the site's goal is to explore new models for 
                                hopping between sense and sound — not to provide a finished language model of Augustan poetry.

                                Please help us improve the quality of the site and leave 
                                observations on the internal {" "} <Link href="/issues">issues</Link> page. 
                            </p>
                            {/* <p>
                                Create Dataset and Calibrate Sound only teach Sound (desk marks,
                                adjacent end-rhyme harvest, a linear ranker on phonetic features).
                                They do not retrain MiniLM. Ask a motif, set the semiotic-square
                                axis (similar · contrary · orthogonal), scope Works if you want;
                                hop labels appear on the Sense hits. Explore sound still fans
                                neighbors from a held line.
                            </p> */}
                        </div>

                        <figure className="research-static-square">
                            {/* eslint-disable-next-line @next/next/no-img-element -- ResearchGate figure; Next optimizer 403s the host */}
                            <img
                                src={GREIMAS_SQUARE_SRC}
                                alt="Greimas semiotic square — similar, contrary, and orthogonal relations for Sense Ask and Sound fan-out"
                                width={360}
                                height={400}
                                className="research-static-square-img"
                                loading="lazy"
                                referrerPolicy="no-referrer"
                            />
                            <figcaption>
                                Semiotic square — Sense axis for Ask. Sound labels sit on those
                                hits; Explore sound still fans neighbors from a held line.
                            </figcaption>
                        </figure>
                    </div>
            </details>

            <div
                className={
                    showNotFollowedPane
                        ? "research-desk has-aside-feed"
                        : "research-desk"
                }
            >
                <div className="research-desk-sources">
                    <SourcesArea
                        availableSources={availableSources}
                        selectedWorks={selectedWorks}
                        updateAvailableSources={updateAvailableSources}
                        updateSelectedWorks={updateSelectedWorks}
                    />
                </div>

                <div className="research-desk-ask">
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
                            w-full
                            h-16
                            rounded-sm
                            border border-zinc-600/50
                            bg-zinc-950/50
                            px-4
                            py-4
                            my-2
                            text-base
                            placeholder:text-zinc-500
                            caret-teal-200
                            focus:outline-none
                            focus:ring-1
                            focus:ring-teal-700/60
                            focus:border-teal-700/40
                        "
                    />

                    <div className="research-desk-actions ui">
                        <label className="flex flex-col justify-left text-left gap-1.5 shrink-0">
                            {/* <span className="research-ui-label">Sense axis</span> */}
                            <select
                                className="research-ui-select"
                                value={relation}
                                onChange={(e) => setRelation(e.target.value as RelationMode)}
                            >
                                <option value="similar">Similar — near your query</option>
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
                    <aside className="research-desk-works" aria-label="Not followed">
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
                                windowSize={liveSearching || feedMode === "sound" ? 5 : 8}
                                live={liveSearching || feedMode === "sound"}
                                mode={feedMode}
                            />
                            {liveSearching || feedMode === "sound" ? (
                                <MotifHud
                                    ask={asideSense}
                                    glances={
                                        feedMode === "sound" && soundActivity?.glances?.length
                                            ? soundActivity.glances
                                            : asideGlances.length
                                              ? asideGlances
                                              : scoringGlances
                                    }
                                    onTuneAsk={handleAskText}
                                />
                            ) : null}
                        </div>
                    </aside>
                ) : null}
            </div>
        </div>
    );
}
