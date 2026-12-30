"use client"
import { useCallback, useEffect, useRef, useState } from "react";
import Image from "next/image";
import { Post, User, GENERATE_STORY, POST, GET, SoundQuery, SoundSearchMeta, AskQuery, AskResult, SCRB_SRCS, SearchProgress, SearchHit, HopFrame, ContraryFanPath, isColdSoundTier } from "../constants";
import {
    beginContraryRun,
    currentContraryRunId,
    getBans,
    hitlWindowId,
    logHitlEvent,
    onContraryPause,
    pruneDroppedContraryHits,
    trackContraryController,
} from "../utils/hitlContrary";
import { DEFAULT_COLLECTION_IDS } from "../literaryWorks";
import {
    buildSearchScope,
    fetchData,
    streamAsk,
    AskProgressEvent,
    ASK_STALL_MS,
    askStallHint as formatAskStallHint,
} from "../utils/utils";
import InputArea from "./InputArea";
import ScansionDesk from "./ScansionDesk";
import SensePad from "./SensePad";
import ProsodyReview from "./ProsodyReview";
import PairedReview from "./PairedReview";
import SenseCheck from "./SenseCheck";
import TrainFineTune from "./TrainFineTune";
import ResearchFigures, { type FigureId } from "./ResearchFigures";
import { AboutDialog, EssayDialog } from "./AboutReader";
import { saveLastSearchLatency } from "./SearchLatencyFigure";
import "../../app/globals.css";

type AppMode = "research" | "dataset" | "finetune" | "sensecheck";
type CreateDataTab = "sound" | "sense" | "prosody" | "paired";

const HERO_IMAGE = "/research/st-james-palace.jpg";

// The backend stamps rank_score (research_graph.similar_rank_score); the
// fallback mirrors it for hits that arrive without one.
const rankScore = (h: SearchHit): number =>
    typeof h?.rank_score === "number"
        ? h.rank_score
        : Number(h?.similarity) || 0;

const sentenceEvidence = (h: SearchHit): number => {
    if (typeof h?.concept_similarity === "number") return h.concept_similarity;
    if (typeof h?.sentence_similarity === "number") return h.sentence_similarity;
    return 0;
};

/** Similar Matches: Motif exact first, then rank_score, then sentence evidence. */
const compareSimilarHits = (a: SearchHit, b: SearchHit): number => {
    const ea = a?.exact_match === true ? 1 : 0;
    const eb = b?.exact_match === true ? 1 : 0;
    if (eb !== ea) return eb - ea;
    const ask = rankScore(b) - rankScore(a);
    if (ask !== 0) return ask;
    return sentenceEvidence(b) - sentenceEvidence(a);
};

export default function UIContainer() {

    const [currentUser] = useState<User | undefined>(undefined);
    const [users] = useState<User[]>([]);
    const [posts] = useState<Post[]>([]);
    // const [sources,setSources] = useState<string[]>([]);
    const [appMode, setAppMode] = useState<AppMode>("research");
    const [createDataTab, setCreateDataTab] = useState<CreateDataTab>("sound");


    // const [currentText, setCurrentText] = useState<string>("");
    const [currentStory, setCurrentStory] = useState<string>("");

    const [currentSoundText, setCurrentSoundText] = useState<string>("");
    const [currentAskText, setCurrentAskText] = useState<string>("");
    const [, setSoundQuery] = useState<SoundQuery>({
        query: "",
    });
    const [searchHits, setSearchHits] = useState<{ query: string; results: SearchHit[] }>({
        query: "",
        results: [],
    });
    const [soundSearchHits, setSoundSearchHits] = useState<{
        query: string;
        results: SearchHit[];
    }>({ query: "", results: [] });
    const [searchMode, setSearchMode] = useState<"sense" | "sound">("sense");
    const [soundSearching, setSoundSearching] = useState(false);
    const [soundSearchError, setSoundSearchError] = useState<string | null>(null);
    const [soundSearchMeta, setSoundSearchMeta] = useState<SoundSearchMeta | null>(null);
    const [askResult, setAskResult] = useState<AskResult | null>(null);
    const [askThreadId, setAskThreadId] = useState<string | undefined>(undefined);

    const [availableSources, setAvailableSources] = useState<Map<string, boolean>>(
        () => new Map(DEFAULT_COLLECTION_IDS.map((id) => [id, false]))
    );
    const [selectedWorks, setSelectedWorks] = useState<Map<string, boolean>>(new Map());
    const [sourcesLoadState, setSourcesLoadState] = useState<"loading" | "ok" | "error">(
        "loading"
    );
    const [sourcesLoadError, setSourcesLoadError] = useState<string | null>(null);
    const [showSpinner, setShowSpinner] = useState(false);
    const [searchPreview, setSearchPreview] = useState("");
    const [askStallHint, setAskStallHint] = useState<string | null>(null);
    const askProgressAtRef = useRef(0);
    const askPreviewKeyRef = useRef("");
    const [searchProgress, setSearchProgress] = useState<SearchProgress | null>(null);
    const [figuresOpen, setFiguresOpen] = useState(false);
    const [figuresInitial, setFiguresInitial] = useState<FigureId | null>(null);
    const [aboutOpen, setAboutOpen] = useState(false);
    const [essayOpen, setEssayOpen] = useState(false);
    const [hopStack, setHopStack] = useState<HopFrame[]>([]);
    const [hopIndex, setHopIndex] = useState(0);
    const askAbortRef = useRef<AbortController | null>(null);
    /** Bumps on every main-bar Search so stale SSE from an aborted Ask cannot revive the old desk. */
    const askGenRef = useRef(0);
    const contraryDeskRef = useRef({
        searchHits,
        searchProgress,
        askResult,
    });
    contraryDeskRef.current = { searchHits, searchProgress, askResult };

    useEffect(() => {
        return onContraryPause(() => {
            const desk = contraryDeskRef.current;
            const progress = desk.searchProgress;
            const ask =
                progress?.research_interest ||
                desk.askResult?.research_interest ||
                desk.searchHits.query ||
                "";
            const banned = getBans(ask);
            const live = desk.searchHits.results || [];
            const saved = (desk.askResult?.citations as SearchHit[] | undefined) || [];
            const liveLeft = pruneDroppedContraryHits(live, banned);
            const savedLeft = pruneDroppedContraryHits(saved, banned);
            const preserved = liveLeft.length ? live : savedLeft.length ? saved : live;

            askGenRef.current += 1;
            askAbortRef.current?.abort();
            askAbortRef.current = null;
            setShowSpinner(false);
            setSearchPreview("");
            setAskStallHint(null);
            askProgressAtRef.current = 0;
            setSearchHits({ query: desk.searchHits.query || ask, results: preserved });
            setAskResult((prev) => ({
                ...(prev || { answer: "" }),
                citations: preserved,
                relation: "opposite",
                research_interest: prev?.research_interest || ask,
                sense_query: prev?.sense_query || progress?.sense_query || ask,
                phase: "brief",
                contrary_fan: progress?.contrary_fan ?? prev?.contrary_fan ?? null,
                anchor_lines: progress?.anchor_lines ?? prev?.anchor_lines ?? null,
                anchor_index: progress?.anchor_index ?? prev?.anchor_index ?? 0,
                unfollowed: prev?.unfollowed || progress?.glances || [],
                decision_trail: progress?.decision_trail ?? prev?.decision_trail ?? [],
            }));
            setSearchProgress(null);
        });
    }, []);

    const handleSoundText = useCallback((text: string) => {
        setCurrentSoundText(text);
    }, []);

    const handleAskText = useCallback((text: string) => {
        setCurrentAskText(text);
    }, []);

    const hasFetched = useRef(false);

    const startSpinner = () => {
        setSearchPreview("");
        setSearchProgress({ preview: "", phase: "intent", log: [], glances: [] });
        setAskStallHint(null);
        askProgressAtRef.current = Date.now();
        askPreviewKeyRef.current = "";
        setShowSpinner(true);
    }
    const stopSpinner = () => {
        setShowSpinner(false);
        setSearchPreview("");
        setSearchProgress(null);
        setAskStallHint(null);
    }

    const applyAskProgress = (ev: AskProgressEvent, gen: number) => {
        if (askGenRef.current !== gen) return;
        const preview = (ev.preview || "").trim();
        if (preview) setSearchPreview(preview);
        const progressKey = `${ev.type || ""}|${ev.phase || ""}|${preview}|${ev.step ?? ""}`;
        // Any SSE tick (incl. proxy keepalives) proves the Ask is alive —
        // bump the stall clock even when the preview string repeats.
        askProgressAtRef.current = Date.now();
        if (progressKey !== askPreviewKeyRef.current) {
            askPreviewKeyRef.current = progressKey;
            setAskStallHint(null);
        }
        setSearchProgress((prev) => {
            if (askGenRef.current !== gen) return prev;
            const nextLog = [...(prev?.log || [])];
            const logPreview = (preview || prev?.preview || "").trim();
            const last = nextLog[nextLog.length - 1];
            const stepChanged =
                ev.step != null && String(ev.step) !== String(last?.step ?? "");
            const boringPreview =
                !logPreview ||
                /^(parsing intent|reading your ask|working|…|\.\.\.)$/i.test(logPreview) ||
                /^sense retrieve\b/i.test(logPreview) ||
                /^(opening|scanning)\b/i.test(logPreview);
            if (
                logPreview &&
                !boringPreview &&
                (!last ||
                    stepChanged ||
                    last.preview !== logPreview ||
                    last.note !== (ev.note || last.note) ||
                    last.phase !== (ev.phase || last.phase) ||
                    last.sense_query !== (ev.sense_query || last.sense_query))
            ) {
                nextLog.push({
                    preview: logPreview,
                    phase: ev.phase,
                    motive: ev.motive,
                    note: ev.note,
                    sense_query: ev.sense_query,
                    step: ev.step,
                });
                if (nextLog.length > 48) nextLog.splice(0, nextLog.length - 48);
            }
            // Prefer explicit arrays from the event (incl. []) so a fresh Search
            // does not keep the previous Ask's looking_at / glances / trail.
            const hasLooking = Object.prototype.hasOwnProperty.call(ev, "looking_at");
            const hasAsideWorks = Object.prototype.hasOwnProperty.call(ev, "aside_works");
            const hasTried = Object.prototype.hasOwnProperty.call(ev, "tried_queries");
            const hasTrail = Object.prototype.hasOwnProperty.call(ev, "decision_trail");
            return {
                preview: preview || prev?.preview || "Working",
                phase: ev.phase ?? prev?.phase,
                relation: prev?.relation,
                motive: ev.motive ?? prev?.motive,
                scope: ev.scope ?? prev?.scope,
                sense_query: ev.sense_query ?? prev?.sense_query,
                research_interest: ev.research_interest ?? prev?.research_interest,
                approved_n: ev.approved_n ?? prev?.approved_n,
                pass_n: ev.pass_n ?? prev?.pass_n,
                unfollowed_n: ev.unfollowed_n ?? prev?.unfollowed_n,
                scoring_n: ev.scoring_n ?? prev?.scoring_n,
                note: ev.note ?? prev?.note,
                loop: ev.loop ?? prev?.loop,
                tried_queries: hasTried
                    ? (ev.tried_queries || [])
                    : prev?.tried_queries,
                looking_at: hasLooking ? (ev.looking_at || []) : prev?.looking_at,
                aside_works: hasAsideWorks
                    ? (ev.aside_works || [])
                    : prev?.aside_works,
                retrieval: ev.retrieval ?? prev?.retrieval,
                glances: (() => {
                    if (Array.isArray(ev.glances)) {
                        return ev.glances.slice(-48);
                    }
                    if (typeof ev.unfollowed_n === "number" && ev.unfollowed_n === 0) {
                        return [];
                    }
                    return prev?.glances;
                })(),
                scoring: (() => {
                    if (Array.isArray(ev.scoring)) return ev.scoring.slice(-32);
                    return prev?.scoring;
                })(),
                held_preview: (() => {
                    if (Array.isArray(ev.held_preview)) {
                        return ev.held_preview;
                    }
                    return prev?.held_preview;
                })(),
                log: nextLog,
                decision_trail: hasTrail
                    ? (ev.decision_trail || [])
                    : prev?.decision_trail,
                contrary_fan:
                    ev.contrary_fan !== undefined ? ev.contrary_fan : prev?.contrary_fan,
                anchor_lines:
                    Array.isArray(ev.anchor_lines)
                        ? ev.anchor_lines
                        : prev?.anchor_lines,
                anchor_index:
                    typeof ev.anchor_index === "number"
                        ? ev.anchor_index
                        : prev?.anchor_index,
            };
        });
        if (
            (ev.type === "partial" || ev.type === "preview") &&
            Array.isArray(ev.citations)
        ) {
            if (askGenRef.current !== gen) return;
            const step = String(ev.step ?? "");
            // Drop must replace (purged foil Matches leave the desk).
            // Keep / ordinary partials MERGE — a shorter Keep shortlist used
            // to wipe fine provisional Results already on the desk.
            // contrary-matches merges the same way.
            const liveContraryDrop = step === "contrary-drop";
            if (!ev.citations.length && !liveContraryDrop) return;
            const ranked = [...(ev.citations as SearchHit[])].sort(compareSimilarHits);
            setSearchHits((prev) => {
                if (askGenRef.current !== gen) return prev;
                const prevResults = prev.results || [];
                const keyOf = (h: SearchHit) =>
                    h?.table != null && h?.id != null
                        ? `${h.table}-${h.id}`
                        : `t:${String(h?.match_text || h?.text || "").slice(0, 80)}`;
                let merged: SearchHit[];
                if (liveContraryDrop) {
                    const ask =
                        ev.research_interest || ev.sense_query || prev.query || "";
                    const banned = getBans(ask);
                    const byKey = new Map<string, SearchHit>();
                    for (const h of pruneDroppedContraryHits(prevResults, banned)) {
                        byKey.set(keyOf(h), h);
                    }
                    for (const h of pruneDroppedContraryHits(ranked, banned)) {
                        byKey.set(keyOf(h), h);
                    }
                    merged = [...byKey.values()].sort(compareSimilarHits);
                } else {
                    // Later passes add lines. A shorter snapshot must not wipe
                    // matches the desk already kept (Similar / ordinary partials).
                    const byKey = new Map<string, SearchHit>();
                    for (const h of prevResults) byKey.set(keyOf(h), h);
                    for (const h of ranked) {
                        const k = keyOf(h);
                        const old = byKey.get(k);
                        if (
                            !old ||
                            rankScore(h) > rankScore(old) ||
                            (rankScore(h) === rankScore(old) &&
                                sentenceEvidence(h) >= sentenceEvidence(old))
                        ) {
                            byKey.set(k, { ...old, ...h });
                        }
                        if (old && prevResults.length && (old.contrary_concepts || h.contrary_concepts)) {
                            const chosen = byKey.get(k) || h;
                            const anchors = Array.from(
                                new Set(
                                    [
                                        ...(old.contrary_concepts || []),
                                        old.contrary_concept,
                                        ...(h.contrary_concepts || []),
                                        h.contrary_concept,
                                    ].filter((c): c is string => Boolean(c))
                                )
                            );
                            byKey.set(k, { ...chosen, contrary_concepts: anchors });
                        }
                    }
                    // Backend already clusters overlaps — do not O(n²) re-cluster
                    // long prose on every SSE tick (that froze Similar).
                    merged = [...byKey.values()].sort(compareSimilarHits);
                }
                const hitKey = (h: SearchHit) =>
                    `${keyOf(h)}:${rankScore(h)}:${sentenceEvidence(h)}`;
                const nextKey = merged.slice(0, 12).map(hitKey).join("|");
                const prevKey = prevResults.slice(0, 12).map(hitKey).join("|");
                if (nextKey === prevKey) return prev;
                return {
                    query: ev.research_interest || ev.sense_query || prev.query,
                    results: merged,
                };
            });
        }
    };

    // Soft stall banner under Search when SSE stays quiet (Ollama/long probe).
    // Does not abort — same desk band as stream-cut / sources inventory errors.
    const [showSpinnerPrev, setShowSpinnerPrev] = useState(showSpinner);
    if (showSpinner !== showSpinnerPrev) {
        setShowSpinnerPrev(showSpinner);
        if (!showSpinner) setAskStallHint(null);
    }
    useEffect(() => {
        if (!showSpinner) return;
        const tick = () => {
            if (!askProgressAtRef.current) return;
            if (Date.now() - askProgressAtRef.current < ASK_STALL_MS) return;
            setAskStallHint(
                formatAskStallHint(
                    askPreviewKeyRef.current.split("|")[2] || searchPreview
                )
            );
        };
        tick();
        const id = window.setInterval(tick, 5_000);
        return () => window.clearInterval(id);
    }, [showSpinner, searchPreview]);

    const loadWorksSources = useCallback(async () => {
        setSourcesLoadState("loading");
        setSourcesLoadError(null);
        try {
            const getSources = await fetchData(SCRB_SRCS, GET);
            const list = Array.isArray(getSources?.sources) ? getSources.sources : [];
            setAvailableSources((prev) => {
                const newMap = new Map(prev);
                list.forEach((src: { name: string }) => {
                    if (src?.name && !newMap.has(src.name)) {
                        newMap.set(src.name, false);
                    }
                });
                return newMap;
            });
            setSourcesLoadState("ok");
        } catch (e) {
            const msg =
                e instanceof Error && e.message
                    ? e.message
                    : "Could not reach the Sense API for the live works inventory.";
            setSourcesLoadState("error");
            setSourcesLoadError(msg);
            console.error("failed to load works/sources", e);
        }
    }, []);

    useEffect(() => {
        const id = window.setTimeout(() => {
            void loadWorksSources();
        }, 0);
        return () => window.clearTimeout(id);
    }, [loadWorksSources]);

    useEffect(() => {
        if (hasFetched.current) return;
        hasFetched.current = true; // set this synchronously, immediately, before any await
        void currentUser;
    }, [currentUser]);

    const getStory = async(prompt: string) => {
        const promptExpanded = 'Convert the following statement into a heroic couplet in the style of Alexander Pope: """' + prompt + '""" '
        console.log("Are we using getStory at all?")
        try {
            const result = await fetchData(GENERATE_STORY, POST, {prompt: promptExpanded});
            setCurrentStory(result?.result?.choices[0]?.message?.content || currentStory);
        } catch (e: unknown) {
            console.error("error message: ", e);
        }
    }

    const updateAvailableSources = (sourcesMap: Map<string, boolean>) => {
        setAvailableSources(sourcesMap);
    }

    const updateSelectedWorks = (worksMap: Map<string, boolean>) => {
        setSelectedWorks(worksMap);
    }

    const dismissHit = useCallback(
        async (hit: SearchHit) => {
            const key = `${hit?.table ?? "hit"}-${hit?.id}`;
            setSearchHits((prev) => ({
                ...prev,
                results: (prev.results || []).filter(
                    (h: SearchHit) => `${h?.table ?? "hit"}-${h?.id}` !== key
                ),
            }));
            setAskResult((prev) => {
                if (!prev?.citations?.length) return prev;
                return {
                    ...prev,
                    citations: prev.citations.filter(
                        (h: SearchHit) => `${h?.table ?? "hit"}-${h?.id}` !== key
                    ),
                };
            });
            try {
                await fetchData("scriblerus/feedback/sense", POST, {
                    label: "negative",
                    ask: searchHits.query || askResult?.research_interest || currentAskText || "",
                    table: hit?.table,
                    id: hit?.id,
                    source: hit?.source,
                    work_title: hit?.work_title,
                    text: hit?.match_text || hit?.text || "",
                    similarity: hit?.similarity,
                    channel: hit?.channel || "sense",
                    mode: "local",
                });
            } catch (e) {
                console.error("sense feedback failed", e);
            }
        },
        [searchHits.query, askResult, currentAskText]
    );

    /** Swap adjacent ranks + record preference for a future re-ranker. */
    const rankFeedback = useCallback(
        async (
            hit: SearchHit,
            label: "rank_too_high" | "rank_too_low",
            rank: number,
            listSize: number
        ) => {
            const key = `${hit?.table ?? "hit"}-${hit?.id}`;
            const sourceList: SearchHit[] =
                (searchHits.results?.length
                    ? searchHits.results
                    : (askResult?.citations as SearchHit[] | undefined)) || [];
            const i = sourceList.findIndex(
                (h) => `${h?.table ?? "hit"}-${h?.id}` === key
            );
            const j = label === "rank_too_low" ? i - 1 : i + 1;
            const neighbor =
                i >= 0 && j >= 0 && j < sourceList.length ? sourceList[j] : null;

            const swapAt = (list: SearchHit[]) => {
                if (i < 0 || j < 0 || j >= list.length) return list;
                const at = list.findIndex(
                    (h) => `${h?.table ?? "hit"}-${h?.id}` === key
                );
                if (at < 0) return list;
                const swapWith = label === "rank_too_low" ? at - 1 : at + 1;
                if (swapWith < 0 || swapWith >= list.length) return list;
                const next = [...list];
                [next[at], next[swapWith]] = [next[swapWith], next[at]];
                return next;
            };

            setSearchHits((prev) => ({
                ...prev,
                results: swapAt(prev.results || []),
            }));
            setAskResult((prev) => {
                if (!prev?.citations?.length) return prev;
                return { ...prev, citations: swapAt(prev.citations as SearchHit[]) };
            });

            try {
                await fetchData("scriblerus/feedback/sense", POST, {
                    label,
                    ask: searchHits.query || askResult?.research_interest || currentAskText || "",
                    table: hit?.table,
                    id: hit?.id,
                    source: hit?.source,
                    work_title: hit?.work_title,
                    text: hit?.match_text || hit?.text || "",
                    similarity: hit?.similarity,
                    channel: hit?.channel || "sense",
                    rank,
                    list_size: listSize,
                    neighbor_table: neighbor?.table,
                    neighbor_id: neighbor?.id,
                    neighbor_text: neighbor?.match_text || neighbor?.text || "",
                    neighbor_rank: neighbor
                        ? label === "rank_too_low"
                            ? rank - 1
                            : rank + 1
                        : undefined,
                    mode: "local",
                });
            } catch (e) {
                console.error("sense rank feedback failed", e);
            }
        },
        [searchHits.results, searchHits.query, askResult, currentAskText]
    );

    /** Attach Sound neighbors from Explore so Figures → dual nearness can plot ♪. */
    const attachSoundEchoes = useCallback((hit: SearchHit, echoes: SearchHit[]) => {
        const key = `${hit?.table ?? "hit"}-${hit?.id}`;
        const sound_echoes = echoes.map((e, i) => ({
            id: e.id,
            table: e.table,
            source: e.source,
            category: e.category,
            text: e.text,
            full_text: e.full_text,
            match_text: e.match_text,
            window_text: e.window_text,
            colon_span: e.colon_span,
            colon_units: e.colon_units,
            colon_index: e.colon_index,
            colon_score: e.colon_score,
            similarity: Number(e.sound_score ?? e.similarity) || 0,
            sound_score: Number(e.sound_score ?? e.similarity) || 0,
            rank: e.rank ?? i + 1,
            phonetic: e.phonetic,
            lexical: e.lexical,
            name_echo: e.name_echo,
            channel: "sound" as const,
            role: "sound" as const,
            work_title: e.work_title,
            speaker: e.speaker,
            display_unit: e.display_unit,
        }));
        const patch = (h: SearchHit) =>
            `${h?.table ?? "hit"}-${h?.id}` === key ? { ...h, sound_echoes } : h;
        setSearchHits((prev) => ({
            ...prev,
            results: (prev.results || []).map(patch),
        }));
        setAskResult((prev) => {
            if (!prev?.citations?.length) return prev;
            return { ...prev, citations: prev.citations.map(patch) };
        });
        // Keep Ask frame snapshot fresh if a bridge trail already exists.
        setHopStack((prev) => {
            if (prev.length < 2) return prev;
            return prev.map((f) =>
                f.kind === "ask"
                    ? {
                          ...f,
                          results: (searchHits.results || []).map(patch),
                      }
                    : f.kind === "sound" &&
                        `${f.seedHit?.table}-${f.seedHit?.id}` === key
                      ? { ...f, results: echoes.map((e) => ({ ...e, channel: "sound" as const })) }
                      : f
            );
        });
    }, [searchHits]);

    const snapshotAskFrame = useCallback((): HopFrame => {
        const askText =
            askResult?.research_interest ||
            searchHits.query ||
            currentAskText ||
            "Ask";
        const results =
            searchHits.results.length
                ? searchHits.results
                : ((askResult?.citations as SearchHit[]) || []);
        return {
            kind: "ask",
            label: "Ask",
            askText,
            relation: askResult?.relation || "similar",
            results: [...results],
            unfollowed: askResult?.unfollowed ? [...askResult.unfollowed] : [],
        };
    }, [askResult, searchHits, currentAskText]);

    /**
     * Bridge only: new Ask from a Sound neighbor’s meaning.
     * Parent Ask stays on the hop trail; seed row + near-copies dropped;
     * verse dumps are not lexical-locked (avoid drink/priest token gravity).
     */
    const bridgeSense = useCallback(
        async (
            neighbor: SearchHit,
            relation: "similar" | "opposite" | "orthogonal",
            seed?: SearchHit
        ) => {
            const raw = (
                neighbor.match_text ||
                neighbor.text ||
                neighbor.full_text ||
                ""
            ).trim();
            const lines = raw
                .split("\n")
                .map((ln) => ln.trim())
                .filter(Boolean);
            // Prefer couplet (or short unit) so MiniLM sees the whole Sound hit.
            const zAsk = (lines.slice(0, 2).join("\n") || raw).trim();
            if (!zAsk) {
                throw new Error("Sense hop needs text from this Sound line.");
            }
            const scope = buildSearchScope(availableSources, selectedWorks);
            const bridgeRunId = currentContraryRunId();
            const bridgeController = new AbortController();
            const untrackBridge = trackContraryController(bridgeController);
            try {
                const res = await fetchData("scriblerus/search", POST, {
                    query: zAsk,
                    relation,
                    limit: 12,
                    name_lock: false,
                    lexical_strict: false,
                    drop_near_query: true,
                    ...(neighbor.table
                        ? { exclude_table: neighbor.table }
                        : {}),
                    ...(neighbor.id != null
                        ? { exclude_id: Number(neighbor.id) }
                        : {}),
                    ...(scope.sources.length ? { sources: scope.sources } : {}),
                    ...(scope.works.length ? { works: scope.works } : {}),
                }, bridgeController.signal);
                if (
                    bridgeController.signal.aborted ||
                    currentContraryRunId() !== bridgeRunId
                ) return;
                const rows = (res?.results || []) as SearchHit[];
                const ask = snapshotAskFrame();
                const soundEchoes =
                    seed?.sound_echoes?.length
                        ? (seed.sound_echoes as SearchHit[])
                        : [];
                const sound: HopFrame | null = seed
                    ? {
                          kind: "sound",
                          label: "Sound of A",
                          askText: ask.askText,
                          relation: ask.relation,
                          seedLine: (seed.match_text || seed.text || "")
                              .split("\n")[0]
                              .trim(),
                          seedHit: seed,
                          results: soundEchoes.length
                              ? soundEchoes
                              : [{ ...neighbor, channel: "sound" as const }],
                      }
                    : null;
                const bridge: HopFrame = {
                    kind: "bridge",
                    label: `Sense · ${relation}`,
                    askText: ask.askText,
                    relation,
                    seedLine: zAsk,
                    seedHit: neighbor,
                    results: rows,
                };
                const next = sound ? [ask, sound, bridge] : [ask, bridge];
                setHopStack(next);
                setHopIndex(next.length - 1);
                setSearchHits({
                    query: zAsk,
                    results: rows,
                });
            } catch (e) {
                if (bridgeController.signal.aborted) return;
                console.error("bridge Sense failed", e);
                throw e;
            } finally {
                untrackBridge();
            }
        },
        [availableSources, selectedWorks, snapshotAskFrame]
    );

    const selectHop = useCallback((i: number) => {
        setHopStack((stack) => {
            const frame = stack[i];
            if (!frame) return stack;
            setHopIndex(i);
            if (frame.kind === "ask") {
                setSearchHits({
                    query: frame.askText,
                    results: frame.results,
                });
                setAskResult((prev) =>
                    prev
                        ? {
                              ...prev,
                              citations: frame.results,
                              unfollowed: frame.unfollowed || prev.unfollowed,
                              research_interest: frame.askText,
                          }
                        : prev
                );
            } else {
                setSearchHits({
                    query: frame.seedLine || frame.askText,
                    results: frame.results,
                });
            }
            return stack;
        });
    }, []);

    const getBySound = async (data: SoundQuery) => {
        askAbortRef.current?.abort();
        askGenRef.current += 1;
        stopSpinner();
        setSearchMode("sound");
        setSoundSearchHits({ query: data.query, results: [] });
        setSoundSearchError(null);
        setSoundSearchMeta({
            search_tier: data.from_line
                ? "hop"
                : data.thorough === false
                  ? "shortlist"
                  : "thorough",
        });
        setSoundSearching(true);
        console.log("%c--------------------------------", "color: orange;");
        console.log("getBySound query: ", data.query);
        console.log("getBySound data: ", data);
        console.log("%c--------------------------------", "color: orange;");
        try {
            const result = await fetchData("scriblerus/search-by-sound", POST, data);
            setSoundQuery(data);
            setSoundSearchHits({
                query: data.query,
                results: result?.results ?? [],
            });
            setSoundSearchMeta({
                search_tier: result?.search_tier
                    || (data.from_line
                        ? "hop"
                        : data.thorough === false
                          ? "shortlist"
                          : "thorough"),
                examined_count: result?.examined_count,
                score_cap: result?.score_cap,
                candidate_gate: result?.candidate_gate,
            });
            return result;
        } catch (e) {
            console.error("sound search failed:", e);
            setSoundSearchError(
                e instanceof Error ? e.message : "Sound search failed."
            );
        } finally {
            setSoundSearching(false);
        }
    }

    const getByAsk = async (data: AskQuery) => {
        setSearchMode("sense");
        askAbortRef.current?.abort();
        const ac = new AbortController();
        askAbortRef.current = ac;
        const gen = ++askGenRef.current;
        const runId = beginContraryRun();
        const continueThread = Boolean(data.continue_thread && askThreadId);
        // Fresh main-bar Search: wipe prior Ask / Matches / trail.
        // Sound branching keeps that state; this path does not.
        setHopStack([]);
        setHopIndex(0);
        setAskResult(null);
        setAskStallHint(null);
        askProgressAtRef.current = Date.now();
        askPreviewKeyRef.current = "||Starting…|";
        setSearchHits({ query: data.question, results: [] });
        setSearchPreview("");
        setSearchProgress({
            preview: "Starting…",
            phase: "intent",
            relation: data.relation || "similar",
            log: [],
            glances: [],
            scoring: [],
            held_preview: [],
            looking_at: [],
            aside_works: [],
            tried_queries: [],
            decision_trail: [],
        });
        setShowSpinner(true);
        if (!continueThread) {
            setAskThreadId(undefined);
        }
        try {
            const result = await streamAsk(
                {
                    question: data.question,
                    ...(continueThread && askThreadId ? { thread_id: askThreadId } : {}),
                    sense_query: data.sense_query,
                    sound_query: data.sound_query,
                    sources: data.sources ?? [],
                    works: data.works ?? [],
                    relation: data.relation,
                    min_syllables: data.min_syllables,
                    max_syllables: data.max_syllables,
                    similar_min: data.similar_min,
                    contrary_max: data.contrary_max,
                    contrary_pole_min: data.contrary_pole_min,
                    result_limit: data.result_limit ?? null,
                    ...(data.relation === "opposite"
                        ? {
                              contrary_ignore: data.contrary_ignore || [],
                              contrary_banned: getBans(data.question),
                              hitl_window: hitlWindowId(),
                              run_id: runId,
                              contrary_caps: data.contrary_caps || {},
                              contrary_poles: data.contrary_poles || [],
                              ...(data.contrary_fill ? { contrary_fill: true } : {}),
                          }
                        : {}),
                },
                (ev) => {
                    if (
                        data.relation === "opposite" &&
                        (currentContraryRunId() !== runId ||
                            (ev.run_id != null && ev.run_id !== runId))
                    ) return;
                    applyAskProgress(ev, gen);
                },
                ac.signal
            );
            if (
                ac.signal.aborted ||
                askGenRef.current !== gen ||
                (data.relation === "opposite" &&
                    (currentContraryRunId() !== runId ||
                        (result?.run_id != null && result.run_id !== runId) ||
                        result?.cancelled ||
                        result?.phase === "cancelled"))
            ) return;
            setAskThreadId(result?.thread_id || (continueThread ? askThreadId : undefined));
            if (data.relation === "opposite") {
                // Passive record of what this Contrary run seated and held.
                // Foils nobody touched count as implicit accepts in export.
                const fanPaths = result?.contrary_fan?.paths ?? [];
                if (fanPaths.length) {
                    void logHitlEvent({
                        action: "final_retrieve",
                        ask: data.question,
                        thread_id: result?.thread_id,
                        foils_target: data.contrary_pole_min,
                        banned_foils_snapshot: getBans(data.question),
                        paths: fanPaths.map((p: ContraryFanPath) => ({
                            pole: p.pole,
                            held: p.held,
                            origin: p.origin,
                            via: p.via,
                            contrast_axis: p.contrast_axis,
                            state: "untouched",
                        })),
                    });
                }
            }
            // Contrary order is verse-first and more-opposite first. Sorting
            // by raw cosine puts a high-scoring prose neighbor above that line.
            const rankedCitations =
                (data.relation || "similar") === "opposite"
                    ? [...(result?.citations || [])]
                    : [...(result?.citations || [])].sort(compareSimilarHits);
            const askText =
                result?.research_interest ||
                result?.sense_query ||
                data.question;
            console.log("askText & result: ", askText, result?.research_interest, result?.sense_query, data.question);
            setAskResult({
                answer: result?.answer || "",
                error:
                    result?.phase === "error"
                        ? String(result?.error || "Search stream cut")
                        : undefined,
                analysis: result?.analysis,
                citations: rankedCitations,
                unfollowed: Array.isArray(result?.unfollowed) ? result.unfollowed : [],
                retrieval: result?.retrieval,
                thread_id: result?.thread_id,
                phase: result?.phase,
                agent: result?.agent,
                awaiting_user: result?.awaiting_user,
                verdict: result?.verdict,
                stats: result?.stats,
                intent_kind: result?.intent_kind,
                research_interest: result?.research_interest,
                relation: data.relation || "similar",
                sense_forks: Array.isArray(result?.sense_forks) ? result.sense_forks : [],
                qualitative: result?.qualitative || "",
                decision_trail: Array.isArray(result?.decision_trail)
                    ? result.decision_trail
                    : [],
                tried_queries: result?.tried_queries,
                looking_at: Array.isArray(result?.looking_at)
                    ? result.looking_at
                    : undefined,
                aside_works: Array.isArray(result?.aside_works)
                    ? result.aside_works
                    : undefined,
                sense_query: result?.sense_query,
                contrary_fan: result?.contrary_fan ?? null,
                anchor_lines: Array.isArray(result?.anchor_lines)
                    ? result.anchor_lines
                    : null,
                anchor_index:
                    typeof result?.anchor_index === "number"
                        ? result.anchor_index
                        : 0,
                latency: result?.latency ?? undefined,
            });
            if (
                result?.latency &&
                (result.latency.marks?.length ||
                    result.latency.retrieves?.length ||
                    result.latency.total_ms)
            ) {
                saveLastSearchLatency({
                    ask: String(
                        result.latency.ask ||
                            result?.research_interest ||
                            askText ||
                            ""
                    ),
                    relation: String(
                        result.latency.relation || data.relation || "similar"
                    ),
                    total_ms: Number(result.latency.total_ms) || 0,
                    hits:
                        typeof result.latency.hits === "number"
                            ? result.latency.hits
                            : Array.isArray(result?.citations)
                              ? result.citations.length
                              : undefined,
                    marks: Array.isArray(result.latency.marks)
                        ? result.latency.marks
                        : [],
                    retrieves: Array.isArray(result.latency.retrieves)
                        ? result.latency.retrieves
                        : [],
                });
            }
            setSearchHits({
                query: askText,
                results: rankedCitations,
            });
            setHopStack([]);
            setHopIndex(0);
            return result;
        } catch (e: unknown) {
            const err = e as { name?: string; message?: string };
            if (
                err?.name === "AbortError" ||
                ac.signal.aborted ||
                askGenRef.current !== gen ||
                (data.relation === "opposite" && currentContraryRunId() !== runId)
            ) {
                return;
            }
            console.error("ask failed:", e);
            // Do not wipe searchHits — partial SSE may already have Matches on
            // the desk; clearing them made a finished Ask look like 0 matches.
            setAskResult({
                answer: "",
                error: err?.message || "Ask failed. Is the API running?",
            });
        } finally {
            if (askAbortRef.current === ac && askGenRef.current === gen) {
                askAbortRef.current = null;
                stopSpinner();
            }
        }
    }

    void posts;
    void users;

    return (
        <div
            className={
                appMode === "research"
                    ? "research-shell flex flex-col"
                    : "flex flex-col ml-8"
            }
            id="title-container"
        >
            {appMode === "research" ? (
                <header className="research-hero">
                    <div className="research-hero-media" aria-hidden>
                        <Image
                            src={HERO_IMAGE}
                            alt=""
                            fill
                            priority
                            sizes="100vw"
                            className="research-hero-img"
                        />
                        <div className="research-hero-veil" />
                    </div>
                    <div className="research-hero-copy">
                        <p className="research-hero-kicker">Pope · Swift · Gay · Arbuthnot · Parnell</p>
                        <h1 className="research-brand">Echo to the Sense</h1>
                        <p className="research-brand-sub">
                            {/* A Dynamic Concordance to Eighteenth-Century Club Satire. */}
                            A concordance to Scriblerian satire with semantic, oppositional, and prosodic retrieval
                            {/* // Motif and prosodic neighbors search for literary scholars, applied AI research, and satire readers. */}
                        </p>
                        <nav className="workspace-nav research-hero-nav" aria-label="Workspace">
                            <button
                                type="button"
                                id="create-data-button"
                                className="workspace-nav-link"
                                onClick={() => setAppMode("dataset")}
                            >
                                Create Data
                            </button>
                            <button
                                type="button"
                                id="figures-link"
                                className="workspace-nav-link"
                                onClick={() => {
                                    setFiguresInitial(null);
                                    setFiguresOpen(true);
                                }}
                            >
                                Figures
                            </button>
                            <button
                                type="button"
                                id="about-link"
                                className="workspace-nav-link"
                                onClick={() => setAboutOpen(true)}
                            >
                                About
                            </button>
                        </nav>
                    </div>
                </header>
            ) : (
                <div className="flex items-start justify-between gap-4 ml-6 mr-4 mt-1">
                    <p className="min-w-0">
                        Echo to the Sense: <br />
                        <span id="site-subtitle">
                        A Dual Concordance to Writings by the Scriblerus Club.
                        </span>
                    </p>
                </div>
            )}

            <main
                className={
                    appMode === "research"
                        ? "research-main flex flex-col flex-1 w-full min-h-0"
                        : "flex flex-col flex-1 w-full min-h-0 justify-between py-2 px-2 bg-white dark:bg-[#0b1020]"
                }
            >
                {appMode === "research" ? (
                <div className="flex flex-col w-full h-full min-h-0 gap-2">
                    <div className="flex flex-col min-h-0 h-[100%] overflow-y-auto">
                        <InputArea
                            currentSoundText={currentSoundText}
                            currentAskText={currentAskText}
                            availableSources={availableSources}
                            selectedWorks={selectedWorks}
                            handleSoundText={handleSoundText}
                            handleAskText={handleAskText}
                            getStory={getStory}
                            getBySound={getBySound}
                            getByAsk={getByAsk}
                            searchMode={searchMode}
                            soundQuery={soundSearchHits.query}
                            soundError={soundSearchError}
                            soundMeta={soundSearchMeta}
                            onReturnToSense={() => setSearchMode("sense")}
                            updateAvailableSources={updateAvailableSources}
                            startSpinner={startSpinner}
                            stopSpinner={stopSpinner}
                            showSpinner={
                                searchMode === "sound"
                                    ? soundSearching
                                    : showSpinner
                            }
                            searchPreview={
                                searchMode === "sound"
                                    ? soundSearching
                                        ? isColdSoundTier(soundSearchMeta?.search_tier)
                                            ? "Cold Sound Search · scoring every eligible verse line…"
                                            : "Find Sound Match · listening from this line…"
                                        : ""
                                    : searchPreview
                            }
                            updateSelectedWorks={updateSelectedWorks}
                            sourcesLoadState={sourcesLoadState}
                            sourcesLoadError={sourcesLoadError}
                            onRetrySources={() => void loadWorksSources()}
                            searchProgress={searchProgress}
                            askStallHint={askStallHint}
                            askResult={searchMode === "sound" ? null : askResult}
                            liveResults={
                                searchMode === "sound"
                                    ? soundSearchHits.results
                                    : searchHits.results
                            }
                            onOpenFigures={() => {
                                setFiguresInitial(null);
                                setFiguresOpen(true);
                            }}
                            onDismissHit={
                                searchMode === "sound" ? undefined : dismissHit
                            }
                            onRankFeedback={
                                searchMode === "sound" ? undefined : rankFeedback
                            }
                            onSoundEchoes={
                                searchMode === "sound"
                                    ? undefined
                                    : attachSoundEchoes
                            }
                            onBridgeSense={bridgeSense}
                            hopStack={searchMode === "sound" ? undefined : hopStack}
                            hopIndex={searchMode === "sound" ? undefined : hopIndex}
                            onHopSelect={selectHop}
                        />
                    </div>
                    <ResearchFigures
                        open={figuresOpen}
                        onClose={() => {
                            setFiguresOpen(false);
                            setFiguresInitial(null);
                        }}
                        initialFigure={figuresInitial}
                        relation={askResult?.relation || "similar"}
                        hits={
                            searchMode === "sound"
                                ? soundSearchHits.results
                                : searchHits.results.length
                                  ? searchHits.results
                                  : (askResult?.citations as SearchHit[]) || []
                        }
                        unfollowed={askResult?.unfollowed || []}
                        query={
                            searchMode === "sound"
                                ? soundSearchHits.query
                                : searchHits.query ||
                                  askResult?.research_interest ||
                                  currentAskText ||
                                  ""
                        }
                        latency={askResult?.latency || null}
                    />
                    <AboutDialog
                        open={aboutOpen}
                        onClose={() => setAboutOpen(false)}
                        onOpenEssay={() => {
                            setAboutOpen(false);
                            setEssayOpen(true);
                        }}
                    />
                    <EssayDialog
                        open={essayOpen}
                        onClose={() => setEssayOpen(false)}
                        onOpenFigures={() => {
                            setEssayOpen(false);
                            setFiguresInitial(null);
                            setFiguresOpen(true);
                        }}
                    />
                </div>
                ) : appMode === "dataset" ? (
                    <div
                        className="flex flex-col h-full min-h-0 desk-workspace"
                        style={{ background: "#0c1220", color: "#e8ecf4" }}
                    >
                        <div className="desk-workspace-nav shrink-0">
                            <button
                                type="button"
                                className="desk-workspace-back"
                                onClick={() => setAppMode("research")}
                            >
                                ← Research
                            </button>
                        </div>
                        <div className="desk-scroll flex-1 min-h-0 px-3 sm:px-5 pt-2">
                            <div className="create-data-tabs" role="tablist" aria-label="Create Data">
                                <button
                                    type="button"
                                    role="tab"
                                    aria-selected={createDataTab === "sound"}
                                    className={
                                        createDataTab === "sound"
                                            ? "create-data-tab is-active"
                                            : "create-data-tab"
                                    }
                                    onClick={() => setCreateDataTab("sound")}
                                >
                                    Sound desk
                                </button>
                                <button
                                    type="button"
                                    role="tab"
                                    aria-selected={createDataTab === "sense"}
                                    className={
                                        createDataTab === "sense"
                                            ? "create-data-tab is-active"
                                            : "create-data-tab"
                                    }
                                    onClick={() => setCreateDataTab("sense")}
                                >
                                    Sense pad
                                </button>
                                <button
                                    type="button"
                                    role="tab"
                                    aria-selected={createDataTab === "prosody"}
                                    className={
                                        createDataTab === "prosody"
                                            ? "create-data-tab is-active"
                                            : "create-data-tab"
                                    }
                                    onClick={() => setCreateDataTab("prosody")}
                                >
                                    Prosody Review
                                </button>
                                <button
                                    type="button"
                                    role="tab"
                                    aria-selected={createDataTab === "paired"}
                                    className={
                                        createDataTab === "paired"
                                            ? "create-data-tab is-active"
                                            : "create-data-tab"
                                    }
                                    onClick={() => setCreateDataTab("paired")}
                                >
                                    Paired Review
                                </button>
                            </div>
                            {createDataTab === "sound" ? (
                                <ScansionDesk
                                    onGoCalibrate={() => setAppMode("finetune")}
                                />
                            ) : createDataTab === "sense" ? (
                                <SensePad
                                    onGoSenseCheck={() => setAppMode("sensecheck")}
                                />
                            ) : createDataTab === "prosody" ? (
                                <ProsodyReview />
                            ) : (
                                <PairedReview />
                            )}
                        </div>
                    </div>
                ) : appMode === "sensecheck" ? (
                    <SenseCheck
                        onBack={() => setAppMode("research")}
                        onGoPad={() => {
                            setCreateDataTab("sense");
                            setAppMode("dataset");
                        }}
                    />
                ) : (
                    <TrainFineTune
                        backLabel="← Sound desk"
                        onBack={() => {
                            setCreateDataTab("sound");
                            setAppMode("dataset");
                        }}
                        onTryInResearch={(seed) => {
                            setCurrentSoundText(seed);
                            setCurrentAskText(seed);
                            setAppMode("research");
                        }}
                    />
                )}
            </main>
        </div>
    )
}