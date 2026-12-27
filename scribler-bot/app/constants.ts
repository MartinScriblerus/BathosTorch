export type User = {
  id: number;
  name: string;
}

export type Post = {
  id: number;
  author_id: number;
  text: string;
  created_at: Date;
  likes: number;
}

export type SearchGlance = {
    text: string;
    work?: string;
    similarity?: number;
    /** Sentence check against the Ask. Shown even when it did not raise the line. */
    sentence_similarity?: number;
    /** Sentence check, when it scored higher than the line's Ask cosine. */
    concept_similarity?: number;
    /** false = Sense retrieved it but the graph did not hold it */
    followed?: boolean;
    table?: string;
    id?: number;
    /** aside = dropped · scoring = still under consideration · held = match */
    stage?: "aside" | "scoring" | "held" | string;
    /** not_held | below_floor | below_match | lone_word | thin_sentence | illegible | unsigned | scoring */
    reason?: string;
};

/** Aside chatter while Explore sound is running (sidebar feed). */
export type SoundDeskActivity = {
    phase: "start" | "done" | "error";
    message: string;
    glances?: SearchGlance[];
};

export type RetrievalStats = {
    floor?: number | null;
    on_target?: number;
    claim_sim?: number | null;
    /** Contrary Motif-foil target for this Ask. */
    pole_min?: number;
    mean_sim?: number;
    best_sim?: number;
    held_n?: number;
    above_floor_n?: number;
    above_floor_share?: number | null;
    score_note?: string;
};

export type SearchWorkCount = {
    title: string;
    n: number;
};

export type SearchLogEntry = {
    preview: string;
    phase?: string;
    motive?: string;
    note?: string;
    sense_query?: string;
    step?: string | number;
};

export type SearchDecision = {
    i: number;
    loop?: number;
    decision: string;
    why: string;
    sense_query?: string;
    next_query?: string;
    /** Typed widen edge: curated_motif | period_vocab | semantic_neighbor | … */
    relation?: string;
    /** ECCO attestation count when relation is period_vocab. */
    ecco_n?: number;
    held_n?: number;
    aside_n?: number;
    mean_sim?: number;
    best_sim?: number;
    works?: string[];
    phase?: string;
};

/** Corpus line grounding the Ask sense for live Contrary invent and the desk UI. */
export type CorpusAnchorLine = {
    text: string;
    source?: string;
    work?: string;
    score?: number;
};

export type SearchProgress = {
    preview: string;
    phase?: string;
    /** Greimas axis for this live Ask (similar / opposite / orthogonal). */
    relation?: "similar" | "opposite" | "orthogonal";
    motive?: string;
    scope?: string;
    sense_query?: string;
    research_interest?: string;
    approved_n?: number;
    pass_n?: number;
    note?: string;
    loop?: number;
    tried_queries?: string[];
    looking_at?: SearchWorkCount[];
    /** Mid-search / final: works among Not followed (not Matches). */
    aside_works?: SearchWorkCount[];
    glances?: SearchGlance[];
    /** Mid-search pool edges — not yet Not-Followed. */
    scoring?: SearchGlance[];
    scoring_n?: number;
    held_preview?: SearchGlance[];
    retrieval?: RetrievalStats;
    log?: SearchLogEntry[];
    unfollowed_n?: number;
    decision_trail?: SearchDecision[];
    contrary_fan?: ContraryFanReceipt | null;
    /** Top corpus lines grounding the Ask sense (Contrary). */
    anchor_lines?: CorpusAnchorLine[] | null;
    /** Active anchor index (0..2). */
    anchor_index?: number;
};

export type PreviewAreaProps = {
    currentStory: string;
    currentSense: SenseQuery;
    currentSound: SoundQuery;
    currentUser: User | undefined;
    postsLength: number;
    updatePosts: (newPost: Post) => void;
}

export type PostsAreaProps = {
    currentUser: User | undefined;
    posts: Post[];
    names: Record<number, string>;
    clickedPost: number;
    getSimilarPosts: (number: number) => void;
}

export type SourcesLoadState = "loading" | "ok" | "error";

export type SourcesAreaProps = {
    availableSources: Map<string, boolean> | undefined;
    selectedWorks: Map<string, boolean>;
    updateAvailableSources: (nextMap: Map<string, boolean>) => void;
    updateSelectedWorks: (nextMap: Map<string, boolean>) => void;
    /** Live corpus inventory from the API (optional — panel still works offline). */
    sourcesLoadState?: SourcesLoadState;
    sourcesLoadError?: string | null;
    onRetrySources?: () => void;
}

export type HitDisplayUnit = {
    display_kind?: string;
    speaker?: string;
    rhyme_unit?: number | null;
    rhyme_scheme?: string | null;
    has_sentence?: boolean;
    line_count?: number;
    act_number?: number | null;
    scene_number?: number | null;
};

export type SearchHitVariant = {
    id: number;
    table?: string;
    source?: string;
    category?: string;
    text: string;
    full_text?: string;
    match_text?: string;
    window_text?: string;
    colon_span?: string;
    colon_units?: string[];
    colon_index?: number | null;
    colon_score?: number;
    similarity: number;
    rank?: number;
    sound_score?: number;
    phonetic?: number;
    lexical?: number;
    name_echo?: number;
    channel?: "sense" | "sound";
    role?: string;
    context?: string;
    work_title?: string;
    speaker?: string;
    display_unit?: HitDisplayUnit;
    exact_match?: boolean;
    lexical_hit?: boolean;
    dnb_alias_hold?: boolean;
    sense_claim?: string;
    sense_claim_form?: string;
}

export type SearchHit = {
    id: number;
    table?: string;
    source?: string;
    category?: string;
    text: string;
    full_text?: string;
    match_text?: string;
    window_text?: string;
    /** Winning prose colon (or ±1 adjacent colon) that produced the peak Sound score. */
    colon_span?: string;
    colon_units?: string[];
    colon_index?: number | null;
    colon_score?: number;
    similarity: number;
    /** 1-based rank when channel is sound (strict score order). */
    rank?: number;
    /** Same as similarity for sound hits — explicit prosody score. */
    sound_score?: number;
    /** Phonetic component (rhyme / meter / stress blend). */
    phonetic?: number;
    lexical?: number;
    name_echo?: number;
    syllable_count?: number;
    meter?: string;
    channel?: "sense" | "sound";
    role?: string;
    approved?: boolean;
    legible?: boolean;
    valid?: boolean;
    context?: string;
    variants?: SearchHitVariant[];
    sound_echoes?: SearchHitVariant[];
    work_title?: string;
    /** Play cue when the held span is a speech unit. */
    speaker?: string;
    display_unit?: HitDisplayUnit;
    /** Sound vs Ask (prosody). Does not replace Sense similarity. */
    sound_to_ask?: number;
    /** echo_fit | sense_only | echo_contrary | bridge_out */
    sound_role?: string;
    /** Plain-English hop label on Ask hits (not only after Explore sound). */
    sound_label?: string;
    /** Reading unit Sound bound: line | couplet | triplet */
    sound_bind?: "line" | "couplet" | "triplet";
    sound_bind_n?: number;
    /** Plain-English Sound tape kinship (variation, spine, join) — not Sense. */
    sound_boxes?: string[];
    poetic?: number;
    /** Explore-from-line Pass A frame score (before in-line re-rank). */
    pass_a?: number;
    /** Explore-from-line Pass B in-line chime among Pass A survivors. */
    inline?: number;
    /** Contrary: cosine to the opposing concept that retrieved this line (not to the Ask). */
    probe_similarity?: number;
    /** Contrary: "antithesis_probe" when an opposing concept retrieved the line. */
    contrary_via?: string;
    /** Contrary: concept the evidence matched (or that retrieved the line). */
    contrary_concept?: string;
    /** Contrary: every concept that retrieved this passage. */
    contrary_concepts?: string[];
    contrary_relation?: string;
    contrary_sense?: string;
    contrary_rationale?: string;
    /** strong | plausible | semantic (line reading) · dense (embedding-only) · association */
    contrary_tier?: "strong" | "plausible" | "semantic" | "dense" | "geometric" | "association";
    /** Motif foil claimed without Ask lemma on the line — soft Similar-on-pole watch. */
    contrary_motif_name_only?: boolean;
    /** Words quoted from this passage that express the opposing concept. */
    contrary_evidence?: string[];
    /** "concept" = the concept's own word; "cues" = model-suggested cue words only. */
    contrary_evidence_kind?: "concept" | "cues" | "";
    /** Widen word that retrieved this line, when it is a period spelling. */
    widen_probe?: string;
    /** Held sentence score. The line names that path, so this ranks it. */
    concept_similarity?: number;
    /** Semantic similarity to a model-checked period search term. */
    period_relevance?: number;
    /** Sentence check against the Ask, including when it stayed below the line. */
    sentence_similarity?: number;
    concept_hold?: boolean;
    /** Archive spelling of the Ask. A MiniLM neighbor is not a lane. */
    vocab_lane?: "period";
    /** Lexical Motif lock (exact / stem) — may hold below the Ask cosine bar. */
    exact_match?: boolean;
    lexical_hit?: boolean;
    /** DNB entity / title alias Motif seat. */
    dnb_alias_hold?: boolean;
    /** Desk claim path: exact | composed | probe | cosine | dnb_alias */
    sense_claim?: string;
    sense_claim_form?: string;
    sense_claim_note?: string;
    /** Backend Similar order score (Ask cosine). */
    rank_score?: number;
    rank_source?: string;
};

/** One step on the Research hop stack (Ask → Sound → Sense bridge). */
export type HopKind = "ask" | "sound" | "bridge";

export type HopFrame = {
    kind: HopKind;
    /** Breadcrumb label */
    label: string;
    /** Motif / Ask text for this frame */
    askText: string;
    relation?: "similar" | "opposite" | "orthogonal";
    /** Seed line A (sound) or Z (bridge) */
    seedLine?: string;
    seedHit?: SearchHit;
    results: SearchHit[];
    unfollowed?: SearchGlance[];
    echoVerdict?: string;
};

export type InputAreaProps = {
    currentSoundText: string;
    currentAskText: string;
    availableSources: Map<string, boolean> | undefined;
    selectedWorks: Map<string, boolean>;
    handleSoundText: (text: string) => void;
    handleAskText: (text: string) => void;
    getStory: (text: string) => void;
    getBySound: (data: SoundQuery) => Promise<unknown> | void;
    getByAsk: (data: AskQuery) => void;
    searchMode?: "sense" | "sound";
    soundQuery?: string;
    soundError?: string | null;
    soundMeta?: SoundSearchMeta | null;
    onReturnToSense?: () => void;
    updateAvailableSources: (nextMap: Map<string, boolean>) => void;
    startSpinner: () => void;
    stopSpinner: () => void;
    showSpinner?: boolean;
    searchPreview?: string;
    searchProgress?: SearchProgress | null;
    updateSelectedWorks: (nextMap: Map<string, boolean>) => void;
    sourcesLoadState?: SourcesLoadState;
    sourcesLoadError?: string | null;
    onRetrySources?: () => void;
    askResult?: AskResult | null;
    liveResults?: SearchHit[];
    onOpenFigures?: (figure?: "held" | "dual") => void;
    onDismissHit?: (hit: SearchHit) => void;
    onRankFeedback?: (
        hit: SearchHit,
        label: "rank_too_high" | "rank_too_low",
        rank: number,
        listSize: number
    ) => void;
    onSoundEchoes?: (hit: SearchHit, echoes: SearchHit[]) => void;
    onBridgeSense?: (
        neighbor: SearchHit,
        relation: "similar" | "opposite" | "orthogonal",
        seed?: SearchHit
    ) => void | Promise<void>;
    hopStack?: HopFrame[];
    hopIndex?: number;
    onHopSelect?: (index: number) => void;
    /** Soft stall copy while Ask is live (banner under Search). */
    askStallHint?: string | null;
};

export type SimilarsProps = {
    results: SearchHit[];
    query?: string;
    showSpinner: boolean;
    searchPreview?: string;
    searchProgress?: SearchProgress | null;
    askResult?: AskResult | null;
    soundScope?: {
        sources?: string[];
        works?: string[];
    };
    onTuneAsk?: (text: string) => void;
};

export type LiteraryDeviceHit = {
    name: string;
    evidence: string;
};

export type AskAnalysis = {
    themes?: string[];
    motifs?: string[];
    devices?: LiteraryDeviceHit[];
    question_focus?: string;
};

export type AskResult = {
    answer: string;
    analysis?: AskAnalysis;
    citations?: SearchHit[];
    /** Sense retrieved these; the graph did not hold them — retune bait. */
    unfollowed?: SearchGlance[];
    retrieval?: RetrievalStats;
    thread_id?: string;
    error?: string;
    phase?: string;
    agent?: string;
    awaiting_user?: boolean;
    verdict?: string;
    intent_kind?: string;
    research_interest?: string;
    /** Ask axis used for this run — drives Sound-bridge panel. */
    relation?: "similar" | "opposite" | "orthogonal";
    /** Period Sense candidates when the Ask has no archive claim — reader chooses. */
    sense_forks?: string[];
    qualitative?: string;
    decision_trail?: SearchDecision[];
    tried_queries?: string[];
    /** Works in the current pass / held Matches (not Not followed). */
    looking_at?: SearchWorkCount[];
    /** Works among Not followed asides — separate from Matches. */
    aside_works?: SearchWorkCount[];
    sense_query?: string;
    /** This Contrary run: lines read, words ignored, paths and caps. Session proof. */
    contrary_fan?: ContraryFanReceipt | null;
    /** Top corpus lines grounding the Ask sense (Contrary invent / desk). */
    anchor_lines?: CorpusAnchorLine[] | null;
    /** Active corpus anchor index (0..2). */
    anchor_index?: number;
    /** Wall-clock marks from the last Ask (Figures → Search latency). */
    latency?: {
        ask?: string;
        relation?: string;
        total_ms?: number;
        marks?: {
            name: string;
            dt_ms: number;
            total_ms: number;
            [key: string]: string | number | boolean | null | undefined;
        }[];
    };
    stats?: {
        count?: number;
        target?: number;
        mean_similarity?: number;
        source_n?: number;
        channels?: string[];
        approved?: number;
        unfollowed?: number;
        backend?: string;
        nearby_queries?: number;
    };
};

export type ContraryFanPath = {
    factor: string;
    pole: string;
    cap: number | null;
    held: number;
    capped: boolean;
    /** Provenance for review. Read-only; retrieval never consumes these. */
    origin?: string | null;
    via?: string | null;
    period_from?: string | null;
    contrast_axis?: string | null;
    contrast_sentence?: string | null;
    cues?: string[];
    /** Lines retrieved under this foil (held + not followed). */
    found?: number;
    /** Why a foil with no held lines held none. Empty when it has lines. */
    why?: string;
    /** The reader Kept this foil, so it skipped the foil-level gates. */
    user_kept?: boolean;
    /** A soft reason shown beside a foil that stays on the desk. */
    flag?: string;
};

/** Visible receipt of one Contrary rendering. Session-only; not gold. */
export type ContraryFanReceipt = {
    ask: string;
    uses: string[];
    neighbors: string[];
    ignored: string[];
    paths: ContraryFanPath[];
    dropped: string[];
    /** Why the search rejected each dropped candidate. Blank when not recorded. */
    dropped_why?: Record<string, string>;
    /** Soft Motif-name-only dominance watch (walk-back hint). */
    watch?: string | null;
};

export type AskQuery = {
    question: string;
    thread_id?: string;
    /** When true, continue guide/need_focus reply. Default: new Search from scratch. */
    continue_thread?: boolean;
    sense_query?: string;
    sound_query?: string;
    sources?: string[];
    works?: string[];
    relation?: "similar" | "opposite" | "orthogonal";
    min_syllables?: number;
    max_syllables?: number;
    limit?: number;
    /** Similar claim bar. Default 0.40 when omitted. */
    similar_min?: number;
    /** Embedding-only contrary ceiling. Default −0.14 when omitted. Rarely the Motif claim path. */
    contrary_max?: number;
    /** Motif foils Contrary aims to seat. Default 3 (`_CONTRARY_POLE_MIN`). */
    contrary_pole_min?: number;
    /** Cap on Matches. Omit for no cap. */
    result_limit?: number | null;
    /** Session Contrary Ignore bag. Applied only to this user's next Contrary run. */
    contrary_ignore?: string[];
    /** Foils kicked out for this Ask. Whole-phrase hard filter (Contrary only). */
    contrary_banned?: string[];
    /** Browser tab id, so live Keep/Drop can reach the running search. */
    hitl_window?: string;
    /** Max passages to keep from one pole or factor. */
    contrary_caps?: Record<string, number>;
    /** Poles already on this rendering. Searched as-is. */
    contrary_poles?: string[];
    /** With contrary_poles: also propose replacements for the empty slots. */
    contrary_fill?: boolean;
    /** Reader-selected corpus anchor index (0..2) for Contrary re-invent. */
    contrary_anchor_index?: number;
};

export type Story = {
    content: string;
    reasoning: string;
    role: string;
};

export type SenseQuery = {
    query: string;
    sources?: string[];
    works?: string[];
    limit?: number;
    relation?: "similar" | "opposite" | "orthogonal";
    max_syllables?: number;
};

export type SoundQuery = {
    query: string;
    sources?: string[];
    works?: string[];
    limit?: number;
    relation?: "similar" | "opposite" | "orthogonal";
    meter_filter?: string;
    min_syllables?: number;
    max_syllables?: number;
    from_line?: boolean;
    /** Focus line inside the couplet window of a hot hop. */
    seed_line?: string;
    /** Explicit dragged verse window. Non-empty skips the silent hop seed. */
    seed_lines?: string[];
    /** False when the hop starts from a prose card. */
    seed_is_verse?: boolean;
    /** Sound neighbor genre. Verse is the default from both verse and prose seeds. */
    target_genre?: "verse" | "prose";
    tape_floor?: number;
    stress_tol?: number;
    /** Cold Sound Search scores every eligible line. A hot hop sets from_line. */
    thorough?: boolean;
    exclude_table?: string;
    exclude_id?: number;
    exclude_source?: string;
};

export type SoundSearchMeta = {
    search_tier?: "thorough" | "shortlist" | "hop";
    examined_count?: number;
    score_cap?: number | null;
    candidate_gate?: string;
};

/** UI path: cold scores every eligible line; hop and shortlist are hot. */
export function isColdSoundTier(tier?: string | null): boolean {
    return tier !== "hop" && tier !== "shortlist" && tier !== "hot";
}

export const API_BASE_URL = "/api-backend/";

export const GENERATE_STORY = "generate";
export const USERS = "users";
export const POSTS = "posts";
export const SIMILAR = "similar";
export const SCRB_SRCS = "scriblerus/sources";

export const DEFAULT_WORKS = [
    "beggars_opera",
    "dunciad",
    "elwin_popeworks",
    "essay_on_man_1751",
    "gulliver",
    "memoirs_scriblerus",
    "miscellanies",
    "moral_essays",
    "peri_bathous",
    "pope_iliad",
    "pope_letters",
    "three_hours",
    "volume_one",
] as const;

export const GET = "GET";
export const POST = "POST";
export const PUT = "PUT";
