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

export type InputAreaProps = {
    // currentText: string;
    currentSoundText: string;
    currentAskText: string;
    availableSources: Map<string, boolean> | undefined;
    selectedWorks: Map<string, boolean>;
    handleSoundText: (text: string) => void;
    handleAskText: (text: string) => void;
    getStory: (text: string) => void;
    getBySound: (data: SoundQuery) => void;
    getByAsk: (data: AskQuery) => void;
    updateAvailableSources: (nextMap: Map<string, boolean>) => void;
    startSpinner: () => void;
    stopSpinner: () => void;
    showSpinner?: boolean;
    searchPreview?: string;
    askResult?: AskResult | null;
}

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
    posts: any;
    names: Record<number, string>;
    clickedPost: number;
    getSimilarPosts: (number: number) => void;
}

export type SourcesAreaProps = {
    availableSources: Map<string, boolean> | undefined;
    selectedWorks: Map<string, boolean>;
    updateAvailableSources: (nextMap: Map<string, boolean>) => void;
    updateSelectedWorks: (nextMap: Map<string, boolean>) => void;
}

export type SearchHitVariant = {
    id: number;
    table?: string;
    source?: string;
    category?: string;
    text: string;
    full_text?: string;
    match_text?: string;
    similarity: number;
    channel?: "sense" | "sound";
    context?: string;
    work_title?: string;
}

export type SearchHit = {
    id: number;
    table?: string;
    source?: string;
    category?: string;
    text: string;
    full_text?: string;
    match_text?: string;
    similarity: number;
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
}

export type SimilarsProps = {
    results: SearchHit[];
    query?: string;
    showSpinner: boolean;
    searchPreview?: string;
    askResult?: AskResult | null;
    soundScope?: {
        sources?: string[];
        works?: string[];
    };
}

export type LiteraryDeviceHit = {
    name: string;
    evidence: string;
}

export type AskAnalysis = {
    themes?: string[];
    motifs?: string[];
    devices?: LiteraryDeviceHit[];
    question_focus?: string;
}

export type AskResult = {
    answer: string;
    analysis?: AskAnalysis;
    citations?: SearchHit[];
    thread_id?: string;
    error?: string;
    phase?: string;
    agent?: string;
    awaiting_user?: boolean;
    verdict?: string;
    intent_kind?: string;
    research_interest?: string;
    stats?: {
        count?: number;
        target?: number;
        mean_similarity?: number;
        source_n?: number;
        channels?: string[];
        approved?: number;
        backend?: string;
        nearby_queries?: number;
    };
}

export type AskQuery = {
    question: string;
    thread_id?: string;
    sense_query?: string;
    sound_query?: string;
    sources?: string[];
    works?: string[];
    relation?: "similar" | "opposite" | "orthogonal";
    min_syllables?: number;
    max_syllables?: number;
    limit?: number;
}

export type Story = {
    content: string;
    reasoning: string;
    role: string;
}

export type SenseQuery = {
    query: string;
    sources?: string[];
    works?: string[];
    limit?: number;
    relation?: "similar" | "opposite" | "orthogonal";
    max_syllables?: number;
}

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
    exclude_table?: string;
    exclude_id?: number;
}



export const API_BASE_URL = "/api-backend/"

export const GENERATE_STORY = "generate";
export const USERS = "users";
export const POSTS = "posts";
export const SIMILAR = "similar";
export const SCRB_SRCS = "scriblerus/sources"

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