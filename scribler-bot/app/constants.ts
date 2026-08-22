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
    currentSenseText: string;
    currentSoundText: string;
    availableSources: Map<string, boolean> | undefined;
    selectedWorks: Map<string, boolean>;
    handleSoundText: (text: string) => void;
    handleSenseText: (text: string) => void;
    getStory: (text: string) => void;
    getBySense: (data: SenseQuery) => void;
    getBySound: (data: SoundQuery) => void;
    updateAvailableSources: (nextMap: Map<string, boolean>) => void;
    startSpinner: () => void;
    stopSpinner: () => void;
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
    variants?: SearchHitVariant[];
}

export type SimilarsProps = {
    results: SearchHit[];
    query?: string;
    showSpinner: boolean;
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