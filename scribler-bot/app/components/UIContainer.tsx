"use client"
import { useCallback, useEffect, useRef, useState } from "react";
import { Post, User, GENERATE_STORY, POST, USERS, GET, POSTS, API_BASE_URL, SIMILAR, SoundQuery, AskQuery, AskResult, SCRB_SRCS } from "../constants";
import { DEFAULT_COLLECTION_IDS } from "../literaryWorks";
import {fetchData, streamAsk, buildSearchScope} from "../utils/utils";
import InputArea from "./InputArea";
import PreviewArea from "./PreviewArea";
import PostsArea from "./PostsArea";
import SourcesArea from "./SourcesArea";
import SimilarsArea from "./SimilarsArea";

export default function UIContainer() {

    const [currentUser, setCurrentUser] = useState<User | undefined>(undefined);
    const [users, setUsers] = useState<User[]>([]);
    const [posts, setPosts] = useState<Post[]>([]);
    
    const [sources,setSources] = useState<string[]>([]);
    

    const [currentText, setCurrentText] = useState<string>("");
    const [currentStory, setCurrentStory] = useState<string>("");

    const [currentSoundText, setCurrentSoundText] = useState<string>("");
    const [currentAskText, setCurrentAskText] = useState<string>("");
    const [currentSound, setSoundQuery] = useState<SoundQuery>({
        query: "",
    });
    const [searchHits, setSearchHits] = useState<{ query: string; results: any[] }>({
        query: "",
        results: [],
    });
    const [askResult, setAskResult] = useState<AskResult | null>(null);
    const [askThreadId, setAskThreadId] = useState<string | undefined>(undefined);

    const [availableSources, setAvailableSources] = useState<Map<string, boolean>>(
        () => new Map(DEFAULT_COLLECTION_IDS.map((id) => [id, false]))
    );
    const [selectedWorks, setSelectedWorks] = useState<Map<string, boolean>>(new Map());
    const [showSpinner, setShowSpinner] = useState(false);
    const [searchPreview, setSearchPreview] = useState("");

    const handleSoundText = useCallback((text: string) => {
        setCurrentSoundText(text);
    }, []);

    const handleAskText = useCallback((text: string) => {
        setCurrentAskText(text);
    }, []);

    const hasFetched = useRef(false);

    const startSpinner = () => {
        if (showSpinner) return;
        setSearchPreview("Parsing intent");
        setShowSpinner(true);
    }
    const stopSpinner = () => {
        setShowSpinner(false);
        setSearchPreview("");
    }

    useEffect(() => {
        (async() => {
            try {
                const getSources = await fetchData(SCRB_SRCS, GET);
                setAvailableSources((prev) => {
                    const newMap = new Map(prev);
                    getSources.sources.forEach((src: { name: string }) => {
                        if (!newMap.has(src.name)) {
                            newMap.set(src.name, false);
                        }
                    });
                    return newMap;
                });
            } catch (e) {
                console.error("failed to load works/sources", e);
            }
        })();
    }, []);

    useEffect(() => {

        if (hasFetched.current) return;
        hasFetched.current = true; // set this synchronously, immediately, before any await

        if (currentUser) return;
        (async () => {
            try {
                const usersFetch = await fetchData(USERS, GET);
                const postsFetch = await fetchData(POSTS, GET);
                const rand = Math.random();
                if (usersFetch && usersFetch.length < 1) {
                    const newUser = await fetchData(USERS, POST, { name: "Matt" });
                    setCurrentUser(newUser);
                    setUsers([newUser]);
                } else {
                    console.log("OOF!! ", Object.keys(usersFetch).length > 1, usersFetch)

                    const random = Math.round(rand);
                    console.log("EEEESG ", random);
                    setCurrentUser(usersFetch[random]);

                    setUsers(usersFetch);
                }
                console.log("CURR USER IS???? ", rand, currentUser);
                setPosts(Object.values(postsFetch));
            } catch (e) {
                console.error("failed to get/create user", e);
            }
        })();
    }, []);

    const getStory = async(prompt: string) => {
        const promptExpanded = 'Convert the following statement into a heroic couplet in the style of Alexander Pope: """' + prompt + '""" '
        try {
            const result = await fetchData(GENERATE_STORY, POST, {prompt: promptExpanded});
            setCurrentStory(result?.result?.choices[0]?.message?.content || currentStory);
        } catch (e: any) {
            console.error("error message: ", e);
        }
    }
    
    const handleUpdatePosts = async (newPost: Post) => {
        try {
            const res = await fetchData(POSTS, POST, {author_id: currentUser?.id, text: newPost.text, likes: 0});
            setPosts((x) => [...x, res]);
        } catch (e) {

        }
    };

    const updateAvailableSources = (sourcesMap: Map<string, boolean>) => {
        setAvailableSources(sourcesMap);
    }

    const updateSelectedWorks = (worksMap: Map<string, boolean>) => {
        setSelectedWorks(worksMap);
    }

    const getBySound = async (data: SoundQuery) => {
        try {
            const result = await fetchData("scriblerus/search-by-sound", POST, data);
            setSoundQuery(data);
            setSearchHits({ query: data.query, results: result?.results ?? [] });
            setAskResult(null);
            return result;
        } catch (e) {
            console.error("sound search failed:", e);
        } finally {
            stopSpinner();
        }
    }

    const getByAsk = async (data: AskQuery) => {
        setCurrentAskText("");
        try {
            const result = await streamAsk({
                question: data.question,
                thread_id: askThreadId,
                sense_query: data.sense_query,
                sound_query: data.sound_query,
                sources: data.sources,
                works: data.works,
                relation: data.relation,
                min_syllables: data.min_syllables,
                max_syllables: data.max_syllables,
                limit: data.limit,
            }, (preview) => {
                setSearchPreview(preview);
            });
            setAskThreadId(result?.thread_id || askThreadId);
            setAskResult({
                answer: result?.answer || "",
                analysis: result?.analysis,
                citations: result?.citations || [],
                thread_id: result?.thread_id,
                phase: result?.phase,
                agent: result?.agent,
                awaiting_user: result?.awaiting_user,
                verdict: result?.verdict,
                stats: result?.stats,
                intent_kind: result?.intent_kind,
                research_interest: result?.research_interest,
            });
            setSearchHits({
                query: result?.research_interest || result?.sense_query || data.question,
                results: result?.citations ?? [],
            });
            return result;
        } catch (e: any) {
            console.error("ask failed:", e);
            setAskResult({
                answer: "",
                error: e?.message || "Ask failed. Is the API running?",
            });
            setSearchHits({ query: data.question, results: [] });
        } finally {
            stopSpinner();
        }
    }

    const authorIds = new Set(posts.map(post => post.author_id));

    const userMap: Record<number, string> = users.reduce((acc, user) => {
        if (authorIds.has(user.id)) {
            acc[user.id] = user.name;
        }
        return acc;
    }, {} as Record<string, string>);


    
    return (
        <div
            className="flex flex-col"
            style={{
                height: "100vh",
                width: "100vw",
                background: "rgba(12, 7, 32, 0.92)"
            }}
        >
            <main className="flex flex-col-reverse flex-1 w-full min-h-0 justify-between py-2 px-2 bg-white dark:bg-black">
                <div className="grid w-full h-full min-h-0 grid-cols-5 gap-2">
                    <div className="flex col-span-3 min-h-0 overflow-hidden">
                        <SimilarsArea 
                        results={searchHits.results} query={searchHits.query} showSpinner={showSpinner} searchPreview={searchPreview} askResult={askResult} soundScope={buildSearchScope(availableSources, selectedWorks)} />
                    </div>
                    <div className="flex flex-col col-span-2 min-h-0 overflow-y-auto">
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
                            updateAvailableSources={updateAvailableSources}
                            startSpinner={startSpinner}
                            stopSpinner={stopSpinner}
                            showSpinner={showSpinner}
                            searchPreview={searchPreview}
                            askResult={askResult}
                        />
                        <SourcesArea
                            availableSources={availableSources}
                            selectedWorks={selectedWorks}
                            updateAvailableSources={updateAvailableSources}
                            updateSelectedWorks={updateSelectedWorks}
                        />
                    </div>
                </div>
                {/* <div className="grid grid-cols-10">
                    <InputArea
                        currentText={currentText}
                        currentSenseText={currentSenseText}
                        currentSoundText={currentSoundText}
                        availableSources={availableSources}
                        handleText={handleText} 
                        getStory={getStory} 
                        getBySense={getBySense}
                        getBySound={getBySound}  
                        updateAvailableSources={updateAvailableSources}  
                    />
                    <PreviewArea
                        currentUser={currentUser}
                        currentStory={currentStory}
                        currentSense={currentSense}
                        currentSound={currentSound}
                        postsLength={posts.map(i=>i.id).length}
                        updatePosts={handleUpdatePosts} />
                </div> */}
            </main>
        </div>
    )
}