"use client"
import { useEffect, useRef, useState } from "react";
import { Post, User, GENERATE_STORY, POST, USERS, GET, POSTS, API_BASE_URL, SIMILAR } from "../constants";
import {fetchData} from "../utils/utils";
import InputArea from "./InputArea";
import PreviewArea from "./PreviewArea";
import PostsArea from "./PostsArea";

export default function UIContainer() {

    const [currentUser, setCurrentUser] = useState<User | undefined>(undefined);
    const [users, setUsers] = useState<User[]>([]);
    const [posts, setPosts] = useState<Post[]>([]);
    const [currentText, setCurrentText] = useState<string>("");
    const [currentStory, setCurrentStory] = useState<string>("");
    const [clickedPost, setClickedPost] = useState<number>(-1);

    const handleText = (text: any) => {
        setCurrentText(text);
    };

    const hasFetched = useRef(false);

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

    const getSimilarPosts = async (clickedPostId: number) => {
        const similarPosts = await fetchData(`posts/${clickedPostId}/${SIMILAR}`, POST, clickedPostId);
        console.log("WHAT ARE SIMILAR POSTS? ", similarPosts);
        setClickedPost(clickedPostId);
    };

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
            <main className="flex flex-col flex-1 w-full justify-between py-2 px-2 bg-white dark:bg-black"
            >
                <PostsArea 
                    posts={posts} 
                    currentUser={currentUser}
                    names={userMap}
                    clickedPost={clickedPost}
                    getSimilarPosts={getSimilarPosts} 
                />
                <InputArea currentText={currentText} handleText={handleText} getStory={getStory} />
                <PreviewArea
                    currentUser={currentUser}
                    currentStory={currentStory}
                    postsLength={posts.map(i=>i.id).length}
                    updatePosts={handleUpdatePosts} />
            </main>
        </div>
    )
}