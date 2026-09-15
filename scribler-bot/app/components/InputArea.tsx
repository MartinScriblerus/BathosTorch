import { useEffect, useRef, useState } from "react";
import { InputAreaProps, AskQuery } from "../constants";
import { buildSearchScope } from "../utils/utils";

const DEFAULT_LIMIT = 20;
type RelationMode = "similar" | "opposite" | "orthogonal";

export default function InputArea(props: InputAreaProps) {
    const {
        currentAskText,
        availableSources,
        selectedWorks,
        handleAskText,
        getByAsk,
        startSpinner,
        showSpinner = false,
        searchPreview = "",
        askResult = null,
    } = props;

    const textRef = useRef<HTMLTextAreaElement>(null);
    const [relation, setRelation] = useState<RelationMode>("similar");
    const scope = buildSearchScope(availableSources, selectedWorks);

    const awaitingFollowup = Boolean(askResult?.awaiting_user) && !showSpinner;
    const needFocus = askResult?.phase === "need_focus" || askResult?.verdict === "need_focus";
    const askPlaceholder = showSpinner
        ? (searchPreview || "Searching…")
        : askResult?.awaiting_user && askResult.intent_kind === "direct"
          ? "Name a motif to search, or ask another question"
          : needFocus
            ? "Refine results..."
            : askResult?.awaiting_user
              ? "Where should we take this next?"
              : "What interests you?";
    const askBlurb = showSpinner
        ? (searchPreview ? `${searchPreview}. This box is cleared for your next reply.` : "Searching the corpus. This box is cleared for your next reply.")
        : awaitingFollowup && askResult?.intent_kind === "direct"
          ? "That was a question. Type here to search, or ask something else."
          : needFocus
            ? "Step back for a moment. On what should we be focusing, exactly?"
            : awaitingFollowup
              ? "Waiting on you. Respond here."
              : "What are the broader stakes here?";
    const askLabel = showSpinner
        ? (searchPreview || "Searching")
        : needFocus
          ? "Bearing down"
          : awaitingFollowup
            ? "Reply in the box"
            : "Ask";
    const askButton = showSpinner
        ? (searchPreview || "Searching…")
        : needFocus
          ? "Update"
          : awaitingFollowup
            ? "Send reply"
            : "Start Research";

    const prevAwaiting = useRef(false);

    useEffect(() => {
        textRef.current?.focus();
    }, []);

    useEffect(() => {
        const now = Boolean(askResult?.awaiting_user) && !showSpinner;
        if (now && !prevAwaiting.current) {
            handleAskText("");
            textRef.current?.focus();
        }
        prevAwaiting.current = now;
    }, [askResult?.awaiting_user, askResult?.thread_id, showSpinner, handleAskText]);

    const focusTextarea = () => {
        console.log("HERE?? ", textRef.current);
        textRef.current?.focus();
    };

    const runAsk = () => {
        const question = currentAskText.trim();
        console.log("ANY ? ? ? QUESTION: ", question, "SHOW SPINNER: ", showSpinner )
        if (!question || showSpinner) return;
        startSpinner();
        handleAskText("");
        const data: AskQuery = {
            question,
            sense_query: question,
            relation,
            limit: 20,
            ...scope,
        };
        getByAsk(data);
        requestAnimationFrame(focusTextarea);
    };

    return (
        <div
            className="flex flex-col w-full shrink-0 p-4"
            onMouseDown={(e) => {
                const tag = (e.target as HTMLElement).tagName;
                if (
                    tag === "TEXTAREA" ||
                    tag === "INPUT" ||
                    tag === "SELECT" ||
                    tag === "BUTTON" ||
                    tag === "OPTION"
                ) {
                    return;
                }
                requestAnimationFrame(focusTextarea);
            }}
        >
            {/* <p className="text-xs opacity-70 mt-2">
                {askBlurb}
            </p>
            <label htmlFor="ask-box" className="text-xs mt-2 font-medium opacity-80">
                {askLabel}
            </label> */}
            <label className="flex items-center gap-2 text-xs mt-2">
                <span>Compare</span>
                <select
                    className="text-xs border border-zinc-500 rounded px-1 py-1 bg-transparent"
                    value={relation}
                    onChange={(e) => setRelation(e.target.value as RelationMode)}
                >
                    <option value="similar">Semantic Similarity (for example, lines on topic of "Art")</option>
                    <option value="opposite">Opposition / Semiotic Contrariety (e.g. "lines focused on Nature")</option>
                    <option value="orthogonal">Orthogonal / Contradictory ("Not-Art" & "Not-Nature")</option>

                    <option value="phonetic" disabled={true}>Phonetic (forthcoming)</option>
                </select>
            </label>

            <input 
                type="text"
                disabled={showSpinner}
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
                    w-full
                    h-16
                    rounded-2xl
                    border border-gray-300
                    bg-white
                    px-4
                    py-4
                    my-4
                    text-base text-gray-900
                    placeholder:text-gray-400
                    caret-gray-900
                    focus:outline-none
                    focus:ring-2
                    focus:ring-blue-500
                    focus:border-transparent
                    dark:bg-gray-800
                    dark:border-gray-700
                    dark:text-gray-100
                    dark:placeholder:text-gray-500
                    dark:caret-gray-100
                "
            />

            {/* <textarea
                id="ask-box"
                ref={textRef}
                className="min-h-[128px] mt-2"
                placeholder={askPlaceholder}
                aria-label={askPlaceholder}
                value={currentAskText}
                disabled={showSpinner}
                onChange={(e) => handleAskText(e.target.value)}
                onFocus={(e) => {
                    e.preventDefault(); 
                    // handleAskText("")
                    textRef.current?.click(); 
                }}
                onKeyDown={(e) => {
                    if (e.key === "Enter" && !e.shiftKey) {
                        e.preventDefault();
                        runAsk();
                    }
                }}
            ></textarea> */}
            <button
                type="button"
                className="px-2 min-h-[32px] mb-2 mt-2"
                disabled={showSpinner}
                style={{
                    background: "teal",
                    color: "rgba(255,255,255,.92)",
                    cursor: showSpinner ? "wait" : "pointer",
                    opacity: showSpinner ? 0.7 : 1,
                }}
                onClick={runAsk}
            >
                {askButton}
            </button>
        </div>
    );
}
