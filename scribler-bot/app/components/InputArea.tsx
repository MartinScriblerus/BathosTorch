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
            ? "A line from the results, a speaker, or a tighter motif"
            : askResult?.awaiting_user
              ? "Your reply — a line, motif, or Club name to search next"
              : "A question, line, or motif — Sense starts here";
    const askBlurb = showSpinner
        ? (searchPreview ? `${searchPreview}. This box is cleared for your next reply.` : "Searching the corpus. This box is cleared for your next reply.")
        : awaitingFollowup && askResult?.intent_kind === "direct"
          ? "That was a question. Type here to search, or ask something else."
          : needFocus
            ? "The last pass scattered. Send a tighter focus; the lines stay on the left."
            : awaitingFollowup
              ? "Waiting on you. This box is empty so you can answer without editing the last Ask."
              : "Ask the corpus. After each round the box clears so you can reply.";
    const askLabel = showSpinner
        ? (searchPreview || "Searching")
        : needFocus
          ? "Bear down"
          : awaitingFollowup
            ? "Your reply"
            : "Ask";
    const askButton = showSpinner
        ? (searchPreview || "Searching…")
        : needFocus
          ? "Bear down"
          : awaitingFollowup
            ? "Send reply"
            : "Ask the corpus";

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
        textRef.current?.focus();
    };

    const runAsk = () => {
        const question = currentAskText.trim();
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
            className="flex flex-col w-full shrink-0"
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
            <p className="text-xs opacity-70 mt-2">
                {askBlurb}
            </p>
            <label htmlFor="ask-box" className="text-xs mt-2 font-medium opacity-80">
                {askLabel}
            </label>
            <label className="flex items-center gap-2 text-xs mt-2">
                <span>Compare</span>
                <select
                    className="text-xs border border-zinc-500 rounded px-1 py-1 bg-transparent"
                    value={relation}
                    onChange={(e) => setRelation(e.target.value as RelationMode)}
                >
                    <option value="similar">Similar</option>
                    <option value="opposite">Opposite</option>
                    <option value="orthogonal">Orthogonal</option>
                </select>
            </label>

            <textarea
                id="ask-box"
                ref={textRef}
                className="min-h-[128px] mt-2"
                placeholder={askPlaceholder}
                aria-label={askPlaceholder}
                value={currentAskText}
                disabled={showSpinner}
                onChange={(e) => handleAskText(e.target.value)}
                onKeyDown={(e) => {
                    if (e.key === "Enter" && !e.shiftKey) {
                        e.preventDefault();
                        runAsk();
                    }
                }}
            ></textarea>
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
