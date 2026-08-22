"use client"
import { useState } from "react";
import { SourcesAreaProps } from "../constants";
import { SOURCE_COLLECTIONS } from "../literaryWorks";

export default function SourcesArea(props: SourcesAreaProps) {
    const {
        availableSources,
        selectedWorks,
        updateAvailableSources,
        updateSelectedWorks,
    } = props;
    const [expanded, setExpanded] = useState<Set<string>>(new Set());

    const toggleExpand = (collectionId: string) => {
        setExpanded((prev) => {
            const next = new Set(prev);
            if (next.has(collectionId)) next.delete(collectionId);
            else next.add(collectionId);
            return next;
        });
    };

    return (
        <div >
            {SOURCE_COLLECTIONS.map((collection) => {
                const lumpChecked = availableSources?.get(collection.id) ?? false;
                const hasWorks = Boolean(collection.works?.length);
                const isExpanded = expanded.has(collection.id);

                return (
                    <div key={collection.id} >
                        <div className="flex items-start gap-1 py-0.5">
                            <label className="flex items-start space-x-2 flex-1">
                                <input
                                    type="checkbox"
                                    id={collection.id}
                                    checked={lumpChecked}
                                    onChange={(e) => {
                                        const nextMap = new Map(availableSources ?? []);
                                        nextMap.set(collection.id, e.target.checked);
                                        updateAvailableSources(nextMap);
                                        if (e.target.checked && collection.works?.length) {
                                            const nextWorks = new Map(selectedWorks);
                                            for (const work of collection.works) {
                                                nextWorks.delete(work.id);
                                            }
                                            updateSelectedWorks(nextWorks);
                                        }
                                    }}
                                />
                                <span className="text-xs">{collection.title}</span>
                            </label>
                            {hasWorks ? (
                                <button
                                    type="button"
                                    className="text-xs px-1 opacity-70 hover:opacity-100"
                                    aria-expanded={isExpanded}
                                    onClick={() => toggleExpand(collection.id)}
                                >
                                    {isExpanded ? "−" : "+"}
                                </button>
                            ) : null}
                        </div>
                        {hasWorks && isExpanded ? (
                            <div className="ml-4 border-l border-zinc-600/40 pl-2 mb-1">
                                {collection.works!.map((work) => (
                                    <label
                                        key={work.id}
                                        className="flex items-start space-x-2 py-0.5"
                                    >
                                        <input
                                            type="checkbox"
                                            id={work.id}
                                            checked={lumpChecked || (selectedWorks.get(work.id) ?? false)}
                                            disabled={lumpChecked}
                                            onChange={(e) => {
                                                const nextWorks = new Map(selectedWorks);
                                                nextWorks.set(work.id, e.target.checked);
                                                updateSelectedWorks(nextWorks);
                                            }}
                                        />
                                        <span className="text-xs opacity-90">{work.title}</span>
                                    </label>
                                ))}
                            </div>
                        ) : null}
                    </div>
                );
            })}
        </div>
    );
}
