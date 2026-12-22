"use client"
import { useMemo, useState } from "react";
import { SourcesAreaProps } from "../constants";
import {
    collectionsGroupedByAuthor,
    nestedWorksInCollection,
} from "../literaryWorks";

export default function SourcesArea(props: SourcesAreaProps) {
    const {
        availableSources,
        selectedWorks,
        updateAvailableSources,
        updateSelectedWorks,
        sourcesLoadState = "ok",
        sourcesLoadError = null,
        onRetrySources,
    } = props;
    const [panelOpen, setPanelOpen] = useState(false);
    const [expanded, setExpanded] = useState<Set<string>>(new Set());

    const { lumpCount, workCount, excludeCount } = useMemo(() => {
        let lumps = 0;
        let works = 0;
        let excluded = 0;
        for (const group of collectionsGroupedByAuthor()) {
            for (const c of group.collections) {
                const lumpOn = availableSources?.get(c.id) ?? false;
                const nested = nestedWorksInCollection(c);
                if (lumpOn) {
                    if (c.scopeWork) works += 1;
                    else lumps += 1;
                    for (const w of nested) {
                        if (selectedWorks.get(w.id) === false) excluded += 1;
                    }
                } else {
                    for (const w of nested) {
                        if (selectedWorks.get(w.id)) works += 1;
                    }
                }
            }
        }
        return { lumpCount: lumps, workCount: works, excludeCount: excluded };
    }, [availableSources, selectedWorks]);

    const scopeSummary =
        lumpCount === 0 && workCount === 0
            ? "Whole corpus"
            : [
                  lumpCount > 0 ? `${lumpCount} collection${lumpCount === 1 ? "" : "s"}` : null,
                  workCount > 0 ? `${workCount} work${workCount === 1 ? "" : "s"}` : null,
                  excludeCount > 0
                      ? `−${excludeCount} excluded`
                      : null,
              ]
                  .filter(Boolean)
                  .join(" · ");

    const toggleExpand = (collectionId: string) => {
        setExpanded((prev) => {
            const next = new Set(prev);
            if (next.has(collectionId)) next.delete(collectionId);
            else next.add(collectionId);
            return next;
        });
    };

    return (
        <div className="sources-area">
            <button
                type="button"
                className="sources-panel-toggle"
                aria-expanded={panelOpen}
                onClick={() => setPanelOpen((o) => !o)}
            >
                <span className="sources-panel-title">Works to search</span>
                <span className="sources-panel-summary">
                    {sourcesLoadState === "loading"
                        ? "Loading corpus…"
                        : sourcesLoadState === "error"
                          ? "API offline · built-in list"
                          : scopeSummary}
                </span>
                <span className="sources-panel-chevron" aria-hidden>
                    {panelOpen ? "▴" : "▾"}
                </span>
            </button>

            {sourcesLoadState === "error" ? (
                <div className="sources-load-banner" role="status">
                    <p className="sources-load-banner-text">
                        Live works inventory failed
                        {sourcesLoadError ? ` (${sourcesLoadError})` : ""}.
                        Built-in Club collections still work for scoping; Search needs the
                        API up.
                    </p>
                    {onRetrySources ? (
                        <button
                            type="button"
                            className="sources-load-retry"
                            onClick={onRetrySources}
                        >
                            Retry
                        </button>
                    ) : null}
                </div>
            ) : null}

            {panelOpen ? (
                <div className="sources-panel-body">
                    {/* <p className="sources-panel-hint">
                        Leave unchecked for the whole corpus. Checks combine with OR.
                        Under a checked collection, uncheck a work to leave it out.
                    </p> */}
                    {collectionsGroupedByAuthor().map((group) => (
                    <div key={group.id} className="sources-author-group">
                        <p className="sources-author">{group.label}</p>
                    {group.collections.map((collection) => {
                        const lumpChecked = availableSources?.get(collection.id) ?? false;
                        const nested = nestedWorksInCollection(collection);
                        const hasWorks = nested.length > 0;
                        const isExpanded = expanded.has(collection.id);
                        const nestedOn = nested.filter((w) =>
                            lumpChecked
                                ? selectedWorks.get(w.id) !== false
                                : Boolean(selectedWorks.get(w.id))
                        ).length;
                        const nestedExcluded = lumpChecked
                            ? nested.length - nestedOn
                            : 0;

                        return (
                            <div key={collection.id} className="sources-row">
                                <div className="flex items-center gap-1.5 py-0.5">
                                    <label className="flex items-center space-x-2 flex-1 min-w-0">
                                        <input
                                            type="checkbox"
                                            id={collection.id}
                                            checked={lumpChecked}
                                            onChange={(e) => {
                                                const on = e.target.checked;
                                                const nextMap = new Map(availableSources ?? []);
                                                nextMap.set(collection.id, on);
                                                updateAvailableSources(nextMap);
                                                if (nested.length) {
                                                    const nextWorks = new Map(selectedWorks);
                                                    if (on) {
                                                        for (const work of nested) {
                                                            nextWorks.set(work.id, true);
                                                        }
                                                    } else {
                                                        for (const work of nested) {
                                                            nextWorks.delete(work.id);
                                                        }
                                                    }
                                                    updateSelectedWorks(nextWorks);
                                                }
                                            }}
                                        />
                                        <span className="text-xs leading-snug">{collection.title}</span>
                                    </label>
                                    {hasWorks ? (
                                        <button
                                            type="button"
                                            className="sources-expand"
                                            aria-expanded={isExpanded}
                                            aria-label={
                                                isExpanded
                                                    ? `Hide ${nested.length} works in ${collection.title}`
                                                    : `Show ${nested.length} works in ${collection.title}`
                                            }
                                            onClick={() => toggleExpand(collection.id)}
                                        >
                                            <span className="sources-expand-label">
                                                {isExpanded ? "Works ▾" : "Works ▸"}
                                            </span>
                                            <span className="sources-expand-count">
                                                {lumpChecked && nestedExcluded > 0
                                                    ? `${nestedOn}/${nested.length}`
                                                    : nestedOn > 0 && !lumpChecked
                                                      ? `${nestedOn}/${nested.length}`
                                                      : nested.length}
                                            </span>
                                        </button>
                                    ) : null}
                                </div>
                                {hasWorks && isExpanded ? (
                                    <div className="sources-nested ml-4 border-l border-zinc-600/40 pl-2 mb-1">
                                        {nested.map((work) => {
                                            const workOn = lumpChecked
                                                ? selectedWorks.get(work.id) !== false
                                                : Boolean(selectedWorks.get(work.id));
                                            return (
                                                <label
                                                    key={work.id}
                                                    className="flex items-start space-x-2 py-0.5"
                                                >
                                                    <input
                                                        type="checkbox"
                                                        id={work.id}
                                                        checked={workOn}
                                                        onChange={(e) => {
                                                            const nextWorks = new Map(selectedWorks);
                                                            if (lumpChecked) {
                                                                if (e.target.checked) {
                                                                    nextWorks.set(work.id, true);
                                                                    updateSelectedWorks(nextWorks);
                                                                } else {
                                                                    nextWorks.set(work.id, false);
                                                                    const stillOn = nested.some(
                                                                        (w) =>
                                                                            w.id !== work.id &&
                                                                            nextWorks.get(w.id) !== false
                                                                    );
                                                                    if (!stillOn) {
                                                                        const nextMap = new Map(
                                                                            availableSources ?? []
                                                                        );
                                                                        nextMap.set(
                                                                            collection.id,
                                                                            false
                                                                        );
                                                                        for (const w of nested) {
                                                                            nextWorks.delete(w.id);
                                                                        }
                                                                        updateAvailableSources(nextMap);
                                                                        updateSelectedWorks(nextWorks);
                                                                    } else {
                                                                        updateSelectedWorks(nextWorks);
                                                                    }
                                                                }
                                                            } else {
                                                                nextWorks.set(
                                                                    work.id,
                                                                    e.target.checked
                                                                );
                                                                updateSelectedWorks(nextWorks);
                                                            }
                                                        }}
                                                    />
                                                    <span className="text-xs opacity-90 leading-snug">
                                                        {work.title}
                                                    </span>
                                                </label>
                                            );
                                        })}
                                    </div>
                                ) : null}
                            </div>
                        );
                    })}
                    </div>
                    ))}
                </div>
            ) : null}
        </div>
    );
}
