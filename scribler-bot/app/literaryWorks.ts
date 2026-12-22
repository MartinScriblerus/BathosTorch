/** Single Club author, or jointly written Club work. */
export type ClubAuthorId =
    | "pope"
    | "warburton"
    | "swift"
    | "gay"
    | "arbuthnot"
    | "parnell"
    | "collaborative";

export const CLUB_AUTHOR_LABELS: Record<ClubAuthorId, string> = {
    pope: "Pope",
    warburton: "William Warburton",
    swift: "Swift",
    gay: "Gay",
    arbuthnot: "Arbuthnot",
    parnell: "Parnell",
    collaborative: "Collaboratively authored",
};

const CLUB_AUTHOR_ORDER: ClubAuthorId[] = [
    "pope",
    "warburton",
    "swift",
    "gay",
    "arbuthnot",
    "parnell",
    "collaborative",
];

/** DB source key for a scraped collection lump. */
export type SourceCollection = {
    id: string;
    title: string;
    author: ClubAuthorId;
    /** Optional individual works within this collection (poems, editions, etc.) */
    works?: LiteraryWorkDef[];
    /** Check this row as a literary work id, not a whole source lump. */
    scopeWork?: string;
    /**
     * When the lump is fully checked, search these work ids instead of the
     * source. Used when a former nested work now has its own top-level row.
     */
    scopeWorks?: string[];
};

export type LiteraryWorkDef = {
    id: string;
    title: string;
    /** Override when a nested work is not the collection's author. */
    author?: ClubAuthorId;
};

export type ClubPick = { id: string; title: string };

/** One Club source for Pope's Iliad. Nested poem/preface ids are the same translation. */
export const ILIAD_SOURCE = "pope_iliad";
const ILIAD_TITLE = "Iliad translation";

/** Default lump groupings — this is the norm in the checkbox UI. */
export const SOURCE_COLLECTIONS: SourceCollection[] = [
    {
        id: "early_shorter_poems",
        title: "Early Poems",
        author: "pope",
        scopeWork: "early_shorter_poems",
    },
    { id: "rape_of_the_lock", title: "The Rape of the Lock", author: "pope" },
    {
        id: "eloisa",
        title: "Eloisa to Abelard",
        author: "pope",
        scopeWork: "eloisa",
    },
    {
        id: "essay_on_criticism_collection",
        title: "An Essay on Criticism",
        author: "pope",
        works: [
            { id: "essay_on_criticism", title: "An Essay on Criticism" },
            {
                id: "warburton_essay_on_criticism",
                title: "Warburton's Notes on An Essay on Criticism",
                author: "warburton",
            },
        ],
        scopeWorks: [
            "essay_on_criticism",
            "warburton_essay_on_criticism",
        ],
    },
    {
        id: "volume_one",
        title: "Pastorals & Georgics",
        author: "pope",
        works: [
            { id: "pastorals", title: "Pastorals" },
            { id: "windsor_forest", title: "Windsor Forest" },
            { id: "messiah", title: "Messiah" },
        ],
        // Temple of Fame is its own row. Keep the Pastorals discourse with this lump.
        scopeWorks: [
            "pastorals",
            "windsor_forest",
            "messiah",
            "discourse_on_pastorals",
        ],
    },
    {
        id: "temple_of_fame",
        title: "The Temple of Fame",
        author: "pope",
        scopeWork: "temple_of_fame",
    },
    {
        id: "essay_on_man_1751",
        title: "Essay on Man",
        author: "pope",
        works: [
            { id: "essay_on_man", title: "Essay on Man" },
            { id: "universal_prayer", title: "Universal Prayer" },
            {
                id: "warburton_essay_on_man_notes",
                title: "Warburton's Notes on Essay on Man",
                author: "warburton",
            },
            {
                id: "warburton_universal_prayer_notes",
                title: "Warburton's Notes on Universal Prayer",
                author: "warburton",
            },
        ],
    },
    {
        id: "moral_essays",
        title: "Moral Epistles & Imitations",
        author: "pope",
        works: [
            { id: "epistle_to_cobham", title: "Epistle to Cobham" },
            { id: "epistle_to_a_lady", title: "Epistle to a Lady" },
            { id: "epistle_to_bathurst", title: "Epistle to Bathurst" },
            { id: "epistle_to_burlington", title: "Epistle to Burlington" },
            { id: "epistle_to_addison", title: "Epistle to Addison" },
            { id: "epistle_to_arbuthnot", title: "Epistle to Dr Arbuthnot" },
            { id: "epistle_to_fortescue", title: "To Fortescue" },
            { id: "epistle_to_bethel", title: "To Bethel" },
            { id: "epistle_to_bolingbroke", title: "To Bolingbroke" },
            { id: "epistle_to_murray", title: "To Murray" },
            { id: "epistle_to_augustus", title: "To Augustus" },
            { id: "second_horatian_epistle", title: "Horatian Imitations" },
            { id: "epilogue_to_the_satires", title: "Epilogue to the Satires" },
            { id: "donne_imitations", title: "Imitations of Donne" },
        ],
    },
    {
        id: "pope_iliad",
        title: "Iliad translation",
        author: "pope",
        works: [
            { id: "iliad", title: "The Iliad" },
            { id: "iliad_preface", title: "Pope's Preface" },
        ],
    },
    { id: "dunciad", title: "The Dunciad", author: "pope" },
    { id: "peri_bathous", title: "Peri Bathous", author: "pope" },
    { id: "pope_letters", title: "Letters", author: "pope" },
    { id: "gulliver", title: "Gulliver's Travels", author: "swift" },
    { id: "tale_of_a_tub", title: "A Tale of a Tub", author: "swift" },
    { id: "battle_of_the_books", title: "Battle of the Books", author: "swift" },
    {
        id: "mechanical_operation",
        title: "Mechanical Operation of the Spirit",
        author: "swift",
    },
    { id: "gay_trivia", title: "Trivia", author: "gay" },
    { id: "gay_shepherds_week", title: "The Shepherd's Week", author: "gay" },
    { id: "beggars_opera", title: "Beggar's Opera", author: "gay" },
    { id: "parnell_hermit", title: "The Hermit", author: "parnell" },
    {
        id: "memoirs_scriblerus",
        title: "Scriblerus's Memoirs",
        author: "collaborative",
    },
    {
        id: "three_hours",
        title: "Three Hours After Marriage",
        author: "collaborative",
    },
    {
        id: "miscellanies",
        title: "Miscellanies",
        author: "collaborative",
        works: [
            {
                id: "cannot_rain",
                title: "It Cannot Rain but It Pours",
                author: "arbuthnot",
            },
            {
                id: "modest_proposal",
                title: "A Modest Proposal",
                author: "swift",
            },
            {
                id: "origin_of_sciences",
                title: "Origin of Sciences",
                author: "collaborative",
            },
        ],
    },
];

export const DEFAULT_COLLECTION_IDS = SOURCE_COLLECTIONS.map((c) => c.id);

/**
 * Sense-pad Club dropdown keeps the prior source vocabulary.
 * Works-to-search regrouping must not rename gold `source` ids.
 */
const CLUB_SOURCE_COLLECTIONS: SourceCollection[] = [
    {
        id: "elwin_popeworks",
        title: "Early Poems",
        author: "pope",
        works: [
            { id: "rape_of_the_lock", title: "The Rape of the Lock" },
            { id: "eloisa", title: "Eloisa to Abelard" },
            { id: "essay_on_criticism", title: "An Essay on Criticism" },
            {
                id: "warburton_essay_on_criticism",
                title: "Warburton's Notes on An Essay on Criticism",
                author: "warburton",
            },
            { id: "universal_prayer_elwin", title: "Universal Prayer" },
            { id: "early_shorter_poems", title: "Early Shorter Poems" },
        ],
    },
    {
        id: "volume_one",
        title: "Pastorals & Georgics",
        author: "pope",
        works: [
            { id: "pastorals", title: "Pastorals" },
            { id: "windsor_forest", title: "Windsor Forest" },
            { id: "temple_of_fame", title: "The Temple of Fame" },
            { id: "messiah", title: "Messiah" },
        ],
    },
    ...SOURCE_COLLECTIONS.filter(
        (c) =>
            c.id !== "early_shorter_poems" &&
            c.id !== "rape_of_the_lock" &&
            c.id !== "eloisa" &&
            c.id !== "essay_on_criticism_collection" &&
            c.id !== "volume_one" &&
            c.id !== "temple_of_fame"
    ),
];

function workAuthor(
    collection: SourceCollection,
    work?: LiteraryWorkDef
): ClubAuthorId {
    return work?.author ?? collection.author;
}

/** Search-panel lumps grouped by Club author. */
export function collectionsGroupedByAuthor(): {
    id: ClubAuthorId;
    label: string;
    collections: SourceCollection[];
}[] {
    const buckets = new Map<ClubAuthorId, SourceCollection[]>();
    for (const id of CLUB_AUTHOR_ORDER) buckets.set(id, []);
    for (const c of SOURCE_COLLECTIONS) {
        buckets.get(c.author)?.push(c);
    }
    return CLUB_AUTHOR_ORDER.filter((id) => (buckets.get(id) || []).length > 0).map(
        (id) => ({
            id,
            label: CLUB_AUTHOR_LABELS[id],
            collections: buckets.get(id) || [],
        })
    );
}

/**
 * Sense-pad Club work dropdown: author groups, then jointly written Club work.
 * Peri Bathous is Pope. A mixed collection stays in the list as the whole
 * lump, and its pieces stay under the authors who wrote them.
 */
export function clubWorkGroups(): { label: string; options: ClubPick[] }[] {
    const buckets = new Map<ClubAuthorId, ClubPick[]>();
    for (const id of CLUB_AUTHOR_ORDER) buckets.set(id, []);

    const add = (author: ClubAuthorId, pick: ClubPick) => {
        const list = buckets.get(author);
        if (!list || list.some((p) => p.id === pick.id)) return;
        list.push(pick);
    };

    for (const c of CLUB_SOURCE_COLLECTIONS) {
        if (c.id === ILIAD_SOURCE) {
            add(c.author, { id: c.id, title: ILIAD_TITLE });
            continue;
        }
        const nested = nestedWorksInCollection(c);
        if (nested.length === 0) {
            add(c.author, { id: c.id, title: c.title });
            continue;
        }
        const authors = new Set(nested.map((w) => workAuthor(c, w)));
        const mixed = authors.size > 1 || !authors.has(c.author);
        if (!mixed) {
            // add(c.author, { id: c.id, title: `${c.title} (whole)` });
                        add(c.author, { id: c.id, title: `${c.title}` });
        } else {
            // A same-titled child already stands for the collection's own
            // author; listing the lump too would show the title twice.
            const sameTitledChild = nested.some(
                (w) =>
                    foldTitle(w.title) === foldTitle(c.title) &&
                    workAuthor(c, w) === c.author
            );
            if (!sameTitledChild) add(c.author, { id: c.id, title: c.title });
        }
        for (const w of nested) {
            add(workAuthor(c, w), { id: w.id, title: w.title });
        }
    }

    return CLUB_AUTHOR_ORDER.filter((id) => (buckets.get(id) || []).length > 0).map(
        (id) => ({
            label: CLUB_AUTHOR_LABELS[id],
            options: buckets.get(id) || [],
        })
    );
}

function foldTitle(s: string): string {
    return s.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
}

/**
 * Nested works shown under a collection checkbox.
 * Hide a lone child that is the same title as the parent lump.
 */
export function nestedWorksInCollection(collection: SourceCollection): LiteraryWorkDef[] {
    const works = collection.works ?? [];
    if (works.length === 0) return [];
    if (works.length === 1) {
        const parent = foldTitle(collection.title);
        const child = foldTitle(works[0].title);
        if (parent === child || parent.startsWith(child) || child.startsWith(parent)) {
            return [];
        }
    }
    return works;
}

export const collectionTitle = (id: string): string =>
    SOURCE_COLLECTIONS.find((c) => c.id === id)?.title ??
    id.replaceAll("_", " ").replace(/\b\w/g, (c) => c.toUpperCase());

/**
 * Source-lump titles for MatchWorks / charts — features (Modest Proposal, Tub
 * sections, Essay epistles, …) roll into their collection so they are not
 * counted beside the parent residual.
 * Aligned with literary_works.SOURCE_TITLES on the server.
 */
export const SOURCE_LUMP_TITLES: Record<string, string> = {
    elwin_popeworks: "Pope Early Poems",
    volume_one: "Pope Volume One",
    essay_on_man_1751: "Essay on Man",
    moral_essays: "Moral Satire and Epistles",
    pope_iliad: "Pope's Iliad",
    dunciad: "The Dunciad",
    gulliver: "Gulliver's Travels",
    peri_bathous: "Peri Bathous",
    memoirs_scriblerus: "Scriblerus's Memoirs",
    pope_letters: "Pope's Letters",
    miscellanies: "Miscellanies",
    beggars_opera: "Beggar's Opera",
    three_hours: "Three Hours After Marriage",
    tale_of_a_tub: "A Tale of a Tub",
    parnell_hermit: "Parnell — The Hermit",
    gay_trivia: "Trivia",
    gay_shepherds_week: "The Shepherd's Week",
    mechanical_operation: "Mechanical Operation of the Spirit",
    battle_of_the_books: "Battle of the Books",
};

/** Collapse a fine work_title (section / epistle / nested feature) to its lump. */
export function rollupWorkTitle(fine: string): string {
    const t = (fine || "").trim();
    if (!t) return "Untitled";
    // "A Tale of a Tub — Section VII" / em/en dashes
    const dash = t.match(/^(.+?)\s*[—–]\s+/);
    if (dash) return dash[1].trim();
    // "Essay on Man, Epistle IV" / "Trivia, Book I" / "Epilogue to the Satires, I"
    const commaPart = t.match(
        /^(Essay on Man|Trivia|Epilogue to the Satires|Shepherd's Week)\s*,/i
    );
    if (commaPart) return commaPart[1].trim();
    return t;
}

/** Collection lump for strip / filter / charts (not the HitCard line label). */
export function lumpTitleForHit(hit: {
    source?: string;
    category?: string;
    work_title?: string;
    work?: string;
}): string {
    if (isUniversalPrayerCategory(hit.category)) return "Universal Prayer";
    const fine = (hit.work_title || hit.work || "").trim();
    if (fine.toLowerCase() === "universal prayer") return "Universal Prayer";
    const src = (hit.source || "").trim();
    if (src && SOURCE_LUMP_TITLES[src]) return SOURCE_LUMP_TITLES[src];
    if (src) return collectionTitle(src);
    return rollupWorkTitle(fine);
}

const CATEGORY_TITLES: Record<string, string> = {
    essay_on_criticism_poem: "An Essay on Criticism",
    essay_on_criticism_contents: "An Essay on Criticism",
    elwin_preface_essay_on_criticism: "An Essay on Criticism",
    warburton_essay_on_eoc: "Warburton's Notes on An Essay on Criticism",
    warburton_essay_on_eoc_elwin_intro: "An Essay on Criticism",
    epistle_1: "Essay on Man, Epistle I",
    epistle_2: "Essay on Man, Epistle II",
    epistle_3: "Essay on Man, Epistle III",
    epistle_4: "Essay on Man, Epistle IV",
    warburton_essay_on_man_appendix: "Warburton's Notes on Essay on Man",
    warburton_essay_on_man_notes: "Warburton's Notes on Essay on Man",
    warburton_universal_prayer_notes: "Warburton's Notes on Universal Prayer",
    universal_prayer: "Universal Prayer",
    universal_prayer_poem: "Universal Prayer",
    universal_prayer_elwin_intro: "Universal Prayer",
    eloisa_poem: "Eloisa to Abelard",
    eloisa_elwin_intro: "Eloisa to Abelard",
    eloisa_argument: "Eloisa to Abelard",
    unfortunate_lady_poem: "Elegy to the Memory of an Unfortunate Lady",
    unfortunate_lady_elwin_intro: "Elegy to the Memory of an Unfortunate Lady",
    epistle_to_cobham: "Epistle to Cobham",
    epistle_to_cobham_intro: "Epistle to Cobham",
    epistle_to_a_lady: "Epistle to a Lady",
    epistle_to_bathurst: "Epistle to Bathurst",
    epistle_to_bathurst_intro: "Epistle to Bathurst",
    epistle_to_burlington: "Epistle to Burlington",
    epistle_to_burlington_intro: "Epistle to Burlington",
    epistle_to_addison: "Epistle to Addison",
    epistle_to_arbuthnot: "Epistle to Dr Arbuthnot",
    epistle_to_arbuthnot_intro: "Epistle to Dr Arbuthnot",
    epistle_to_fortescue: "To Fortescue",
    epistle_to_bethel: "To Bethel",
    epistle_to_bolingbroke: "To Bolingbroke",
    epistle_to_murray: "To Murray",
    epistle_to_augustus: "To Augustus",
    epistle_to_augustus_advertisement: "To Augustus",
    second_horatian_epistle: "Horatian Imitations",
    epilogue_dialogue_one: "Epilogue to the Satires, I",
    epilogue_dialogue_two: "Epilogue to the Satires, II",
    donne_satire_two: "Imitation of Donne, Satire II",
    donne_satire_four: "Imitation of Donne, Satire IV",
    horatian_satires_advertisement: "Horace imitations",
    cannot_rain: "It Cannot Rain but It Pours",
    modest_proposal: "A Modest Proposal",
    origin_of_sciences: "Pope & Arbuthnot: Origin of Sciences",
    hermit: "The Hermit",
    trivia_1: "Trivia, Book I",
    trivia_2: "Trivia, Book II",
    trivia_3: "Trivia, Book III",
    shepherds_prologue: "Shepherd's Week — Prologue",
    shepherds_monday: "Shepherd's Week — Monday",
    shepherds_tuesday: "Shepherd's Week — Tuesday",
    shepherds_wednesday: "Shepherd's Week — Wednesday",
    shepherds_thursday: "Shepherd's Week — Thursday",
    shepherds_friday: "Shepherd's Week — Friday",
    shepherds_saturday: "Shepherd's Week — Saturday",
    mech_op_discourse: "Mechanical Operation of the Spirit",
    battle_account: "Battle of the Books",
};

const CATEGORY_PREFIXES: { source: string; prefix: string; title: string }[] = [
    { source: "elwin_popeworks", prefix: "rol_", title: "The Rape of the Lock" },
    { source: "elwin_popeworks", prefix: "eloisa_", title: "Eloisa to Abelard" },
    { source: "elwin_popeworks", prefix: "essay_on_criticism_", title: "An Essay on Criticism" },
    { source: "elwin_popeworks", prefix: "universal_prayer_", title: "Universal Prayer" },
    { source: "volume_one", prefix: "pastorals_", title: "Pastorals" },
    { source: "volume_one", prefix: "windsor_forest_", title: "Windsor Forest" },
    { source: "volume_one", prefix: "temple_of_fame_", title: "The Temple of Fame" },
    { source: "volume_one", prefix: "messiah_", title: "Messiah" },
    { source: "pope_iliad", prefix: "book_", title: "The Iliad" },
];

function isUniversalPrayerCategory(category?: string): boolean {
    const cat = category || "";
    const key = cat.includes(".") ? cat.slice(cat.lastIndexOf(".") + 1) : cat;
    return (
        key === "universal_prayer" ||
        key === "universal_prayer_poem" ||
        key === "universal_prayer_elwin_intro" ||
        key === "warburton_universal_prayer_notes" ||
        cat.startsWith("universal_prayer_")
    );
}

export const workTitle = (source?: string, category?: string): string => {
    const cat = category || "";
    const key = cat.includes(".") ? cat.slice(cat.lastIndexOf(".") + 1) : cat;
    if (CATEGORY_TITLES[cat]) return CATEGORY_TITLES[cat];
    if (key && CATEGORY_TITLES[key]) return CATEGORY_TITLES[key];
    const src = source || "";
    for (const row of CATEGORY_PREFIXES) {
        if (row.source === src && (cat.startsWith(row.prefix) || key.startsWith(row.prefix))) {
            return row.title;
        }
    }
    return collectionTitle(src);
};
