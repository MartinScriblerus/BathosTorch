/** DB source key for a scraped collection lump. */
export type SourceCollection = {
    id: string;
    title: string;
    /** Optional individual works within this collection (poems, editions, etc.) */
    works?: LiteraryWorkDef[];
};

export type LiteraryWorkDef = {
    id: string;
    title: string;
};

/** Default lump groupings — this is the norm in the checkbox UI. */
export const SOURCE_COLLECTIONS: SourceCollection[] = [
    {
        id: "elwin_popeworks",
        title: "Pope: Early Poems",
        works: [
            { id: "rape_of_the_lock", title: "The Rape of the Lock" },
            { id: "eloisa", title: "Eloisa to Abelard" },
            { id: "essay_on_criticism", title: "An Essay on Criticism" },
            { id: "early_shorter_poems", title: "Early Shorter Poems" },
        ],
    },
    {
        id: "volume_one",
        title: "Pope: Pastorals & Georgics",
        works: [
            { id: "pastorals", title: "Pastorals" },
            { id: "windsor_forest", title: "Windsor Forest" },
            { id: "temple_of_fame", title: "The Temple of Fame" },
            { id: "messiah", title: "Messiah" },
        ],
    },
    { id: "essay_on_man_1751", title: "Essay on Man" },
    {
        id: "moral_essays",
        title: "Pope: Moral Epistles & Imitations",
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
            { id: "second_horatian_epistle", title: "Horace, Epistle II" },
            { id: "epilogue_to_the_satires", title: "Epilogue to the Satires" },
            { id: "donne_imitations", title: "Imitations of Donne" },
        ],
    },
    {
        id: "pope_iliad",
        title: "Pope: Iliad translation",
        works: [
            { id: "iliad", title: "The Iliad" },
            { id: "iliad_preface", title: "Pope's Preface" },
        ],
    },
    { id: "dunciad", title: "Pope: Dunciad" },
    { id: "peri_bathous", title: "Pope: Peri Bathous" },
    { id: "memoirs_scriblerus", title: "Pope et. al.: Scriblerus's Memoirs" },
    { id: "pope_letters", title: "Pope: Letters" },
    { id: "three_hours", title: "Pope, Gay, Arbuthnot: Three Hours After Marriage" },
    { id: "gulliver", title: "Swift: Gulliver's Travels" },
    { id: "tale_of_a_tub", title: "Swift: A Tale of a Tub" },
    { id: "battle_of_the_books", title: "Swift: Battle of the Books" },
    { id: "mechanical_operation", title: "Swift: Mechanical Operation of the Spirit" },
    { id: "parnell_hermit", title: "Parnell: The Hermit" },
    { id: "gay_trivia", title: "Gay: Trivia" },
    { id: "gay_shepherds_week", title: "Gay: The Shepherd's Week" },
    { id: "beggars_opera", title: "Gay: Beggar's Opera" },
    {
        id: "miscellanies",
        title: "Miscellanies",
        works: [
            { id: "cannot_rain", title: "Arbuthnot: It Cannot Rain but It Pours" },
            { id: "modest_proposal", title: "Swift: A Modest Proposal" },
            {
                id: "origin_of_sciences",
                title: "Pope & Arbuthnot: Origin of Sciences",
            },
        ],
    },
];

export const DEFAULT_COLLECTION_IDS = SOURCE_COLLECTIONS.map((c) => c.id);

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
    moral_essays: "Pope Moral Poetry",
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
    gay_trivia: "Gay — Trivia",
    gay_shepherds_week: "Gay — The Shepherd's Week",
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
    work_title?: string;
    work?: string;
}): string {
    const src = (hit.source || "").trim();
    if (src && SOURCE_LUMP_TITLES[src]) return SOURCE_LUMP_TITLES[src];
    if (src) return collectionTitle(src);
    const fine = (hit.work_title || hit.work || "").trim();
    return rollupWorkTitle(fine);
}

const CATEGORY_TITLES: Record<string, string> = {
    essay_on_criticism_poem: "An Essay on Criticism",
    essay_on_criticism_contents: "An Essay on Criticism",
    elwin_preface_essay_on_criticism: "An Essay on Criticism",
    warburton_essay_on_eoc: "An Essay on Criticism",
    warburton_essay_on_eoc_elwin_intro: "An Essay on Criticism",
    epistle_1: "Essay on Man, Epistle I",
    epistle_2: "Essay on Man, Epistle II",
    epistle_3: "Essay on Man, Epistle III",
    epistle_4: "Essay on Man, Epistle IV",
    universal_prayer: "Universal Prayer",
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
    second_horatian_epistle: "Horace, Epistle II",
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
    { source: "volume_one", prefix: "pastorals_", title: "Pastorals" },
    { source: "volume_one", prefix: "windsor_forest_", title: "Windsor Forest" },
    { source: "volume_one", prefix: "temple_of_fame_", title: "The Temple of Fame" },
    { source: "volume_one", prefix: "messiah_", title: "Messiah" },
    { source: "pope_iliad", prefix: "book_", title: "The Iliad" },
];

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

