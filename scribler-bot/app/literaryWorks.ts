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
        title: "Pope Early Poems",
        works: [
            { id: "rape_of_the_lock", title: "The Rape of the Lock" },
            { id: "eloisa", title: "Eloisa to Abelard" },
            { id: "essay_on_criticism", title: "An Essay on Criticism" },
            { id: "early_shorter_poems", title: "Early Shorter Poems" },
        ],
    },
    {
        id: "volume_one",
        title: "Pope Volume One",
        works: [
            { id: "pastorals", title: "Pastorals" },
            { id: "windsor_forest", title: "Windsor Forest" },
            { id: "temple_of_fame", title: "The Temple of Fame" },
            { id: "messiah", title: "Messiah" },
        ],
    },
    { id: "essay_on_man_1751", title: "Essay on Man" },
    { id: "moral_essays", title: "Pope Moral Poetry" },
    {
        id: "pope_iliad",
        title: "Pope's Iliad",
        works: [
            { id: "iliad", title: "The Iliad" },
            { id: "iliad_preface", title: "Pope's Preface" },
        ],
    },
    { id: "dunciad", title: "Dunciad" },
    { id: "gulliver", title: "Gulliver's Travels" },
    { id: "peri_bathous", title: "Peri Bathous" },
    { id: "memoirs_scriblerus", title: "Scriblerus's Memoirs" },
    { id: "pope_letters", title: "Pope's Letters" },
    { id: "miscellanies", title: "Miscellanies" },
    { id: "beggars_opera", title: "Beggar's Opera" },
    { id: "three_hours", title: "Three Hours After Marriage" },
];

export const DEFAULT_COLLECTION_IDS = SOURCE_COLLECTIONS.map((c) => c.id);

export const collectionTitle = (id: string): string =>
    SOURCE_COLLECTIONS.find((c) => c.id === id)?.title ??
    id.replaceAll("_", " ").replace(/\b\w/g, (c) => c.toUpperCase());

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

