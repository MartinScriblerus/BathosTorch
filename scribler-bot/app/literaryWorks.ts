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
    {
        id: "essay_on_man_1751",
        title: "Essay on Man (1751)",
        works: [{ id: "essay_on_man", title: "Essay on Man" }],
    },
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
