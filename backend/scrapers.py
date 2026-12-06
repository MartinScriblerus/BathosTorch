"""
Merged Scriblerus scrapers: Three Hours After Marriage, A Tale of a Tub,
The Beggar's Opera, and Gulliver's Travels.

Consolidated from five source files. Changes made during the merge:

1. Deduplicated `scraper_tale_of_a_tub` — docs 19 and 21 were identical;
   only one copy is kept.
2. `roman_to_arabic` is now a single shared, synchronous function (it's a
   pure dict lookup — there was never a reason for it to be async/awaited)
   with a safe fallback instead of raising KeyError on an unrecognized
   numeral.
3. Per-play `get_character` functions replaced with dicts. This fixes two
   real bugs found while merging:
     - Three Hours: character_names[28] ('Fossile.') had no matching
       branch in the old if/elif chain and silently fell through to
       `return None`. Added to the map.
     - Three Hours: `character_fullnames` was missing commas between
       "First Woman", "Second Woman", "Third Woman" — Python's adjacent
       string-literal concatenation silently merged them into one string,
       corrupting the regex built from that list. Fixed.
4. Replaced `global` state in every scraper with plain local variables —
   none of it was actually read outside its own function, so `global`
   was just adding cross-call risk for no benefit.
5. Beggar's Opera: `re.sub(r'.', '', sent)` used an unescaped `.` (matches
   ANY character), which stripped every character from `sent` before the
   exit-pattern search — `is_exit` could never match. Fixed to search
   `sent` directly, matching how Three Hours does the same check.
6. Beggar's Opera: `current_air` lookup for `match_new_air_name` was
   built from `match_new_air[0]` instead of `match_new_air_name[0]`.
   Fixed to use its own match.
7. Gulliver: the generic `PART I.|PART II.|...` pattern matches on the
   same line as the specific `A VOYAGE TO LILLIPUT.`-style patterns, so
   the old code incremented `part_num` twice per part transition (once
   via the specific branch setting it directly, once via the generic
   branch's `+= 1`). Made mutually exclusive with elif.
8. Tale of a Tub: the 11-branch `if section_num == 1: ... elif == 2: ...`
   chain (repeated per play) replaced with a single bounds-checked dict
   lookup.

Everything else — the actual regex patterns, state names, and section
boundaries — is preserved as-is from the source files, since only you
can confirm those against the real source texts. Where a pattern or
piece of state-machine logic looked potentially wrong but I wasn't
certain it was a bug (vs. an intentional quirk of the source material),
I left it alone and did not silently "fix" it.
"""

from bs4 import BeautifulSoup
from pathlib import Path
import re
import time
import asyncio
from concurrent.futures import ThreadPoolExecutor

import nodes as nodes
import dunciad_notes
from text_clean import (
    is_volume_one_poem_line_leak,
    should_join_split_word,
    strip_annotator_attribution,
)

_HTML_SOURCES = Path(__file__).resolve().parents[1] / "html_sources"

_executor = ThreadPoolExecutor()


async def async_re_find(pattern, text):
    """Run re.findall on a background thread. Used by scraper_peri_bathous,
    where regex work on large chapter text was worth taking off the event
    loop. Every call site MUST be awaited -- the original source had three
    call sites that weren't, which silently broke chapter/endnote
    detection (see the fix notes in scraper_peri_bathous below)."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(_executor, re.findall, pattern, text)


async def async_re_sub(pattern, repl, text):
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(_executor, re.sub, pattern, repl, text)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

_ROMAN_VALUES = {
    'I': 1, 'II': 2, 'III': 3, 'IV': 4, 'V': 5, 'VI': 6, 'VII': 7, 'VIII': 8,
    'IX': 9, 'X': 10, 'XI': 11, 'XII': 12, 'XIII': 13, 'XIV': 14, 'XV': 15,
    'XVI': 16, 'XVII': 17, 'XVIII': 18, 'XIX': 19, 'XX': 20, 'XXI': 21,
    'XXII': 22, 'XXIII': 23, 'XXIV': 24, 'XXV': 25, 'XXVI': 26, 'XXVII': 27,
    'XXVIII': 28, 'XXIX': 29, 'XXX': 30, 'XXXI': 31, 'XXXII': 32,
    'XXXIII': 33, 'XXXIV': 34, 'XXXV': 35, 'XXXVI': 36, 'XXXVII': 37,
    'XXXVIII': 38, 'XXXIX': 39, 'XL': 40, 'XLI': 41, 'XLII': 42, 'XLIII': 43,
    'XLIV': 44, 'XLV': 45, 'XLVI': 46, 'XLVII': 47, 'XLVIII': 48, 'XLIX': 49,
    'L': 50, 'LI': 51, 'LII': 52, 'LIII': 53, 'LIV': 54, 'LV': 55, 'LVI': 56,
    'LVII': 57, 'LVIII': 58, 'LIX': 59, 'LX': 60, 'LXI': 61, 'LXII': 62,
    'LXIII': 63, 'LXIV': 64, 'LXV': 65, 'LXVI': 66, 'LXVII': 67, 'LXVIII': 68,
}


def roman_to_arabic(roman: str, default: int = 0) -> int:
    """Convert a Roman numeral string to an int. Returns `default`
    (instead of raising) if `roman` isn't a recognized numeral, since
    scraped/OCR'd text can contain near-matches or noise."""
    return _ROMAN_VALUES.get(roman, default)


async def _sents_from_divs(divs, sent_tokenize) -> list[str]:
    """Shared first pass: pull text out of every element, tokenize into
    sentences, and flatten into one list. Poem blocks keep verse lines
    instead of being sentence-tokenized into prose blobs.

    `inner_text()` is already plain text (BeautifulSoup wrapper or
    Playwright); do not re-parse it as HTML.
    """
    sents: list[str] = []
    for div in divs:
        content_text = await div.inner_text()
        class_name = (await div.get_attribute("class")) or ""
        if "poem" in class_name.split():
            sents.extend(line.strip() for line in content_text.splitlines() if line.strip())
        else:
            sents.extend(sent_tokenize(content_text, "english"))
    return sents


# ---------------------------------------------------------------------------
# Three Hours After Marriage
# ---------------------------------------------------------------------------

THREE_HOURS_CHARACTER_MAP = {
    'Foss.': 'Fossile',
    'Town.': 'Townley',
    'Serv.': 'Servant',
    'Clink.': 'Clinket',
    'Maid': 'Maid',
    'Boy.': 'Boy',
    'Ptis.': 'Ptisan',
    '1st Play.': 'First Player',
    'Sir Trem.': 'Sir Tremendous',
    'Plot.': 'Plotwell',
    'Plotw.': 'Plotwell',
    '2d Play.': 'Second Player',
    'Sars.': 'Sarsnet',
    'Within.': 'Within',
    'Old Wom.': 'Old Woman',
    'Fos.': 'Fossile',
    'Fossile,': 'Fossile',
    'Foot.': 'Footman',
    'Underp.': 'Underplot',
    'Hugh.': 'Hugh',
    '1st Wom.': 'First Woman',
    '2d Wom.': 'Second Woman',
    '3d Wom.': 'Third Woman',
    'Naut.': 'Nautilus',
    'Pos.': 'Fossile',
    'Poss.': 'Fossile',
    'Prue.': 'Prue',
    'Sail.': 'Sailor',
    'Fossile.': 'Fossile',  # previously unmatched — fixed during merge
}

THREE_HOURS_FULLNAMES = [
    "Fossile", "Townley", "Servant", "Clinket", "Maid", "Boy", "Ptisan",
    "First Player", "Sir Tremendous", "Plotwell", "Second Player",
    "Sarsnet", "Within", "Old Woman", "Footman", "Underplot", "Hugh",
    "First Woman", "Second Woman", "Third Woman",  # comma bug fixed here
    "Nautilus", "Prue", "Sailor",
]

_three_hours_full_name_pattern = (
    r'\b(' + '|'.join(map(re.escape, THREE_HOURS_FULLNAMES)) + r')\b'
)
_exit_pattern = r'\bexit\b'
_character_name_pattern = r"[\w\s]+\.?"


def _cached_soup(filename: str) -> BeautifulSoup:
    path = _HTML_SOURCES / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}")
    raw = path.read_text(encoding="utf-8", errors="replace")
    if raw.startswith("Result:"):
        raw = raw.split("Result:", 1)[1].strip()
        if raw.startswith('"'):
            raw = raw[1:]
        if raw.endswith('"'):
            raw = raw[:-1]
    return BeautifulSoup(raw, "html.parser")


def _heading_text(tag) -> str:
    return " ".join(tag.get_text(" ", strip=True).split())


def _paras_until_heading(start_tag) -> list[str]:
    texts: list[str] = []
    for sib in start_tag.find_next_siblings():
        if sib.name in {"h1", "h2", "h3", "h4"}:
            break
        if sib.name != "p":
            continue
        text = re.sub(r"\[\d+\]", "", sib.get_text(" ", strip=True))
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            texts.append(text)
    return texts


def _br_lines(tag) -> list[str]:
    if tag is None:
        return []
    for br in tag.find_all("br"):
        br.replace_with("\n")
    lines: list[str] = []
    for raw in tag.get_text("\n").splitlines():
        line = re.sub(r"\[\d+\]", "", raw)
        line = re.sub(r"\s+", " ", line).strip()
        if line:
            lines.append(line)
    return lines


async def scraper_three_hours(divs, sent_tokenize):
    start = time.time()
    print("in three hours -> scrape")

    soup = _cached_soup("three_hours.html")
    scriblerus_data = {
        "three_hours_prologue": [],
        "three_hours_dramatic_personae": [],
        "three_hours_play": [],
        "three_hours_key_to_marriage": [],
        "three_hours_letter_to_publisher": [],
    }
    # Harrington 1961 intro is a later editor — skip until Pope/Gay/Arbuthnot.
    current_act = 0
    node_id = 0
    speaker = "no speaker"

    for tag in soup.find_all(["h2", "h3", "p"]):
        title = _heading_text(tag)
        if tag.name in {"h2", "h3"}:
            if re.search(r"PROLOGUE", title, re.I) and re.search(r"Spoke by Mr", title, re.I):
                poem = tag.find_next("div", class_="poem")
                lines = _br_lines(poem) if poem else _paras_until_heading(tag)
                for i, text in enumerate(lines, 1):
                    scriblerus_data["three_hours_prologue"].append(
                        nodes.PoemNode(book_number=1, line_number=i, line=text)
                    )
            elif re.search(r"Dramatis Person", title, re.I):
                texts = _paras_until_heading(tag)
                table = tag.find_next("table")
                if table and not texts:
                    texts = [re.sub(r"\s+", " ", table.get_text(" ", strip=True))]
                for text in texts:
                    scriblerus_data["three_hours_dramatic_personae"].append(
                        nodes.ShortGeneralNode(title="Dramatis Personae", text=text)
                    )
            elif m := re.match(r"ACT\s+([IVXLCDM]+)", title, re.I):
                current_act = roman_to_arabic(m.group(1), default=current_act)
            elif tag.get("id") == "KEY" or re.search(r"K\s*E\s*Y", title, re.I):
                current_act = 0
                for text in _paras_until_heading(tag):
                    scriblerus_data["three_hours_key_to_marriage"].append(
                        nodes.ShortGeneralNode(title="Key to the Comedy", text=text)
                    )
            elif re.search(r"^A LETTER", title, re.I):
                current_act = 0
                for text in _paras_until_heading(tag):
                    scriblerus_data["three_hours_letter_to_publisher"].append(
                        nodes.ShortGeneralNode(title="Letter to the Publisher", text=text)
                    )
            continue

        if current_act < 1:
            continue
        if tag.find_parent(["h2", "h3"]):
            continue
        text = re.sub(r"\s+", " ", tag.get_text(" ", strip=True))
        if len(text) < 2:
            continue
        if re.match(r"PUBLICATIONS OF THE AUGUSTAN", text):
            break
        is_sd = text.startswith("[")
        name_match = re.match(r"^([A-Z][\w.\s]{0,20}\.)\s+", text)
        if name_match and name_match.group(1) in THREE_HOURS_CHARACTER_MAP:
            speaker = name_match.group(1)
        scriblerus_data["three_hours_play"].append(nodes.PlayNode(
            id=node_id,
            act_number=current_act,
            scene_number="1",
            speaker=THREE_HOURS_CHARACTER_MAP.get(speaker, speaker),
            characters_present=[],
            line=text,
            is_stage_direction=is_sd,
        ))
        node_id += 1

    print(f"Elapsed time in Three Hours After Marriage: {time.time() - start:.4f}s")
    for key, items in scriblerus_data.items():
        print(f"  {key}: {len(items)}")
    return scriblerus_data


# ---------------------------------------------------------------------------
# A Tale of a Tub
# ---------------------------------------------------------------------------

def _tub_section_key(title: str) -> str | None:
    t = re.sub(r"p\.\s*\d+", "", title, flags=re.I)
    t = re.sub(r"\s+", " ", t).strip()
    if re.search(r"FOOTNOTES", t, re.I):
        return "end"
    if re.search(r"^CONTENTS\.?$", t, re.I):
        return None
    if re.search(r"ORIGINAL ADVERTISEMENT", t, re.I):
        return "advertisement"
    if re.search(r"JOHN LORD SOMERS", t, re.I):
        return "dedication_somers"
    if re.search(r"EPISTLE DEDICATORY", t, re.I):
        return "dedication_posterity"
    if re.search(r"THE PREFACE", t, re.I):
        return "preface"
    if m := re.search(r"SECTION\s+([IVXLCDM]+)", t, re.I):
        n = roman_to_arabic(m.group(1).upper())
        if 1 <= n <= 11:
            return f"section_{n}"
    if re.search(r"THE CONCLUSION", t, re.I):
        return "conclusion"
    if re.search(r"HISTORY OF MARTIN", t, re.I):
        return "the_history_of_martin"
    if re.search(r"UNIVERSAL BENEFIT", t, re.I):
        return "universal_benefit"
    if re.search(r"DIGRESSION ON THE NATURE", t, re.I):
        return "the_history_of_martin"
    return None


async def scraper_tale_of_a_tub(divs, sent_tokenize):
    start = time.time()
    print("in tale of a tub -> scrape")
    soup = _cached_soup("tale_of_a_tub.html")

    scriblerus_data = {f"section_{n}": [] for n in range(1, 12)}
    scriblerus_data.update({
        "advertisement": [],
        "dedication_somers": [],
        "dedication_posterity": [],
        "preface": [],
        "conclusion": [],
        "the_history_of_martin": [],
        "universal_benefit": [],
    })

    current = None
    node_id = 0
    for tag in soup.find_all(["h2", "h3", "p"]):
        if tag.find_parent("table"):
            continue
        title = _heading_text(tag)
        if tag.name in {"h2", "h3"}:
            key = _tub_section_key(title)
            if key == "end":
                break
            if key:
                current = key
            continue
        if not current:
            continue
        text = re.sub(r"\[\d+[a-z]?\]", "", tag.get_text(" ", strip=True))
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) < 8:
            continue
        # ChapterProseNode lands in chapter_prose_nodes — Sense searches that table.
        # (GeneralNode → general_nodes is invisible to Ask/Sense.)
        scriblerus_data[current].append(nodes.ChapterProseNode(
            id=node_id,
            chapter_number=node_id,
            subtitle=current.replace("_", " "),
            text=text,
        ))
        node_id += 1

    print(f"Elapsed time in A Tale of a Tub: {time.time() - start:.4f}s")
    for key, items in scriblerus_data.items():
        print(f"  {key}: {len(items)}")
    return scriblerus_data


# ---------------------------------------------------------------------------
# The Beggar's Opera
# ---------------------------------------------------------------------------

BEGGARS_OPERA_CHARACTER_NAMES = [
    'Player.', 'Beggar.', 'Filch.', 'Peachum.', 'Mrs. Peachum.', 'Polly.',
    'Macheath.', 'Ben.', 'Matt.', 'Jemmy.', 'Crook.', 'Wat.', 'Robin.',
    'Ned.', 'Harry.', 'Chorus.', 'Drawer,', 'Jenny.', 'Mrs. Coaxer.',
    'Mrs. Vixen.', 'Brazen.', 'Tawdry.', 'Mrs. Slammekin.', 'Trull.',
    'Lockit.', 'Lucy.', 'Servant.', 'Mrs. Trapes.', 'Jailor', 'All.',
]

BEGGARS_OPERA_FULLNAMES = [
    "Player", "Beggar", "Filch", "Peachum", "Mrs. Peachum", "Polly",
    "Macheath", "Ben", "Matt", "Jemmy", "Crook", "Wat", "Robin", "Ned",
    "Harry", "Chorus", "Drawer", "Jenny", "Mrs. Coaxer", "Mrs. Vixen",
    "Brazen", "Tawdry", "Mrs. Slammekin", "Trull", "Lockit", "Lucy",
    "Servant", "Mrs. Trapes", "Jailor", "All",
]

# These two lists are already index-aligned 1:1 in the source, so a zip
# gives the same mapping the old 29-branch if/elif chain did.
BEGGARS_OPERA_CHARACTER_MAP = dict(zip(BEGGARS_OPERA_CHARACTER_NAMES, BEGGARS_OPERA_FULLNAMES))

_beggars_opera_full_name_pattern = (
    r'\b(' + '|'.join(map(re.escape, BEGGARS_OPERA_FULLNAMES)) + r')\b'
)


def _get_beggars_opera_character(short_name: str) -> str:
    """Matches the original's fallback behavior: unknown short names are
    returned as-is rather than mapped to None."""
    return BEGGARS_OPERA_CHARACTER_MAP.get(short_name, short_name)


def _match_beggars_speaker(text: str) -> str | None:
    stripped = text.lstrip()
    for short in BEGGARS_OPERA_CHARACTER_NAMES:
        if stripped.startswith(short):
            return short
    return None


async def scraper_beggars_opera(divs, sent_tokenize):
    start = time.time()
    print("in beggar's opera -> scrape")
    soup = _cached_soup("beggars_opera.html")

    scriblerus_data = {"beggars_opera": []}
    current_act = 0
    current_scene = 0
    current_speaker = ""
    started = False
    node_id = 0

    for tag in soup.find_all(["h2", "h3", "p"]):
        title = _heading_text(tag)
        if tag.name in {"h2", "h3"}:
            if re.match(r"INTRODUCTION", title, re.I):
                started = True
                current_act = 0
                current_scene = 0
                continue
            act_m = re.search(r"ACT\s+([IVXLCDM]+)", title, re.I)
            scene_m = re.search(r"SCENE\s+([IVXLCDM]+)", title, re.I)
            if act_m:
                started = True
                current_act = roman_to_arabic(act_m.group(1).upper(), default=current_act)
            if scene_m:
                current_scene = roman_to_arabic(scene_m.group(1).upper(), default=current_scene)
            continue

        if not started:
            continue
        text = re.sub(r"\s+", " ", tag.get_text(" ", strip=True)).strip()
        if re.search(r"END OF THE PROJECT GUTENBERG", text, re.I):
            break
        if len(text) < 2:
            continue
        speaker = _match_beggars_speaker(text)
        if speaker:
            current_speaker = speaker
        scriblerus_data["beggars_opera"].append(nodes.PlayNode(
            id=node_id,
            act_number=current_act,
            scene_number=current_scene,
            speaker=_get_beggars_opera_character(current_speaker),
            characters_present=[],
            line=text,
            is_stage_direction=text.startswith("["),
        ))
        node_id += 1

    print(f"Elapsed time in The Beggar's Opera: {time.time() - start:.4f}s")
    print(f"  beggars_opera: {len(scriblerus_data['beggars_opera'])}")
    return scriblerus_data


# ---------------------------------------------------------------------------
# Gulliver's Travels
# ---------------------------------------------------------------------------

async def scraper_gulliver(divs, sent_tokenize):
    start = time.time()
    print("in gulliver -> scrape")
    soup = _cached_soup("gulliver.html")

    scriblerus_data = {
        "publisher_to_reader": [],
        "gulliver_to_sympson": [],
        "part_1": [],
        "part_2": [],
        "part_3": [],
        "part_4": [],
    }
    section = None
    part_num = 0
    chapter_num = 0
    node_id = 0

    for tag in soup.find_all(["h2", "h3", "p"]):
        if tag.find_parent("table"):
            continue
        title = _heading_text(tag)
        if tag.name in {"h2", "h3"}:
            if re.fullmatch(r"Contents", title, re.I):
                continue
            if re.search(r"PUBLISHER TO THE READER", title, re.I):
                section = "publisher_to_reader"
            elif re.search(r"LETTER FROM CAPTAIN GULLIVER", title, re.I):
                section = "gulliver_to_sympson"
            elif m := re.search(r"PART\s+(I{1,3}|IV)\.", title, re.I):
                part_num = roman_to_arabic(m.group(1).upper())
                section = f"part_{part_num}"
                chapter_num = 0
            elif section and section.startswith("part_") and (
                m := re.match(r"CHAPTER\s+([IVXLCDM]+)", title, re.I)
            ):
                chapter_num = roman_to_arabic(m.group(1).upper(), default=chapter_num)
            continue

        if section is None:
            continue
        text = re.sub(r"\[\d+\]", "", tag.get_text(" ", strip=True))
        text = re.sub(r"\s+", " ", text).strip()
        if re.search(r"END OF THE PROJECT GUTENBERG", text, re.I):
            break
        if len(text) < 12 and not re.search(r"\d{4}", text):
            continue
        if section.startswith("part_"):
            scriblerus_data[section].append(nodes.ChapterProseNode(
                id=node_id,
                chapter_number=chapter_num,
                subtitle=f"Part {part_num}, Chapter {chapter_num}",
                text=text,
            ))
        else:
            scriblerus_data[section].append(nodes.GeneralNode(
                title=section,
                identifier=f"{section}_{node_id}",
                text=text,
            ))
        node_id += 1

    print(f"Elapsed time in Gulliver's Travels: {time.time() - start:.4f}s")
    for key, items in scriblerus_data.items():
        print(f"  {key}: {len(items)}")
    return scriblerus_data



# ---------------------------------------------------------------------------
# Pope's Works, Volume One
# ---------------------------------------------------------------------------

async def scraper_volume_one(divs, sent_tokenize):
    start = time.time()
    print("in volume one -> scrape")

    scriblerus_data = {
        "temple_of_fame_intro": [],
        "temple_of_fame_poem": [],
        "pastorals_intro": [],
        "discourse_on_pastorals": [],
        "pastorals_poems_spring": [],
        "pastorals_poems_summer": [],
        "pastorals_poems_autumn": [],
        "pastorals_poems_winter": [],
        "messiah_intro": [],
        "messiah_poem": [],
        "windsor_forest_intro": [],
        "windsor_forest_poem": [],
    }

    current_state = ''
    current_line_num = 0

    patterns = {
        "in_tof_intro_match": r'The hint of the following',
        "in_tof_poem_match": r'In that soft season',
        "in_tof_end_poem_match": r'or grant me none',
        "in_pastorals_intro_match": r'WRITTEN IN THE YEAR 1704',
        "in_pastorals_intro_end_match": r'he showed his face in the',
        "in_discourse_on_pastorals_match": r'a greater number of any sort of verses than',
        "in_discourse_on_pastorals_end_match": r'have not wanted care to imitate',
        "in_pastorals_spring_match": r'THE FIRST PASTORAL',
        "in_pastorals_spring_end_match": r'And from the Pleiads',
        "in_pastorals_summer_match": r'Led forth his flocks',
        "in_pastorals_summer_end_match": r'By night he scorches',
        "in_pastorals_autumn_match": r'THE THIRD PASTORAL',
        "in_pastorals_autumn_end_match": r'And the low sun had lengthened',
        "in_pastorals_winter_match": r'THE FOURTH PASTORAL',
        "in_pastorals_winter_end_match": r'And from the Pleiads',
        "in_messiah_intro_match": r"IN IMITATION OF VIRGIL",
        "in_messiah_poem_match": r'Ye Nymphs of Solyma',
        "in_messiah_poem_end_match": r'thy own Messiah reigns',
        "in_windsor_forest_intro_match": r'To the Right Honourable George',
        "in_windsor_forest_intro_end_match": r'numerous verse was extinct',
        "in_windsor_forest_poem_match": r'Thy forest, Windsor',
        "in_windsor_forest_poem_end_match": r'fields I sung the sylvan strains',
    }
    ignorecase_states = {
        "in_pastorals_spring_match",
        "in_pastorals_autumn_match",
        "in_pastorals_winter_match",
        "in_windsor_forest_intro_match",
        "in_messiah_intro_match",
    }

    sents = await _sents_from_divs(divs, sent_tokenize)

    def _append_poem(bucket: str, book: int, raw: str) -> None:
        cleaned = strip_annotator_attribution(raw)
        if is_volume_one_poem_line_leak(cleaned):
            return
        nonlocal current_line_num
        current_line_num += 1
        scriblerus_data[bucket].append(nodes.PoemNode(
            book_number=book, line_number=current_line_num, line=cleaned
        ))

    for sent in sents:
        for line in re.split(r'\n', sent):
            line = line.strip()
            if len(line) < 1:
                continue

            for state, pattern in patterns.items():
                flags = re.IGNORECASE if state in ignorecase_states else 0
                if re.findall(pattern, line, flags):
                    current_state = state
                    break

            # Volume One “intro” spans in the Gutenberg HTML mix later editor
            # life/notes (Johnson, etc.) with headnotes — do not store as Club
            # Sense. Keep Discourse on Pastorals + verse. Advance state only.
            # Poem spans also nest Elwin/Johnson prose; drop those line-wise.
            if current_state == "in_tof_intro_match":
                pass
            elif current_state == "in_tof_poem_match":
                _append_poem("temple_of_fame_poem", 1, line)
            elif current_state == "in_pastorals_intro_match":
                pass
            elif current_state == "in_discourse_on_pastorals_match":
                scriblerus_data['discourse_on_pastorals'].append(nodes.ShortGeneralNode(
                    title='discourse_on_pastorals', text=line
                ))
            elif current_state == "in_pastorals_spring_match":
                _append_poem("pastorals_poems_spring", 1, line)
            elif current_state == "in_pastorals_summer_match":
                _append_poem("pastorals_poems_summer", 2, line)
            elif current_state == "in_pastorals_autumn_match":
                _append_poem("pastorals_poems_autumn", 3, line)
            elif current_state == "in_pastorals_winter_match":
                _append_poem("pastorals_poems_winter", 4, line)
            elif current_state == "in_messiah_intro_match":
                pass
            elif current_state == "in_messiah_poem_match":
                _append_poem("messiah_poem", 5, line)
            elif current_state == "in_windsor_forest_intro_match":
                pass
            elif current_state == "in_windsor_forest_poem_match":
                _append_poem("windsor_forest_poem", 1, line)
            elif current_state == "in_windsor_forest_poem_end_match":
                print(f"Elapsed time in Volume One: {time.time() - start:.4f}s")
                return scriblerus_data

    print(f"Elapsed time in Volume One: {time.time() - start:.4f}s")
    return scriblerus_data


# ---------------------------------------------------------------------------
# The Dunciad
# ---------------------------------------------------------------------------
# NOTE: this state machine is the densest and least certain of the batch
# (see the earlier review -- several branches such as `in_index_of_things`
# never get set True anywhere, and `current_ftn not in sentence` is a
# substring check whose intent wasn't fully clear from static reading).
# Rather than guess and silently change behavior, this port preserves the
# original logic as-is, only converting `global` state to locals and
# fixing the one unambiguous bug: `match` being referenced before
# definition in the (currently unreachable) `in_index_of_things` branch.
# Verify this one against real output before trusting it in production.

async def scraper_dunciad(divs, sent_tokenize):
    start = time.time()

    scriblerus_data = {
        'dunciad_essays': [],
        'dunciad_essays_advertisement': [],
        'dunciad_essays_letter_to_publisher': [],
        'dunciad_essays_scriblerus_of_poem': [],
        'dunciad_essays_testimonies_of_authors': [],
        'dunciad_appendices': [],
        'dunciad_summaries': [],
        'dunciad_poem': [],
        'dunciad_ftns': [],
        'dunciad_ftns_remarks': [],
        'dunciad_index': [],
    }

    push_to_dunciad_ftns = False
    poem_and_remaining = []

    current_book = 1
    current_ftn = 1
    in_authors_of_notes_index = False
    in_index_of_things = False
    last_entry = ""
    last_line = None
    processed_combinations = set()
    index_hash = []
    curr_entry = {'book': None, 'line': None, 'text': last_entry}
    in_summaries = False
    in_dunciad_appendices = False
    in_essays = True
    in_poem = False
    in_dunciad_index = False
    current_essay_state = ''
    curr_author_testimony = ''

    text_start_matcher = r'THE DUNCIAD, IN THREE BOOKS, WITH Notes Variorum.'
    book_1_poem_matcher = r"BOOKS and the Man I sing,"
    book_2_poem_matcher = r"HIGH on a gorgeous seat,"
    book_3_poem_matcher = r"BUT in her Temple's last recess"

    matcher_insummaries_start = r"ARGUMENT to BOOK the FIRST."
    matcher_remarks_start = r"REMARKS on BOOK the"
    pattern_end_book_3 = r'REMARKS on BOOK the THIRD'
    pattern_end = r"ARGUMENT to BOOK the"
    index_pattern_matcher_start = r'JOHN BARBER'
    index_pattern_matcher_end = r'others, passim'
    extended_index_pattern_matcher_start = r'A little abject Thing'
    extended_index_pattern_matcher_end = r'Whirligigs iii. 49'

    for div in divs:
        content_text = await div.inner_text()
        soup_dunciad = BeautifulSoup(content_text, "html.parser").get_text()
        soup_dunciad = re.sub(r'Line \d+', '', soup_dunciad)
        soup_dunciad = soup_dunciad.replace("b.", "")

        pattern_start = r'\b(?!Nov\.)V\.\s\d+\b'
        pattern_start_book_3 = r'\d+ V\.'

        matches_start = re.findall(pattern_start, soup_dunciad)
        matches_end = re.findall(pattern_end, soup_dunciad)
        matches_third_book_done = re.findall(pattern_end_book_3, soup_dunciad)
        match_remarks_start = re.findall(matcher_remarks_start, soup_dunciad)

        if matches_start or matches_third_book_done or match_remarks_start:
            in_summaries = False
            push_to_dunciad_ftns = True
        if matches_end:
            push_to_dunciad_ftns = False
            in_summaries = True

        if push_to_dunciad_ftns is True:
            in_summaries = False
            soup_dunciad = re.sub(r'\s+', ' ', soup_dunciad).strip()

            for sentence in sent_tokenize(soup_dunciad, "english"):
                sentence = re.sub(r"\b(Book |Verse)\b", "", sentence)
                if index_pattern_matcher_start in sentence or extended_index_pattern_matcher_start in sentence:
                    in_dunciad_index = True
                if in_dunciad_appendices is True:
                    scriblerus_data["dunciad_appendices"].append(sentence)
                if extended_index_pattern_matcher_end in sentence:
                    scriblerus_data['dunciad_index'].append(sentence + '. 49')
                    in_dunciad_index = False
                if index_pattern_matcher_end in sentence:
                    scriblerus_data['dunciad_index'].append(sentence)
                    in_dunciad_appendices = True
                    in_dunciad_index = False
                if in_dunciad_index and (index_pattern_matcher_start not in sentence and extended_index_pattern_matcher_start not in sentence):
                    scriblerus_data["dunciad_index"].append(sentence)
                if extended_index_pattern_matcher_start in sentence:
                    sentence = re.sub(r'\b(?!i{1,3}\b)[ivxlcdm]+\b', '', sentence)
                    in_dunciad_appendices = False
                    scriblerus_data["dunciad_index"].append(sentence)

                match = re.search(pattern_start, sentence)
                if match and in_dunciad_index is False and in_dunciad_appendices is False:
                    current_ftn = match.group().split(" ")[1]
                    if (int(current_ftn) == 1 and current_book == 1) or (int(current_ftn) == 219 and current_book == 2) or (int(current_ftn) == 5 and current_book == 3):
                        scriblerus_data["dunciad_ftns_remarks"].append(nodes.PoemNode(
                            book_number=current_book, line_number=0, line=sentence
                        ))
                    elif current_ftn not in sentence:
                        scriblerus_data["dunciad_ftns"].append(nodes.PoemNode(
                            book_number=current_book, line_number=int(current_ftn), line=sentence
                        ))
                elif in_dunciad_index is False and in_dunciad_appendices is False:
                    if (int(current_ftn) == 1 and current_book == 1) or (int(current_ftn) == 219 and current_book == 2) or (int(current_ftn) == 5 and current_book == 3):
                        scriblerus_data["dunciad_ftns_remarks"].append(nodes.PoemNode(
                            book_number=current_book, line_number=0, line=sentence
                        ))
                    elif current_ftn not in sentence:
                        scriblerus_data["dunciad_ftns"].append(nodes.PoemNode(
                            book_number=current_book, line_number=int(current_ftn), line=sentence
                        ))
        else:
            book_1_start_matcher = (
                r"cause, and apprehending the period of her empire from the old age of the present monarch "
                r"Settle: Wherefore debating whether to betake himself to Law or Politicks, he raises an altar "
                r"of proper books, and \(making first his solemn prayer and declaration\) purposes thereon to "
                r"sacrifice all his unsuccessful writings. As the pile is kindled, the Goddess beholding "
                r"the slame from her seat, flies in person and puts it out, by casting upon it the poem of "
                r"Thule. She forthwith reveals berself to him, transports him to her Temple, unfolds her arts, "
                r"and initiates him into her mysteries: then announcing the death of Settle that night, "
                r"anoints, and proclaims him Successor.\n\nBOOKS and the Man I sing, the first who brings\n"
                r"The Smithfield Muses to the Ear of Kings."
            )
            essays_start_matcher = r'IT will be sufficient to say of this Edition'
            initial_essay_done = r'THE DUNCIAD, IN THREE BOOKS, WITH Notes Variorum.'
            advertisement_matcher = r'IT will be sufficient to say'
            cleland_intro_letter_to_publisher_matcher = r'OCCASIONED BY THE FIRST CORRECT EDITION OF THE DUNCIAD'
            scriblerus_intro_essay_matcher = r'MARTINUS SCRIBLERUS OF THE POEM.'
            testimonies_of_authors_matcher = r'TESTIMONIES OF AUTHORS.'

            if len(soup_dunciad) > 0:
                if essays_start_matcher in soup_dunciad:
                    in_essays = True
                    in_summaries = False
                if initial_essay_done in soup_dunciad:
                    in_essays = False
                    in_summaries = True
                if book_3_poem_matcher in soup_dunciad:
                    current_book = 3
                if book_1_poem_matcher in soup_dunciad:
                    in_essays = False
                    in_poem = True
                    split_1_text = re.split(book_1_poem_matcher, soup_dunciad)
                    book_1_opening_couplet = book_1_poem_matcher + split_1_text[1]
                    book_1_opening_couplet_split = re.split("brings", book_1_opening_couplet)
                    book_1_opening_couplet_split_1 = book_1_opening_couplet_split[0] + "brings"
                    book_1_opening_couplet_split_2 = re.split(book_1_start_matcher, book_1_opening_couplet_split[1])[0].split()
                    opening_earofkings = ' '.join(book_1_opening_couplet_split_2)
                    poem_and_remaining.append(book_1_opening_couplet_split_1 + '\n')
                    poem_and_remaining.append(opening_earofkings + '\n')
                elif book_2_poem_matcher in soup_dunciad:
                    in_essays = False
                    current_book = 2
                    in_poem = True
                    in_summaries = False
                    split_2_text = re.split(book_2_poem_matcher, soup_dunciad)
                    book_2_part_2 = book_2_poem_matcher + split_2_text[1]
                    poem_and_remaining.append(book_2_part_2 + '\n')
                elif in_essays is not True and in_poem is True:
                    poem_and_remaining.append(soup_dunciad + '\n')
                elif in_essays is True and in_summaries is not True:
                    for line in re.split(r'\n', soup_dunciad):
                        elem = re.sub(r'\s+', ' ', line)
                        if re.findall(advertisement_matcher, elem):
                            current_essay_state = "in_advertisement_match"
                        elif re.findall(cleland_intro_letter_to_publisher_matcher, elem):
                            current_essay_state = "in_cleland_intro_letter_to_publisher_match"
                        elif re.findall(scriblerus_intro_essay_matcher, elem):
                            current_essay_state = "in_scriblerus_intro_essay_match"
                        elif re.findall(testimonies_of_authors_matcher, elem):
                            current_essay_state = "in_testimonies_of_authors_match"

                        if current_essay_state == "in_advertisement_match":
                            if len(line) > 0:
                                scriblerus_data["dunciad_essays_advertisement"].append(line)
                        elif current_essay_state == "in_cleland_intro_letter_to_publisher_match":
                            if len(line) > 0:
                                scriblerus_data["dunciad_essays_letter_to_publisher"].append(line)
                        elif current_essay_state == "in_scriblerus_intro_essay_match":
                            if len(line) > 0:
                                scriblerus_data["dunciad_essays_scriblerus_of_poem"].append(line)
                        elif current_essay_state == "in_testimonies_of_authors_match":
                            testimony_author_matcher = (
                                r"(Mr\.\s+[A-Z][a-z]+|Dr\.\s+[A-Z][a-z]+|M\.\s+[A-Z][a-z]+|"
                                r"(?:[A-Z]{2,}(?:\s+[A-Z]{2,})*)(?:\s+[A-Z][a-z]+)?|"
                                r"JOHN Duke of BUCKINGHAM|SIMON HARCOURT|MIST'S JOURNAL|"
                                r"JAMES MOORE SMITH, Gent\.|Mr\. POPE'S PROPOSAL for the ODYSSEY|"
                                r"JOHN DENNIS|Mr\. GILDON and DENNIS)"
                            )
                            in_new_curr_author_testimony = re.findall(testimony_author_matcher, line)
                            if in_new_curr_author_testimony:
                                banned_authors = (
                                    'Mr. Pope' in in_new_curr_author_testimony
                                    or 'Mr. Addison' in in_new_curr_author_testimony
                                    or 'NOW' in in_new_curr_author_testimony
                                    or 'TESTIMONIES OF AUTHORSCONCERNING OUR POET AND HIS WORKS' in in_new_curr_author_testimony
                                    or 'ESSAY ON CRITICISM' in in_new_curr_author_testimony
                                    or 'BATHURST' in in_new_curr_author_testimony
                                )
                                if not banned_authors and len(in_new_curr_author_testimony) > 0:
                                    curr_author_testimony = in_new_curr_author_testimony
                            if len(line) < 1:
                                continue
                            scriblerus_data["dunciad_essays_testimonies_of_authors"].append({
                                'line': line, 'author': curr_author_testimony
                            })

    the_poem = {'book_1': [], 'book_2': [], 'book_3': []}
    for elem in poem_and_remaining:
        if pattern_end in elem:
            in_summaries = True
        if text_start_matcher in elem:
            in_summaries = False
        if book_1_poem_matcher in elem:
            in_summaries = False
            in_essays = False
            current_book = 1
        if book_2_poem_matcher in elem:
            in_summaries = False
            in_essays = False
            current_book = 2
        if book_3_poem_matcher in elem:
            in_summaries = False
            in_essays = False
            current_book = 3
        if matcher_remarks_start in elem and pattern_end_book_3 not in elem:
            in_summaries = False
            scriblerus_data["dunciad_ftns"].append(nodes.PoemNode(
                book_number=current_book, line_number=0, line=elem
            ))
            push_to_dunciad_ftns = True
        if (matcher_insummaries_start in elem and pattern_end_book_3 not in elem) or in_summaries is True:
            in_summaries = True
            elem = re.sub(r'\s+', ' ', elem).strip()
            for sentence in sent_tokenize(elem):
                if matcher_insummaries_start in sentence:
                    begin_bk_1_args = matcher_insummaries_start + sentence
                    scriblerus_data["dunciad_summaries"].append({
                        "dunciad_book_summary": begin_bk_1_args, "current_book": current_book
                    })
                else:
                    sentence = re.sub(r'\d+\.', '', sentence)
                    scriblerus_data["dunciad_summaries"].append({
                        "dunciad_book_summary": sentence, "current_book": current_book
                    })
        else:
            if current_book == 1 and elem is not None and in_summaries is not True:
                the_poem['book_1'].append(str(elem))
            elif current_book == 2 and elem is not None and in_summaries is not True:
                the_poem['book_2'].append(elem)
            elif current_book == 3 and elem is not None and in_summaries is not True:
                the_poem['book_3'].append(elem)

    joined_books = {
        '1': " ".join(the_poem['book_1']),
        '2': " ".join(the_poem['book_2']),
        '3': " ".join(the_poem['book_3']),
    }
    processed_lines = {'book_1': [], 'book_2': [], 'book_3': []}
    the_line = 0
    in_book_2 = False
    in_book_3 = False

    for book_num, book in enumerate(joined_books):
        book_of_poem = filter(None, joined_books[str(book_num + 1)].split('\n'))
        for i, line in enumerate(book_of_poem):
            cleaned_line = re.sub(r'\s+', ' ', line).strip()
            cleaned_line = re.sub(r'Line|\d+', '', cleaned_line)
            if cleaned_line is not None:
                processed_lines[f'book_{book_num + 1}'].append((i, cleaned_line))
        for line_num, text in filter(None, processed_lines[f'book_{book_num + 1}']):
            if text is not None and len(str(text)) > 0:
                if book_num == 2 and not in_book_2:
                    in_book_2 = True
                    the_line = 0
                elif book_num == 3 and not in_book_3:
                    in_book_3 = True
                    the_line = 0
                the_line += 1
                scriblerus_data["dunciad_poem"].append(nodes.PoemNode(
                    book_number=book_num + 1, line_number=int(the_line), line=text
                ))

    stripped_text = re.sub(r'[^A-Za-z0-9. -]+', ' ', " ".join(scriblerus_data["dunciad_index"]))
    stripped_text = re.sub(r'\s+', ' ', stripped_text)
    joined_index_data = stripped_text.strip()
    joined_index_data = joined_index_data.replace('INDEX OF PERSONS CELEBRATED IN THIS POEM.', '')
    joined_index_data = joined_index_data.replace(
        'INDEX TO THE DUNCIAD OF THINGS INCLUDING AUTHORS TO BE FOUND IN THE NOTES C. '
        'THE FIRST NUMBER DENOTES THE BOOK THE SECOND THE VERSE. PRO. PROLEGOMENA.', ''
    )

    regex = r"(?<=\d)\s+(?=[A-Z])|(?<=\s)(?=[ivxlc]{1,3}\s+[A-Z])"
    result = [re.split(regex, joined_index_data)]
    joined_indices = [[x for x in lst if x] for lst in result]

    appendices_to_sentence = re.sub(r'\s+', ' ', " ".join(scriblerus_data["dunciad_appendices"])).strip()
    sentences_dunciad_appendices = sent_tokenize(appendices_to_sentence, "english")

    rom_num_pattern = r"\b(i{1,3})\.\s*(\d+)"
    roman_to_arabic_local = {'i': 1, 'ii': 2, 'iii': 3}

    first_entry_things = True
    for entry in joined_indices[0]:
        if re.findall(r'INDEX OF THE AUTHORS OF THE NOTES', entry):
            in_authors_of_notes_index = True

        if in_index_of_things is True:
            if first_entry_things is True:
                author_things_overlap_arr = re.split(r" A. ", entry)
                split_things = author_things_overlap_arr[1] if len(author_things_overlap_arr) > 1 else ''
                for ent in split_things:
                    m = re.findall(rom_num_pattern, ent)
                    if not m:
                        continue
                    match = m[0]
                    book_number = roman_to_arabic_local.get(match[0])
                    if book_number is None:
                        continue
                    line_number = int(match[1])
                    if (book_number, line_number) in processed_combinations:
                        continue
                    processed_combinations.add((book_number, line_number))
                    edited_entry = re.sub(rom_num_pattern, '', entry).strip()
                    edited_entry2 = re.sub(r"\.", '', edited_entry).rstrip()
                    if in_authors_of_notes_index is not True and in_index_of_things is not True:
                        index_hash.append(nodes.PoemNode(
                            book_number=book_number, line_number=int(line_number), line=edited_entry2
                        ))
            first_entry_things = False

        if in_authors_of_notes_index is True:
            edited_entry = re.sub(r"\b(B|B\.|B\u2014|b|b.|v|v\.|Book|Verse|\.)\b", '', entry)
            split_entry = re.split(r'\s+|,|Mr|MR|Mr\.', edited_entry)

            def extract_rom_num_and_num(text):
                no_roms = re.sub(rom_num_pattern, "", text)
                return re.sub(r'\d+', '', no_roms)

            c_lines = []
            for ent in split_entry:
                if ent is None:
                    continue
                is_text = re.compile(r'\b(?!i{1,3}\b)[a-zA-Z]{2,}\b')
                is_rom = re.compile(r'\b[i]{1,3}\b')
                is_num = re.compile(r'^\d+(\.\d+)?$')
                if re.fullmatch(is_text, ent):
                    last_entry = last_entry + ' ' + extract_rom_num_and_num(re.findall(is_text, ent)[0])
                    curr_entry['text'] = last_entry
                if re.fullmatch(is_rom, ent):
                    curr_entry['book'] = int(roman_to_arabic_local.get(re.findall(is_rom, ent)[0], 0))
                if re.findall(is_num, ent):
                    for l in ent:
                        if l is not None:
                            c_lines.append(int(l))
                if curr_entry['book'] is not None and len(c_lines) > 0 and curr_entry['text'] != "":
                    l = int("".join(map(str, c_lines)))
                    curr_entry['text'] = re.sub(r'INDEX OF THE AUTHORS OF THE', '', curr_entry['text']).strip()
                    index_hash.append(nodes.PoemNode(
                        book_number=curr_entry['book'], line_number=l, line=curr_entry['text']
                    ))
                    last_line = None
                    last_entry = ''
                    c_lines = []
                else:
                    continue

        if entry is None:
            continue
        matches = re.findall(rom_num_pattern, entry)
        for match in matches:
            if in_authors_of_notes_index is True:
                continue
            book_number = roman_to_arabic_local.get(match[0])
            if book_number is None:
                continue
            line_number = int(match[1])
            if (book_number, line_number) in processed_combinations:
                continue
            processed_combinations.add((book_number, line_number))
            edited_entry = re.sub(rom_num_pattern, '', entry).strip()
            edited_entry2 = re.sub(r"\.", '', edited_entry).rstrip()
            if in_authors_of_notes_index is not True and in_index_of_things is not True:
                index_hash.append(nodes.PoemNode(
                    book_number=book_number, line_number=int(line_number), line=edited_entry2
                ))

    results = {
        'threebk_dunciad': {
            "dunciad_poem": scriblerus_data["dunciad_poem"],
            "dunciad_summaries": scriblerus_data["dunciad_summaries"],
            "dunciad_essays_advertisement": scriblerus_data["dunciad_essays_advertisement"],
            "dunciad_essays_letter_to_publisher": scriblerus_data["dunciad_essays_letter_to_publisher"],
            "dunciad_essays_scriblerus_of_poem": scriblerus_data["dunciad_essays_scriblerus_of_poem"],
            "dunciad_essays_testimonies_of_authors": scriblerus_data["dunciad_essays_testimonies_of_authors"],
            "dunciad_appendices": sentences_dunciad_appendices,
            "dunciad_ftns": dunciad_notes.assemble_note_nodes(scriblerus_data["dunciad_ftns"]),
            "dunciad_ftns_remarks": dunciad_notes.assemble_note_nodes(scriblerus_data["dunciad_ftns_remarks"]),
            "dunciad_index": index_hash,
        }
    }
    print(f"Elapsed time in three book Dunciad: {time.time() - start:.4f}s")
    return results


def _clean_dunciad_line(text: str) -> str:
    text = re.sub(r'\[\s*R\s*\d+\s*\]', '', text)
    text = re.sub(r'\[\d+\]', '', text)
    text = re.sub(r'^\s*\d+\s+', '', text)
    text = re.sub(r'^Y\s+ET\b', 'YET', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def _fetch_wikisource_html(url: str) -> str:
    import html_cache
    html, _ = html_cache.load_html(html_cache.url_cache_name(url), [url])
    return html


def _wikisource_note_text(li) -> str:
    text = li.get_text('\n', strip=True)
    text = re.sub(r'^↑\s*', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def _parse_dunciad_footnote(note_text: str) -> tuple[int | None, str, bool]:
    """Return (line_number, body, is_remark).

    Cue line is the *lemma at the head* of the note (``Ver. 517. …`` /
    ``Ver . 517, his Cup``). Wikisource often puts a space before the period
    (``Ver . 517``). Never take a later body citation such as
    ``Invocation ver. 5`` — that mis-filed the Mysteries/Initiation note as
    line 5 and left only the short Cup note searchable.
    """
    t = (note_text or "").strip()
    is_remark = bool(re.match(
        r"^(The Dunciad,\s*Book IV\.|Ver\s*\.\s*1,\s*&?c\.|Ver\s*\.\s*1\.)",
        t,
        re.I,
    ))
    match = re.match(r"^Ver\s*\.?\s*(\d+)", t, re.I)
    line_number = int(match.group(1)) if match else None
    return line_number, note_text, is_remark


async def scraper_dunciad_book4(divs, sent_tokenize):
    """Wikisource four-book Dunciad, Book IV only.
    Mirrors the three-book paratext categories:
      - dunciad_summaries (argument)
      - dunciad_poem
      - dunciad_ftns
      - dunciad_ftns_remarks
      - dunciad_appendices (Imitations)
    https://en.wikisource.org/wiki/The_Dunciad/Book_4
    """
    start = time.time()
    print("in dunciad book 4 -> scrape")

    url = "https://en.wikisource.org/wiki/The_Dunciad/Book_4"
    # Prefer the named cache used by run_scrapers.py so a verified local dump
    # is what we ingest (same bytes as the remote Book_4 mirror when present).
    import html_cache

    prefer = html_cache.cache_path("dunciad_book4.html")
    if prefer.exists() and prefer.stat().st_size > 1000:
        html = prefer.read_text(encoding="utf-8", errors="ignore")
    else:
        html = _fetch_wikisource_html(url)
    soup = BeautifulSoup(html, 'html.parser')
    content = soup.select_one('div.mw-parser-output')
    if content is None:
        raise RuntimeError('Could not find mw-parser-output on Wikisource page')

    summaries: list = []
    poem_lines: list = []
    ftns: list = []
    remarks: list = []
    appendices: list = []

    # --- Argument -> dunciad_summaries (same shape as books 1-3) ---
    argument_started = False
    for p in content.find_all('p', recursive=True):
        text = re.sub(r'\s+', ' ', p.get_text(' ', strip=True))
        if not text:
            continue
        if text == 'ARGUMENT.':
            argument_started = True
            continue
        if argument_started:
            if 'The Poet being' in text:
                summaries.append({
                    'dunciad_book_summary': text,
                    'current_book': 4,
                })
            elif summaries:
                summaries.append({
                    'dunciad_book_summary': text,
                    'current_book': 4,
                })
            if re.search(r'yet a moment, one dim Ray', text, re.I):
                break

    # --- Poem lines ---
    line_num = 0
    for span in content.select('span.ws-poem-line'):
        raw = span.get_text(' ', strip=True)
        cleaned = _clean_dunciad_line(raw)
        if len(cleaned) < 3:
            continue
        line_num += 1
        poem_lines.append(nodes.PoemNode(
            book_number=4, line_number=line_num, line=cleaned
        ))
        if re.search(r'universal Darkness buries All', cleaned, re.I):
            break

    # --- Footnotes and Imitations ---
    ref_ols = content.select('ol.references')
    if ref_ols:
        for li in ref_ols[0].find_all('li', recursive=False):
            note_text = _wikisource_note_text(li)
            if len(note_text) < 10:
                continue
            line_number, body, is_remark = _parse_dunciad_footnote(note_text)
            if is_remark or line_number is None:
                remarks.append(nodes.PoemNode(
                    book_number=4,
                    line_number=line_number or 0,
                    line=body,
                ))
            else:
                ftns.append(nodes.PoemNode(
                    book_number=4,
                    line_number=line_number,
                    line=body,
                ))

        if len(ref_ols) > 1:
            for li in ref_ols[1].find_all('li', recursive=False):
                note_text = _wikisource_note_text(li)
                if len(note_text) > 5:
                    appendices.append(note_text)

    print(f"Elapsed time in Dunciad Book 4: {time.time() - start:.4f}s")
    print(f"  summaries={len(summaries)} poem={len(poem_lines)} "
          f"ftns={len(ftns)} remarks={len(remarks)} appendices={len(appendices)}")
    return {
        'fourbk_dunciad': {
            'dunciad_summaries': summaries,
            'dunciad_poem': poem_lines,
            'dunciad_ftns': dunciad_notes.assemble_note_nodes(ftns),
            'dunciad_ftns_remarks': dunciad_notes.assemble_note_nodes(remarks),
            'dunciad_appendices': appendices,
        }
    }


_DUNCIAD_1743_PARATEXT = [
    ("Advert", "advert"),
    ("Advertisement_to_the_Reader", "advertisement_to_the_reader"),
    ("By_Authority", "by_authority"),
    ("A_Letter_to_the_Publisher", "letter_to_the_publisher"),
    ("Martinus_Scriblerus", "martinus_scriblerus"),
    ("Testimonies_of_Authors", "testimonies_of_authors"),
    ("Martinus_Scriblerus_of_the_Poem", "scriblerus_of_the_poem"),
    ("Ricardus_Aristarchus_of_the_hero_of_the_poem", "aristarchus_of_the_hero"),
    ("Appendix_1", "appendix_1"),
    ("Appendix_2", "appendix_2"),
    ("Appendix_3", "appendix_3"),
    ("Appendix_4", "appendix_4"),
    ("Appendix_5", "appendix_5"),
    ("Appendix_6", "appendix_6"),
    ("Appendix_7", "appendix_7"),
    ("Appendix_8", "appendix_8"),
    ("Declaration", "declaration"),
    ("Index_of_Persons", "index_of_persons"),
    ("Index_of_Matters", "index_of_matters"),
]

_WS_CHROME = (
    "Jump to content", "Retrieved from", "This page was last edited",
    "Add languages", "Layout 2", "←", "→",
)


def _ws_plain(el) -> str:
    text = re.sub(r"\[\d+\]", "", el.get_text(""))
    return re.sub(r"\s+", " ", text).strip()


def _is_ws_chrome(text: str) -> bool:
    if not text:
        return True
    if any(marker in text for marker in _WS_CHROME):
        return True
    if re.fullmatch(r"[A-Z]", text):
        return True
    return False


def _extract_dunciad_1743_page(content, *, is_index: bool) -> list[str]:
    for junk in content.select(
        ".noprint, .mw-editsection, .ws-noexport, table.ambox, "
        "#toc, .toc, .sister-wikipedia"
    ):
        junk.decompose()
    for drop in content.select(".dropinitial"):
        drop.replace_with(drop.get_text(strip=True))

    if is_index:
        lines = [_ws_plain(li) for li in content.find_all("li")
                 if not li.find_parent("ol", class_="references")]
        if not any(len(t) >= 8 and not _is_ws_chrome(t) for t in lines):
            lines = [_ws_plain(span) for span in content.select("span.ws-poem-line")]
        items: list[str] = []
        for text in lines:
            if _is_ws_chrome(text) or re.fullmatch(r"FINIS\.?", text, re.I):
                continue
            if text.startswith("—") and items:
                items[-1] = f"{items[-1]} {text}"
                continue
            if len(text) < 8:
                continue
            items.append(text)
        return items

    seen: set[int] = set()
    items = []
    for el in content.find_all(["p", "li"]):
        if id(el) in seen:
            continue
        seen.add(id(el))
        if el.find_parent("li") and el.name == "p":
            continue
        text = _ws_plain(el)
        if _is_ws_chrome(text) or len(text) < 12:
            continue
        if re.fullmatch(r"FINIS\.?", text, re.I):
            continue
        items.append(text)
    return items


_MD_CHROME = (
    "Wikisource, the free online library",
    "Layout 2",
    "Retrieved from",
    "Jump to content",
)


def _paras_from_markdown(md: str, *, is_index: bool) -> list[str]:
    """Whole paragraphs / index entries from a Wikisource markdown snapshot."""
    cleaned: list[str] = []
    for raw in md.splitlines():
        line = raw.strip()
        if line.startswith("# ") or line.startswith("The Dunciad/"):
            continue
        if line in {"---", "Search"} or any(marker in line for marker in _MD_CHROME):
            cleaned.append("")
            continue
        cleaned.append(line)

    if is_index:
        items: list[str] = []
        for line in cleaned:
            if line.startswith("- "):
                text = re.sub(r"\s+", " ", line[2:]).strip()
                if len(text) >= 8 and not re.fullmatch(r"[A-Z]", text):
                    items.append(text)
            elif line and not re.fullmatch(r"[A-Z]", line) and "," in line and len(line) >= 12:
                items.append(re.sub(r"\s+", " ", line))
        return items

    paras: list[str] = []
    buf: list[str] = []
    for line in cleaned + [""]:
        if not line:
            text = re.sub(r"\s+", " ", " ".join(buf)).strip()
            buf = []
            if len(text) < 12:
                continue
            if re.fullmatch(r"[IVX]+\.?|[A-Z]{1,3}\.", text):
                continue
            paras.append(text)
        else:
            buf.append(line)
    return paras


def _dunciad_1743_texts(key: str, path: str) -> list[str]:
    is_index = key.startswith("index_")
    url = f"https://en.wikisource.org/wiki/The_Dunciad/{path}"
    try:
        html = _fetch_wikisource_html(url)
        soup = BeautifulSoup(html, "html.parser")
        content = soup.select_one("div.mw-parser-output")
        if content is not None:
            texts = _extract_dunciad_1743_page(content, is_index=is_index)
            if texts:
                return texts
    except Exception as exc:
        print(f"  [html] {key}: {exc}")

    import html_cache
    md_path = html_cache.HTML_SOURCES / "dunciad_1743" / f"{key}.md"
    if md_path.is_file() and md_path.stat().st_size > 40:
        return _paras_from_markdown(md_path.read_text(encoding="utf-8"), is_index=is_index)
    return []


async def scraper_dunciad_1743_paratext(divs, sent_tokenize):
    """1743 four-book Dunciad apparatus from Wikisource.

    Prefaces, Scriblerus/Aristarchus essays, appendices, declaration,
    and both indices. Books I–IV stay on the existing poem scrapers.
    One paragraph or index entry per row — not sentence-split.
    """
    start = time.time()
    print("in dunciad 1743 paratext -> scrape")
    data: dict[str, list] = {}

    for path, key in _DUNCIAD_1743_PARATEXT:
        texts = _dunciad_1743_texts(key, path)
        data[key] = [
            nodes.GeneralNode(title=key, identifier=f"{key}_{i}", text=text)
            for i, text in enumerate(texts, 1)
        ]
        print(f"  {key}: {len(data[key])}")

    print(f"Elapsed time in Dunciad 1743 paratext: {time.time() - start:.4f}s")
    return {"fourbk_dunciad": data}


def _lines_from_poem_div(poem_div) -> list[str]:
    """Extract verse lines from Wikisource div.poem, merging drop-cap fragments."""
    work = BeautifulSoup(str(poem_div), "html.parser")
    root = work.find(True)
    if root is None:
        return []
    for tag in root.find_all(["style", "link"]):
        tag.decompose()
    for tag in root.select("span.wst-pline, .ws-pagenum, .pagenum"):
        tag.decompose()
    for drop in root.select(".dropinitial"):
        drop.replace_with(drop.get_text(strip=True))
    for br in root.find_all("br"):
        br.replace_with("\n")
    raw_lines = [re.sub(r"\s+", " ", line).strip() for line in root.get_text("").splitlines()]
    return [line for line in raw_lines if line and not re.fullmatch(r"\d+", line)]


async def scraper_essay_on_man_1751(divs, sent_tokenize):
    """1751 Edinburgh edition from Wikisource (James Reid, Leith).
    https://en.wikisource.org/wiki/An_Essay_on_Man
    """
    start = time.time()
    print("in essay on man 1751 -> scrape")

    base = 'https://en.wikisource.org/wiki/An_Essay_on_Man'
    chapters = [
        ('Chapter_1', 'design', None),
        ('Chapter_2', 'contents', None),
        ('Chapter_3', 'epistle_1', 1),
        ('Chapter_4', 'epistle_2', 2),
        ('Chapter_5', 'epistle_3', 3),
        ('Chapter_6', 'epistle_4', 4),
        ('Chapter_7', 'universal_prayer', 5),
        ('Notes', 'notes', None),
    ]

    scriblerus_data = {key: [] for _, key, _ in chapters}

    for chapter_path, key, book_number in chapters:
        html = _fetch_wikisource_html(f'{base}/{chapter_path}')
        soup = BeautifulSoup(html, 'html.parser')
        content = soup.select_one('div.mw-parser-output')
        if content is None:
            continue

        if book_number is not None:
            line_num = 0
            for poem_div in content.select('div.poem'):
                for line in _lines_from_poem_div(poem_div):
                    line_num += 1
                    scriblerus_data[key].append(nodes.PoemNode(
                        book_number=book_number,
                        line_number=line_num,
                        line=line,
                    ))
        else:
            for p in content.find_all('p'):
                text = re.sub(r'\s+', ' ', p.get_text(' ', strip=True))
                if len(text) < 30:
                    continue
                if any(skip in text for skip in (
                    'Jump to content', 'Retrieved from', 'This page was last edited',
                    '←', '→', 'Add languages',
                )):
                    continue
                scriblerus_data[key].append(nodes.ShortGeneralNode(
                    title=key, text=text
                ))

    print(f"Elapsed time in Essay on Man 1751: {time.time() - start:.4f}s")
    for k, v in scriblerus_data.items():
        print(f"  {k}: {len(v)}")
    return scriblerus_data


# ---------------------------------------------------------------------------
# Peri Bathous (The Art of Sinking in Poetry)
# ---------------------------------------------------------------------------

async def scraper_peri_bathous(divs, sent_tokenize):
    start = time.time()
    print("in peri bathous -> scrape")

    results = []
    current_chapter = "Introduction"
    chapter_pattern = r'CHAP\.\s+([IVXLCDM]+)'
    
    for idx, p_tag in enumerate(divs):
        content_text = await p_tag.inner_text()
        content_text = re.sub(r'\s+', ' ', content_text).strip()
        # Wikisource editorial banner (authorship note + Motte letter). Strip
        # before sentence-tokenize — otherwise fragments land as Sense rows.
        content_text = re.sub(
            r'While this work is included within The Works of the Rev\.? Jonathan Swift.*?'
            r'attributing this poem to Alexander Pope\.?',
            '',
            content_text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        content_text = re.sub(r'https?://\S+', '', content_text)
        content_text = re.sub(r'\s+', ' ', content_text).strip()

        if len(content_text) < 10:
            continue
        
        # Check if this is a chapter heading
        chapter_match = re.search(chapter_pattern, content_text)
        if chapter_match:
            current_chapter = f"Chapter {chapter_match.group(1)}"
            continue
        
        # Tokenize and store sentences
        from text_clean import strip_note_markers, is_scrape_metadata_line, is_title_or_contents_line

        sentences = sent_tokenize(strip_note_markers(content_text), "english")
        for sent in sentences:
            sent = sent.strip()
            if len(sent) <= 5:
                continue
            if is_scrape_metadata_line(sent) or is_title_or_contents_line(sent):
                continue
            results.append(nodes.ShortGeneralNode(
                title=current_chapter,
                text=sent
            ))
    
    print(f"Elapsed time in Art of Sinking: {time.time() - start:.4f}s")
    return {'peri_bathous': results}


# ---------------------------------------------------------------------------
# Pope's Letters
# ---------------------------------------------------------------------------

def _month_name_to_number(month: str):
    months = ['January', 'February', 'March', 'April', 'May', 'June', 'July',
              'August', 'September', 'October', 'November', 'December']
    for i, m in enumerate(months, start=1):
        if month == m:
            return i
    print(f"Invalid month: {month}")
    return None


async def scraper_pope_letters(divs, sent_tokenize):
    start = time.time()
    print("in pope letters -> scrape")
    from text_clean import is_broken_page_continuation, split_sentences

    results = []
    pending_text: str | None = None
    
    for idx, div in enumerate(divs):
        paragraphs = div.select("p")
        if paragraphs:
            chunks = [
                re.sub(r"\s+", " ", p.get_text(" ", strip=True)).strip()
                for p in paragraphs
            ]
        else:
            chunks = [re.sub(r"\s+", " ", await div.inner_text()).strip()]

        for chunk in chunks:
            if not chunk or len(chunk) < 10:
                continue
            chunk = re.sub(
                r'To the extent possible under law, the Text Creation Partnership has waived all copyright and '
                r'related or neighboring rights to this keyboarded and encoded edition of the work described '
                r'above, according to the terms of the CC0 1.0 Public Domain Dedication '
                r'\(http://creativecommons.org/publicdomain/zero/1.0/\). This waiver does not extend to any page '
                r'images or other supplementary files associated with this work, which may be protected by '
                r'copyright or other license restrictions. Please go to http://www.lib.umich.edu/tcp/ecco/ for '
                r'more information',
                '',
                chunk,
            )
            if not chunk:
                continue

            if pending_text:
                if is_broken_page_continuation(pending_text, chunk):
                    chunk = f"{pending_text.rstrip()} {chunk.lstrip()}".strip()
                    if results:
                        results.pop()
                pending_text = None

            # Abbreviation-aware split — NLTK cuts on ``Mr.`` / ``Mrs.``.
            for sent in split_sentences(chunk):
                sent = sent.strip()
                if len(sent) <= 5:
                    continue
                results.append(nodes.ShortGeneralNode(
                    title=f"Letter div {idx+1}",
                    text=sent,
                ))
                if not re.search(r"[.!?…][\"'”’)\]]*\s*$", sent):
                    pending_text = sent

    print(f"Elapsed time in Pope Letters: {time.time() - start:.4f}s")
    return {'pope_letters': results}


# ---------------------------------------------------------------------------
# Moral Essays / Epistles & Satires
# ---------------------------------------------------------------------------

async def scraper_moral_essays(divs, sent_tokenize):
    start = time.time()
    print("in moral essays -> scrape")

    scriblerus_data = {
        'epistle_to_cobham_intro': [], 'epistle_to_cobham': [], 'epistle_to_a_lady': [],
        'epistle_to_bathurst_intro': [], 'epistle_to_bathurst': [],
        'epistle_to_burlington_intro': [], 'epistle_to_burlington': [],
        'epistle_to_addison': [], 'epistle_to_arbuthnot_intro': [], 'epistle_to_arbuthnot': [],
        'horatian_satires_advertisement': [], 'epistle_to_fortescue': [], 'epistle_to_bethel': [],
        'epistle_to_bolingbroke': [], 'epistle_to_murray': [],
        'epistle_to_augustus_advertisement': [], 'epistle_to_augustus': [],
        'second_horatian_epistle': [], 'donne_satire_two': [], 'donne_satire_four': [],
        'epilogue_dialogue_one': [], 'epilogue_dialogue_two': [],
    }

    current_state = ''
    current_line_num = 0

    # (state_name, pattern, ignorecase, dict_key, book_number, node_type)
    transitions = [
        ("in_cobham", r'IN FOUR EPISTLES TO SEVERAL PERSONS.', False, 'epistle_to_cobham_intro', None, "short"),
        ("in_cobham_poem", r'Yes, you despise the man', False, 'epistle_to_cobham', 1, "poem"),
        ("in_to_a_lady", r'Of the Characters of Women.', False, 'epistle_to_a_lady', 2, "poem"),
        ("in_bathurst", r'TO ALLEN LORD BATHURST', True, 'epistle_to_bathurst_intro', None, "short"),
        ("in_bathurst_poem", r'Who shall decide', False, 'epistle_to_bathurst', 3, "poem"),
        ("in_burlington", r'TO RICHARD BOYLE', False, 'epistle_to_burlington_intro', None, "short"),
        ("in_burlington_poem", r'Tis strange, the miser', False, 'epistle_to_burlington', 4, "poem"),
        ("in_addison_medals", r'Occasioned by his Dialogues on Medals.', False, 'epistle_to_addison', 5, "poem"),
        ("in_arbuthnot_epistle_intro", r'EPISTLE TO DR. ARBUTHNOT.', False, 'epistle_to_arbuthnot_intro', None, "short"),
        ("in_arbuthnot_epistle_poem", r'Shut, shut the door', False, 'epistle_to_arbuthnot', 1, "poem"),
        ("in_horatian_satires_advertisement", r'SATIRES AND EPISTLES OF HORACE IMITATED.', False, 'horatian_satires_advertisement', None, "short"),
        ("in_to_fortescue_satire", r'TO MR. FORTESCUE.', False, 'epistle_to_fortescue', 2, "poem"),
        ("in_to_bethel_satire", r'TO MR. BETHEL.', False, 'epistle_to_bethel', 3, "poem"),
        ("in_to_bolingbroke", r'TO LORD BOLINGBROKE.', False, 'epistle_to_bolingbroke', 4, "poem"),
        ("in_to_murray", r'TO MR. MURRAY.', False, 'epistle_to_murray', 5, "poem"),
        ("in_to_augustus_advertisement", r'The Reflections of Horace', False, 'epistle_to_augustus_advertisement', None, "short"),
        ("in_to_augustus_poem", r'TO AUGUSTUS.', False, 'epistle_to_augustus', 6, "poem"),
        ("in_second_horatian_epistle", r'Ludentis', False, 'second_horatian_epistle', 7, "poem"),
        ("in_donne_satire_two", r'Yes; thank my stars', False, 'donne_satire_two', 8, "poem"),
        ("in_donne_satire_four", r'if it be my time', False, 'donne_satire_four', 9, "poem"),
        # pg2428 also contains Essay on Man before the Moral Essays proper.
        # Skip it — we scrape EoM from essay_on_man_1751. Without this, a
        # loose "Epilogue to the Satires" match in editorial prose can dump
        # the entire Essay on Man into epilogue_dialogue_one.
        ("skip_essay_on_man", r'(?i)^\s*AN ESSAY ON MAN\b', False, None, None, "skip"),
        # Title line only (must start the line). Editorial sentences like
        # "used as the Epilogue to the Satires were first published" must not match.
        ("in_epilogue_dialogue_one", r'(?i)^\s*EPILOGUE TO THE SATIRES\b', False, 'epilogue_dialogue_one', 10, "poem"),
        ("in_epilogue_dialogue_two", r"(?i)Tis all a libel|’Tis all a libel|'Tis all a libel", False, 'epilogue_dialogue_two', 11, "poem"),
        # Fixed: original had a typo -- "in_volune_end" in the append
        # check vs "in_volume_end" at assignment -- so this early-return
        # branch could never fire. Spelling now matches in both places.
        ("in_volume_end", r'END OF THE PROJECT GUTENBERG EBOOK', False, None, None, "end"),
    ]

    short_lines: dict[str, list[str]] = {}

    def _flush_short():
        import wrapped_prose
        for k, ls in short_lines.items():
            for sentence in wrapped_prose.join_wrapped_lines(ls):
                scriblerus_data[k].append(nodes.ShortGeneralNode(title=k, text=sentence))

    sents = await _sents_from_divs(divs, sent_tokenize)

    for sent in sents:
        for line in re.split(r'\n', sent):
            if len(line) < 1:
                continue

            matched = None
            for state, pattern, ignorecase, *_ in transitions:
                flags = re.IGNORECASE if ignorecase else 0
                if re.search(pattern, line, flags):
                    matched = state
                    break
            if matched:
                current_state = matched

            entry = next((t for t in transitions if t[0] == current_state), None)
            if entry is None:
                continue
            state, pattern, ignorecase, key, book_number, node_type = entry

            if node_type == "end":
                _flush_short()
                print(f"Elapsed time in Moral Essays: {time.time() - start:.4f}s")
                return scriblerus_data
            elif node_type == "skip":
                continue
            elif node_type == "short":
                short_lines.setdefault(key, []).append(line)
            elif node_type == "poem":
                if matched == state:
                    current_line_num = 0  # reset on the line that triggered this state
                current_line_num += 1
                scriblerus_data[key].append(nodes.PoemNode(
                    book_number=book_number, line_number=current_line_num, line=line
                ))

    _flush_short()
    print(f"Elapsed time in Moral Essays: {time.time() - start:.4f}s")
    return scriblerus_data


# ---------------------------------------------------------------------------
# Miscellanies
# ---------------------------------------------------------------------------

_MISC_HEAD_KEYS = [
    (r"BOOKSELLERS ADVERTISEMENT", "advertisement"),
    (r"NARRATIVE OF Dr|Deplorable FRENZY", "deplorable_frenzy"),
    (r"Revenge by POISON|Horrid and Barbarous REVENGE", "revenge_by_poison"),
    (r"FURTHER ACCOUNT|Deplorable Condition OF Mr", "curll_deplorable_condition"),
    (r"Strange but True RELATION HOW EDMUND CURLL", "curll_converted"),
    (r"Revenge AGAINST PUNNING", "revenge_against_punning"),
    (r"WONDERFUL WONDER of WONDERS", "wonderful_wonder_1"),
    (r"WONDER Of all the Wonders", "wonderful_wonder_2"),
    (r"MAYOR and ALDERMEN|Humble Petition Of the Colliers", "humble_petition"),
    (r"Trade and Mistery of UPHOL|examining the Trade", "examining_drugs"),
    (r"Annus Mirabilis", "annus_mirabilis"),
    (r"ORIGINE of SCIENCES|MARTINUS SCRIBLERUS, Concerning the ORIGIN", "origin_of_sciences"),
    (r"VIRGILIUS RESTAURATUS", "virgilius_restauratus"),
    (r"cannot Rain but it Pours|LONDON strow", "cannot_rain"),
    (r"INFALIBLE SCHEME", "infallible_schemes"),
    (r"MODEST PROPOSAL", "modest_proposal"),
    (r"VINDICATION OF THE Lord|Lord CARTERET", "vindication_of_carteret"),
    (r"Fates of CLERGYMEN", "fates_of_clergymen"),
    (r"Modern Education", "on_modern_education"),
    (r"A LETTER TO THE INTELLIGENCER", "letter_intelligencer"),
    (r"SECOND LETTER TO THE Intelligencer", "second_letter_intelligencer"),
    (r"True and Faithful NARRATIVE", "true_faithful_narrative"),
    (r"JOURNAL OF A Modern LADY", "journal_modern_lady"),
    (r"THE COUNTRY LIFE", "country_life"),
    (r"Cutting down the OLD", "cutting_old_thorn"),
    (r"A PASTORAL DIALOGUE", "pastoral_dialogue"),
    (r"Mary the Cook-Maid", "mary_the_cook"),
    (r"Mad MULLINIX|Mad MULLINEUX", "mad_mullineux_and_timothy"),
    (r"England.s Arch-Poet|compleat Catalogue of his Works", "england_arch_poet"),
    (r"writing the Dunciad", "swift_to_pope_while_writing_dunciad"),
    (r"BOUNCE TO FOP", "bounce_to_fop"),
    (r"Countess of B", "countess_cutting_paper"),
    (r"certain Lady at Court", "certain_lady_at_court"),
    (r"SOLDIER AND A SCHOLAR", "soldier_scholar"),
    (r"TO Doctor D|LIBELS Writ against him", "to_dr_dly"),
    (r"^EPITAPH of By Words|^EPITAPH \[ of By", "epitaph_on_francis"),
    (r"^EPIGRAM\.?$|^Another\.$", "peter_epigram"),
    (r"HERE lies a round Woman|round Woman", "epitaph_round_woman"),
    (r"worthy Prelate", "epigram_on_a_prelate"),
    (r"from the FRENCH", "epigram_from_french"),
    (r"Kit-Cat", "epigram_kit_kats"),
    (r"Temple of Fame", "to_a_lady_temple_of_fame"),
]

_MISC_FOLD = re.compile(
    r"Mrs\.?\s*Curll|Instructions to a Porter|PRAYER\.?\s*\(To save"
    r"|POSTSCRIPT|Shewing the miserable Fates|^BEING,|^And Lastly"
    r"|Epistle from a Dog|Written to the most Learned|For all Persons of Quality"
    r"|^VERSES$|Arrival of a White Bear|wonderful Wild Man",
    re.I,
)
_MISC_SKIP = re.compile(
    r"Page\s+(\[unnumbered\]|\d+)|^\s*description\s*$|^ADVERTISEMENTS\.?$"
    r"|Annotations Tools|About this Item|^Pages$|^Notes$"
    r"|University of Michigan|Digital Collections|Policies and Copyright|Contact Us",
    re.I,
)
_MISC_END = re.compile(r"BOOKS printed for", re.I)


def _misc_plain(text: str) -> str:
    text = text.replace("\u00ad", "").replace("∣", "")
    text = re.sub(r"_\s*\+\s*_\s*\+\s*", "—", text)
    text = re.sub(r"PAGE\s*(?:\[UNNUMBERED\]|\d+\.?)", "", text, flags=re.I)
    # Soft wraps — spaces (not the letter n).
    text = re.sub(r"\\r\\n|\\n|\\r", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _misc_heading_key(title: str, epitaph_n: list[int] | None = None) -> str | None:
    t = _misc_plain(title)
    if not t or _MISC_SKIP.search(t):
        return None
    if _MISC_END.search(t):
        return "end"
    if _MISC_FOLD.search(t):
        return "keep"
    if re.fullmatch(r"EPITAPH\.?", t, re.I):
        n = (epitaph_n[0] + 1) if epitaph_n is not None else 1
        if epitaph_n is not None:
            epitaph_n[0] = n
        return "epitaph_on_francis" if n == 1 else "epitaph_on_jack"
    for pattern, key in _MISC_HEAD_KEYS:
        if re.search(pattern, t, re.I):
            return key
    return "keep"


def _keep_misc_para(text: str) -> bool:
    if len(text) < 25:
        return False
    if re.search(r"Text Creation Partnership|CC0 1\.0 Public Domain", text, re.I):
        return False
    return not re.fullmatch(r"description|Page\s+\d+", text, re.I)


def _article_paragraphs(article) -> list[str]:
    texts: list[str] = []
    for el in article.find_all(["p", "blockquote"]):
        text = _misc_plain(el.get_text(" ", strip=True))
        if _keep_misc_para(text):
            texts.append(text)
    if texts:
        return texts

    main = article.select_one("div.fullview-main") or article
    text = _misc_plain(main.get_text(" ", strip=True))
    for heading in article.find_all(["h3", "h4"]):
        head = _misc_plain(_heading_text(heading))
        if head and text.startswith(head):
            text = text[len(head):].lstrip(" .")
    return [text] if _keep_misc_para(text) else []


def _article_chunks(article, headed: list[tuple[str, str]], current: str) -> list[tuple[str, str]]:
    """One or more (piece_key, paragraph) pairs for a page.

    Multi-title verse pages are split on the heading strings so Kit-Cat
    and Temple of Fame do not share a blob.
    """
    paras = _article_paragraphs(article)
    if len(headed) <= 1:
        return [(current, text) for text in paras]

    main = article.select_one("div.fullview-main") or article
    full = _misc_plain(main.get_text(" ", strip=True))
    chunks: list[tuple[str, str]] = []
    for i, (title, key) in enumerate(headed):
        start = full.lower().find(title.lower())
        if start < 0:
            continue
        start += len(title)
        if i + 1 < len(headed):
            nxt = full.lower().find(headed[i + 1][0].lower(), start)
            body = full[start:nxt if nxt >= 0 else None]
        else:
            body = full[start:]
        body = body.lstrip(" .")
        if _keep_misc_para(body):
            chunks.append((key, body))
    return chunks or [(current, text) for text in paras]


def _misc_sentence_complete(text: str) -> bool:
    """True when a Miscellanies paragraph looks finished (not an ECCO page split)."""
    t = (text or "").rstrip()
    if not t:
        return True
    # Soft hyphen / mid-word cut at page end.
    if t.endswith("-") or t.endswith("\u00ad"):
        return False
    return bool(re.search(r"[.!?…][\"'”’)\]]*\s*$", t))


def _misc_should_glue_words(left: str, right: str) -> bool:
    """Join explicit hyphenation or a corpus-supported mid-word page break."""
    return should_join_split_word(left, right)


def _stitch_misc_chunks(chunks: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Merge ECCO page-broken paragraphs within the same piece.

    Pages often end mid-clause (…administer'd by) and the next page continues
    with a lowercase run-on (such Persons…). Without this, Sense Matches stop
    halfway through a sentence.
    """
    out: list[tuple[str, str]] = []
    pending_key: str | None = None
    pending_text = ""
    for key, text in chunks:
        text = (text or "").strip()
        if not text:
            continue
        if pending_key is not None:
            if key == pending_key:
                if _misc_should_glue_words(pending_text, text):
                    pending_text = pending_text.rstrip("-").rstrip("\u00ad") + text.lstrip()
                else:
                    pending_text = pending_text.rstrip() + " " + text.lstrip()
                if _misc_sentence_complete(pending_text):
                    out.append((pending_key, pending_text))
                    pending_key, pending_text = None, ""
                continue
            # Piece changed — flush incomplete prior.
            out.append((pending_key, pending_text))
            pending_key, pending_text = None, ""
        if _misc_sentence_complete(text):
            out.append((key, text))
        else:
            pending_key, pending_text = key, text
    if pending_key is not None and pending_text:
        out.append((pending_key, pending_text))
    return out


async def scraper_miscellanies(divs, sent_tokenize):
    """Pope/Swift 1742 Miscellanies: one paragraph per row, keyed by piece.

    Walks ECCO article pages and real h3/h4 titles. Page-number headings,
    Motte ads, and subtitle leaves stay folded into the parent piece.
    Incomplete page-end paragraphs are stitched to the next page's lead-in.
    """
    start = time.time()
    print("in miscellanies -> scrape")
    soup = _cached_soup("miscellanies.html")

    piece_keys = [key for _, key in _MISC_HEAD_KEYS] + ["epitaph_on_jack"]
    data: dict[str, list] = {key: [] for key in dict.fromkeys(piece_keys)}

    current: str | None = None
    epitaph_n = [0]
    node_id = 0
    raw_chunks: list[tuple[str, str]] = []
    for article in soup.select("article.fullview-page"):
        headed: list[tuple[str, str]] = []
        stopped = False
        for heading in article.find_all(["h3", "h4"]):
            decision = _misc_heading_key(_heading_text(heading), epitaph_n)
            if decision == "end":
                stopped = True
                break
            if decision and decision not in {None, "keep"}:
                current = decision
                headed.append((_misc_plain(_heading_text(heading)), current))
        if stopped:
            break
        if not current:
            continue
        raw_chunks.extend(_article_chunks(article, headed, current))

    for key, text in _stitch_misc_chunks(raw_chunks):
        # ChapterProseNode → Sense-searchable. GeneralNode was invisible to Ask.
        data.setdefault(key, []).append(nodes.ChapterProseNode(
            id=node_id,
            chapter_number=node_id,
            subtitle=key.replace("_", " "),
            text=text,
        ))
        node_id += 1

    print(f"Elapsed time in Miscellanies: {time.time() - start:.4f}s")
    for key, items in data.items():
        if items:
            print(f"  {key}: {len(items)}")
    return data


# ---------------------------------------------------------------------------
# Memoirs of Martinus Scriblerus
# ---------------------------------------------------------------------------

def _clean_memoirs_prose(text: str) -> str:
    """Normalize ECCO Memoirs prose before tokenize / store.

    Michigan ECCO snapshots often prefix page-continuation chunks with the
    literal token ``inline`` (and soft-hyphen ``∣`` mid-word). Those must not
    reach chapter_prose_nodes or Motif windows start mid-garbage.
    """
    s = text or ""
    s = s.replace("∣", "")
    s = re.sub(r"\\r\\n|\\n|\\r", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    # Leading page-continuation marker (optionally glued to a quote).
    s = re.sub(r"^(?:inline\s*)+", "", s, flags=re.IGNORECASE)
    # Mid-line ECCO "inline" before the continued words.
    s = re.sub(r"\binline\b", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip()
    # ", "Happy → ," Happy spacing after stripping inline before a quote.
    s = re.sub(r',\s*"\s*', ', "', s)
    s = re.sub(r"'\s+", "'", s) if s.startswith("'") else s
    return s


def _memoirs_prev_incomplete(prev_text: str) -> bool:
    """Previous chunk looks cut mid-sentence (ECCO page break)."""
    p = (prev_text or "").rstrip()
    if not p:
        return False
    # Stop at strong/clause ends so "And …" after ';' stays its own seat.
    return p[-1] not in '.?!…:;!"\'”’)'


def _memoirs_is_page_continuation(
    raw: str, cleaned: str, prev_text: str
) -> bool:
    """True when this chunk continues the previous page mid-sentence."""
    raw_l = (raw or "").lstrip()
    if re.match(r"inline\b", raw_l, flags=re.IGNORECASE):
        return True
    if not _memoirs_prev_incomplete(prev_text):
        return False
    c = (cleaned or "").lstrip("\"'“”‘’ ").strip()
    return bool(c) and c[0].islower()


async def scraper_memoirs_scriblerus(divs, sent_tokenize):
    start = time.time()
    print("in scrib memoirs -> scrape")

    scriblerus_data = {'memoirs': []}
    chapter_starter = r"\bCHAP\.\s+[IVXLCDM]+\b"
    chapter_regex = r"\bCHAP\.\s+([IVXLCDM]+)\b"
    chapter_title_matcher = r"\b(?:[A-Z']+\s+)+(?:[A-Z']+)\b"
    curr_title = None
    curr_chapter = 0
    node_id = 0  # running counter across all divs, not just per-div

    for div in divs:
        content_text = await div.inner_text()
        soup_memoirs = BeautifulSoup(content_text, "html.parser").get_text()
        # ECCO embeds the two-character sequence \n as soft wraps — spaces, not "n".
        soup_memoirs = _clean_memoirs_prose(soup_memoirs)
        lines = sent_tokenize(soup_memoirs)

        # Hoisted out of the inner loop -- only depends on the div's full
        # text, not the individual line, so it only needs to run once
        # per div rather than once per line.
        if re.findall(chapter_starter, soup_memoirs):
            curr_title = re.findall(chapter_title_matcher, soup_memoirs)
            curr_rom_num = re.findall(chapter_regex, soup_memoirs)
            if curr_rom_num:
                curr_chapter = roman_to_arabic(curr_rom_num[0], default=curr_chapter)

        for line in lines:
            if re.findall(r'END OF THE PROJECT GUTENBERG EBOOK', line):
                continue
            raw_line = line
            line = re.sub(r'PAGE \[UNNUMBERED\]', '', line)
            line = re.sub(r'PAGE \d+\.', '', line)
            # Any leftover ECCO soft-wrap markers → space (never strip `\` alone —
            # that left bare "n" between words).
            line = re.sub(r'[|/]', '', line)
            line = _clean_memoirs_prose(line)
            if not line:
                continue
            # Stitch ECCO page-break continuations onto the previous sentence.
            if scriblerus_data["memoirs"] and _memoirs_is_page_continuation(
                raw_line, line, scriblerus_data["memoirs"][-1].text
            ):
                prev = scriblerus_data["memoirs"][-1]
                prev.text = _clean_memoirs_prose(f"{prev.text} {line}")
                continue
            scriblerus_data['memoirs'].append(nodes.ChapterProseNode(
                id=node_id,
                chapter_number=curr_chapter,
                subtitle=" ".join(curr_title).strip() if curr_title else None,
                text=line,
                annotation='',
            ))
            node_id += 1

    print(f"Elapsed time for Memoirs of Martinus Scriblerus: {time.time() - start:.4f}s")
    return scriblerus_data['memoirs']


# ---------------------------------------------------------------------------
# Elwin's edition of Pope's Works
# ---------------------------------------------------------------------------
# NOTE: this is the largest and bug-densest scraper in the batch. The
# three confirmed bug categories are fixed below: (1) unawaited coroutine
# truthiness checks that made a `!= 0` guard always true, (2) a
# self-comparison (`last_line_num[0] == last_line_num`) that could never
# be true and so never fired its `continue`, and (3) missing
# `int()`/`" ".join()` conversions feeding raw lists/strings into node
# fields that elsewhere in this same function are always converted
# first. Everything else is preserved as originally written -- this
# state machine deserves a real diff-against-output check, not just
# static reading, before you trust it on real source text.

def _rom_num_converter_small(rom_num: str) -> int:
    return {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5}.get(rom_num, 0)


# Title-page furniture, canto headings and the Martial epigraph are not verse.
_ROL_FRONT_MATTER = re.compile(
    r"^(THE|RAPE OF THE LOCK\.?|CANTO\s+[IVX]+\.?|Mart\.?|First Edition\.?|"
    r"Nolueram,.*|Sed juvat,?.*|ELEGY|TO THE MEMORY OF|AN UNFORTUNATE LADY\.?)$",
    re.IGNORECASE,
)


async def scraper_elwin_popeworks(divs, sent_tokenize):
    start = time.time()
    print("in pope works -> scrape")

    scriblerus_data = {
        'elwin_preface_essay_on_criticism': [], 'essay_on_criticism_contents': [],
        'essay_on_criticism_poem': [], 'warburton_essay_on_eoc_elwin_intro': [],
        'warburton_essay_on_eoc': [], 'rol_elwin_intro': [], 'rol_fermor_preface': [],
        'rol_poem': [], 'rol_1712_poem': [], 'unfortunate_lady_elwin_intro': [],
        'unfortunate_lady_poem': [], 'eloisa_elwin_intro': [], 'eloisa_poem': [],
        'eloisa_argument': [], 'eom_elwin_intro': [], 'eom_argument': [], 'eom_poem': [],
        'universal_prayer_elwin_intro': [], 'universal_prayer_poem': [],
        'warburton_essay_on_man_appendix': [], 'warburton_essay_on_man_notes': [],
    }

    current_state = ''
    last_line_num = None
    current_line_num = 0
    in_warburton_essay = False
    current_line_ftn = None
    in_ftn_update = False
    current_canto = 0
    current_epistle = 0
    current_eom_state = 'arguments'
    eom_commentary_epistle = 0
    next_entry_ready = False
    last_comment = []

    sents = await _sents_from_divs(divs, sent_tokenize)

    for sent in sents:
        in_elwin_intro_eoc_poem = len(re.findall(r'WRITTEN IN THE YEAR 1709', sent)) > 0
        in_rol_elwin_intro = re.findall(r'AN HEROI-COMICAL POEM.', sent)
        sent = re.sub(r'\[Pg \d+\]', '', sent)

        if in_elwin_intro_eoc_poem:
            current_state = 'elwin_intro_eoc_poem'
        if in_rol_elwin_intro:
            current_state = 'rol_elwin_intro'

        if current_state == 'elwin_intro_eoc_poem':
            for line in re.split(r'\n', sent):
                line = re.sub(r"\[(\d+)\]", '', line)
                if len(line) < 1:
                    continue
                if re.findall(r'CONTENTS', line):
                    current_state = 'essay_on_criticism_contents'
                scriblerus_data['elwin_preface_essay_on_criticism'].append(nodes.ShortGeneralNode(
                    title="Elwin Preface", text=line
                ))

        if current_state == 'essay_on_criticism_contents':
            if re.findall(r'AN\s+ESSAY ON CRITICISM', sent) or re.findall(r'greater want of skill', sent):
                current_state = 'essay_on_criticism_poem'
            match = re.match(r'(\d+)\s*to\s*(\d+)\u2014(.*)', sent)
            if match:
                all_matches = match.groups()
                line_text = all_matches[:-1]
                line_nums_eoc_warburton = all_matches[-1]
                scriblerus_data['essay_on_criticism_contents'].append(nodes.GeneralNode(
                    title="Essay on Criticism Contents",
                    identifier=line_nums_eoc_warburton,
                    text=line_text,
                ))

        if current_state == 'essay_on_criticism_poem':
            if re.findall(r'endeavouring to demonstrate', sent):
                current_state = 'warburton_essay_on_eoc_elwin_intro'
            for line in re.split(r'\n', sent):
                possible_line_numbers = re.findall(r'(?<!\[)\b\d+\b(?!\])', line)
                if len(possible_line_numbers) > 0:
                    last_line_num = possible_line_numbers
                    current_line_num = int(last_line_num[0])
                if last_line_num and last_line_num[0] == line:
                    continue
                line = re.sub(r"\[\d+\]", "", line)
                line_left = re.findall(r'^[1-9]\d*', line)
                if line_left or len(line) < 1:
                    continue
                if 'greater want of skill' in line:
                    current_line_num = 1
                else:
                    current_line_num += 1
                scriblerus_data['essay_on_criticism_poem'].append(nodes.PoemNode(
                    line_number=current_line_num,
                    line=line,
                    book_number=int(last_line_num[0]) if last_line_num else None,
                ))

        if current_state == 'warburton_essay_on_eoc_elwin_intro':
            for line in re.split(r'\n', sent):
                if re.findall(r'THE COMMENTARY AND NOTES OF', line):
                    in_warburton_essay = True
                    current_state = 'warburton_essay_on_eoc'
                if in_warburton_essay or current_state == 'warburton_essay_on_eoc':
                    current_line_ftn = re.findall(r"Ver\. (\d+)", line)
                    scriblerus_data['warburton_essay_on_eoc'].append(nodes.GeneralNode(
                        title="Warburton Essay on Essay on Criticism",
                        identifier=" ".join(current_line_ftn),
                        text=line,
                    ))
                else:
                    scriblerus_data['warburton_essay_on_eoc_elwin_intro'].append(nodes.GeneralNode(
                        title="Elwin essay on Warburton's essay on Essay on Criticism",
                        identifier=" ".join(current_line_ftn) if current_line_ftn else None,
                        text=line,
                    ))

        if current_state == 'warburton_essay_on_eoc':
            verse_matcher_line_nums = re.findall(r"Ver\.\s*(\d+)", sent)
            line = re.sub(r"\[Pg \d+\]", "", sent).strip()
            if re.findall(r'WRITTEN IN THE YEAR 1712.', sent):
                current_state = "rol_elwin_intro"
            if verse_matcher_line_nums:
                current_line_ftn = verse_matcher_line_nums
                # Keep the printed `Ver. N` and its quoted lemma with the
                # note; store N in identifier too, preserving the text link.
            scriblerus_data['warburton_essay_on_eoc'].append(nodes.GeneralNode(
                title="Warburton Essay on Essay on Criticism",
                identifier=int(current_line_ftn[0]) if current_line_ftn else None,
                text=line,
            ))

        if current_state == "rol_elwin_intro":
            if re.findall(r'almost deserving the name of revelations.', sent):
                current_state = "rol_fermor_preface"
                last_line_num = []
            for line in re.split(r'\n', sent):
                if len(line) < 1:
                    continue
                scriblerus_data['rol_elwin_intro'].append(nodes.ShortGeneralNode(
                    title="RoL Elwin Intro", text=line
                ))

        if current_state == "rol_fermor_preface":
            for line in re.split(r'\n', sent):
                if re.findall(r'RAPE OF THE LOCK.', line):
                    current_state = "rol_poem"
                    last_line_num = []
                    current_line_num = 0
                scriblerus_data['rol_fermor_preface'].append(nodes.ShortGeneralNode(
                    title="Letter to Fermor - Preface to RoL", text=line
                ))

        if current_state == "rol_poem":
            new_canto_matcher = r'CANTO\s[IVX]+\.'
            rom_num_matcher = r'CANTO\s([IVX]+)\.'
            for line in re.split(r'\n', sent):
                line = re.sub(r"\[(\d+)\]", '', line)
                if re.findall(r"\d+", line) or len(line) < 1:
                    continue
                new_canto_match = re.findall(new_canto_matcher, line)
                if re.search(r'tribuisse tuis', line) or re.search(r'UNFORTUNATE LADY', line):
                    current_state = "rol_1712" if "tribuisse" in line else "unfortunate_lady_elwin_intro"
                    last_line_num = []
                    current_line_num = 0
                    continue
                if new_canto_match:
                    current_canto += 1
                    num = re.findall(rom_num_matcher, new_canto_match[0])
                    if num:
                        # Fixed: was checking `rom_num_converter(num[0])
                        # != 0` unawaited (always truthy), so the
                        # fallback branch could never run.
                        converted = _rom_num_converter_small(num[0])
                        current_canto = converted if converted != 0 else current_canto

                possible_line_numbers = re.findall(r'(?<!\[)\b\d+\b(?!\])', line)
                if len(possible_line_numbers) > 0:
                    last_line_num = possible_line_numbers
                # Fixed: was `last_line_num[0] == last_line_num` (string
                # vs its own list -- never true). Compares against `line`.
                if last_line_num and last_line_num[0] == line:
                    continue

                if 'What dire offence' in line:
                    current_line_num = 1
                else:
                    current_line_num += 1

                line = re.sub(r"\d+", '', line)
                if len(line) < 1 or _ROL_FRONT_MATTER.match(line.strip()):
                    continue
                scriblerus_data['rol_poem'].append(nodes.PoemNode(
                    book_number=current_canto, line_number=current_line_num, line=line
                ))

        if current_state == "rol_1712":
            new_canto_matcher = r'CANTO\s[IVX]+\.'
            rom_num_matcher = r'CANTO\s([IVX]+)\.'
            new_canto_match = re.findall(new_canto_matcher, sent)
            if new_canto_match:
                current_canto += 1
                num = re.findall(rom_num_matcher, new_canto_match[0])
                if num:
                    converted = _rom_num_converter_small(num[0])
                    current_canto = converted if converted != 0 else current_canto

            for line in re.split(r'\n', sent):
                line = re.sub(r"\[(\d+)\]", '', line)
                line = re.sub(r"\d+", '', line)
                if len(line) < 1:
                    continue
                if re.findall(r'See the Duke of', line, re.IGNORECASE):
                    last_line_num = []
                    current_state = "unfortunate_lady_elwin_intro"
                    break
                if _ROL_FRONT_MATTER.match(line.strip()):
                    continue

                possible_line_numbers = re.findall(r'(?<!\[)\b\d+\b(?!\])', line)
                if len(possible_line_numbers) > 0:
                    last_line_num = possible_line_numbers
                if last_line_num and last_line_num[0] == line:
                    continue

                if 'What dire offence' in line:
                    current_line_num = 1
                else:
                    current_line_num += 1
                scriblerus_data['rol_1712_poem'].append(nodes.PoemNode(
                    book_number=current_canto, line_number=current_line_num, line=line
                ))

        if current_state == "unfortunate_lady_elwin_intro":
            for line in re.split(r'\n', sent):
                if re.findall(r'too artificial for the occasion', line, re.IGNORECASE):
                    current_state = "unfortunate_lady_poem"
                    last_line_num = []
                line = re.sub(r"\[(\d+)\]", '', line)
                if len(line) < 1:
                    continue
                scriblerus_data['unfortunate_lady_elwin_intro'].append(nodes.ShortGeneralNode(
                    title="Elwin Intro - Unfortunate Lady", text=line
                ))

        if current_state == "unfortunate_lady_poem":
            for line in re.split(r'\n', sent):
                if re.findall(r'ELOISA TO ABELARD.', line):
                    current_state = "eloisa_elwin_intro"
                possible_line_numbers = re.findall(r'(?<!\[)\b\d+\b(?!\])', line)
                if len(possible_line_numbers) > 0:
                    last_line_num = possible_line_numbers
                line = re.sub(r"\[(\d+)\]", '', line)
                if len(line) < 1:
                    continue
                scriblerus_data['unfortunate_lady_poem'].append(nodes.PoemAnnotationNode(
                    book_number=1,
                    line_number=int(last_line_num[0]) if last_line_num else None,
                    text=line,
                ))

        if current_state == "eloisa_elwin_intro":
            for line in re.split(r'\n', sent):
                if re.findall(r'impassioned strains in his Epistle of Eloisa.', line):
                    current_state = "eloisa_argument"
                    last_line_num = []
                line = re.sub(r"\[(\d+)\]", '', line)
                if len(line) < 1:
                    continue
                scriblerus_data['eloisa_elwin_intro'].append(nodes.ShortGeneralNode(
                    title="Elwin Intro - Eloisa to Abelard", text=line
                ))

        if current_state == "eloisa_argument":
            for line in re.split(r'\n', sent):
                scriblerus_data['eloisa_argument'].append(nodes.ShortGeneralNode(
                    title="Argument to Eloisa to Abelard", text=line
                ))
                if re.findall(r'virtue and passion', line):
                    current_state = "eloisa_poem"
                    current_line_num = 0

        if current_state == "eloisa_poem":
            for line in re.split(r'\n', sent):
                if re.findall(r'IN FOUR EPISTLES', line):
                    last_line_num = []
                    current_state = "eom_elwin_intro"
                possible_line_numbers = re.findall(r'(?<!\[)\b\d+\b(?!\])', line)
                if len(possible_line_numbers) > 0:
                    last_line_num = possible_line_numbers
                line = re.sub(r"\[(\d+)\]", '', line)
                if len(line) < 1:
                    continue
                if last_line_num and last_line_num[0] == line:
                    continue
                if "In these deep solitudes" in line:
                    current_line_num = 1
                else:
                    current_line_num += 1
                scriblerus_data['eloisa_poem'].append(nodes.PoemNode(
                    book_number=1, line_number=current_line_num, line=line
                ))

        if current_state == "eom_elwin_intro":
            for line in re.split(r'\n', sent):
                line = re.sub(r"\[(\d+)\]", '', line)
                if len(line) < 1:
                    continue
                if re.findall(r'found worthless.', line):
                    current_state = "eom_poem"
                    last_line_num = []
                    current_line_num = 0
                line = re.sub(r"\\", "", line)
                scriblerus_data['eom_elwin_intro'].append(nodes.ShortGeneralNode(
                    title="Essay on Man - Elwin Intro", text=line
                ))

        if current_state == "eom_poem":
            new_epistle_matcher = r'EPISTLE\s[IVX]+\.'
            rom_num_matcher = r'EPISTLE\s([IVX]+)\.'
            in_arg_pattern = r'OF THE NATURE AND STATE OF MAN'
            in_poem_pattern = r'EPISTLE '

            for line in re.split(r'\n', sent):
                line = re.sub(r"\[(\d+)\]", '', line)
                if len(line) < 1:
                    continue
                new_epistle_match = re.findall(new_epistle_matcher, line)
                in_poem_matcher = re.findall(in_poem_pattern, line)

                if re.findall(in_arg_pattern, line):
                    current_eom_state = "arguments"

                if new_epistle_match:
                    current_state = "eom_poem"
                    current_epistle += 1
                    num = re.findall(rom_num_matcher, new_epistle_match[0])
                    if num:
                        converted = _rom_num_converter_small(num[0])
                        current_epistle = converted if converted != 0 else current_epistle

                possible_line_numbers = re.findall(r'(\d+)', line)
                if possible_line_numbers:
                    last_line_num = possible_line_numbers

                if current_eom_state == "arguments":
                    if in_poem_matcher:
                        current_eom_state = "poem"
                        last_line_num = []
                        continue
                    scriblerus_data['eom_argument'].append(nodes.PoemAnnotationNode(
                        book_number=current_epistle,
                        line_number=int(last_line_num[0]) if last_line_num else None,
                        text=line,
                    ))
                    continue

                if re.findall(r'And all our knowledge is, ourselves to know.', line):
                    current_state = "universal_prayer_elwin_intro"

                if line == "Awake, my St." or new_epistle_match:
                    current_line_num = 1
                else:
                    current_line_num += 1
                if last_line_num and last_line_num[0] in line:
                    continue
                scriblerus_data['eom_poem'].append(nodes.PoemNode(
                    book_number=current_epistle, line_number=current_line_num, line=line
                ))

        if current_state == "universal_prayer_elwin_intro":
            for line in re.split(r'\n', sent):
                line = re.sub(r"\[(\d+)\]", '', line)
                if len(line) < 1:
                    continue
                scriblerus_data["universal_prayer_elwin_intro"].append(nodes.ShortGeneralNode(
                    title="Universal Prayer - Elwin Intro", text=line
                ))
                if re.findall(r'second rate hymn', line):
                    current_state = "universal_prayer_poem"
                    last_line_num = []
                    continue

        if current_state == "universal_prayer_poem":
            for line in re.split(r'\n', sent):
                line = re.sub(r"\[(\d+)\]", '', line)
                if len(line) < 1:
                    continue
                if re.findall(r'WILLIAM WARBURTON, D.D.', line):
                    current_state = "in_warburton_eom_appendices"
                    last_line_num = []
                    continue
                possible_line_numbers = re.findall(r'(?<!\[)\b\d+\b(?!\])', line)
                if len(possible_line_numbers) > 0:
                    last_line_num = possible_line_numbers
                if re.findall(r'Father of all!', line):
                    current_line_num = 1
                else:
                    current_line_num += 1
                if last_line_num and last_line_num[0] in line:
                    continue
                if line not in (
                    "APPENDIX.", "THE COMMENTARY AND NOTES OF",
                    "The composition is tame and prosaic, and never rises above the level of a second rate hymn.",
                ):
                    scriblerus_data["universal_prayer_poem"].append(nodes.PoemNode(
                        book_number=1, line_number=current_line_num, line=line
                    ))

        if re.findall(r'The wild relates', sent):
            current_state = "in_eom_warburton_notes"
            last_line_num = []
            eom_commentary_epistle = 0

        if current_state == "in_warburton_eom_appendices":
            if len(sent) < 1:
                continue
            if re.findall(r'COMMENTARY ON EPISTLE', sent):
                eom_commentary_epistle += 1
                last_comment = []
            if re.findall(r'Ver\.', sent):
                next_entry_ready = True
            if next_entry_ready:
                number_match = re.findall(r'(\d+)', sent)
                if number_match:
                    last_line_num = number_match[0]
                    scriblerus_data['warburton_essay_on_man_appendix'].append(nodes.PoemAnnotationNode(
                        book_number=eom_commentary_epistle,
                        line_number=int(last_line_num) if last_line_num else None,
                        # Fixed: was passing `last_comment` (a list) as
                        # `text`; joined to a string like everywhere else.
                        text=" ".join(last_comment),
                    ))
                    last_comment = []
                    next_entry_ready = False
            else:
                last_comment.append(sent)

        if current_state == "in_eom_warburton_notes":
            for line in re.split(r'\n', sent):
                next_entry_ready = False
                if re.findall(r'Ver\.', line):
                    next_entry_ready = True

                if next_entry_ready:
                    number_match = re.findall(r'(\d+)(?: to (\d+))?|(?:, )?(\d+)', line)
                    if re.findall(r'NOTES ON EPISTLE', line):
                        eom_commentary_epistle += 1
                        last_comment = []
                        current_state = "vol_end"

                    if number_match:
                        nums = [s for s in number_match[0] if s]
                        for num in nums:
                            scriblerus_data['warburton_essay_on_man_notes'].append(nodes.PoemAnnotationNode(
                                book_number=eom_commentary_epistle,
                                # Fixed: was passing the raw regex-match
                                # string without casting to int.
                                line_number=int(num),
                                text=" ".join(last_comment),
                            ))
                        last_comment = []
                        next_entry_ready = False
                else:
                    last_comment.append(sent)

        if current_state == "vol_end":
            pass

    print(f"Elapsed time in Elwin Pope Works: {time.time() - start:.4f}s")
    return scriblerus_data


# ---------------------------------------------------------------------------
# Pope's Iliad (Gutenberg 6130, files/6130-h)
# ---------------------------------------------------------------------------

_ILIAD_FN_REF = re.compile(r'\[\d+\]')
_ILIAD_BOOK = re.compile(r'^BOOK\s+([IVXLCDM]+)\.?$', re.I)


def _iliad_html_path() -> Path:
    return _HTML_SOURCES / "pope_iliad.html"


def _iliad_lines_from_p(p) -> list[str]:
    for br in p.find_all("br"):
        br.replace_with("\n")
    lines: list[str] = []
    for raw in p.get_text("\n").splitlines():
        line = _ILIAD_FN_REF.sub("", raw)
        line = re.sub(r"\s+", " ", line).strip()
        if line:
            lines.append(line)
    return lines


def _iliad_prose_from_p(p) -> str:
    text = _ILIAD_FN_REF.sub("", p.get_text(" ", strip=True))
    return re.sub(r"\s+", " ", text).strip()


async def scraper_pope_iliad(divs, sent_tokenize):
    """Pope's Iliad from the local Gutenberg 6130-h snapshot.

    Keeps Pope's verse and his preface/arguments. Drops Buckley's
    19th-century introduction, Flaxman captions, and the footnote dump.
    `divs` is unused — the markup is `div.chapter` / `<br>` verse, same
    as essay_on_man_1751.
    """
    start = time.time()
    print("in pope iliad -> scrape")

    path = _iliad_html_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Save Gutenberg 6130-h.htm there "
            "(https://www.gutenberg.org/files/6130/6130-h/6130-h.htm)."
        )

    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "html.parser")
    scriblerus_data: dict[str, list] = {"preface": []}
    prose_id = 0

    for chapter in soup.select("div.chapter"):
        heading = chapter.find(["h1", "h2", "h3"])
        title = " ".join(heading.get_text(" ", strip=True).split()) if heading else ""
        book_match = _ILIAD_BOOK.match(title)

        if re.search(r"PREFACE TO THE ILIAD", title, re.I):
            for p in chapter.find_all("p"):
                cls = p.get("class") or []
                if any(c in cls for c in ("caption", "footnote", "center")):
                    continue
                text = _iliad_prose_from_p(p)
                if len(text) < 40:
                    continue
                scriblerus_data["preface"].append(nodes.ChapterProseNode(
                    id=prose_id, chapter_number=0, subtitle="Pope's Preface",
                    text=text, annotation="",
                ))
                prose_id += 1
            continue

        if not book_match:
            continue

        book_number = roman_to_arabic(book_match.group(1).upper())
        if book_number < 1:
            continue
        poem_key = f"book_{book_number:02d}"
        arg_key = f"argument_{book_number:02d}"
        scriblerus_data.setdefault(poem_key, [])
        scriblerus_data.setdefault(arg_key, [])

        line_num = 0
        for p in chapter.find_all("p"):
            cls = set(p.get("class") or [])
            if cls & {"caption", "footnote", "center", "poem"}:
                continue
            if "letter" in cls:
                text = _iliad_prose_from_p(p)
                if text:
                    scriblerus_data[arg_key].append(nodes.ChapterProseNode(
                        id=prose_id, chapter_number=book_number,
                        subtitle=f"Book {book_number} Argument",
                        text=text, annotation="",
                    ))
                    prose_id += 1
                continue
            if cls:
                continue
            if not p.find("br"):
                continue
            for line in _iliad_lines_from_p(p):
                line_num += 1
                scriblerus_data[poem_key].append(nodes.PoemNode(
                    book_number=book_number, line_number=line_num, line=line,
                ))

    print(f"Elapsed time in Pope Iliad: {time.time() - start:.4f}s")
    for key in sorted(scriblerus_data):
        print(f"  {key}: {len(scriblerus_data[key])}")
    return scriblerus_data


def _elwin_verse_lines(poem_el) -> list[str]:
    lines: list[str] = []
    spans = poem_el.select("span.i0, span.i1, span.i2, span.i3, span.i4")
    if spans:
        for span in spans:
            text = re.sub(r"\[\d+\]", "", span.get_text(" ", strip=True))
            text = re.sub(r"\s+", " ", text).strip()
            text = re.sub(r"\s+\d+$", "", text)
            if text and not re.fullmatch(r"\[?Pg\s*\d+\]?", text, re.I):
                lines.append(text)
        return lines
    return _br_lines(poem_el)


def _elwin_poems_until(start_heading, stop_re: re.Pattern) -> list[str]:
    lines: list[str] = []
    for el in start_heading.find_all_next(["div", "h2"]):
        if el.name == "h2":
            if stop_re.search(_heading_text(el)):
                break
            continue
        if "poem" in (el.get("class") or []):
            lines.extend(_elwin_verse_lines(el))
    return lines


async def scraper_elwin_later_poems(divs, sent_tokenize):
    """Pope verse only from Elwin HTML: Unfortunate Lady, Eloisa, Universal Prayer.
    Skips Elwin headnotes. Essay on Man stays on the 1751 Wikisource scrape.
    """
    start = time.time()
    print("in elwin later poems -> scrape")
    soup = _cached_soup("elwin_popeworks.html")
    data = {
        "unfortunate_lady_poem": [],
        "eloisa_poem": [],
        "universal_prayer_poem": [],
    }

    lady_h = next(
        (h for h in soup.find_all("h2") if re.search(r"UNFORTUNATE LADY", _heading_text(h), re.I)),
        None,
    )
    eloisa_anchor = soup.find(id="ELOISA_TO_ABELARD")
    eloisa_h = eloisa_anchor.find_parent("h2") if eloisa_anchor else None
    if eloisa_h is None:
        eloisa_h = next(
            (h for h in soup.find_all("h2") if re.search(r"ELOISA TO ABELARD", _heading_text(h), re.I)),
            None,
        )
    prayer_h = next(
        (h for h in soup.find_all("h2") if re.fullmatch(r"THE UNIVERSAL PRAYER\.?", _heading_text(h), re.I)),
        None,
    )

    def _from_first(lines: list[str], start_re: re.Pattern) -> list[str]:
        for i, line in enumerate(lines):
            if start_re.search(line):
                return lines[i:]
        return lines

    if lady_h:
        raw = _elwin_poems_until(lady_h, re.compile(r"ELOISA TO ABELARD", re.I))
        for i, line in enumerate(_from_first(raw, re.compile(r"What beck", re.I)), 1):
            data["unfortunate_lady_poem"].append(nodes.PoemNode(1, i, line))
    if eloisa_h:
        raw = _elwin_poems_until(eloisa_h, re.compile(r"ESSAY ON MAN|UNIVERSAL PRAYER", re.I))
        for i, line in enumerate(_from_first(raw, re.compile(r"In these deep solitudes", re.I)), 1):
            data["eloisa_poem"].append(nodes.PoemNode(1, i, line))
    if prayer_h:
        raw = _elwin_poems_until(prayer_h, re.compile(r"APPENDIX|WARBURTON|COMMENTARY", re.I))
        for i, line in enumerate(_from_first(raw, re.compile(r"Father of all", re.I)), 1):
            data["universal_prayer_poem"].append(nodes.PoemNode(1, i, line))

    print(f"Elapsed time in Elwin later poems: {time.time() - start:.4f}s")
    for key, items in data.items():
        print(f"  {key}: {len(items)}")
    return data


def _heading_has_id(tag, ids: set[str]) -> bool:
    if tag.get("id") in ids:
        return True
    return bool(tag.find(id=lambda value: value in ids))


def _warburton_paras_until(start, stop_ids: set[str]) -> list[str]:
    texts: list[str] = []
    for el in start.find_all_next(["p", "h2", "h3", "table"]):
        if el.name in {"h2", "h3"}:
            title = _heading_text(el)
            if _heading_has_id(el, stop_ids) or re.search(
                r"FOOTNOTES|END OF VOL", title, re.I
            ):
                break
            continue
        if el.find_parent("div", class_="footnotes"):
            break
        text = re.sub(r"\[\d+\]", "", el.get_text(" ", strip=True))
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) < 20:
            continue
        if re.match(r"END OF VOL", text, re.I):
            break
        if re.search(r"BRADBURY,\s*EVANS", text, re.I):
            break
        if re.fullmatch(r"THE COMMENTARY AND NOTES OF|WILLIAM WARBURTON, D\.D\.|ON THE|ESSAY ON MAN\.?", text, re.I):
            continue
        texts.append(text)
    return texts


def _warburton_from_elwin() -> dict[str, list]:
    """Warburton's commentary as printed in the Elwin volume.

    Pope appointed Warburton his literary executor; these notes are
    authorized. Elwin's headnotes before each Warburton block are omitted.
    """
    soup = _cached_soup("elwin_popeworks.html")
    data: dict[str, list] = {
        "warburton_essay_on_eoc": [],
        "warburton_essay_on_man_appendix": [],
        "warburton_essay_on_man_notes": [],
        "warburton_universal_prayer_notes": [],
    }

    starts = {
        "warburton_essay_on_eoc": (soup.find(id="THE_COMMENTARY_AND_NOTES_OF"), {"RAPE_OF_THE_LOCK"}),
        "warburton_essay_on_man_appendix": (soup.find(id="APPENDIX"), {"NOTES_MAN", "NOTES_OF_W_WARBURTON_ON_THE"}),
        "warburton_essay_on_man_notes": (soup.find(id="NOTES_MAN"), {"NOTES_OF_W_WARBURTON_ON_THE", "FOOTNOTES"}),
        "warburton_universal_prayer_notes": (soup.find(id="NOTES_OF_W_WARBURTON_ON_THE"), {"FOOTNOTES"}),
    }
    for key, (start, stops) in starts.items():
        heading = start.find_parent("h2") if start is not None and start.name != "h2" else start
        if heading is None:
            print(f"  [warburton] missing start for {key}")
            continue
        for i, text in enumerate(_warburton_paras_until(heading, stops), 1):
            verse_numbers = re.findall(r"(?i)\bVer\.\s*(\d+)\b", text)
            verse_number = verse_numbers[0] if verse_numbers else None
            data[key].append(nodes.GeneralNode(
                title=key,
                identifier=(
                    int(verse_number)
                    if verse_number is not None
                    else f"{key}_{i}"
                ),
                text=text,
            ))
    return data


async def scraper_warburton_eoc(divs, sent_tokenize):
    start = time.time()
    print("in warburton eoc -> scrape")
    data = {"warburton_essay_on_eoc": _warburton_from_elwin()["warburton_essay_on_eoc"]}
    print(f"Elapsed time in Warburton EoC: {time.time() - start:.4f}s")
    print(f"  warburton_essay_on_eoc: {len(data['warburton_essay_on_eoc'])}")
    return data


async def scraper_warburton_eom(divs, sent_tokenize):
    start = time.time()
    print("in warburton eom -> scrape")
    all_notes = _warburton_from_elwin()
    data = {
        "warburton_essay_on_man_appendix": all_notes["warburton_essay_on_man_appendix"],
        "warburton_essay_on_man_notes": all_notes["warburton_essay_on_man_notes"],
        "warburton_universal_prayer_notes": all_notes["warburton_universal_prayer_notes"],
    }
    print(f"Elapsed time in Warburton EoM: {time.time() - start:.4f}s")
    for key, items in data.items():
        print(f"  {key}: {len(items)}")
    return data


# ---------------------------------------------------------------------------
# Wikisource additions: Hermit, Trivia, Shepherd's Week, Mechanical Operation,
# Battle of the Books (body only)
# ---------------------------------------------------------------------------

_WS_BASE = "https://en.wikisource.org"


def _ws_soup(url: str):
    html = _fetch_wikisource_html(url)
    soup = BeautifulSoup(html, "html.parser")
    out = soup.select_one("div.mw-parser-output")
    if not out:
        return None
    for bad in out.select(
        ".ws-noexport, .noprint, .mw-editsection, .sister-projects, "
        "table.wikitable, .wst-header, .ws-header"
    ):
        bad.decompose()
    return out


def _squash_drop_initials(root) -> None:
    """Fold Wikisource drop-caps into following text in-place."""
    if root is None:
        return
    for img in root.select(
        ".dropinitial-initial img, .dropinitial img, "
        "span.wst-largeinitial img, .ws-poem-hi .dropinitial img"
    ):
        letter = (img.get("alt") or "").strip()
        if letter:
            img.replace_with(letter)
    for span in root.select("span.wst-largeinitial, span.dropinitial-initial"):
        letter = span.get_text(strip=True)
        span.replace_with(letter)


def _joined_initial_is_word(letter: str, rest: str) -> bool:
    """True when letter + first word of rest is a form the period corpus knows."""
    first = re.match(r"[A-Za-z']+", rest)
    if not first:
        return True
    try:
        from training.period_vocab import ecco_freq
    except Exception:
        return True
    return ecco_freq((letter + first.group(0)).lower()) >= 5


def _clean_verse_line(text: str) -> str:
    text = text.replace("\u00ad", "")  # soft hyphen
    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text)  # line-break hyphenation
    text = re.sub(r"\[\s*\d+[a-z]?\s*\]", "", text)
    text = re.sub(r"\s+\d{1,3}$", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    # Drop-cap leftovers after wst-largeinitial / image alt:
    #   "W hoever" → "Whoever"
    #   "T HY younglings" → "THY younglings"
    #   "I T is" → "It is"
    #   "L O," → "LO,"
    m = re.match(r"^([A-Za-z])\s+(.+)$", text)
    if m and m.group(1) in "OAIoai" and not _joined_initial_is_word(m.group(1), m.group(2)):
        # "O may", "O Trivia": the letter is a word of its own.
        m = None
    if m:
        letter, rest = m.group(1), m.group(2)
        if rest[:1].isalpha():
            if rest[0].islower():
                text = letter + rest
            elif len(rest) >= 2 and rest[0].isupper() and (
                rest[1].isupper() or rest[1] in ",;:!.—"
            ):
                text = letter + rest
            else:
                text = letter + rest[0].lower() + rest[1:]
    return text


def _merge_drop_initials(lines: list[str]) -> list[str]:
    """Rejoin split drop-caps: 'T'+'hrough' → 'Through'; 'Far'+'in a…' → 'Far in…'."""
    out: list[str] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if nxt and len(ln) <= 4 and nxt[:1].islower() and not ln.endswith((".", ";", ":", "!", "?")):
            if len(ln) == 1:
                out.append(ln + nxt)
            else:
                out.append(f"{ln} {nxt}")
            i += 2
            continue
        out.append(ln)
        i += 1
    return out


def _line_from_ws_poem_el(el) -> str:
    clone = BeautifulSoup(str(el), "html.parser")
    node = clone
    for bad in node.select("sup.reference, span.wst-pline, span.ws-poem-break, style, link"):
        bad.decompose()
    _squash_drop_initials(node)
    return _clean_verse_line(node.get_text(" ", strip=True))


def _wikisource_verse_lines(url: str) -> list[str]:
    out = _ws_soup(url)
    if not out:
        return []
    lines: list[str] = []

    # Modern Wikisource poem markup (Shepherd's Week, etc.)
    ws_lines = out.select("span.ws-poem-line, div.ws-poem-line")
    if ws_lines:
        for el in ws_lines:
            ln = _line_from_ws_poem_el(el)
            if ln:
                lines.append(ln)
    else:
        # Classic div.poem / br lines (Parnell Hermit, Trivia)
        poems = out.select("div.poem")
        containers = poems if poems else [out]
        for box in containers:
            _squash_drop_initials(box)
            for bad in box.select("sup.reference, span.wst-pline, style, link"):
                bad.decompose()
            for br in box.find_all("br"):
                br.replace_with("\n")
            # Empty separator so inline spans (largeinitial + smallcaps) join
            text = box.get_text("")
            for ln in text.splitlines():
                ln = _clean_verse_line(ln)
                if ln:
                    lines.append(ln)
        lines = _merge_drop_initials(lines)

    # Drop page chrome / running titles
    skip_exact = {
        "THE HERMIT.", "THE HERMIT", "TRIVIA.", "TRIVIA",
        "BOOK I", "BOOK II", "BOOK III",
        "PROLOGUE", "PROLOGUE.",
        "MONDAY", "MONDAY;", "TUESDAY", "TUESDAY;",
        "WEDNESDAY", "WEDNESDAY;", "THURSDAY", "THURSDAY;",
        "FRIDAY", "FRIDAY;", "SATURDAY", "SATURDAY;",
    }
    cleaned: list[str] = []
    for ln in lines:
        if ln in skip_exact:
            continue
        if ln.isupper() and len(ln) < 48 and not re.search(r"[;,:]", ln):
            # keep speaker labels (LOBBIN CLOUT / CUDDY.)
            if len(ln.split()) <= 3:
                cleaned.append(ln)
            continue
        if re.fullmatch(r"\d+", ln) or re.fullmatch(r"Line\s+\d+\.?", ln, re.I):
            continue
        if re.match(r"^(OR, THE|DIRGE\.?)$", ln, re.I):
            continue
        cleaned.append(ln)

    out_lines: list[str] = []
    for ln in cleaned:
        if out_lines and out_lines[-1] == ln:
            continue
        if len(ln) < 2:
            continue
        out_lines.append(ln)
    return out_lines


def _wikisource_prose_paragraphs(url: str, *, min_len: int = 40) -> list[str]:
    out = _ws_soup(url)
    if not out:
        return []
    _squash_drop_initials(out)
    for bad in out.select("sup.reference, style, link"):
        bad.decompose()
    paras: list[str] = []
    for p in out.find_all("p"):
        text = _clean_verse_line(p.get_text(" ", strip=True))
        if len(text) < min_len:
            continue
        if re.search(r"Retrieved from|Hidden categories|Jump to content", text, re.I):
            continue
        paras.append(text)
    if len(paras) < 3:
        for br in out.find_all("br"):
            br.replace_with("\n")
        blob = out.get_text("\n")
        for chunk in re.split(r"\n\s*\n+", blob):
            text = _clean_verse_line(chunk)
            if len(text) >= min_len:
                paras.append(text)
    return paras


def _poem_nodes_from_lines(lines: list[str], *, book: int = 1) -> list:
    nodes_out = []
    n = 0
    for ln in lines:
        if len(ln) < 8 and not re.search(r"[a-zA-Z]{3,}", ln):
            continue
        n += 1
        nodes_out.append(nodes.PoemNode(book_number=book, line_number=n, line=ln))
    return nodes_out


async def scraper_parnell_hermit(divs, sent_tokenize):
    url = f"{_WS_BASE}/wiki/The_Poetical_Works_of_Thomas_Parnell/Poem_23"
    print("in parnell hermit -> scrape")
    lines = _wikisource_verse_lines(url)
    body = [ln for ln in lines if not ln.upper().startswith("THE HERMIT")]
    data = {"hermit": _poem_nodes_from_lines(body, book=1)}
    print(f"  hermit: {len(data['hermit'])} lines")
    return data


async def scraper_gay_trivia(divs, sent_tokenize):
    print("in gay trivia -> scrape")
    parts = {
        "trivia_1": f"{_WS_BASE}/wiki/Trivia_(Gay)/Part_1",
        "trivia_2": f"{_WS_BASE}/wiki/Trivia_(Gay)/Part_2",
        "trivia_3": f"{_WS_BASE}/wiki/Trivia_(Gay)/Part_3",
    }
    data = {}
    for i, (key, url) in enumerate(parts.items(), start=1):
        lines = _wikisource_verse_lines(url)
        lines = [
            ln for ln in lines
            if not re.match(r"^(TRIVIA\.?|BOOK\s+[IVX]+|OF THE IMPLEMENTS)", ln, re.I)
            and not re.match(r"^AND SIGNS OF THE WEATHER", ln, re.I)
            and not re.match(r"^!?\s*goddess, leave these low", ln, re.I)
        ]
        data[key] = _poem_nodes_from_lines(lines, book=i)
        print(f"  {key}: {len(data[key])} lines")
    return data


async def scraper_gay_shepherds_week(divs, sent_tokenize):
    print("in gay shepherd's week -> scrape")
    parts = [
        ("shepherds_prologue", f"{_WS_BASE}/wiki/The_Shepherd%27s_Week/Prologue", 0),
        ("shepherds_monday", f"{_WS_BASE}/wiki/The_Shepherd%27s_Week/First_Pastoral", 1),
        ("shepherds_tuesday", f"{_WS_BASE}/wiki/The_Shepherd%27s_Week/Second_Pastoral", 2),
        ("shepherds_wednesday", f"{_WS_BASE}/wiki/The_Shepherd%27s_Week/Third_Pastoral", 3),
        ("shepherds_thursday", f"{_WS_BASE}/wiki/The_Shepherd%27s_Week/Fourth_Pastoral", 4),
        ("shepherds_friday", f"{_WS_BASE}/wiki/The_Shepherd%27s_Week/Fifth_Pastoral", 5),
        ("shepherds_saturday", f"{_WS_BASE}/wiki/The_Shepherd%27s_Week/Sixth_Pastoral", 6),
    ]
    data = {}
    for key, url, book in parts:
        lines = _wikisource_verse_lines(url)
        data[key] = _poem_nodes_from_lines(lines, book=max(book, 1))
        print(f"  {key}: {len(data[key])} lines")
    return data


async def scraper_mechanical_operation(divs, sent_tokenize):
    url = (
        f"{_WS_BASE}/wiki/The_Works_of_the_Rev._Jonathan_Swift/Volume_2/"
        "A_Discourse_concerning_the_Mechanical_Operation_of_the_Spirit"
    )
    print("in mechanical operation -> scrape")
    paras = _wikisource_prose_paragraphs(url, min_len=50)
    body = []
    started = False
    for p in paras:
        if not started:
            # Skip bookseller letter / dedicatory address until the treatise proper
            if re.search(
                r"BOOKSELLER|came into my hands perfect|For\s+T\.\s*H\.|"
                r"Academy of the Beaux|SECTION\s+I|It is a great abuse",
                p,
                re.I,
            ):
                if re.search(r"It is a great abuse|SECTION\s+I\b.*Mechanical|THE MECHANICAL", p, re.I):
                    started = True
                    body.append(p)
                continue
            # If we never see the marker, start once past short headers
            if len(p) > 120 and not re.match(r"^(A DISCOURSE|SECTION)", p, re.I):
                started = True
                body.append(p)
            continue
        if re.match(r"^(SECTION|A DISCOURSE)\b", p, re.I) and len(p) < 90:
            continue
        body.append(p)
    data = {
        "mech_op_discourse": [
            nodes.ChapterProseNode(
                id=i,
                chapter_number=1,
                subtitle="Mechanical Operation of the Spirit",
                text=p,
            )
            for i, p in enumerate(body)
        ]
    }
    print(f"  discourse: {len(data['mech_op_discourse'])} paragraphs")
    return data


async def scraper_battle_of_the_books(divs, sent_tokenize):
    """Body only — skips Bookseller to the Reader and Author's Preface."""
    url = (
        f"{_WS_BASE}/wiki/The_Works_of_the_Rev._Jonathan_Swift/Volume_2/"
        "The_Battle_of_the_Books/A_full_and_true_Account_of_the_Battle,_%26c."
    )
    print("in battle of the books -> scrape (body only)")
    paras = _wikisource_prose_paragraphs(url, min_len=45)
    body = []
    for p in paras:
        if re.match(r"^A FULL AND TRUE ACCOUNT", p, re.I):
            continue
        body.append(p)
    data = {
        "battle_account": [
            nodes.ChapterProseNode(
                id=i,
                chapter_number=1,
                subtitle="Battle of the Books",
                text=p,
            )
            for i, p in enumerate(body)
        ]
    }
    print(f"  battle: {len(data['battle_account'])} paragraphs")
    return data


# ---------------------------------------------------------------------------
# Dispatch table -- convenience for calling any scraper by name
# ---------------------------------------------------------------------------

SCRAPERS = {
    'volume_one': scraper_volume_one,
    'dunciad': scraper_dunciad,
    'peri_bathous': scraper_peri_bathous,
    'pope_letters': scraper_pope_letters,
    'moral_essays': scraper_moral_essays,
    'miscellanies': scraper_miscellanies,
    'memoirs_scriblerus': scraper_memoirs_scriblerus,
    'elwin_popeworks': scraper_elwin_popeworks,
    'elwin_later_poems': scraper_elwin_later_poems,
    'warburton_eoc': scraper_warburton_eoc,
    'warburton_eom': scraper_warburton_eom,
    'three_hours': scraper_three_hours,
    'tale_of_a_tub': scraper_tale_of_a_tub,
    'beggars_opera': scraper_beggars_opera,
    'gulliver': scraper_gulliver,
    'dunciad_book4': scraper_dunciad_book4,
    'dunciad_1743_paratext': scraper_dunciad_1743_paratext,
    'essay_on_man_1751': scraper_essay_on_man_1751,
    'pope_iliad': scraper_pope_iliad,
    'parnell_hermit': scraper_parnell_hermit,
    'gay_trivia': scraper_gay_trivia,
    'gay_shepherds_week': scraper_gay_shepherds_week,
    'mechanical_operation': scraper_mechanical_operation,
    'battle_of_the_books': scraper_battle_of_the_books,
}
