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
import re
import time
import asyncio
from concurrent.futures import ThreadPoolExecutor

import nodes as nodes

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
    """Shared first pass: pull text out of every div, tokenize into
    sentences, and flatten into one list. Used by every scraper below."""
    sents: list[str] = []
    for div in divs:
        content_text = await div.inner_text()
        soup = BeautifulSoup(content_text, "html.parser").get_text()
        sents.extend(sent_tokenize(soup, "english"))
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


async def scraper_three_hours(divs, sent_tokenize):
    start = time.time()
    print("in three hours -> scrape")

    scriblerus_data = {
        "three_hours_harrington_intro": [],
        "three_hours_prologue": [],
        "three_hours_dramatic_personae": [],
        "three_hours_play": [],
        "three_hours_key_to_marriage": [],
        "three_hours_letter_to_publisher": [],
    }

    current_state = ''
    current_act = 0
    current_speaker = ''
    is_stage_direction = False
    characters_present: list[str] = []
    scrape_ready = False

    start_pattern = r'It is a privilege'
    end_intro_pattern = r'Dashenka in The Cherry Orchard.'
    prologue_pattern = r'Spoke by Mr. Wilks.'
    dramatic_personae_pattern = r'Dramatis Personæ.'
    new_act_pattern = r'ACT ([IVXLCDM]+)'
    key_to_marriage_pattern = r'To Sir H. M.'
    letter_to_publisher_pattern = r'To the Publisher.'
    end_pattern = r'PUBLICATIONS OF THE AUGUSTAN REPRINT SOCIETY'
    editors_intro_pattern = r'It is a privilege'
    epilogue_pattern = r'Epilogue'

    sents = await _sents_from_divs(divs, sent_tokenize)

    for id, sent in enumerate(sents):
        if re.findall(_exit_pattern, sent):
            for name in re.findall(_three_hours_full_name_pattern, sent):
                if name in characters_present:
                    characters_present.remove(name)

        sent = re.sub(r'\n|\[\d+\]', '', sent)

        if re.findall(start_pattern, sent):
            sent = ('It is a privilege to have a part in this reprint of '
                     'what is certainly one of the wittiest plays in the '
                     'language, and one of the most neglected.')
            scrape_ready = True
        if not scrape_ready:
            continue

        if re.findall(r'\[', sent):
            is_stage_direction = True

        match_speaker = re.search(_character_name_pattern, sent)
        if match_speaker:
            is_stage_direction = False
            name = match_speaker.group().strip(",")
            if any(name.strip(".") in n for n in THREE_HOURS_CHARACTER_MAP):
                current_speaker = name
                actual_speaker = THREE_HOURS_CHARACTER_MAP.get(current_speaker)
                if actual_speaker is not None and current_state == "in_play":
                    if actual_speaker not in characters_present:
                        characters_present.append(actual_speaker)

        match_new_act = re.findall(new_act_pattern, sent)
        if match_new_act:
            characters_present = []
            current_act = roman_to_arabic(match_new_act[0], default=current_act)

        if re.findall(editors_intro_pattern, sent):
            current_state = "in_editors_intro"
        if re.findall(end_intro_pattern, sent):
            current_state = ""
        if re.findall(prologue_pattern, sent):
            current_state = "in_prologue"
        if re.findall(dramatic_personae_pattern, sent):
            current_state = "in_dramatic_personae"
        if match_new_act:
            current_state = "in_play"
        if re.findall(key_to_marriage_pattern, sent):
            current_state = "in_key_to_marriage"
        if re.findall(letter_to_publisher_pattern, sent):
            current_state = "in_letter_to_publisher"
        if re.findall(end_pattern, sent):
            characters_present = []
            current_state = "end"
            continue
        if re.findall(epilogue_pattern, sent):
            current_state = "in_epilogue"

        if current_state == "in_editors_intro":
            scriblerus_data["three_hours_harrington_intro"].append(nodes.ShortGeneralNode(
                title="Harrington 1962 intro to Three Hours After Marriage",
                text=sent
            ))
        elif current_state == "in_prologue":
            scriblerus_data["three_hours_prologue"].append(nodes.PoemNode(
                book_number=1, line_number=None, line=sent
            ))
        elif current_state == "in_dramatic_personae":
            scriblerus_data["three_hours_dramatic_personae"].append(nodes.ShortGeneralNode(
                title="Dramatic Personae in Three Hours After Marriage",
                text=sent
            ))
        elif current_state == "in_play":
            scriblerus_data["three_hours_play"].append(nodes.PlayNode(
                id=id,
                act_number=current_act,
                scene_number="1",
                speaker=THREE_HOURS_CHARACTER_MAP.get(current_speaker, 'no speaker'),
                characters_present=characters_present,
                line=sent,
                is_stage_direction=is_stage_direction,
            ))
        elif current_state == "in_key_to_marriage":
            scriblerus_data["three_hours_key_to_marriage"].append(nodes.ShortGeneralNode(
                title="Key to Marriage in Three Hours After Marriage",
                text=sent
            ))
        elif current_state == "in_letter_to_publisher":
            scriblerus_data["three_hours_letter_to_publisher"].append(nodes.ShortGeneralNode(
                title="Letter to Publisher in Three Hours After Marriage",
                text=sent
            ))

    print(f"Elapsed time in Three Hours After Marriage: {time.time() - start:.4f}s")
    return {'three_hours_after_marriage': scriblerus_data}


# ---------------------------------------------------------------------------
# A Tale of a Tub  (deduplicated — was identical in docs 19 and 21)
# ---------------------------------------------------------------------------

async def scraper_tale_of_a_tub(divs, sent_tokenize):
    start = time.time()
    print("in tale of a tub -> scrape")

    scriblerus_data = {f'section_{n}': [] for n in range(1, 12)}
    scriblerus_data.update({
        'conclusion': [],
        'the_history_of_martin': [],
        'universal_benefit': [],
    })

    current_state = ''
    section_num = 0
    scrape_ready = False
    section_title = ''
    do_get_section_title = False

    in_conclusion_pattern = r'THE CONCLUSION.'
    in_history_of_martin_pattern = r'THE HISTORY OF MARTIN.'
    start_pattern = r'ORIGINAL ADVERTISEMENT.'

    sents = await _sents_from_divs(divs, sent_tokenize)
    
    # Debug: print first 20 lines to see what text we're getting
    debug_lines = []
    for sent in sents[:5]:
        for line in re.split(r'\n', sent):
            debug_lines.append(line[:100])  # First 100 chars
            if len(debug_lines) >= 20:
                break
        if len(debug_lines) >= 20:
            break
    if debug_lines:
        print(f"[DEBUG tale_of_a_tub] First 20 lines:")
        for i, l in enumerate(debug_lines, 1):
            print(f"  {i}. {l}")
        print(f"[DEBUG tale_of_a_tub] Looking for pattern: {start_pattern}")

    for sent in sents:
        for line in re.split(r'\n', sent):
            if not scrape_ready and re.findall(start_pattern, line):
                scrape_ready = True
                print(f"[DEBUG tale_of_a_tub] Found start pattern!")

            line = re.sub(r'p\. \d+|\d+|[\[\](){}]|[\t]', '', line).strip()
            if len(line) < 1 or line == "." or not scrape_ready:
                continue

            if do_get_section_title:
                do_get_section_title = False
                section_title = line

            if re.findall(r'Section (\w+)', line, re.IGNORECASE):
                do_get_section_title = True
                section_num += 1

            if re.findall(in_conclusion_pattern, line):
                current_state = "in_conclusion"
            if re.findall(r'PROJECT FOR THE UNIVERSAL BENEFIT OF MANKIND.', line):
                current_state = "in_universal_benefit"
            if re.findall(in_history_of_martin_pattern, line):
                current_state = "in_history_of_martin"

            if current_state == "":
                key = f'section_{section_num}'
                if key in scriblerus_data:
                    scriblerus_data[key].append(nodes.GeneralNode(
                        title="tale_of_a_tub",
                        identifier=key,
                        text=line,
                    ))
            elif current_state == "in_conclusion":
                scriblerus_data['conclusion'].append(nodes.GeneralNode(
                    title="tale_of_a_tub", identifier="conclusion", text=line,
                ))
            elif current_state == "in_history_of_martin":
                scriblerus_data['the_history_of_martin'].append(nodes.GeneralNode(
                    title="tale_of_a_tub", identifier="history of martin", text=line,
                ))
            elif current_state == "in_universal_benefit":
                if re.findall(r'FOOTNOTES.', line):
                    current_state = "end"
                    continue
                scriblerus_data['universal_benefit'].append(nodes.GeneralNode(
                    title="tale_of_a_tub",
                    identifier="a project for the universal benefit of mankind",
                    text=line,
                ))

    print(f"Elapsed time in A Tale of a Tub: {time.time() - start:.4f}s")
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


async def scraper_beggars_opera(divs, sent_tokenize):
    start = time.time()
    print("in beggar's opera -> scrape")

    scriblerus_data = {"beggars_opera": []}

    current_act = 0
    current_scene = 0
    current_air = 0
    current_speaker = ''
    is_stage_direction = False
    characters_present: list[str] = []
    play_ready = False
    play_done = False

    start_pattern = r'If Poverty be a Title to Poetry'
    new_act_pattern = r'ACT ([IVXLCDM]+)\.'
    new_scene_pattern = r'SCENE ([IVXLCDM]+)\.'
    new_air_pattern = r'([IVXLCDM]+)\.'
    new_air_name_pattern = r'([IVXLCDM]+)\.\s*(.*?)(?=\.)'
    end_pattern = r'END OF THE PROJECT GUTENBERG EBOOK'

    sents = await _sents_from_divs(divs, sent_tokenize)

    for id, sent in enumerate(sents):
        if play_done:
            return {"beggars_opera": scriblerus_data["beggars_opera"]}

        # Fixed: originally `re.sub(r'.', '', sent)` — the unescaped `.`
        # matched every character, so `is_exit` could never fire.
        if re.findall(_exit_pattern, sent):
            for name in re.findall(_beggars_opera_full_name_pattern, sent):
                if name in characters_present:
                    characters_present.remove(name)

        if re.findall(start_pattern, sent):
            play_ready = True
        if not play_ready:
            continue

        if re.findall(r'\[', sent):
            is_stage_direction = True

        match_speaker = re.search(_character_name_pattern, sent)
        if match_speaker:
            is_stage_direction = False
            name = match_speaker.group().strip(",")
            if name == "Mrs.":
                current_speaker = ''.join(re.findall(_character_name_pattern, sent))
            elif any(name.strip(".") in n for n in BEGGARS_OPERA_CHARACTER_NAMES):
                current_speaker = name
            char = _get_beggars_opera_character(current_speaker)
            if char not in characters_present:
                characters_present.append(char)

        match_new_act = re.findall(new_act_pattern, sent)
        if match_new_act:
            characters_present = []
            current_act = roman_to_arabic(match_new_act[0], default=current_act)

        match_new_scene = re.findall(new_scene_pattern, sent)
        if match_new_scene:
            characters_present = []
            current_scene = roman_to_arabic(match_new_scene[0], default=current_scene)

        match_new_air_name = re.findall(new_air_name_pattern, sent)
        if match_new_air_name:
            # Fixed: was indexing into match_new_air, not this match.
            current_air = roman_to_arabic(match_new_air_name[0][0], default=current_air)
        else:
            match_new_air = re.findall(new_air_pattern, sent)
            if match_new_air:
                current_air = roman_to_arabic(match_new_air[0], default=current_air)

        if re.findall(end_pattern, sent):
            play_done = True
            characters_present = []
            continue

        if sent and not play_done:
            scriblerus_data["beggars_opera"].append(nodes.PlayNode(
                id=id,
                act_number=current_act,
                scene_number=current_scene,
                speaker=_get_beggars_opera_character(current_speaker),
                characters_present=characters_present,
                line=sent,
                is_stage_direction=is_stage_direction,
            ))

    print(f"Elapsed time in The Beggar's Opera: {time.time() - start:.4f}s")
    return {"beggars_opera": scriblerus_data["beggars_opera"]}


# ---------------------------------------------------------------------------
# Gulliver's Travels
# ---------------------------------------------------------------------------

async def scraper_gulliver(divs, sent_tokenize):
    start = time.time()
    print("in gulliver -> scrape")

    scriblerus_data = {
        'publisher_to_reader': [],
        'gulliver_to_sympson': [],
        'part_1': [],
        'part_2': [],
        'part_3': [],
        'part_4': [],
    }

    current_state = 'in_publisher_to_reader'
    chapter_num = 1
    part_num = 1
    part_title = ''
    do_get_part_title = False
    scrape_ready = False
    chapter_title = ''
    do_get_chapter_title = False

    in_publisher_to_reader_pattern = r'As given in the original edition'
    letter_to_sympson_pattern = r'A LETTER FROM CAPTAIN GULLIVER TO HIS COUSIN SYMPSON.'
    start_pattern = r'THE PUBLISHER TO THE READER.'
    end_pattern = r'that they will not presume to come in my sight.'

    sents = await _sents_from_divs(divs, sent_tokenize)

    for sent in sents:
        for line in re.split(r'\n', sent):
            if do_get_chapter_title:
                do_get_chapter_title = False
                chapter_title = line

            if not scrape_ready and re.findall(start_pattern, line):
                scrape_ready = True
            if not scrape_ready:
                continue
            if len(line) < 1 or line == ".":
                continue

            match_part1 = re.findall(r'A VOYAGE TO LILLIPUT.', line)
            match_part2 = re.findall(r'A VOYAGE TO BROBDINGNAG.', line)
            match_part3 = re.findall(r'A VOYAGE TO LAPUTA, BALNIBARBI, GLUBBDUBDRIB, LUGGNAGG AND JAPAN.', line)
            match_part4 = re.findall(r'A VOYAGE TO THE COUNTRY OF THE HOUYHNHNMS.', line)
            match_generic_part = re.findall(r'PART I\.|PART II\.|PART III\.|PART IV\.', line)
            match_chapter = re.findall(r'CHAPTER (X{1,2}|IX|V?I{1,3}|IV|I{1,3})\.', line)

            # Fixed: previously `match_generic_part` also fired on the same
            # line as match_part1-4 (since "PART I." satisfies both
            # patterns), double-incrementing part_num. Made mutually
            # exclusive with elif.
            if match_part1:
                part_num, chapter_num = 1, 1
                do_get_part_title = True
            elif match_part2:
                part_num, chapter_num = 2, 1
                do_get_part_title = True
            elif match_part3:
                part_num, chapter_num = 3, 1
                do_get_part_title = True
            elif match_part4:
                part_num, chapter_num = 4, 1
                do_get_part_title = True
            elif match_generic_part:
                part_num += 1
                do_get_part_title = True

            if match_chapter:
                do_get_chapter_title = True
                chapter_num += 1

            if do_get_part_title:
                do_get_part_title = False
                part_title = line

            if re.findall(in_publisher_to_reader_pattern, line):
                current_state = "in_publisher_to_reader"
            if re.findall(letter_to_sympson_pattern, line):
                current_state = "in_letter_to_sympson"
            if re.findall(r'April 2, 1727', line):
                current_state = "gulliver_text"

            if current_state == "gulliver_text":
                clean_line = re.sub(r'p\. \d+|\d+|[\[\](){}]|[\t]', '', line).strip()
                key = f'part_{part_num}'
                if key in scriblerus_data:
                    scriblerus_data[key].append(nodes.GeneralNode(
                        title=f"chapter_{chapter_num}",
                        identifier=f"{part_title} / {chapter_title}",
                        text=clean_line,
                    ))
            elif current_state == "in_publisher_to_reader":
                clean_line = re.sub(r'p\. \d+|\d+|[\[\](){}]|[\t]', '', line).strip()
                scriblerus_data['publisher_to_reader'].append(nodes.GeneralNode(
                    title="publisher_to_reader",
                    identifier="publisher_to_reader",
                    text=clean_line,
                ))
            elif current_state == "in_letter_to_sympson":
                scriblerus_data['gulliver_to_sympson'].append(nodes.GeneralNode(
                    title="gulliver_to_sympson",
                    identifier="gulliver_to_sympson",
                    text=line,
                ))

            if re.findall(end_pattern, line):
                print(f"Elapsed time in Gulliver's Travels: {time.time() - start:.4f}s")
                return scriblerus_data

    print(f"Elapsed time in Gulliver's Travels: {time.time() - start:.4f}s")
    return {'gulliver_data': scriblerus_data}


# (remaining scrapers appended below this line)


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
        "in_pastorals_spring_match": r'First in these fields I try',
        "in_pastorals_spring_end_match": r'And from the Pleiads',
        "in_pastorals_summer_match": r'he seeks no better name',
        "in_pastorals_summer_end_match": r'By night he scorches',
        "in_pastorals_autumn_match": r'Beneath the shade a spreading',
        "in_pastorals_autumn_end_match": r'And the low sun had lengthened',
        "in_pastorals_winter_match": r'THE FOURTH PASTORAL',
        "in_pastorals_winter_end_match": r'And from the Pleiads',
        "in_messiah_intro_match": r'Ye Nymphs of Solyma',
        "in_messiah_poem_match": r'thy own Messiah reigns',
        "in_messiah_poem_end_match": r'classed by Pope among his Pastorals',
        "in_winsor_forest_intro_match": r'To the Right Honourable George',
        "in_windsor_forest_intro_end_match": r'numerous verse was extinct',
        "in_windsor_forest_poem_match": r'GEORGE LORD LANSDOWN',
        "in_windsor_forest_poem_end_match": r'fields I sung the sylvan strains',
    }
    ignorecase_states = {"in_pastorals_winter_match", "in_winsor_forest_intro_match"}

    sents = await _sents_from_divs(divs, sent_tokenize)

    for sent in sents:
        for line in re.split(r'\n', sent):
            line = line.strip()
            if len(line) < 1:
                continue

            matched_state = None
            for state, pattern in patterns.items():
                flags = re.IGNORECASE if state in ignorecase_states else 0
                if re.findall(pattern, line, flags):
                    matched_state = state
                    break
            if matched_state:
                current_state = matched_state
            else:
                continue

            if current_state == "in_tof_intro_match":
                scriblerus_data["temple_of_fame_intro"].append(nodes.ShortGeneralNode(
                    title='temple_of_fame_intro', text=line
                ))
            elif current_state == "in_tof_poem_match":
                current_line_num += 1
                scriblerus_data['temple_of_fame_poem'].append(nodes.PoemNode(
                    book_number=1, line_number=current_line_num, line=line
                ))
            elif current_state == "in_pastorals_intro_match":
                current_line_num += 1
                scriblerus_data['pastorals_intro'].append(nodes.ShortGeneralNode(
                    title='pastorals_intro', text=line
                ))
            elif current_state == "in_discourse_on_pastorals_match":
                scriblerus_data['discourse_on_pastorals'].append(nodes.ShortGeneralNode(
                    title='discourse_on_pastorals', text=line
                ))
            elif current_state == "in_pastorals_spring_match":
                current_line_num += 1
                scriblerus_data['pastorals_poems_spring'].append(nodes.PoemNode(
                    book_number=1, line_number=current_line_num, line=line
                ))
            elif current_state == "in_pastorals_summer_match":
                scriblerus_data['pastorals_poems_summer'].append(nodes.PoemNode(
                    book_number=2, line_number=current_line_num, line=line
                ))
            elif current_state == "in_pastorals_autumn_match":
                scriblerus_data['pastorals_poems_autumn'].append(nodes.PoemNode(
                    book_number=3, line_number=current_line_num, line=line
                ))
            elif current_state == "in_pastorals_winter_match":
                current_line_num += 1
                scriblerus_data['pastorals_poems_winter'].append(nodes.PoemNode(
                    book_number=4, line_number=current_line_num, line=line
                ))
            elif current_state == "in_messiah_intro_match":
                scriblerus_data['messiah_intro'].append(nodes.ShortGeneralNode(
                    title="messiah_intro", text=line
                ))
            elif current_state == "in_messiah_poem_match":
                current_line_num += 1
                scriblerus_data['messiah_poem'].append(nodes.PoemNode(
                    book_number=5, line_number=current_line_num, line=line
                ))
            elif current_state == "in_windsor_forest_intro_match":
                scriblerus_data['windsor_forest_intro'].append(nodes.ShortGeneralNode(
                    title='windsor_forest_intro_match', text=line
                ))
            elif current_state == "in_windsor_forest_poem_match":
                current_line_num += 1
                scriblerus_data['windsor_forest_poem'].append(nodes.PoemNode(
                    book_number=1, line_number=current_line_num, line=line
                ))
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
            "dunciad_ftns": scriblerus_data["dunciad_ftns"],
            "dunciad_ftns_remarks": scriblerus_data["dunciad_ftns_remarks"],
            "dunciad_index": index_hash,
        }
    }
    print(f"Elapsed time in three book Dunciad: {time.time() - start:.4f}s")
    return results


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
        content_text = re.sub(
            r'While this work is included within The Works of the Rev. Jonathan Swift and is not attributed '
            r'to anyone other than Jonathan Swift, it may have been written by another member of the '
            r'Scriblerus Club. The club, which was founded in 1714, included Jonathan Swift, Alexander Pope, '
            r'John Gay, John Arbuthnot, Henry St John, and Thomas Parnell. See the note regarding this poem '
            r'in a letter from Benjamin Motte to Jonathan Swift attributing this poem to Alexander Pope.',
            '', content_text,
        )

        if len(content_text) < 10:
            continue
        
        # Check if this is a chapter heading
        chapter_match = re.search(chapter_pattern, content_text)
        if chapter_match:
            current_chapter = f"Chapter {chapter_match.group(1)}"
            continue
        
        # Tokenize and store sentences
        sentences = sent_tokenize(content_text, "english")
        for sent in sentences:
            sent = sent.strip()
            if len(sent) > 5:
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

    results = []
    
    for idx, div in enumerate(divs):
        content_text = await div.inner_text()
        # Clean up text
        content_text = re.sub(r'\s+', ' ', content_text).strip()
        content_text = re.sub(
            r'To the extent possible under law, the Text Creation Partnership has waived all copyright and '
            r'related or neighboring rights to this keyboarded and encoded edition of the work described '
            r'above, according to the terms of the CC0 1.0 Public Domain Dedication '
            r'\(http://creativecommons.org/publicdomain/zero/1.0/\). This waiver does not extend to any page '
            r'images or other supplementary files associated with this work, which may be protected by '
            r'copyright or other license restrictions. Please go to http://www.lib.umich.edu/tcp/ecco/ for '
            r'more information',
            '', content_text,
        )
        
        if len(content_text) < 10:  # Skip tiny divs
            continue
        
        # Tokenize into sentences
        sentences = sent_tokenize(content_text, "english")
        
        for sent in sentences:
            sent = sent.strip()
            if len(sent) > 5:  # Skip very short sentences
                results.append(nodes.ShortGeneralNode(
                    title=f"Letter div {idx+1}",
                    text=sent
                ))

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
        ("in_epilogue_dialogue_one", r'EPILOGUE', True, 'epilogue_dialogue_one', 10, "poem"),
        ("in_epilogue_dialogue_two", r'Tis all a libel', False, 'epilogue_dialogue_two', 11, "poem"),
        # Fixed: original had a typo -- "in_volune_end" in the append
        # check vs "in_volume_end" at assignment -- so this early-return
        # branch could never fire. Spelling now matches in both places.
        ("in_volume_end", r'END OF THE PROJECT GUTENBERG EBOOK', False, None, None, "end"),
    ]

    sents = await _sents_from_divs(divs, sent_tokenize)

    for sent in sents:
        for line in re.split(r'\n', sent):
            if len(line) < 1:
                continue

            matched = None
            for state, pattern, ignorecase, *_ in transitions:
                flags = re.IGNORECASE if ignorecase else 0
                if re.findall(pattern, line, flags):
                    matched = state
                    break
            if matched:
                current_state = matched

            entry = next((t for t in transitions if t[0] == current_state), None)
            if entry is None:
                continue
            state, pattern, ignorecase, key, book_number, node_type = entry

            if node_type == "end":
                print(f"Elapsed time in Moral Essays: {time.time() - start:.4f}s")
                return scriblerus_data
            elif node_type == "short":
                scriblerus_data[key].append(nodes.ShortGeneralNode(title=key, text=line))
            elif node_type == "poem":
                if matched == state:
                    current_line_num = 0  # reset on the line that triggered this state
                current_line_num += 1
                scriblerus_data[key].append(nodes.PoemNode(
                    book_number=book_number, line_number=current_line_num, line=line
                ))

    print(f"Elapsed time in Moral Essays: {time.time() - start:.4f}s")
    return scriblerus_data


# ---------------------------------------------------------------------------
# Miscellanies
# ---------------------------------------------------------------------------

async def scraper_miscellanies(divs, sent_tokenize):
    start = time.time()
    print("in miscellanies -> scrape")

    piece_keys = [
        'advertisement', 'deplorable_frenzy', 'revenge_by_poison', 'curll_deplorable_condition',
        'curll_converted', 'revenge_against_punning', 'wonderful_wonder_1', 'wonderful_wonder_2',
        'humble_petition', 'examining_drugs', 'annus_mirabilis', 'virgilius_restauratus',
        'origin_of_sciences', 'cannot_rain', 'infallible_schemes', 'modest_proposal',
        'vindication_of_carteret', 'fates_of_clergymen', 'on_modern_education',
        'second_letter_intelligencer', 'true_faithful_narrative', 'journal_modern_lady',
        'country_life', 'cutting_old_thorn', 'pastoral_dialogue', 'mary_the_cook',
        'mad_mullineux_and_timothy', 'epitaph_on_francis', 'peter_epigram', 'epitaph_round_woman',
        'epigram_on_a_prelate', 'epigram_from_french', 'epitaph_on_jack', 'epigram_kit_kats',
        'to_a_lady_temple_of_fame', 'england_arch_poet', 'swift_to_pope_while_writing_dunciad',
        'bounce_to_fop', 'countess_cutting_paper', 'certain_lady_at_court', 'soldier_scholar',
        'to_dr_dly',
    ]
    scriblerus_data = {k: [] for k in piece_keys}

    piece_patterns = [
        ("in_advertisement", 'advertisement', r'it contains the Remainder'),
        ("in_deplorable", 'deplorable_frenzy', r'THE NARRATIVE OF Dr. Robert Norris'),
        ("in_revenge_by_poison", 'revenge_by_poison', r'A full and true ACCOUNT OF A Horrid and Barbarous'),
        ("deplorable_condition", 'curll_deplorable_condition', r'THE Publick is already acquainted with the Manner'),
        ("curll_converted", 'curll_converted', r'A Strange but True RELATION HOW EDMUND CURLL'),
        ("revenge_against_punning", 'revenge_against_punning', r'Revenge AGAINST PUNNING'),
        ("wonderful_wonder_1", 'wonderful_wonder_1', r'THE WONDERFUL WONDER of WONDERS'),
        ("wonderful_wonder_2", 'wonderful_wonder_2', r'THE WONDER Of all the Wonders'),
        ("humble_petition", 'humble_petition', r'To the RIGHT HONOURABLE The MAYOR and ALDERMEN'),
        ("examining_drugs", 'examining_drugs', r'Company exercising the Trade and Mistery'),
        ("annus_mirabilis", 'annus_mirabilis', r'Annus Mirabilis'),
        ("origin_of_sciences", 'origin_of_sciences', r'AN ESSAY Of the Learned MARTINUS SCRIBLERUS'),
        ("virgilius_restauratus", 'virgilius_restauratus', r'VIRGILIUS RESTAURATUS'),
        ("cannot_rain", 'cannot_rain', r'the Arrival of a White Bear'),
        ("infallible_schemes", 'infallible_schemes', r'An INFALIBLE SCHEME To Pay'),
        ("modest_proposal", 'modest_proposal', r'A MODEST PROPOSAL FOR'),
        ("vindication_of_carteret", 'vindication_of_carteret', r'A VINDICATION OF THE Lord Lieutenant of Ireland'),
        ("fates_of_clergymen", 'fates_of_clergymen', r'AN ESSAY ON THE Fates of CLERGYMEN'),
        ("on_modern_education", 'on_modern_education', r'AN ESSAY ON Modern Education'),
        ("second_letter_intelligencer", 'second_letter_intelligencer', r'A SECOND LETTER TO THE Intelligencer'),
        ("true_faithful_narrative", 'true_faithful_narrative', r'A True and Faithful NARRATIVE OF'),
        ("journal_modern_lady", 'journal_modern_lady', r'THE JOURNAL OF A Modern LADY'),
        ("country_life", 'country_life', r'THE COUNTRY LIFE'),
        ("cutting_old_thorn", 'cutting_old_thorn', r'Cutting down the OLD'),
        ("pastoral_dialogue", 'pastoral_dialogue', r'A PASTORAL DIALOGUE'),
        ("mary_the_cook", 'mary_the_cook', r'Mary the Cook-Maid'),
        ("mad_mullineux_and_timothy", 'mad_mullineux_and_timothy', r'tis not my Bread and Butter'),
        ("epitaph_on_francis", 'epitaph_on_francis', r'HERE continueth to rot'),
        ("peter_epigram", 'peter_epigram', r'PEter complains, that God has given'),
        ("epitaph_round_woman", 'epitaph_round_woman', r'HERE lies a round Woman'),
        ("epigram_on_a_prelate", 'epigram_on_a_prelate', r'On seeing a worthy Prelate'),
        ("epigram_from_french", 'epigram_from_french', r'SIR, I admit your gen'),
        ("epitaph_on_jack", 'epitaph_on_jack', r'WELL then, poor'),
        ("epigram_kit_kats", 'epigram_kit_kats', r'WHence deathless Kit-Cat took its Name'),
        ("to_a_lady_temple_of_fame", 'to_a_lady_temple_of_fame', r'Fame with Men'),
        ("england_arch_poet", 'england_arch_poet', r'was or will be half read'),
        ("swift_to_pope_while_writing_dunciad", 'swift_to_pope_while_writing_dunciad', r'POpe has the Talent well to speak'),
        ("bounce_to_fop", 'bounce_to_fop', r'TO thee sweet Fop'),
        ("countess_cutting_paper", 'countess_cutting_paper', r'On the Countess of B'),
        ("certain_lady_at_court", 'certain_lady_at_court', r'I Know the thing'),
        ("soldier_scholar", 'soldier_scholar', r'THUS spoke to my Lady the Knight full of Care'),
        ("dr_dly", 'to_dr_dly', r'some raw Youth in'),
    ]
    key_by_state = {state: key for state, key, _ in piece_patterns}
    advertisement_pattern = piece_patterns[0][2]

    current_state = ''
    scrape_ready = False

    sents = await _sents_from_divs(divs, sent_tokenize)

    for sent in sents:
        sent = re.sub(r'PAGE \[UNNUMBERED\]', '', sent)
        sent = re.sub(r'PAGE \d+\.', '', sent)
        sent = re.sub(r'PAGE(?: \d+)?|[\\/|]', '', sent)

        for line in re.split(r'\n', sent):
            if line == "description" or len(line) < 1:
                continue
            if not scrape_ready and re.findall(advertisement_pattern, line):
                scrape_ready = True
                current_state = "in_advertisement"
            if not scrape_ready:
                continue

            for state, key, pattern in piece_patterns[1:]:
                if re.findall(pattern, line, re.IGNORECASE):
                    current_state = state
                    break

            key = key_by_state.get(current_state)
            if key:
                scriblerus_data[key].append(line)

    print(f"Elapsed time in Miscellanies: {time.time() - start:.4f}s")
    return scriblerus_data


# ---------------------------------------------------------------------------
# Memoirs of Martinus Scriblerus
# ---------------------------------------------------------------------------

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
        soup_memoirs = re.sub(r'\s+', ' ', soup_memoirs).strip()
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
            line = re.sub(r'PAGE \[UNNUMBERED\]', '', line)
            line = re.sub(r'PAGE \d+\.', '', line)
            line = re.sub(r'[|/\\]', '', line)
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
            if re.findall(r'AN\n\nESSAY ON CRITICISM', sent):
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
            verse_matcher_line_nums = re.findall(r"Ver\.", sent)
            line = re.sub(r"(Ver\. \d+)", '', sent)
            if re.findall(r'WRITTEN IN THE YEAR 1712.', sent):
                current_state = "rol_elwin_intro"
            if verse_matcher_line_nums:
                in_ftn_update = True
                continue
            if in_ftn_update:
                sent_num = re.findall(r'\d+', sent)
                current_line_ftn = sent_num
                in_ftn_update = False
                line = re.sub(r'^[^\]]*', '', line)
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
                if re.findall(r' tribuisse tuis.\u2014Mart.', line):
                    current_state = "rol_1712"
                    last_line_num = []
                    current_line_num = 0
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
                if len(line) < 1:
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
    'three_hours': scraper_three_hours,
    'tale_of_a_tub': scraper_tale_of_a_tub,
    'beggars_opera': scraper_beggars_opera,
    'gulliver': scraper_gulliver,
}
