import re


class POS_Datum:
    def __init__(self, token, pos):
        self.token = token
        self.part_of_speech = pos


class PoemNode:
    def __init__(self, book_number, line_number, line):
        self.book_number = book_number
        self.line_number = line_number
        self.line = line

    def __eq__(self, other):
        if not isinstance(other, PoemNode):
            return NotImplemented
        return (self.book_number, self.line_number) == (other.book_number, other.line_number)

    def __hash__(self):
        return hash((self.book_number, self.line_number))

    def __repr__(self):
        return f"Book {self.book_number}, Line {self.line_number}: {self.line}"


class PoemAnnotationNode:
    def __init__(self, book_number, line_number, text, author=None):
        self.book_number = book_number
        self.line_number = line_number
        self.text = text
        self.author = author

    def __eq__(self, other):
        if not isinstance(other, PoemAnnotationNode):
            return NotImplemented
        return (self.book_number, self.line_number) == (other.book_number, other.line_number)

    def __hash__(self):
        return hash((self.book_number, self.line_number))

    def __repr__(self):
        return f"Book {self.book_number}, Line {self.line_number}: {self.text}"


class PlayNode:
    def __init__(self, id, act_number, scene_number, speaker, characters_present, line, is_stage_direction):
        self.id = id
        self.act_number = act_number
        self.scene_number = scene_number
        self.speaker = speaker
        self.characters_present = characters_present
        self.line = line
        self.is_stage_direction = is_stage_direction

    def __eq__(self, other):
        if not isinstance(other, PlayNode):
            return NotImplemented
        return self.id == other.id

    def __hash__(self):
        return hash(self.id)

    def __repr__(self):
        return (f"Act {self.act_number}, Scene {self.scene_number}, SPEAKER: {self.speaker}, "
                f"CHARACTERS PRESENT: {self.characters_present}, LINE: {self.line} / "
                f"is stage direction? {self.is_stage_direction}")


class GeneralNode:
    def __init__(self, title, identifier, text):
        self.title = title
        self.identifier = identifier
        self.text = text

    def __eq__(self, other):
        if not isinstance(other, GeneralNode):
            return NotImplemented
        # Fixed: was `self.tile` (typo for `self.title`) -- this raised
        # AttributeError on every comparison, which would break anything
        # that compares, dedupes, or puts GeneralNode instances in a set.
        return (self.title, self.identifier) == (other.title, other.identifier)

    def __hash__(self):
        return hash((self.title, self.identifier))

    def __repr__(self):
        return f"Book {self.title}, Line {self.identifier}: {self.text}"


class ShortGeneralNode:
    def __init__(self, title, text):
        self.title = title
        self.text = text

    def __eq__(self, other):
        if not isinstance(other, ShortGeneralNode):
            return NotImplemented
        return self.title == other.title

    def __hash__(self):
        return hash(self.title)

    def __repr__(self):
        return f"Book {self.title}: {self.text}"


class ChapterProseNode:
    def __init__(self, id, chapter_number, subtitle, text, annotation=None):
        self.id = id
        self.chapter_number = chapter_number
        self.subtitle = subtitle
        self.text = text
        self.annotation = annotation

    def __eq__(self, other):
        if not isinstance(other, ChapterProseNode):
            return NotImplemented
        return (self.chapter_number, self.id) == (other.chapter_number, other.id)

    def __hash__(self):
        return hash((self.chapter_number, self.id))

    def to_dict(self):
        # Fixed: the original signature shadowed each attribute with an
        # identically-named parameter (e.g. `chapter_number` the param vs
        # `self.chapter_number`), and built a dict using the *values* of
        # self.id/self.chapter_number/etc. as keys rather than the field
        # names as keys -- e.g. `{self.id: id}` produces a key like `3`
        # (whatever self.id happened to be), not the string "id". It also
        # required the caller to pass in every field again despite them
        # already living on `self`. This version just serializes the
        # node's own attributes under their real field names.
        return {
            "id": self.id,
            "chapter_number": self.chapter_number,
            "subtitle": self.subtitle,
            "text": self.text,
            "annotation": self.annotation,
        }

    def __repr__(self):
        return f"Book {self.chapter_number}, Line {self.subtitle}: {self.text}"


# ---------------------------------------------------------------------------
# Index-entry helpers (unrelated to the node classes above -- unchanged)
# ---------------------------------------------------------------------------

roman_to_int = {
    'i': 1,
    'ii': 2,
    'iii': 3,
}

roman_numeral_pattern = r'\b(i|ii|iii)\b'
line_number_pattern = r'\d+'
ibid_pattern = r'\bIbid\b'


def create_hash_object(text):
    hash_obj = {}
    last_book = None
    last_line_numbers = []

    entries = text.splitlines()

    for entry in entries:
        entry = entry.strip()

        roman_numerals = re.findall(roman_numeral_pattern, entry)
        line_numbers = re.findall(line_number_pattern, entry)

        if re.search(ibid_pattern, entry):
            for ln in last_line_numbers:
                if last_book not in hash_obj:
                    hash_obj[last_book] = {}
                if ln not in hash_obj[last_book]:
                    hash_obj[last_book][ln] = []
                hash_obj[last_book][ln].append(entry)
        else:
            if roman_numerals and line_numbers:
                for rn in roman_numerals:
                    book_number = roman_to_int[rn]
                    last_book = book_number
                    last_line_numbers = line_numbers
                    for ln in line_numbers:
                        ln = int(ln)
                        if book_number not in hash_obj:
                            hash_obj[book_number] = {}
                        if ln not in hash_obj[book_number]:
                            hash_obj[book_number][ln] = []
                        hash_obj[book_number][ln].append(entry)

    return hash_obj
