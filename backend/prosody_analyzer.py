"""
Prosody analysis for poetry lines.
Extracts phonetic, rhythmic, and metrical features for sound-based search.
"""

import pronouncing
import pyphen
import re
from functools import lru_cache
from typing import Dict, List, Optional, Any, Mapping
import numpy as np


_SOUND_WORD_PATTERN = r"[a-z]+(?:['’][a-z]+)*"


def _sound_words(text: str) -> List[str]:
    """Tokenize verse words without splitting poetic elisions like dress'd."""
    return re.findall(_SOUND_WORD_PATTERN, (text or "").lower())


@lru_cache(maxsize=65536)
def _pronunciation_spelling(word: str) -> str:
    """Expand common verse elisions into a spelling CMU Pronouncing can use."""
    w = str(word or "").lower().replace("’", "'")
    special = {
        "o'er": "over",
        "e'er": "ever",
        "ne'er": "never",
        "e'en": "even",
        "pow'r": "power",
        "flow'r": "flower",
        "heav'n": "heaven",
        "ev'ry": "every",
        "th'": "the",
    }
    if w in special:
        return special[w]
    # Compound elisions: gillyflow'r → gillyflower, heav'nly → heavenly.
    w = re.sub(r"flow'?r\b", "flower", w)
    w = re.sub(r"pow'?r\b", "power", w)
    w = re.sub(r"heav'?n", "heaven", w)
    w = re.sub(r"ev'?ry", "every", w)
    if w.endswith("'d") and len(w) > 2:
        return w[:-2] + "ed"
    return w.replace("'", "")


# Initialize pyphen for syllable detection
dic = pyphen.Pyphen(lang='en_US')

# Syllabic -le families (and inflected -bled / -tles): consonant + le, not sale/tale.
_SYLLABIC_LE_RE = re.compile(
    r"(?i)(?<![aeiouy])([bcdfgkmnprstvxz])le(?:s|d)?$"
)
# Classical pastoral hiatus endings (Bowzybeus → be-us).
_CLASSICAL_HIATUS_RE = re.compile(r"(?i)(?:aeus|oeus|(?<![aeiouy])eus|(?<![aeiouy])ius)$")

# Default mix when no training round is active.
# Old 3-key rounds (no internal_rhyme key) keep internal at 0 so they do not
# silently pick up this default.
DEFAULT_SOUND_WEIGHTS: Dict[str, float] = {
    "rhyme": 40.0,
    "internal_rhyme": 25.0,
    # Train ablation: bag/bigram overlap was near-tied across tiers and
    # promoted no-match lines; keep a light partial prior, not 20.
    "partial_phone": 5.0,
    "meter": 15.0,
}


def normalize_sound_weights(
    weights: Optional[Mapping[str, Any]] = None,
) -> Dict[str, float]:
    """
    Turn weight ints/floats into fractions that sum to 1.0.

    If the incoming map has no internal_rhyme key, that slot stays 0
    (saved 3-number rounds keep their old mix).
    """
    if not weights:
        raw = {k: float(v) for k, v in DEFAULT_SOUND_WEIGHTS.items()}
    else:
        src = weights
        raw = {
            "rhyme": float(src.get("rhyme", DEFAULT_SOUND_WEIGHTS["rhyme"])),
            "internal_rhyme": float(
                src.get("internal_rhyme", 0.0)
                if "internal_rhyme" not in src
                else src.get("internal_rhyme")
            ),
            "partial_phone": float(
                src.get("partial_phone", DEFAULT_SOUND_WEIGHTS["partial_phone"])
            ),
            "meter": float(src.get("meter", DEFAULT_SOUND_WEIGHTS["meter"])),
        }
    for k, v in list(raw.items()):
        if v < 0 or v != v:  # NaN
            raw[k] = DEFAULT_SOUND_WEIGHTS[k]
    total = sum(raw.values()) or 1.0
    return {k: v / total for k, v in raw.items()}


def _score_sound_ranker(parts: Mapping[str, Any], ranker: Mapping[str, Any]) -> float:
    """Score pairwise-learned Sound features without treating bias as evidence."""
    keys = ranker.get("feature_keys") or []
    weights = ranker.get("weights") or {}
    if not keys:
        keys = list(weights)
    # fit_sound_ranker learns on positive-vs-negative feature DELTAS. An
    # intercept cancels from pairwise comparisons and is not a candidate prior;
    # old saved rounds therefore cannot use their large positive bias as an
    # absolute similarity score.
    acc = 0.0
    lo = 0.0
    hi = 0.0
    for k in keys:
        weight = float(weights.get(k) or 0.0)
        acc += weight * float(parts.get(k) or 0.0)
        lo += min(weight, 0.0)
        hi += max(weight, 0.0)
    span = hi - lo
    if span <= 0:
        return 0.0
    return float(max(0.0, min(1.0, (acc - lo) / span)))


def _blend_with_weights(
    *,
    rhyme: float,
    partial: float,
    meter: float,
    internal: float = 0.0,
    weights: Optional[Mapping[str, Any]] = None,
) -> float:
    """Weighted sum of end-rhyme / internal-rhyme / shared-phone / unique-rhythm."""
    w = normalize_sound_weights(weights)
    score = (
        w["rhyme"] * float(rhyme)
        + w.get("internal_rhyme", 0.0) * float(internal)
        + w["partial_phone"] * float(partial)
        + w["meter"] * float(meter)
    )
    return float(max(0.0, min(1.0, score)))


def _vowel_nucleus_count(word: str) -> int:
    """Grapheme syllable count for OOV / verse spellings.

    Handles syllabic -le (-ble/-tle/… and -bled/-tles), silent final e,
    and classical hiatus (-eus/-ius) so Blouzelind / Bowzybeus / gillyflower
    land on the right nucleus count when CMU and pyphen miss.
    """
    w = re.sub(r"[^a-z]", "", (word or "").lower())
    if not w:
        return 1
    hiatus = bool(_CLASSICAL_HIATUS_RE.search(w))
    syllabic_le = bool(_SYLLABIC_LE_RE.search(w))
    # Count vowel groups; y is a vowel except word-initial (young).
    count = 0
    prev_vowel = False
    for i, ch in enumerate(w):
        is_vowel = ch in "aeiou" or (ch == "y" and i > 0)
        if is_vowel:
            if not prev_vowel:
                count += 1
            prev_vowel = True
        else:
            prev_vowel = False
    # Silent final e (sale→1) unless the e is the syllabic -le vowel (sable→2)
    # or a classical -eus/-ius nucleus we still need.
    if (
        w.endswith("e")
        and not syllabic_le
        and not hiatus
        and not w.endswith(("le", "ue", "ie", "oe"))
        and count > 1
    ):
        count -= 1
    # -ed: syllable only after /t/ or /d/ (wanted vs walked).
    if len(w) > 3 and w.endswith("ed") and w[-3] not in "aeiouytd":
        # "flings"/"cloud" don't end ed; "abled" is syllabic-le+d → keep.
        if not syllabic_le and count > 1:
            # walked: a,e → 2 then silent ed vowel already in groups; subtract
            # the e of -ed when it is not a real syllable.
            pass
    if hiatus and w.endswith(("eus", "ius")):
        # Bowzybeus → Bow-zy-be-us: e+u was one group; split -us.
        before = w[:-3]
        if before and before[-1] not in "aeiouy":
            count += 1
    # Syllabic -le guarantees at least the final syllable (sable, bottles).
    if syllabic_le:
        count = max(count, 2 if len(w) > 3 else 1)
    return max(1, count)


@lru_cache(maxsize=65536)
def count_syllables(word: str) -> int:
    """Count syllables in a word using CMU, then careful OOV nuclei."""
    raw = str(word or "").lower().replace("’", "'")
    # Verse elision flow'r / pow'r is one spoken syllable (gillyflow'r → 3).
    elided = re.search(r"(.*?)(flow|pow)['’]?r$", raw)
    if elided:
        head = (elided.group(1) or "").rstrip("'")
        return (count_syllables(head) if head else 0) + 1
    spelled = _pronunciation_spelling(word)
    # Try CMU dictionary first (most accurate for English)
    phones_list = pronouncing.phones_for_word(spelled.lower())
    if phones_list:
        return pronouncing.syllable_count(phones_list[0])
    # Possessive base may be in CMU (hector's → hector).
    if raw.endswith("'s") and len(raw) > 2:
        base_n = count_syllables(raw[:-2])
        if base_n:
            return base_n

    # Trust pyphen only when it actually hyphenates; "welkin" → "welkin"
    # used to short-circuit the vowel counter at 1. Prefer the larger of
    # pyphen vs vowel nuclei when pyphen under-segments (gillyflower).
    hyphenated = dic.inserted(spelled)
    vow_n = _vowel_nucleus_count(spelled)
    if hyphenated and "-" in hyphenated:
        hyp_n = len(hyphenated.split("-"))
        return max(1, hyp_n, vow_n)

    return vow_n


_FUNCTION_WORDS = {
    'a', 'an', 'the', 'and', 'or', 'but', 'of', 'to', 'in', 'on', 'at', 'for',
    'by', 'with', 'from', 'as', 'is', 'are', 'was', 'were', 'be', 'been', 'that',
    'this', 'his', 'her', 'its', 'their', 'our', 'my', 'your',
}

# Closed-class / weak beats for metrical scansion only — not for phone bags.
_METRICAL_WEAK_WORDS = _FUNCTION_WORDS | {
    'should', 'would', 'could', 'shall', 'will', 'may', 'might', 'must', 'can',
    'than', 'then', 'nor', 'yet', 'so', 'if', 'when', 'while', 'though', 'tho',
    'into', 'onto', 'upon', 'over', 'under', 'about', 'above', 'below', 'amid',
    'am', 'do', 'does', 'did', 'has', 'have', 'had', 'not', 'no', 'all', 'both',
    'each', 'own', 'such', 'what', 'which', 'who', 'whom', 'whose', 'how', 'why',
    'where', 'whether', 'either', 'neither', 'every', 'any', 'some', 'these',
    'those', 'them', 'they', 'we', 'he', 'she', 'it', 'you', 'ye', 'thou', 'thee',
    'thy', 'thine', 'me', 'him', 'us', 'i', 'o', 'oh', 'ah', 'lo', 'nay', 'yes',
}


_APPROX_VOWELS = {
    'AA', 'AE', 'AH', 'AO', 'AW', 'AY', 'EH', 'ER', 'EY',
    'IH', 'IY', 'OW', 'OY', 'UH', 'UW',
}


def approximate_phones(word: str) -> str:
    """Very rough grapheme→phoneme for OOV words so nonsense still has a sound shape.

    Every vowel nucleus gets a stress digit (final nucleus primary) so OOV
    syllable counts and metrical peaks stay aligned with ``count_syllables``.
    """
    w = re.sub(r'[^a-z]', '', word.lower())
    if not w:
        return ""
    reps = [
        ('ough', 'AO'), ('augh', 'AO'), ('tion', 'SH AH N'), ('sion', 'ZH AH N'),
        ('ch', 'CH'), ('sh', 'SH'), ('th', 'TH'), ('ph', 'F'), ('wh', 'W'),
        ('ck', 'K'), ('ng', 'NG'), ('qu', 'K W'),
        ('ee', 'IY'), ('ea', 'IY'), ('oo', 'UW'), ('oa', 'OW'), ('ai', 'EY'),
        ('ay', 'EY'), ('oy', 'OY'), ('ou', 'AW'), ('ow', 'AW'), ('au', 'AO'),
        ('oi', 'OY'), ('ie', 'IY'), ('ei', 'EY'),
        # Classical -eus / -ius hiatus (Bowzybeus → … EH AH S).
        ('eus', 'EH AH S'), ('ius', 'IY AH S'),
    ]
    out = []
    i = 0
    while i < len(w):
        matched = False
        for src, dst in reps:
            if w.startswith(src, i):
                out.append(dst)
                i += len(src)
                matched = True
                break
        if matched:
            continue
        ch = w[i]
        single = {
            'a': 'AE', 'e': 'EH', 'i': 'IH', 'o': 'AA', 'u': 'AH', 'y': 'IY',
            'b': 'B', 'c': 'K', 'd': 'D', 'f': 'F', 'g': 'G', 'h': 'HH',
            'j': 'JH', 'k': 'K', 'l': 'L', 'm': 'M', 'n': 'N', 'p': 'P',
            'r': 'R', 's': 'S', 't': 'T', 'v': 'V', 'w': 'W', 'x': 'K S',
            'z': 'Z',
        }
        out.append(single.get(ch, ''))
        i += 1
    phones = ' '.join(p for p in out if p)
    parts = phones.split()
    vowel_idxs = [j for j, p in enumerate(parts) if p in _APPROX_VOWELS]
    for j in vowel_idxs:
        parts[j] = parts[j] + '0'
    if vowel_idxs:
        # English OOV default: primary on the first nucleus (welkin, Blouzelind).
        first = vowel_idxs[0]
        parts[first] = re.sub(r'[0-2]$', '1', parts[first])
    return ' '.join(parts)


def _cmu_phones(word: str) -> Optional[str]:
    hits = pronouncing.phones_for_word(word)
    return hits[0] if hits else None


def _american_our_spelling(word: str) -> Optional[str]:
    """British -our ending only: honours -> honors, ardour -> ardor."""
    if len(word) > 4 and word.endswith("ours"):
        return word[:-4] + "ors"
    if len(word) > 3 and word.endswith("our"):
        return word[:-3] + "or"
    return None


def _possessive_suffix(base_phones: str) -> str:
    last = re.sub(r"[0-2]", "", base_phones.split()[-1])
    if last in {"S", "Z", "SH", "ZH", "CH", "JH"}:
        return "IH0 Z"
    if last in {"P", "T", "K", "F", "TH"}:
        return "S"
    return "Z"


def _possessive_phones(word: str) -> Optional[str]:
    """hector's -> hector + Z/S, after the base word is in CMU."""
    raw = str(word or "").lower().replace("’", "'")
    if not raw.endswith("'s") or len(raw) <= 2:
        return None
    base = _pronunciation_spelling(raw[:-2])
    phones = _cmu_phones(base)
    if not phones:
        alt = _american_our_spelling(base)
        phones = _cmu_phones(alt) if alt else None
    if not phones:
        return None
    return f"{phones} {_possessive_suffix(phones)}"


@lru_cache(maxsize=65536)
def phones_for_word_safe(word: str) -> Optional[str]:
    spelled = _pronunciation_spelling(word)
    hit = _cmu_phones(spelled)
    if hit:
        return hit
    possessive = _possessive_phones(word)
    if possessive:
        return possessive
    return _phones_for_word_cached(spelled)


def _phone_tokens(phones: Optional[str]) -> List[str]:
    """Normalize a pronunciation into whole ARPABET symbols, never characters."""
    if not phones:
        return []
    return [
        token
        for token in re.split(r"\s+", str(phones).strip())
        if token
    ]


@lru_cache(maxsize=65536)
def _phones_for_word_cached(word: str) -> Optional[str]:
    hit = _cmu_phones(word)
    if hit:
        return hit
    alt = _american_our_spelling(word)
    if alt:
        hit = _cmu_phones(alt)
        if hit:
            return hit
    approx = approximate_phones(word)
    return approx or None


def get_lexical_stress_pattern(text: str) -> List[int]:
    """Raw unreduced CMU citation stress (may mark function words as 1).

    Kept for diagnostics; rhyme / phone-bigram scoring still reads ARPABET
    vowels from ``phones_for_word_safe``, not this contour.
    """
    words = _sound_words(text)
    stress_pattern: List[int] = []

    for word in words:
        phones = phones_for_word_safe(word)
        if phones:
            stresses = [int(c) for c in phones if c.isdigit()]
            if stresses:
                stress_pattern.extend(stresses)
                continue
        syllables = count_syllables(word)
        if word in _FUNCTION_WORDS or syllables <= 1:
            stress_pattern.extend([0] * max(1, syllables))
        else:
            stress_pattern.extend([0] * (syllables - 1) + [1])

    return stress_pattern


def _align_stresses_to_syllables(stresses: List[int], n: int) -> List[int]:
    """Pad / trim a phone stress list to the grapheme syllable count."""
    if n <= 0:
        return []
    if not stresses:
        return [0] * (n - 1) + [1] if n else []
    if len(stresses) == n:
        return list(stresses)
    if len(stresses) > n:
        # Prefer keeping the primary-stress peak.
        primary = max(range(len(stresses)), key=lambda i: (stresses[i], i))
        keep = sorted(
            set(
                list(range(n - 1))
                + [min(primary, n - 1)]
            )
        )[:n]
        while len(keep) < n:
            keep.append(keep[-1] if keep else 0)
        return [stresses[i] if i < len(stresses) else 0 for i in keep[:n]]
    # Fewer phone nuclei than grapheme syllables — pad unstressed.
    return list(stresses) + [0] * (n - len(stresses))


def get_metrical_stress_pattern(text: str) -> List[int]:
    """Contextual scansion contour for meter (binary peaks, weak closed class).

    Polysyllables keep a single primary peak; unreduced CMU citation stress
    on function / modal monosyllables is demoted so iambic tetra/pentameter
    reads as 0/1/0/1/… instead of 1/1/0/1/1/1/….
    """
    return list(_metrical_stress_tuple(text))


@lru_cache(maxsize=65536)
def _metrical_stress_tuple(text: str) -> tuple[int, ...]:
    words = _sound_words(text)
    pattern: List[int] = []
    for word in words:
        n = max(1, count_syllables(word))
        weak = word in _METRICAL_WEAK_WORDS
        if weak:
            pattern.extend([0] * n)
            continue
        phones = phones_for_word_safe(word)
        stresses: List[int] = []
        if phones:
            stresses = _align_stresses_to_syllables(
                [int(c) for c in phones if c.isdigit()], n
            )
        if not stresses:
            stresses = [0] * (n - 1) + [1]
        # Binary metrical peaks: primary → 1, secondary/unstressed → 0.
        binary = [1 if s == 1 else 0 for s in stresses]
        if n > 1 and not any(binary):
            # Secondary-only CMU words: promote the strongest syllable.
            best = max(range(len(stresses)), key=lambda i: stresses[i])
            binary = [0] * n
            binary[min(best, n - 1)] = 1
        if n > 1 and sum(binary) > 1:
            # One peak per content word for template matching.
            best = max(range(n), key=lambda i: (binary[i], stresses[i] if i < len(stresses) else 0, i))
            binary = [0] * n
            binary[best] = 1
        if n == 1:
            binary = [1]
        pattern.extend(binary)
    return tuple(pattern)


def get_stress_pattern(text: str) -> List[int]:
    """Metrical stress contour used for meter / unique-rhythm scansion."""
    return get_metrical_stress_pattern(text)


def get_stress_notation(text: str) -> str:
    """Get stress pattern as compact string notation (e.g., '1/0/1/0/1')."""
    pattern = get_stress_pattern(text)
    return '/'.join(map(str, pattern))


def get_rhyme_phones(word: str) -> Optional[str]:
    """Get the rhyming part (phonemes from primary stress to end)."""
    phones = phones_for_word_safe(word)
    if not phones:
        return None
    phones_list = pronouncing.phones_for_word(word.lower())
    if phones_list:
        return pronouncing.rhyming_part(phones_list[0])
    # OOV: use last vowel→end as rhyme proxy
    parts = phones.split()
    for i in range(len(parts) - 1, -1, -1):
        if re.match(r'[AEIOU]', parts[i]):
            return ' '.join(parts[i:])
    return parts[-1] if parts else None


def get_final_phoneme(text: str) -> str:
    """Get the final phoneme string of the last word (for rhyme detection)."""
    words = _sound_words(text)
    if not words:
        return ""
    return phones_for_word_safe(words[-1]) or ""


def detect_alliteration(text: str) -> float:
    """
    Detect alliteration intensity (0.0 to 1.0) over content words.
    Skips short function words so "stares and stares" still counts.
    Uses initial phoneme when available, else first letter.
    """
    words = _sound_words(text)
    content = [w for w in words if w not in _FUNCTION_WORDS and len(w) > 1]
    if len(content) < 2:
        return 0.0

    initials = []
    for word in content:
        phones_list = pronouncing.phones_for_word(word)
        if phones_list:
            first = re.sub(r'[0-2]', '', phones_list[0].split()[0])
            initials.append(first)
        else:
            initials.append(word[0])

    matches = sum(1 for i in range(len(initials) - 1) if initials[i] == initials[i + 1])
    return matches / (len(initials) - 1)


def classify_meter(stress_pattern: List[int]) -> str:
    """
    Classify the metrical pattern.
    Returns: 'iambic', 'trochaic', 'anapestic', 'dactylic', 'irregular'
    """
    if len(stress_pattern) < 2:
        return 'irregular'

    binary = [1 if int(s) > 0 else 0 for s in stress_pattern]
    n = len(binary)
    iamb_tmpl = [i % 2 for i in range(n)]          # 0/1/0/1/…
    troch_tmpl = [1 - (i % 2) for i in range(n)]   # 1/0/1/0/…

    def _agree(tmpl: List[int]) -> float:
        return sum(1 for a, b in zip(binary, tmpl) if a == b) / float(n)

    iamb_score = _agree(iamb_tmpl)
    troch_score = _agree(troch_tmpl)
    # Perfect tetra/pentameter iambs have nearly equal 0→1 and 1→0 counts,
    # so a raw transition ratio used to call them irregular.
    if iamb_score >= 0.75 and iamb_score >= troch_score:
        return 'iambic'
    if troch_score >= 0.75 and troch_score > iamb_score:
        return 'trochaic'
    if (
        iamb_score >= 0.6
        and iamb_score > troch_score
        and binary[0] == 0
        and n in (6, 8, 10, 12)
    ):
        return 'iambic'
    if (
        troch_score >= 0.6
        and troch_score > iamb_score
        and binary[0] == 1
        and n in (6, 8, 10, 12)
    ):
        return 'trochaic'

    unstressed_to_stressed = 0
    stressed_to_unstressed = 0
    for i in range(n - 1):
        if binary[i] == 0 and binary[i + 1] > 0:
            unstressed_to_stressed += 1
        elif binary[i] > 0 and binary[i + 1] == 0:
            stressed_to_unstressed += 1

    if unstressed_to_stressed > stressed_to_unstressed * 1.5:
        return 'iambic'
    if stressed_to_unstressed > unstressed_to_stressed * 1.5:
        return 'trochaic'
    if n >= 3:
        triplets = [tuple(binary[i:i + 3]) for i in range(n - 2)]
        anapestic_count = sum(1 for t in triplets if t == (0, 0, 1))
        dactylic_count = sum(1 for t in triplets if t == (1, 0, 0))
        if anapestic_count > len(triplets) * 0.4:
            return 'anapestic'
        if dactylic_count > len(triplets) * 0.4:
            return 'dactylic'

    return 'irregular'


def meter_to_vector(meter: str) -> List[float]:
    """Convert meter classification to one-hot vector."""
    meters = ['iambic', 'trochaic', 'anapestic', 'dactylic', 'irregular']
    vector = [0.0] * len(meters)
    if meter in meters:
        vector[meters.index(meter)] = 1.0
    return vector


def phoneme_to_features(phoneme: str) -> np.ndarray:
    """
    Convert a single CMU phoneme to a 6-dim feature vector:
    [is_vowel, is_consonant, stress, frontness/place, height/manner, roundness/voicing]
    """
    base_phone = re.sub(r'[0-2]', '', phoneme)
    stress = int(phoneme[-1]) if phoneme[-1].isdigit() else 0

    vowels = {
        'AA': (0.5, 0.2, 0.2),  # frontness, height, roundness
        'AE': (0.9, 0.3, 0.1),
        'AH': (0.5, 0.4, 0.2),
        'AO': (0.2, 0.3, 0.8),
        'AW': (0.4, 0.3, 0.5),
        'AY': (0.7, 0.5, 0.2),
        'EH': (0.8, 0.4, 0.1),
        'ER': (0.5, 0.4, 0.3),
        'EY': (0.8, 0.6, 0.1),
        'IH': (0.7, 0.6, 0.1),
        'IY': (0.9, 0.9, 0.1),
        'OW': (0.2, 0.5, 0.8),
        'OY': (0.3, 0.5, 0.7),
        'UH': (0.3, 0.5, 0.6),
        'UW': (0.1, 0.8, 0.9),
    }
    if base_phone in vowels:
        f, h, r = vowels[base_phone]
        return np.array([1.0, 0.0, stress / 2.0, f, h, r], dtype=np.float32)

    # Consonants: place (0=bilabial … 1=glottal), manner (0=stop … 1=approx), voicing
    consonants = {
        'P': (0.05, 0.1, 0.0), 'B': (0.05, 0.1, 1.0),
        'T': (0.35, 0.1, 0.0), 'D': (0.35, 0.1, 1.0),
        'K': (0.7, 0.1, 0.0), 'G': (0.7, 0.1, 1.0),
        'CH': (0.45, 0.35, 0.0), 'JH': (0.45, 0.35, 1.0),
        'F': (0.15, 0.5, 0.0), 'V': (0.15, 0.5, 1.0),
        'TH': (0.3, 0.5, 0.0), 'DH': (0.3, 0.5, 1.0),
        'S': (0.4, 0.5, 0.0), 'Z': (0.4, 0.5, 1.0),
        'SH': (0.5, 0.5, 0.0), 'ZH': (0.5, 0.5, 1.0),
        'HH': (1.0, 0.5, 0.0),
        'M': (0.05, 0.7, 1.0), 'N': (0.35, 0.7, 1.0), 'NG': (0.7, 0.7, 1.0),
        'L': (0.35, 0.85, 1.0), 'R': (0.4, 0.85, 1.0),
        'W': (0.05, 0.95, 1.0), 'Y': (0.6, 0.95, 1.0),
    }
    place, manner, voice = consonants.get(base_phone, (0.5, 0.5, 0.5))
    return np.array([0.0, 1.0, 0.0, place, manner, voice], dtype=np.float32)


def get_phoneme_sequence_vector(text: str, max_phonemes: int = 20) -> np.ndarray:
    """
    Create a vector encoding the full phoneme sequence.
    Returns flattened vector of phoneme features (20 phonemes × 6 features = 120-dim)
    """
    words = _sound_words(text)
    all_phonemes = []

    for word in words:
        phones = phones_for_word_safe(word)
        if phones:
            all_phonemes.extend(phones.split())

    phoneme_vectors = [phoneme_to_features(p) for p in all_phonemes[:max_phonemes]]
    while len(phoneme_vectors) < max_phonemes:
        phoneme_vectors.append(np.zeros(6, dtype=np.float32))

    return np.concatenate(phoneme_vectors)


def compute_vowel_pattern(text: str) -> np.ndarray:
    """
    Extract vowel pattern for assonance detection.
    Returns 10-dim vector counting each major vowel type.
    """
    words = _sound_words(text)
    vowel_counts = {
        'IY': 0, 'IH': 0, 'EY': 0, 'EH': 0, 'AE': 0,
        'AA': 0, 'AO': 0, 'OW': 0, 'UH': 0, 'UW': 0
    }

    for word in words:
        if word in _FUNCTION_WORDS or len(word) <= 1:
            continue
        phones = phones_for_word_safe(word)
        if not phones:
            continue
        for ph in phones.split():
            base = re.sub(r'[0-2]', '', ph)
            if base == 'ER':
                base = 'AH'
            if base in vowel_counts:
                vowel_counts[base] += 1

    total = sum(vowel_counts.values()) or 1
    return np.array([v / total for v in vowel_counts.values()], dtype=np.float32)


def create_prosody_vector(text: str, include_phoneme_sequence: bool = True) -> np.ndarray:
    """
    Create a comprehensive prosody feature vector.
    
    If include_phoneme_sequence=True: ~175-dim vector with full phonetic encoding
    If include_phoneme_sequence=False: ~35-dim vector with summary features only
    
    Structure:
    - Basic features (2): syllable count, alliteration
    - Stress pattern (16): normalized stress values
    - Meter (5): one-hot encoding
    - Vowel pattern (10): normalized vowel type counts
    - Rhyme features (2): final phoneme characteristics
    - [Optional] Phoneme sequence (120): full phonetic encoding
    """
    features = []
    
    # 1. Syllable count (normalized, 0-1 range)
    syllable_count = sum(count_syllables(w) for w in _sound_words(text))
    features.append(min(syllable_count / 20.0, 1.0))  # Normalize by max ~20 syllables
    
    # 2. Alliteration score
    features.append(detect_alliteration(text))
    
    # 3. Stress pattern (pad/truncate to 16 positions)
    stress_pattern = get_stress_pattern(text)
    stress_normalized = [s / 2.0 for s in stress_pattern]  # Normalize 0-2 → 0-1
    stress_padded = (stress_normalized + [0.0] * 16)[:16]
    features.extend(stress_padded)
    
    # 4. Meter classification (one-hot, 5 dimensions)
    meter = classify_meter(stress_pattern)
    features.extend(meter_to_vector(meter))
    
    # 5. Vowel pattern (10 dimensions) - NEW!
    vowel_pattern = compute_vowel_pattern(text)
    features.extend(vowel_pattern.tolist())
    
    # 6. Rhyme features (phoneme hash of final sound)
    final_phones = get_final_phoneme(text)
    # Simple phoneme hash: count of specific phoneme types
    vowel_count = len(re.findall(r'[AEIOU]', final_phones))
    consonant_count = len(re.findall(r'[BCDFGHJKLMNPQRSTVWXYZ]', final_phones))
    features.append(min(vowel_count / 5.0, 1.0))
    features.append(min(consonant_count / 10.0, 1.0))
    
    # 7. Full phoneme sequence (120 dimensions) - NEW!
    if include_phoneme_sequence:
        phoneme_seq = get_phoneme_sequence_vector(text, max_phonemes=20)
        features.extend(phoneme_seq.tolist())
    
    return np.array(features, dtype=np.float32)


def analyze_prosody(text: str, include_phoneme_sequence: bool = True) -> Dict:
    """
    Complete prosodic analysis of a text line.
    Returns all features in a structured dictionary.
    
    Args:
        text: The text to analyze
        include_phoneme_sequence: If True, include full phoneme encoding in vector (175-dim),
                                 otherwise just summary features (35-dim)
    """
    stress_pattern = get_stress_pattern(text)
    words = _sound_words(text)
    content_words = [w for w in words if w not in _FUNCTION_WORDS and len(w) > 1]
    counts: Dict[str, int] = {}
    for w in content_words:
        counts[w] = counts.get(w, 0) + 1
    repeated_word_counts = {w: n for w, n in counts.items() if n >= 3}

    vector = create_prosody_vector(text, include_phoneme_sequence)
    return {
        'text': text,
        'syllable_count': sum(count_syllables(w) for w in words),
        'stress_pattern': stress_pattern,
        'stress_notation': '/'.join(map(str, stress_pattern)),
        'meter': classify_meter(stress_pattern),
        'alliteration_score': detect_alliteration(text),
        'final_phoneme': get_final_phoneme(text),
        'rhyme_part': get_rhyme_phones(words[-1]) if words else None,
        'word_rhyme_parts': _content_rhyme_parts(text),
        'vowel_pattern': compute_vowel_pattern(text).tolist(),
        'onset_phones': content_onset_phones(text),
        'phone_bag': phone_bag(text),
        'phone_seq': content_phone_sequence(text),
        'repeated_words': list(repeated_word_counts),
        'repeated_word_counts': repeated_word_counts,
        'prosody_vector': vector.tolist(),
        'vector_dim': len(vector),
    }


def content_onset_phones(text: str) -> List[str]:
    """Initial phonemes of content words — captures alliterative cascades."""
    words = _sound_words(text)
    onsets = []
    for word in words:
        if word in _FUNCTION_WORDS or len(word) <= 1:
            continue
        phones = phones_for_word_safe(word)
        if phones:
            onsets.append(re.sub(r'[0-2]', '', phones.split()[0]))
        else:
            onsets.append(word[0])
    return onsets


def content_phone_sequence(text: str) -> List[str]:
    """Ordered base phones with explicit boundaries between content words."""
    seq: List[str] = []
    for word in _sound_words(text):
        if word in _FUNCTION_WORDS or len(word) <= 1:
            continue
        phones = phones_for_word_safe(word)
        if not phones:
            continue
        if seq:
            seq.append("#")
        for ph in _phone_tokens(phones):
            seq.append(re.sub(r'[0-2]', '', ph))
    return seq


def phone_bag(text: str, content_only: bool = True) -> Dict[str, int]:
    """Count of base CMU phones in the line (stress stripped)."""
    bag: Dict[str, int] = {}
    for word in _sound_words(text):
        if content_only and (word in _FUNCTION_WORDS or len(word) <= 1):
            continue
        phones = phones_for_word_safe(word)
        if not phones:
            continue
        for ph in phones.split():
            base = re.sub(r'[0-2]', '', ph)
            bag[base] = bag.get(base, 0) + 1
    return bag


def _parse_stress_notation(notation: Optional[str]) -> List[int]:
    if not notation:
        return []
    parts = []
    for p in str(notation).split('/'):
        p = p.strip()
        if p.isdigit():
            parts.append(int(p))
    return parts


def _seq_similarity(a: List, b: List) -> float:
    """
    Stress-contour similarity in [0, 1].
    Compares shared length only and penalizes length mismatch —
    zero-padding used to make every short irregular line look alike.
    """
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    aa = [1 if int(x) > 0 else 0 for x in a]
    bb = [1 if int(x) > 0 else 0 for x in b]
    n = min(len(aa), len(bb))
    if n == 0:
        return 0.0
    matches = sum(1 for i in range(n) if aa[i] == bb[i])
    align = matches / n
    length = 1.0 - abs(len(aa) - len(bb)) / max(len(aa), len(bb))
    if length < 0.6:
        return 0.35 * align * length
    return 0.55 * align + 0.45 * length


_VOWEL_PHONES = {
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY",
    "IH", "IY", "OW", "OY", "UH", "UW",
}
# Same coda, different vowel: pest EH1 S T / priest IY1 S T.
NEAR_RHYME_GRADE = 0.72
# Same vowel, different coda: chief IY1 F / priest IY1 S T.
ASSONANCE_RHYME_GRADE = 0.58


def _bare_rhyme(part: Optional[str]) -> str:
    return " ".join(
        re.sub(r"[0-2]", "", p) for p in str(part or "").split() if p
    )


def _split_rhyme(part: Optional[str]) -> tuple[str, tuple]:
    """(stressed vowel, following consonants) from a CMU rhyming part.

    The coda stops at the next vowel, so a second syllable is not treated
    as consonants. Stress digits are ignored. This is the general split
    for every rhyme-part, not a special case for one couplet.
    """
    phones = [p for p in _bare_rhyme(part).split() if p]
    for i, phone in enumerate(phones):
        if phone in _VOWEL_PHONES:
            coda = []
            for later in phones[i + 1:]:
                if later in _VOWEL_PHONES:
                    break
                coda.append(later)
            return phone, tuple(coda)
    return "", tuple(phones)


def rhyme_grade(part_a: Optional[str], part_b: Optional[str]) -> float:
    """How a reader hears two rhyme-parts.

    Perfect match is 1. A shared coda with a different vowel is a near rhyme.
    A shared vowel with two real codas is assonance. A bare vowel (he, be)
    does not assonate with the whole language.
    """
    if not part_a or not part_b:
        return 0.0
    if _bare_rhyme(part_a) == _bare_rhyme(part_b):
        return 1.0
    vowel_a, coda_a = _split_rhyme(part_a)
    vowel_b, coda_b = _split_rhyme(part_b)
    if coda_a and coda_a == coda_b and vowel_a and vowel_b and vowel_a != vowel_b:
        return NEAR_RHYME_GRADE
    if vowel_a and vowel_a == vowel_b and coda_a and coda_b and coda_a != coda_b:
        return ASSONANCE_RHYME_GRADE
    return 0.0


def _content_rhyme_parts(text: str) -> List[str]:
    """Rhyme phones of content words, in order. Empty strings dropped."""
    out: List[str] = []
    for word in _sound_words(text):
        if word in _FUNCTION_WORDS or len(word) <= 1:
            continue
        part = get_rhyme_phones(word)
        if part:
            out.append(part)
    return out


def internal_rhyme_score(text_a: str, text_b: str) -> float:
    """
    Mid-line chime between two lines. Last-word vs last-word is end rhyme
    and does not count here.

    Shared coda, shared vowel with two real codas, or an exact rhyme-part
    all count. A bare vowel (he, be) still does not assonate.
    """
    a = _content_rhyme_parts(text_a)
    b = _content_rhyme_parts(text_b)
    if len(a) < 2 and len(b) < 2:
        return 0.0
    a_mid, b_mid = a[:-1], b[:-1]
    a_all, b_all = set(a), set(b)
    a_mid_set, b_mid_set = set(a_mid), set(b_mid)
    # A word inside the line against the other line's rhyme word.
    # Near rhyme, assonance with two real codas, or exact rhyme-part.
    graded = 0.0
    if b:
        for part in a_mid:
            g = rhyme_grade(part, b[-1])
            if g >= ASSONANCE_RHYME_GRADE:
                graded = max(graded, g)
    if a:
        for part in b_mid:
            g = rhyme_grade(part, a[-1])
            if g >= ASSONANCE_RHYME_GRADE:
                graded = max(graded, g)
    cross = (a_mid_set & b_all) | (b_mid_set & a_all)
    if not cross and not (a_mid_set & b_mid_set):
        if graded > 0.0:
            return graded
        # Shared within-line internals (same class twice in each line).
        def _doubled(parts: List[str]) -> set:
            seen: set = set()
            twice: set = set()
            for p in parts:
                if p in seen:
                    twice.add(p)
                seen.add(p)
            return twice

        shared_within = _doubled(a) & _doubled(b)
        return 0.85 if shared_within else 0.0
    denom = max(1, min(len(a_mid) or 1, len(b_mid) or 1))
    mid_mid = a_mid_set & b_mid_set
    hits = len(cross) + 0.5 * len(mid_mid - cross)
    return float(min(1.0, hits / denom))


def _substitution_map(feet: Optional[List]) -> Dict[int, str]:
    out: Dict[int, str] = {}
    if not feet:
        return out
    for f in feet:
        if not isinstance(f, Mapping):
            continue
        if f.get("removed") or not f.get("substitution"):
            continue
        try:
            pos = int(f.get("position") or 0)
        except (TypeError, ValueError):
            continue
        if pos <= 0:
            continue
        out[pos] = str(f.get("foot_type") or "")
    return out


def unique_rhythm_score(
    q_stress: List,
    c_stress: List,
    query_feet: Optional[List] = None,
    candidate_feet: Optional[List] = None,
    query_text: Optional[str] = None,
    candidate_text: Optional[str] = None,
    scansion_prior: Optional[Mapping[str, Any]] = None,
) -> float:
    """
    Shared *unusual* beat. Two default iambic lines score 0.
    A spondee you marked is a spondee. Desk feet win when present.
    A CMU spondee is predicted only if the desk marks spondees at that place;
    otherwise the meter template (your balancing) wins.
    """
    q_subs = _substitution_map(query_feet)
    c_subs = _substitution_map(candidate_feet)
    if not q_subs and query_text:
        try:
            from training.scansion import predicted_substitution_map

            q_subs = predicted_substitution_map(
                query_text, scansion_prior=scansion_prior
            )
        except Exception:
            q_subs = {}
    if not c_subs and candidate_text:
        try:
            from training.scansion import predicted_substitution_map

            c_subs = predicted_substitution_map(
                candidate_text, scansion_prior=scansion_prior
            )
        except Exception:
            c_subs = {}
    if not q_subs or not c_subs:
        return 0.0
    union = set(q_subs) | set(c_subs)
    if not union:
        return 0.0
    exact = sum(1 for p, t in q_subs.items() if c_subs.get(p) == t)
    same_pos = len(set(q_subs) & set(c_subs))
    return float(min(1.0, 0.65 * (exact / len(union)) + 0.35 * (same_pos / len(union))))


def _cosine_lists(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    aa = np.asarray(a, dtype=np.float32)
    bb = np.asarray(b, dtype=np.float32)
    na = float(np.linalg.norm(aa))
    nb = float(np.linalg.norm(bb))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(aa, bb) / (na * nb))


# Very common English phones — unigram overlap on these alone means little.
_COMMON_PHONES = {
    'AH', 'IH', 'EH', 'AE', 'IY', 'AA', 'UW', 'OW',
    'N', 'T', 'D', 'S', 'R', 'L', 'M', 'K', 'Z', 'W', 'HH', 'DH', 'P', 'B',
}


def _bag_overlap(a: Dict[str, int], b: Dict[str, int], weighted: bool = False) -> float:
    if not a or not b:
        return 0.0

    def weight(phone: str) -> float:
        if not weighted:
            return 1.0
        return 0.35 if phone in _COMMON_PHONES else 1.6

    keys = set(a) | set(b)
    dot = sum(
        a.get(k, 0) * b.get(k, 0) * (weight(k) ** 2)
        for k in keys
    )
    na = sum((v * weight(k)) ** 2 for k, v in a.items()) ** 0.5
    nb = sum((v * weight(k)) ** 2 for k, v in b.items()) ** 0.5
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(dot / (na * nb))


def _phone_bigrams(seq: List[str]) -> Dict[str, int]:
    bag: Dict[str, int] = {}
    for i in range(len(seq) - 1):
        if seq[i] == "#" or seq[i + 1] == "#":
            continue
        bg = f"{seq[i]}|{seq[i + 1]}"
        bag[bg] = bag.get(bg, 0) + 1
    return bag


def _bigram_rarity_weight(bigram: str) -> float:
    """A pair of common phones collides everywhere. A pair that includes a
    rare phone is the distinctive one. Both-common pairs still count a little
    so a real run of ordinary phones does not go to zero."""
    parts = str(bigram).split("|")
    if len(parts) != 2:
        return 1.0
    rare = sum(1 for p in parts if p and p not in _COMMON_PHONES)
    if rare >= 2:
        return 1.6
    if rare == 1:
        return 1.0
    return 0.35


def _jaccard_bags(a: Dict[str, int], b: Dict[str, int]) -> float:
    if not a or not b:
        return 0.0
    keys = set(a) | set(b)
    inter = sum(min(a.get(k, 0), b.get(k, 0)) for k in keys)
    union = sum(max(a.get(k, 0), b.get(k, 0)) for k in keys)
    return inter / union if union else 0.0


def _weighted_jaccard_bags(a: Dict[str, int], b: Dict[str, int], weight_of) -> float:
    if not a or not b:
        return 0.0
    keys = set(a) | set(b)
    inter = 0.0
    union = 0.0
    for k in keys:
        w = float(weight_of(k))
        inter += min(a.get(k, 0), b.get(k, 0)) * w
        union += max(a.get(k, 0), b.get(k, 0)) * w
    return inter / union if union else 0.0


# Live-search tie-breaks. Sound@k calls phonetic_similarity and does not
# see these. They must stay smaller than a real gap in the phonetic score:
# repeating "dress'd", or rhyming on a common "-est", must not outrank a
# line that actually shares the sound of the line.
_RHYME_CLASS_BUMP = 0.01
_WORD_SHARE_BUMP = 0.02
_RHYME_WORD_BUMP = 0.03
_BUMP_CAP = 0.04
# Phone-only admission: at least a fifth of the query's uncommon phones.
_RARE_PHONE_FLOOR = 0.20


def _content_words(text: str) -> List[str]:
    return [
        w for w in _sound_words(text)
        if w not in _FUNCTION_WORDS and len(w) > 1
    ]


def _rare_phone_list(seq: List[str]) -> List[str]:
    return [p for p in seq if p != "#" and p not in _COMMON_PHONES]


def ending_rarity(rhyme_part: Optional[str]) -> float:
    """How unusual an ending is from its phones alone.

    EH1 S T ("dress'd", "breast", "pressed") is all common phones, so it is
    an expected ending. An ending that contains a rare phone is not.
    """
    phones = [
        re.sub(r"[0-2]", "", p)
        for p in str(rhyme_part or "").split()
        if p
    ]
    if not phones:
        return 0.5
    rare = sum(1 for p in phones if p not in _COMMON_PHONES)
    if rare <= 0:
        return 0.25
    if rare == 1:
        return 0.6
    return 0.9


def bump_keeps_candidate(bump: float) -> bool:
    """A repeated word or a rhyme does not skip the phonetic floor."""
    return False


def sound_match_bump(query: Mapping, candidate_text: str) -> float:
    """Positive lift for a live Sound hit. Length is not a factor."""
    q_words = _content_words(str(query.get("text") or ""))
    c_words = _content_words(candidate_text)
    q_set = set(q_words)
    c_set = set(c_words)
    shared = q_set & c_set
    denom = max(1, min(len(q_set) or 1, len(c_set) or 1))
    word_share = (len(shared) / denom) if shared else 0.0
    rhyme_word = q_words[-1] if q_words else ""
    rhyme_word_hit = 1.0 if rhyme_word and rhyme_word in c_set else 0.0
    q_rhyme = get_rhyme_phones(q_words[-1]) if q_words else None
    c_rhyme = get_rhyme_phones(c_words[-1]) if c_words else None
    rhyme_class = 1.0 if q_rhyme and c_rhyme and q_rhyme == c_rhyme else 0.0
    bump = (
        _RHYME_WORD_BUMP * rhyme_word_hit
        + _WORD_SHARE_BUMP * word_share
        + _RHYME_CLASS_BUMP * rhyme_class
    )
    return float(min(_BUMP_CAP, max(0.0, bump)))


def rare_phone_overlap(query: Mapping, candidate_text: str) -> float:
    """Share of the query's uncommon phones that also appear in the candidate."""
    q_seq = list(query.get("phone_seq") or [])
    if not q_seq and query.get("text"):
        q_seq = content_phone_sequence(str(query.get("text") or ""))
    q_rare = _rare_phone_list(q_seq)
    if not q_rare:
        return 0.0
    c_set = set(_rare_phone_list(content_phone_sequence(candidate_text)))
    if not c_set:
        return 0.0
    return sum(1 for p in q_rare if p in c_set) / len(q_rare)


def end_rhyme_grade(query: Mapping, candidate_text: str) -> float:
    """Exact or near rhyme of the two line-endings. Assonance is not admission."""
    q_words = _content_words(str(query.get("text") or ""))
    c_words = _content_words(candidate_text)
    if not q_words or not c_words:
        return 0.0
    q_part = query.get("rhyme_part") or get_rhyme_phones(q_words[-1])
    return rhyme_grade(q_part, get_rhyme_phones(c_words[-1]))


def cheap_sound_priority(query: Mapping, candidate_text: str) -> float:
    """Who may reach the full phonetic score.

    Length is ignored. Uncommon phones lead. A shared word or a rhyme can
    still enter, but it stays behind a stronger phone match, so the shortlist
    cannot fill with every line that ends in "-est" or repeats one word.
    """
    bump = sound_match_bump(query, candidate_text)
    rare = rare_phone_overlap(query, candidate_text)
    if bump <= 0.0 and rare < _RARE_PHONE_FLOOR:
        return 0.0
    if rare < _RARE_PHONE_FLOOR:
        return float(min(0.19, 0.05 + bump))
    return float(min(1.0, 0.85 * rare + bump))


def _line_tape_channel_scores(
    query: Mapping[str, Any],
    candidate_text: str,
    *,
    query_feet: Optional[List] = None,
    candidate_feet: Optional[List] = None,
    candidate_meter: Optional[str] = None,
    query_line: Optional[Mapping[str, Any]] = None,
    candidate_line: Optional[Mapping[str, Any]] = None,
    scansion_prior: Optional[Mapping[str, Any]] = None,
) -> Dict[str, float]:
    """
    Line Tape kinship channels missing from the CMU phone blend.

    Uses desk ``contour`` / ``phenomena`` / ``feet`` when present; otherwise
    ``training.sound_tape.line_tape`` falls back to predicted breaks /
    demotions on unannotated text. Returns zeros if tape is unavailable.
    """
    empty = {
        "demotions": 0.0,
        "contour": 0.0,
        "caesura": 0.0,
        "enjambment": 0.0,
    }
    try:
        from training.sound_tape import line_tape, tape_overlap
    except Exception:
        return empty

    def _merge_side(
        base: Optional[Mapping[str, Any]],
        *,
        text: str,
        feet: Optional[List],
        meter: Optional[str],
        fallback: Optional[Mapping[str, Any]] = None,
    ) -> dict:
        out: dict = {}
        for src in (fallback, base):
            if not src:
                continue
            for key in (
                "id",
                "text",
                "meter",
                "feet",
                "contour",
                "line_contour",
                "phenomena",
                "caesura",
                "enjambment",
                "enjambed",
                "stress_notation",
                "words",
            ):
                if key in out and out[key] not in (None, "", [], {}):
                    continue
                if src.get(key) is not None:
                    out[key] = src.get(key)
        if text and not out.get("text"):
            out["text"] = text
        if feet is not None and not out.get("feet"):
            out["feet"] = feet
        if meter and not out.get("meter"):
            out["meter"] = meter
        return out

    q_side = _merge_side(
        query_line,
        text=str(query.get("text") or ""),
        feet=query_feet if query_feet is not None else query.get("feet"),
        meter=str(query.get("meter") or "") or None,
        fallback=query,
    )
    c_side = _merge_side(
        candidate_line,
        text=candidate_text,
        feet=candidate_feet,
        meter=candidate_meter,
    )
    try:
        ta = line_tape(q_side, scansion_prior=scansion_prior)
        tb = line_tape(c_side, scansion_prior=scansion_prior)
        ov = tape_overlap(ta, tb)
    except Exception:
        return empty
    return {
        "demotions": float(ov.get("demotions") or ov.get("demotion") or 0.0),
        "contour": float(ov.get("contour") or 0.0),
        "caesura": float(ov.get("caesura") or 0.0),
        "enjambment": float(ov.get("enjambment") or 0.0),
    }


_FOOT_STRESS = {
    "iamb": (0, 1),
    "trochee": (1, 0),
    "spondee": (1, 1),
    "pyrrhic": (0, 0),
    "anapest": (0, 0, 1),
    "dactyl": (1, 0, 0),
    "amphibrach": (0, 1, 0),
    "molossus": (1, 1, 1),
    "tribrach": (0, 0, 0),
}
_VOWEL_PHONE = re.compile(r"^([A-Z]+)([012])$")
_DESK_LINE_INDEX: Optional[Dict[str, Dict[str, Any]]] = None


def _norm_line_key(text: str) -> str:
    return " ".join(str(text or "").lower().split())


def _desk_line_index() -> Dict[str, Dict[str, Any]]:
    """Gold desk rows, keyed by line id and by normalized text. Read-only."""
    global _DESK_LINE_INDEX
    if _DESK_LINE_INDEX is not None:
        return _DESK_LINE_INDEX
    import json
    from pathlib import Path

    index: Dict[str, Dict[str, Any]] = {}
    root = Path(__file__).resolve().parent.parent
    for path in (
        root / "training" / "data" / "sound-corpus-7" / "annotated.jsonl",
        root / "sound_corpus.jsonl",
    ):
        if not path.exists():
            continue
        try:
            for raw in path.read_text(encoding="utf-8").splitlines():
                if not raw.strip():
                    continue
                row = json.loads(raw)
                if row.get("record_type") != "line":
                    continue
                lid = str(row.get("id") or "")
                key = _norm_line_key(str(row.get("text") or ""))
                if lid and f"id:{lid}" not in index:
                    index[f"id:{lid}"] = row
                if key and f"text:{key}" not in index:
                    index[f"text:{key}"] = row
        except Exception:
            continue
        if index:
            break
    _DESK_LINE_INDEX = index
    return index


def resolve_desk_line(
    text: str,
    line: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Attach desk words/feet when the caller only has a pair side or raw text."""
    row = dict(line) if isinstance(line, Mapping) else {}
    if row.get("words") and (row.get("feet") or not text):
        row.setdefault("text", text)
        return row
    index = _desk_line_index()
    gold = None
    lid = str(row.get("id") or "")
    if lid:
        gold = index.get(f"id:{lid}")
    if gold is None:
        gold = index.get(f"text:{_norm_line_key(text or row.get('text') or '')}")
    if not gold:
        row.setdefault("text", text)
        return row
    merged = dict(gold)
    for key, value in row.items():
        if value not in (None, "", [], {}):
            merged[key] = value
    if not row.get("words"):
        merged["words"] = gold.get("words")
    if not row.get("feet") and gold.get("feet"):
        merged["feet"] = gold.get("feet")
    merged["text"] = str(text or merged.get("text") or "")
    return merged


def _feet_stress_bits(feet: Optional[List]) -> List[int]:
    bits: List[int] = []
    rows = [
        f
        for f in (feet or [])
        if isinstance(f, Mapping) and not f.get("removed") and not f.get("synthetic")
    ]
    rows.sort(key=lambda f: int(f.get("position") or 0))
    for foot in rows:
        pattern = _FOOT_STRESS.get(str(foot.get("foot_type") or "").strip().lower())
        if pattern:
            bits.extend(pattern)
    return bits


def _align_bits(bits: List[int], n: int, text: str) -> List[int]:
    if n <= 0:
        return []
    if len(bits) == n:
        return list(bits)
    if len(bits) < n:
        tail = [1 if int(s) > 0 else 0 for s in get_metrical_stress_pattern(text)]
        pad = tail[len(bits) :] if len(tail) >= n else []
        while len(pad) < n - len(bits):
            pad.append(0)
        return list(bits) + pad[: n - len(bits)]
    return list(bits[:n])


def line_stress_bits(
    text: str,
    *,
    line: Optional[Mapping[str, Any]] = None,
    feet: Optional[List] = None,
    meter: Optional[str] = None,
    scansion_prior: Optional[Mapping[str, Any]] = None,
) -> List[int]:
    """Line stress from desk feet. Unmarked lines use the meter overlay, not raw CMU."""
    desk = resolve_desk_line(text, line)
    marked = _feet_stress_bits(
        feet if feet is not None else desk.get("feet")
    )
    if marked:
        return marked
    body = str(text or desk.get("text") or "")
    try:
        from training.scansion import predict_feet_for_line

        prior = scansion_prior if isinstance(scansion_prior, Mapping) else None
        by_form = (prior or {}).get("by_form") or {}
        follow = (prior or {}).get("follow") or {}
        form = "couplet" if "couplet" in by_form else None
        predicted = predict_feet_for_line(
            {
                "text": body,
                "meter": meter or desk.get("meter") or "iambic",
            },
            prior_by_pos=(by_form.get(form) if form else None),
            follow_by_pos=(follow.get(form) if form else None),
        )
        bits = _feet_stress_bits(predicted)
        if bits:
            return bits
    except Exception:
        pass
    return [1 if int(s) > 0 else 0 for s in get_metrical_stress_pattern(body)]


def _line_syllable_phones(text: str) -> List[List[str]]:
    syllables: List[List[str]] = []
    for word in _sound_words(text):
        phones = phones_for_word_safe(word)
        if not phones:
            continue
        current: List[str] = []
        seen_vowel = False
        for tok in phones.split():
            is_vowel = bool(_VOWEL_PHONE.match(tok))
            if is_vowel and seen_vowel:
                if current:
                    syllables.append(current)
                current = [tok]
            else:
                current.append(tok)
                if is_vowel:
                    seen_vowel = True
        if current:
            syllables.append(current)
    return syllables


def _desk_syllable_phones(line: Mapping[str, Any]) -> List[List[str]]:
    """CMU phones aligned to the desk syllable split, not raw dictionary nuclei."""
    if not (line.get("words") or []):
        return []
    try:
        from training.scansion import line_syllable_features
    except Exception:
        return []
    out: List[List[str]] = []
    for feat in line_syllable_features(line):
        out.append([str(tok) for tok in (feat.get("phones") or [])])
    return out


def _align_cmu_syllables(syllables: List[List[str]], n: int) -> List[List[str]]:
    if n <= 0 or not syllables:
        return syllables
    if len(syllables) == n:
        return syllables
    if len(syllables) > n:
        head = syllables[: n - 1]
        tail = [tok for group in syllables[n - 1 :] for tok in group]
        return head + [tail]
    return syllables + [[] for _ in range(n - len(syllables))]


def line_stress_phone_sequences(
    text: str,
    *,
    line: Optional[Mapping[str, Any]] = None,
    feet: Optional[List] = None,
    meter: Optional[str] = None,
    scansion_prior: Optional[Mapping[str, Any]] = None,
) -> Dict[str, List[str]]:
    """Phonemes on line-stressed syllables, kept in desk syllable order."""
    desk = resolve_desk_line(text, line)
    body = str(text or desk.get("text") or "")
    desk_syllables = _desk_syllable_phones(desk)
    syllables = desk_syllables or _line_syllable_phones(body)
    bits = line_stress_bits(
        body,
        line=desk,
        feet=feet if feet is not None else desk.get("feet"),
        meter=meter or desk.get("meter"),
        scansion_prior=scansion_prior,
    )
    vowels: List[str] = []
    consonants: List[str] = []
    if not syllables or not bits:
        return {"vowels": vowels, "consonants": consonants}
    if desk_syllables:
        # Desk syllable count is the line. Fit the stress tape to it.
        bits = _align_bits(bits, len(syllables), body)
    elif len(syllables) != len(bits):
        syllables = _align_cmu_syllables(syllables, len(bits))
        bits = _align_bits(bits, len(syllables), body)
    for stressed, syl in zip(bits, syllables):
        if not stressed:
            continue
        for tok in syl:
            match = _VOWEL_PHONE.match(tok)
            if match:
                vowels.append(match.group(1))
            else:
                consonants.append(re.sub(r"[0-2]$", "", tok))
    return {"vowels": vowels, "consonants": consonants}


def phone_sequence_score(left: List[str], right: List[str]) -> float:
    """Longest common subsequence over max length. Order is the match."""
    a = [str(x) for x in left if str(x)]
    b = [str(x) for x in right if str(x)]
    if not a or not b:
        return 0.0
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        row = dp[i]
        prev = dp[i - 1]
        ai = a[i - 1]
        for j in range(1, m + 1):
            if ai == b[j - 1]:
                row[j] = prev[j - 1] + 1
            else:
                row[j] = prev[j] if prev[j] >= row[j - 1] else row[j - 1]
    return float(dp[n][m] / max(n, m))


def phonetic_similarity(
    query: Dict,
    candidate_text: str,
    candidate_stress_notation: Optional[str] = None,
    candidate_syllables: Optional[int] = None,
    candidate_meter: Optional[str] = None,
    poetic: bool = False,
    sound_weights: Optional[Mapping[str, Any]] = None,
    rhyme_prior: Optional[Mapping[str, Any]] = None,
    query_feet: Optional[List] = None,
    candidate_feet: Optional[List] = None,
    sound_ranker: Optional[Mapping[str, Any]] = None,
    scansion_prior: Optional[Mapping[str, Any]] = None,
    return_parts: bool = False,
    defer_inline: bool = False,
    query_line: Optional[Mapping[str, Any]] = None,
    candidate_line: Optional[Mapping[str, Any]] = None,
) -> Any:
    """
    Composite sound similarity in [0, 1].

    Four families when weights are set: end-rhyme, internal-rhyme,
    shared phones (assonance/consonance), unique rhythm (not “both iambic”).

    ``defer_inline=True`` (Pass A / frame): leave assonance /
    consonance / internal out of the blend so they cannot admit hits.
    Parts still include ``inline_sound`` for a later Pass B re-rank.
    """
    cand_stress = _parse_stress_notation(candidate_stress_notation)
    if not cand_stress:
        cand_stress = get_stress_pattern(candidate_text)

    q_stress = query.get('stress_pattern') or _parse_stress_notation(query.get('stress_notation'))
    stress_score = _seq_similarity(q_stress, cand_stress)

    c_vowels = compute_vowel_pattern(candidate_text).tolist()
    vowel_score = _cosine_lists(query.get('vowel_pattern') or [0.0] * 10, c_vowels)
    stressed_vowel = 0.0
    q_text_early = str(query.get("text") or "")
    if q_text_early and candidate_text:
        try:
            from training.scansion import stressed_vowel_overlap, consonant_overlap

            stressed_vowel = float(stressed_vowel_overlap(q_text_early, candidate_text))
            vowel_score = 0.55 * vowel_score + 0.45 * stressed_vowel
            cons_overlap = float(consonant_overlap(q_text_early, candidate_text))
        except Exception:
            stressed_vowel = 0.0
            cons_overlap = 0.0
    else:
        cons_overlap = 0.0

    q_onsets = query.get('onset_phones') or []
    c_onsets = content_onset_phones(candidate_text)
    onset_score = _bag_overlap(
        {o: q_onsets.count(o) for o in set(q_onsets)},
        {o: c_onsets.count(o) for o in set(c_onsets)},
    ) if q_onsets and c_onsets else 0.0

    def _max_run(seq: List[str]) -> int:
        if not seq:
            return 0
        best = cur = 1
        for i in range(1, len(seq)):
            if seq[i] == seq[i - 1]:
                cur += 1
                best = max(best, cur)
            else:
                cur = 1
        return best

    q_run = _max_run(q_onsets)
    c_run = _max_run(c_onsets)
    q_dom = (max(q_onsets.count(o) for o in set(q_onsets)) / len(q_onsets)) if q_onsets else 0.0
    c_dom = (max(c_onsets.count(o) for o in set(c_onsets)) / len(c_onsets)) if c_onsets else 0.0
    cascade_mode = q_run >= 3
    cascade_hit = False
    same_dom = 0.0
    if cascade_mode:
        cascade = min(c_run / max(q_run, 1), 1.0) if q_run else 0.0
        dom_match = min(c_dom / q_dom, 1.0) if q_dom else 0.0
        q_top = max(set(q_onsets), key=q_onsets.count) if q_onsets else ""
        c_top = max(set(c_onsets), key=c_onsets.count) if c_onsets else ""
        same_dom = 1.0 if q_top and q_top == c_top else 0.0
        q_top_count = c_onsets.count(q_top) if q_top else 0
        # Real cascade: a run of 3, or at least 3 of the query's dominant onset.
        cascade_hit = (c_run >= 3) or (q_top_count >= 3 and same_dom >= 1.0)
        onset_score = 0.35 * onset_score + 0.25 * cascade + 0.25 * dom_match + 0.15 * same_dom

    q_bag = query.get('phone_bag') or {}
    c_bag = phone_bag(candidate_text)
    phone_score = _bag_overlap(q_bag, c_bag, weighted=True)

    q_seq = query.get('phone_seq') or []
    c_seq = content_phone_sequence(candidate_text)
    # Rarity-weighted: AH|N does not count the same as a rare pair.
    bigram_score = (
        _weighted_jaccard_bags(
            _phone_bigrams(q_seq), _phone_bigrams(c_seq), _bigram_rarity_weight
        )
        if q_seq and c_seq else 0.0
    )

    rare_q = [p for p in q_seq if p not in _COMMON_PHONES]
    if rare_q:
        c_set = set(c_seq)
        coverage = sum(1 for p in rare_q if p in c_set) / len(rare_q)
    else:
        coverage = phone_score

    q_rhyme = query.get('rhyme_part')
    q_text_for_rhyme = str(query.get("text") or "")
    q_content_parts = _content_rhyme_parts(q_text_for_rhyme)
    if q_content_parts:
        q_rhyme = q_content_parts[-1]
    c_words = _sound_words(candidate_text)
    c_content = [w for w in c_words if w not in _FUNCTION_WORDS and len(w) > 1]
    c_rhyme = get_rhyme_phones(c_words[-1]) if c_words else None
    if c_content:
        c_rhyme_content = get_rhyme_phones(c_content[-1])
        rhyme_score = max(
            rhyme_grade(q_rhyme, c_rhyme),
            rhyme_grade(q_rhyme, c_rhyme_content),
        )
    else:
        rhyme_score = rhyme_grade(q_rhyme, c_rhyme)

    repeat_score = 0.0
    q_repeat_counts = query.get('repeated_word_counts') or {}
    if not q_repeat_counts and query.get('repeated_words'):
        q_repeat_counts = {w: 3 for w in query.get('repeated_words') or []}
    if q_repeat_counts and c_content:
        best_repeat = 0.0
        for qw, qn in q_repeat_counts.items():
            stem = qw[:4] if len(qw) >= 4 else qw
            echoes = 0
            for cw in c_content:
                if cw == qw or (stem and len(cw) >= 4 and (cw.startswith(stem) or stem.startswith(cw[:4]))):
                    echoes += 1
            # 3+ echoes saturates; a single rhyming word is not a cascade.
            denom = max(3, min(int(qn), 6))
            best_repeat = max(best_repeat, min(echoes / denom, 1.0))
        repeat_score = best_repeat

    q_text = str(query.get("text") or "")
    internal_score = internal_rhyme_score(q_text, candidate_text) if q_text else 0.0

    # Unusual shared beat only. Same default iambs score 0.
    meter_family = unique_rhythm_score(
        q_stress or [],
        cand_stress or [],
        query_feet=query_feet if query_feet is not None else query.get("feet"),
        candidate_feet=candidate_feet,
        query_text=str(query.get("text") or ""),
        candidate_text=candidate_text,
        scansion_prior=scansion_prior,
    )

    rhyme_family = float(rhyme_score)
    rhyme_rarity = 1.0
    if rhyme_score >= 1.0 and q_rhyme:
        prior = rhyme_prior or {}
        rarity_map = prior.get("class_rarity") or {}
        if rarity_map:
            rhyme_rarity = float(rarity_map.get(q_rhyme, ending_rarity(q_rhyme)))
            rhyme_family = float(rhyme_score) * (0.52 + 0.48 * rhyme_rarity)
        else:
            # A perfect rhyme stays a rhyme. Rarity only trims the small
            # bonus below, so a common "-est" is not thrown out.
            rhyme_rarity = ending_rarity(q_rhyme)
            rhyme_family = float(rhyme_score)
    elif rhyme_score > 0.0:
        # Shared coda (near rhyme) or shared vowel (assonance), any words.
        rhyme_family = float(rhyme_score)
    partial_family = float(
        0.32 * bigram_score
        + 0.22 * coverage
        + 0.18 * onset_score
        + 0.14 * phone_score
        + 0.08 * vowel_score
        + 0.06 * repeat_score
    )
    inline_sound = float((internal_score + stressed_vowel + cons_overlap) / 3.0)
    # Pass A: measure the frame without letting mid-line chime admit candidates.
    blend_inline = 0.0 if defer_inline else inline_sound
    blend_internal = 0.0 if defer_inline else internal_score
    tape = _line_tape_channel_scores(
        query,
        candidate_text,
        query_feet=query_feet if query_feet is not None else query.get("feet"),
        candidate_feet=candidate_feet,
        candidate_meter=candidate_meter,
        query_line=query_line,
        candidate_line=candidate_line,
        scansion_prior=scansion_prior,
    )
    ranker_keys = set((sound_ranker or {}).get("feature_keys") or [])
    need_line_seq = bool(
        return_parts
        or "line_consonance" in ranker_keys
        or "line_assonance" in ranker_keys
    )
    line_consonance = 0.0
    line_assonance = 0.0
    if need_line_seq:
        q_line_phones = line_stress_phone_sequences(
            q_text_early or str(query.get("text") or ""),
            line=query_line,
            feet=query_feet if query_feet is not None else query.get("feet"),
            meter=str(query.get("meter") or "") or None,
            scansion_prior=scansion_prior,
        )
        c_line_phones = line_stress_phone_sequences(
            candidate_text,
            line=candidate_line,
            feet=candidate_feet,
            meter=candidate_meter,
            scansion_prior=scansion_prior,
        )
        line_consonance = phone_sequence_score(
            q_line_phones["consonants"], c_line_phones["consonants"]
        )
        line_assonance = phone_sequence_score(
            q_line_phones["vowels"], c_line_phones["vowels"]
        )
    parts = {
        "end_rhyme": float(rhyme_score),
        "internal_rhyme": float(internal_score),
        "assonance": float(stressed_vowel),
        "consonance": float(cons_overlap),
        "phone_bigram": float(bigram_score),
        "onset": float(onset_score),
        "phone_bag": float(phone_score),
        "vowel": float(vowel_score),
        "stressed_vowel": float(stressed_vowel),
        "repeat": float(repeat_score),
        "rare_coverage": float(coverage),
        "unique_rhythm": float(meter_family),
        # Line Tape tracks (desk contour/phenomena/feet when present).
        "demotions": float(tape.get("demotions") or 0.0),
        "contour": float(tape.get("contour") or 0.0),
        "caesura": float(tape.get("caesura") or 0.0),
        "enjambment": float(tape.get("enjambment") or 0.0),
        "line_consonance": float(line_consonance),
        "line_assonance": float(line_assonance),
        "rhyme_family": float(rhyme_family),
        "partial_family": float(partial_family),
        "inline_sound": inline_sound,
        "defer_inline": bool(defer_inline),
    }
    if return_parts:
        return parts
    if sound_ranker is not None:
        rank_parts = dict(parts)
        if defer_inline:
            rank_parts["inline_sound"] = 0.0
            rank_parts["internal_rhyme"] = 0.0
            rank_parts["assonance"] = 0.0
            rank_parts["consonance"] = 0.0
        return _score_sound_ranker(rank_parts, sound_ranker)

    if cascade_mode:
        score = _blend_with_weights(
            rhyme=rhyme_family,
            internal=blend_inline,
            partial=float(
                0.40 * onset_score
                + 0.30 * repeat_score
                + 0.18 * bigram_score
                + 0.12 * coverage
            ),
            meter=meter_family,
            weights=sound_weights,
        )
        if not cascade_hit and repeat_score < 0.5:
            score *= 0.2
        elif not cascade_hit:
            score *= 0.45
    elif poetic:
        if defer_inline and sound_weights is None:
            # Perfect, near (shared coda), and assonance (shared vowel) all
            # enter the frame. Perfect stays above the other two.
            heard = max(rhyme_score, internal_score)
            rhyme_term = 1.0 if rhyme_score >= 1.0 else heard
            score = (
                0.26 * bigram_score
                + 0.14 * coverage
                + 0.14 * onset_score
                + 0.20 * rhyme_term
                + 0.10 * phone_score
                + 0.08 * vowel_score
                + 0.08 * meter_family
            )
        else:
            # Default poetic path uses DEFAULT_SOUND_WEIGHTS so prepare /
            # eval / live search share one mix (partial_phone now light).
            score = _blend_with_weights(
                rhyme=rhyme_family,
                internal=blend_inline,
                partial=partial_family,
                meter=meter_family,
                weights=sound_weights,
            )
    else:
        score = _blend_with_weights(
            rhyme=rhyme_family,
            internal=blend_internal,
            partial=partial_family,
            meter=meter_family,
            weights=sound_weights,
        )

    # Demand real phonetic evidence — shared the/and/man inventory is not enough.
    evidence = max(bigram_score, coverage if rare_q else 0.0, onset_score if cascade_mode else onset_score * 0.35)
    if cascade_mode:
        if not cascade_hit and repeat_score < 0.5:
            score *= 0.5
    elif poetic:
        distinctive = max(
            rhyme_score,
            0.0 if defer_inline else internal_score,
            bigram_score,
            onset_score,
            coverage if rare_q else 0.0,
        )
        if distinctive < 0.22:
            score *= 0.35
        if (
            bigram_score < 0.10
            and rhyme_score < NEAR_RHYME_GRADE
            and internal_score < ASSONANCE_RHYME_GRADE
            and (defer_inline or internal_score < 0.45)
        ):
            score *= 0.55
    else:
        # A near rhyme or an assonance is evidence. Do not throw it out
        # because the rest of the line does not share a phone run.
        if bigram_score < 0.12 and rhyme_score < NEAR_RHYME_GRADE and internal_score < ASSONANCE_RHYME_GRADE:
            score *= 0.45
        if evidence < 0.18 and rhyme_score < NEAR_RHYME_GRADE and internal_score < ASSONANCE_RHYME_GRADE:
            score *= 0.4
        if rare_q and coverage < 0.25 and rhyme_score < 0.5:
            score *= 0.5
    if rhyme_score >= 1.0 and (not cascade_mode or cascade_hit):
        prior = rhyme_prior or {}
        if prior.get("class_rarity"):
            # Chicago table: expected chime stays small, a rare class stays larger.
            bump = 0.04 + 0.08 * float(rhyme_rarity)
        else:
            # A perfect rhyme outranks a shared coda or a shared vowel.
            bump = 0.18
        score = min(1.0, score + bump)
    elif max(rhyme_score, internal_score) >= ASSONANCE_RHYME_GRADE and (
        not cascade_mode or cascade_hit
    ):
        # Shared coda or shared vowel, at the end or against the rhyme word.
        # Below a perfect rhyme, above an unrelated line.
        score = min(1.0, score + 0.25 * max(rhyme_score, internal_score))

    return float(max(0.0, min(1.0, score)))


def _base_phones(word: str) -> List[str]:
    phones = phones_for_word_safe(word)
    if not phones:
        return []
    return [re.sub(r"[0-2]", "", p) for p in phones.split()]


def _onset_phone(word: str) -> Optional[str]:
    seq = _base_phones(word)
    return seq[0] if seq else (word[0].upper() if word else None)


_NEAR_VOWELS = {
    "AO": "AW", "AW": "AW", "AA": "AW", "AE": "AW", "AH": "AH",
    "OW": "OW", "UW": "UW", "UH": "UW",
    "EY": "EY", "EH": "EH", "IY": "IY", "IH": "IH",
    "AY": "AY", "OY": "OY", "ER": "ER",
}


def _vowel_class(phone: Optional[str]) -> Optional[str]:
    if not phone:
        return None
    base = re.sub(r"[0-2]", "", phone)
    return _NEAR_VOWELS.get(base)


def _rhyme_class(word: str) -> Optional[str]:
    rh = get_rhyme_phones(word)
    if not rh:
        return None
    parts = [re.sub(r"[0-2]", "", p) for p in rh.split()]
    return " ".join(_vowel_class(p) or p for p in parts)


def name_units_from_query(query: str) -> List[str]:
    """
    Same span policy as scriblerus_search.name_spans_from_query:
    a short distinctive query is one name; also echo 2-part compounds.
    """
    try:
        import scriblerus_search
        return list(scriblerus_search.distinctive_query_tokens(query))
    except Exception:
        pass
    # Import-fail fallback: same rule as scriblerus_search — hyphens only.
    chunks = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)+|[a-z0-9]+", (query or "").lower())
    return [c for c in chunks if "-" in c]


def _part_echoes(query_part: str, cand_part: str) -> bool:
    """One name-part vs one spoken word: exact, stem, or onset + vowel class."""
    qp, tp = query_part.lower(), cand_part.lower()
    if qp == tp:
        return True
    if len(qp) >= 3 and (tp.startswith(qp) or qp.startswith(tp)):
        return True
    if _onset_phone(qp) != _onset_phone(tp):
        return False
    q_vs = [_vowel_class(p) for p in _base_phones(qp) if _vowel_class(p)]
    t_vs = [_vowel_class(p) for p in _base_phones(tp) if _vowel_class(p)]
    if not (q_vs and t_vs and q_vs[-1] == t_vs[-1]):
        return False
    qn, tn = len(_base_phones(qp)), len(_base_phones(tp))
    return bool(qn and tn and abs(qn - tn) <= 2)


def name_echo_score(query: str, candidate_text: str) -> float:
    """
    Multi-word name echo: consecutive words, in order.

    Full span (Ebn-Hai Paw-Waw as four beats) scores highest. An ordered
    compound (Paw-Waw / pow-wow) still counts. A single leftover syllable
    does not — that is what would make search unpalatable.
    """
    units = name_units_from_query(query)
    if not units:
        return 0.0

    hay = (candidate_text or "").lower()
    hay_compact = re.sub(r"[^a-z0-9]", "", hay)
    raw_words = [
        w for w in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", hay)
        if w not in _FUNCTION_WORDS and len(w) > 1
    ]
    atoms: List[str] = []
    for w in raw_words:
        atoms.extend(p for p in w.split("-") if p)

    best = 0.0
    units_sorted = sorted(units, key=lambda u: u.count("-"), reverse=True)
    for unit in units_sorted:
        compact = unit.replace("-", "")
        if unit.replace("-", " ") in hay or unit in hay or (
            len(compact) >= 6 and compact in hay_compact
        ):
            return 1.0

        q_parts = [p for p in unit.split("-") if p] if "-" in unit else [unit]
        n = len(q_parts)
        if not atoms:
            continue

        if n == 1:
            if any(_part_echoes(q_parts[0], a) and len(q_parts[0]) >= 5 for a in atoms):
                best = max(best, 0.86)
            continue

        # Ordered window over consecutive spoken words.
        for width in range(n, 1, -1):
            for start in range(0, len(q_parts) - width + 1):
                q_win = q_parts[start : start + width]
                for i in range(0, len(atoms) - width + 1):
                    c_win = atoms[i : i + width]
                    if all(_part_echoes(qp, cp) for qp, cp in zip(q_win, c_win)):
                        if width == n:
                            best = max(best, 0.96)
                        elif width >= 3:
                            best = max(best, 0.8)
                        else:
                            best = max(best, 0.68)

        # Compacted two-beat (powwow ≈ paw-waw)
        if n >= 2:
            for a in atoms:
                if "-" in a:
                    continue
                for j in range(len(q_parts) - 1):
                    pair = q_parts[j : j + 2]
                    q_seq: List[str] = []
                    for p in pair:
                        q_seq.extend(_base_phones(p))
                    t_seq = _base_phones(a)
                    if not (q_seq and t_seq) or abs(len(q_seq) - len(t_seq)) > 1:
                        continue
                    q_vs = [p for p in q_seq if _vowel_class(p)]
                    t_vs = [p for p in t_seq if _vowel_class(p)]
                    if (
                        _onset_phone(pair[0]) == (t_seq[0] if t_seq else None)
                        and q_vs
                        and t_vs
                        and all(_vowel_class(x) == _vowel_class(y) for x, y in zip(q_vs, t_vs))
                    ):
                        best = max(best, 0.68)

    return float(min(1.0, best))


def windowed_phonetic_match(
    query: Dict,
    candidate_text: str,
    candidate_stress_notation: Optional[str] = None,
    candidate_syllables: Optional[int] = None,
    candidate_meter: Optional[str] = None,
    allow_windows: bool = False,
    poetic: bool = False,
    sound_weights: Optional[Mapping[str, Any]] = None,
    rhyme_prior: Optional[Mapping[str, Any]] = None,
    sound_ranker: Optional[Mapping[str, Any]] = None,
    scansion_prior: Optional[Mapping[str, Any]] = None,
    defer_inline: bool = False,
    query_feet: Optional[List] = None,
    candidate_feet: Optional[List] = None,
    query_line: Optional[Mapping[str, Any]] = None,
    candidate_line: Optional[Mapping[str, Any]] = None,
) -> tuple[float, str]:
    """
    Score the whole candidate. Windowing is only for name-in-paragraph
    queries; verse/cascade lines must not cherry-pick a lucky prose slice.
    """
    text = candidate_text or ""
    whole = phonetic_similarity(
        query,
        text,
        candidate_stress_notation=candidate_stress_notation,
        candidate_syllables=candidate_syllables,
        candidate_meter=candidate_meter,
        poetic=poetic,
        sound_weights=sound_weights,
        rhyme_prior=rhyme_prior,
        query_feet=query_feet,
        candidate_feet=candidate_feet,
        sound_ranker=sound_ranker,
        scansion_prior=scansion_prior,
        defer_inline=defer_inline,
        query_line=query_line,
        candidate_line=candidate_line,
    )
    if not allow_windows:
        return float(whole), text

    matches = list(re.finditer(_SOUND_WORD_PATTERN, text.lower()))
    q_words = max(2, int(query.get("syllable_count") or 4) // 2)
    window = max(6, min(24, q_words * 4))
    if len(matches) <= window + 2:
        return float(whole), text

    best = whole
    best_span = text
    step = max(2, window // 2)
    for i in range(0, len(matches) - window + 1, step):
        chunk = " ".join(m.group() for m in matches[i : i + window])
        score = phonetic_similarity(
            query,
            chunk,
            poetic=poetic,
            sound_weights=sound_weights,
            rhyme_prior=rhyme_prior,
            sound_ranker=sound_ranker,
            scansion_prior=scansion_prior,
            defer_inline=defer_inline,
        )
        if score > best:
            best = score
            best_span = text[matches[i].start() : matches[i + window - 1].end()]
        if best >= 0.98:
            break
    return float(best), best_span


def windowed_phonetic_similarity(
    query: Dict,
    candidate_text: str,
    candidate_stress_notation: Optional[str] = None,
    candidate_syllables: Optional[int] = None,
    candidate_meter: Optional[str] = None,
    sound_weights: Optional[Mapping[str, Any]] = None,
) -> float:
    score, _ = windowed_phonetic_match(
        query,
        candidate_text,
        candidate_stress_notation=candidate_stress_notation,
        candidate_syllables=candidate_syllables,
        candidate_meter=candidate_meter,
        sound_weights=sound_weights,
    )
    return score


def find_rhymes(word: str, limit: int = 10) -> List[str]:
    """Find words that rhyme with the given word."""
    return pronouncing.rhymes(word.lower())[:limit]


def lines_rhyme(line1: str, line2: str) -> bool:
    """Check if two lines rhyme (based on final word)."""
    words1 = _sound_words(line1)
    words2 = _sound_words(line2)
    
    if not words1 or not words2:
        return False
    
    rhyme1 = get_rhyme_phones(words1[-1])
    rhyme2 = get_rhyme_phones(words2[-1])
    
    return rhyme1 is not None and rhyme1 == rhyme2


if __name__ == "__main__":
    # Test the analyzer
    test_lines = [
        "To err is human, to forgive divine",
        "The proper study of mankind is man",
        "A little learning is a dangerous thing"
    ]
    
    print("=" * 70)
    print("PHONETIC VECTOR COMPARISON")
    print("=" * 70)
    
    for line in test_lines:
        print(f"\n📝 {line}")
        
        # Summary features only
        analysis_summary = analyze_prosody(line, include_phoneme_sequence=False)
        print(f"  Summary vector: {analysis_summary['vector_dim']}-dim")
        
        # Full phonetic encoding
        analysis_full = analyze_prosody(line, include_phoneme_sequence=True)
        print(f"  Full phonetic vector: {analysis_full['vector_dim']}-dim")
        
        print(f"  Syllables: {analysis_full['syllable_count']}")
        print(f"  Stress: {analysis_full['stress_notation']}")
        print(f"  Meter: {analysis_full['meter']}")
        print(f"  Alliteration: {analysis_full['alliteration_score']:.2f}")
        print(f"  Vowel pattern (top 3): ", end="")
        
        # Show top vowel types
        vowel_names = ['IY', 'IH', 'EY', 'EH', 'AE', 'AA', 'AO', 'OW', 'UH', 'UW']
        vowel_counts = list(zip(vowel_names, analysis_full['vowel_pattern']))
        vowel_counts.sort(key=lambda x: x[1], reverse=True)
        print(", ".join([f"{v}:{c:.2f}" for v, c in vowel_counts[:3]]))
