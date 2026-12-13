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
    }
    if w in special:
        return special[w]
    if w.endswith("'d") and len(w) > 2:
        return w[:-2] + "ed"
    return w.replace("'", "")


# Initialize pyphen for syllable detection
dic = pyphen.Pyphen(lang='en_US')


# Default mix when no training round is active.
# Old 3-key rounds (no internal_rhyme key) keep internal at 0 so they do not
# silently pick up this default.
DEFAULT_SOUND_WEIGHTS: Dict[str, float] = {
    "rhyme": 40.0,
    "internal_rhyme": 25.0,
    "partial_phone": 20.0,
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


def count_syllables(word: str) -> int:
    """Count syllables in a word using multiple methods."""
    word = _pronunciation_spelling(word)
    # Try CMU dictionary first (most accurate for English)
    phones_list = pronouncing.phones_for_word(word.lower())
    if phones_list:
        # Count stress markers (0, 1, 2) in phonemes
        return pronouncing.syllable_count(phones_list[0])
    
    # Fallback to pyphen
    hyphenated = dic.inserted(word)
    if hyphenated:
        return len(hyphenated.split('-'))
    
    # Last resort: vowel counting heuristic
    return max(1, len(re.findall(r'[aeiouy]+', word.lower())))


_FUNCTION_WORDS = {
    'a', 'an', 'the', 'and', 'or', 'but', 'of', 'to', 'in', 'on', 'at', 'for',
    'by', 'with', 'from', 'as', 'is', 'are', 'was', 'were', 'be', 'been', 'that',
    'this', 'his', 'her', 'its', 'their', 'our', 'my', 'your',
}


def approximate_phones(word: str) -> str:
    """Very rough grapheme→phoneme for OOV words so nonsense still has a sound shape."""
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
            'a': 'AE', 'e': 'EH', 'i': 'IH', 'o': 'AA', 'u': 'AH', 'y': 'Y',
            'b': 'B', 'c': 'K', 'd': 'D', 'f': 'F', 'g': 'G', 'h': 'HH',
            'j': 'JH', 'k': 'K', 'l': 'L', 'm': 'M', 'n': 'N', 'p': 'P',
            'r': 'R', 's': 'S', 't': 'T', 'v': 'V', 'w': 'W', 'x': 'K S',
            'z': 'Z',
        }
        out.append(single.get(ch, ''))
        i += 1
    phones = ' '.join(p for p in out if p)
    parts = phones.split()
    for j in range(len(parts) - 1, -1, -1):
        if parts[j] in {
            'AA', 'AE', 'AH', 'AO', 'AW', 'AY', 'EH', 'ER', 'EY',
            'IH', 'IY', 'OW', 'OY', 'UH', 'UW',
        }:
            parts[j] = parts[j] + '1'
            break
    return ' '.join(parts)


def phones_for_word_safe(word: str) -> Optional[str]:
    return _phones_for_word_cached(_pronunciation_spelling(word))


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
    phones_list = pronouncing.phones_for_word(word)
    if phones_list:
        return phones_list[0]
    approx = approximate_phones(word)
    return approx or None


def get_stress_pattern(text: str) -> List[int]:
    """
    Extract stress pattern from text.
    Returns list of stress values: 0 (unstressed), 1 (primary), 2 (secondary)
    """
    words = _sound_words(text)
    stress_pattern = []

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
    
    # Count transitions
    unstressed_to_stressed = 0
    stressed_to_unstressed = 0
    
    for i in range(len(stress_pattern) - 1):
        if stress_pattern[i] == 0 and stress_pattern[i + 1] > 0:
            unstressed_to_stressed += 1
        elif stress_pattern[i] > 0 and stress_pattern[i + 1] == 0:
            stressed_to_unstressed += 1
    
    # Classify based on predominant pattern
    if unstressed_to_stressed > stressed_to_unstressed * 1.5:
        return 'iambic'  # u / u / u /
    elif stressed_to_unstressed > unstressed_to_stressed * 1.5:
        return 'trochaic'  # / u / u / u
    elif len(stress_pattern) >= 3:
        # Check for three-syllable patterns
        triplets = [tuple(stress_pattern[i:i+3]) for i in range(len(stress_pattern) - 2)]
        anapestic_count = sum(1 for t in triplets if t == (0, 0, 1) or t == (0, 0, 2))
        dactylic_count = sum(1 for t in triplets if t == (1, 0, 0) or t == (2, 0, 0))
        
        if anapestic_count > len(triplets) * 0.4:
            return 'anapestic'  # u u /
        elif dactylic_count > len(triplets) * 0.4:
            return 'dactylic'  # / u u
    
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
    """
    a = _content_rhyme_parts(text_a)
    b = _content_rhyme_parts(text_b)
    if len(a) < 2 and len(b) < 2:
        return 0.0
    a_mid, b_mid = a[:-1], b[:-1]
    a_all, b_all = set(a), set(b)
    a_mid_set, b_mid_set = set(a_mid), set(b_mid)
    # A mid-word matching anything in the other line (including its end).
    cross = (a_mid_set & b_all) | (b_mid_set & a_all)
    if not cross and not (a_mid_set & b_mid_set):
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


def _jaccard_bags(a: Dict[str, int], b: Dict[str, int]) -> float:
    if not a or not b:
        return 0.0
    keys = set(a) | set(b)
    inter = sum(min(a.get(k, 0), b.get(k, 0)) for k in keys)
    union = sum(max(a.get(k, 0), b.get(k, 0)) for k in keys)
    return inter / union if union else 0.0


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
    bigram_score = (
        _jaccard_bags(_phone_bigrams(q_seq), _phone_bigrams(c_seq))
        if q_seq and c_seq else 0.0
    )

    rare_q = [p for p in q_seq if p not in _COMMON_PHONES]
    if rare_q:
        c_set = set(c_seq)
        coverage = sum(1 for p in rare_q if p in c_set) / len(rare_q)
    else:
        coverage = phone_score

    q_rhyme = query.get('rhyme_part')
    c_words = _sound_words(candidate_text)
    c_content = [w for w in c_words if w not in _FUNCTION_WORDS and len(w) > 1]
    c_rhyme = get_rhyme_phones(c_words[-1]) if c_words else None
    if c_content:
        c_rhyme_content = get_rhyme_phones(c_content[-1])
        rhyme_score = 1.0 if (
            q_rhyme and (
                (c_rhyme and q_rhyme == c_rhyme) or
                (c_rhyme_content and q_rhyme == c_rhyme_content)
            )
        ) else 0.0
    else:
        rhyme_score = 1.0 if (q_rhyme and c_rhyme and q_rhyme == c_rhyme) else 0.0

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
            rhyme_rarity = float(rarity_map.get(q_rhyme, 0.75))
            rhyme_family = float(rhyme_score) * (0.52 + 0.48 * rhyme_rarity)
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
        if sound_weights is not None:
            score = _blend_with_weights(
                rhyme=rhyme_family,
                internal=blend_inline,
                partial=partial_family,
                meter=meter_family,
                weights=sound_weights,
            )
        elif defer_inline:
            # Redistribute the usual 0.16 inline slot into frame cues.
            score = (
                0.26 * bigram_score
                + 0.14 * coverage
                + 0.14 * onset_score
                + 0.20 * rhyme_score
                + 0.10 * phone_score
                + 0.08 * vowel_score
                + 0.08 * meter_family
            )
        else:
            score = (
                0.22 * bigram_score
                + 0.12 * coverage
                + 0.12 * onset_score
                + 0.16 * rhyme_score
                + 0.16 * inline_sound
                + 0.08 * phone_score
                + 0.06 * vowel_score
                + 0.08 * meter_family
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
            and rhyme_score < 1.0
            and (defer_inline or internal_score < 0.45)
        ):
            score *= 0.55
    else:
        if bigram_score < 0.12:
            score *= 0.45
        if evidence < 0.18:
            score *= 0.4
        if rare_q and coverage < 0.25:
            score *= 0.5
    if rhyme_score >= 1.0 and (not cascade_mode or cascade_hit):
        # Expected chime: small bump; rare anomaly: larger bump.
        bump = 0.04 + 0.08 * float(rhyme_rarity)
        score = min(1.0, score + bump)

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
        sound_ranker=sound_ranker,
        scansion_prior=scansion_prior,
        defer_inline=defer_inline,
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
