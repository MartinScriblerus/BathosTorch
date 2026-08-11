"""
Prosody analysis for poetry lines.
Extracts phonetic, rhythmic, and metrical features for sound-based search.
"""

import pronouncing
import pyphen
import re
from typing import Dict, List, Optional
import numpy as np


# Initialize pyphen for syllable detection
dic = pyphen.Pyphen(lang='en_US')


def count_syllables(word: str) -> int:
    """Count syllables in a word using multiple methods."""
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


def get_stress_pattern(text: str) -> List[int]:
    """
    Extract stress pattern from text.
    Returns list of stress values: 0 (unstressed), 1 (primary), 2 (secondary)
    """
    words = re.findall(r'\b\w+\b', text.lower())
    stress_pattern = []
    
    for word in words:
        phones_list = pronouncing.phones_for_word(word)
        if phones_list:
            # Extract stress markers from phonemes
            phones = phones_list[0]
            stresses = [int(c) for c in phones if c.isdigit()]
            stress_pattern.extend(stresses)
        else:
            # Unknown word: assume unstressed syllables
            syllables = count_syllables(word)
            stress_pattern.extend([0] * syllables)
    
    return stress_pattern


def get_stress_notation(text: str) -> str:
    """Get stress pattern as compact string notation (e.g., '1/0/1/0/1')."""
    pattern = get_stress_pattern(text)
    return '/'.join(map(str, pattern))


def get_rhyme_phones(word: str) -> Optional[str]:
    """Get the rhyming part (phonemes from primary stress to end)."""
    phones_list = pronouncing.phones_for_word(word.lower())
    if phones_list:
        return pronouncing.rhyming_part(phones_list[0])
    return None


def get_final_phoneme(text: str) -> str:
    """Get the final phoneme of the last word (for rhyme detection)."""
    words = re.findall(r'\b\w+\b', text.lower())
    if not words:
        return ""
    
    last_word = words[-1]
    phones_list = pronouncing.phones_for_word(last_word)
    if phones_list:
        return phones_list[0]
    return ""


def detect_alliteration(text: str) -> float:
    """
    Detect alliteration intensity (0.0 to 1.0).
    Returns proportion of consecutive words starting with same sound.
    """
    words = re.findall(r'\b\w+\b', text.lower())
    if len(words) < 2:
        return 0.0
    
    matches = 0
    for i in range(len(words) - 1):
        # Simple check: same first letter
        if words[i][0] == words[i + 1][0]:
            matches += 1
    
    return matches / (len(words) - 1)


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
    Convert a single CMU phoneme to a feature vector.
    CMU phonemes: vowels (AA, AE, AH, etc.) + consonants (B, CH, D, etc.)
    Returns 5-dim vector: [is_vowel, is_consonant, is_stressed, frontness, height]
    """
    # Strip stress markers
    base_phone = re.sub(r'[0-2]', '', phoneme)
    stress = int(phoneme[-1]) if phoneme[-1].isdigit() else 0
    
    # Vowel categories (simplified IPA-style features)
    vowels = {
        'AA': [1, 0, 0.5, 0.8],  # [is_vowel, frontness, height, roundness]
        'AE': [1, 0, 0.2, 0.2],
        'AH': [1, 0, 0.5, 0.5],
        'AO': [1, 0, 0.8, 0.8],
        'AW': [1, 0, 0.4, 0.3],
        'AY': [1, 0, 0.3, 0.4],
        'EH': [1, 0, 0.3, 0.4],
        'ER': [1, 0, 0.5, 0.5],
        'EY': [1, 0, 0.2, 0.3],
        'IH': [1, 0, 0.2, 0.6],
        'IY': [1, 0, 0.1, 0.8],
        'OW': [1, 0, 0.7, 0.7],
        'OY': [1, 0, 0.6, 0.6],
        'UH': [1, 0, 0.8, 0.7],
        'UW': [1, 0, 0.9, 0.8],
    }
    
    if base_phone in vowels:
        return np.array([1, 0, stress/2.0] + vowels[base_phone][1:], dtype=np.float32)
    else:
        # Consonant: [is_vowel=0, is_consonant=1, stress, manner, place]
        # Simplified consonant features
        return np.array([0, 1, 0, 0.5, 0.5, 0.5], dtype=np.float32)


def get_phoneme_sequence_vector(text: str, max_phonemes: int = 20) -> np.ndarray:
    """
    Create a vector encoding the full phoneme sequence.
    Returns flattened vector of phoneme features (20 phonemes × 6 features = 120-dim)
    """
    words = re.findall(r'\b\w+\b', text.lower())
    all_phonemes = []
    
    for word in words:
        phones_list = pronouncing.phones_for_word(word)
        if phones_list:
            phonemes = phones_list[0].split()
            all_phonemes.extend(phonemes)
    
    # Convert each phoneme to features
    phoneme_vectors = []
    for phoneme in all_phonemes[:max_phonemes]:
        phoneme_vectors.append(phoneme_to_features(phoneme))
    
    # Pad to max_phonemes
    while len(phoneme_vectors) < max_phonemes:
        phoneme_vectors.append(np.zeros(6, dtype=np.float32))
    
    return np.concatenate(phoneme_vectors)


def compute_vowel_pattern(text: str) -> np.ndarray:
    """
    Extract vowel pattern for assonance detection.
    Returns 10-dim vector counting each major vowel type.
    """
    words = re.findall(r'\b\w+\b', text.lower())
    vowel_counts = {
        'IY': 0, 'IH': 0, 'EY': 0, 'EH': 0, 'AE': 0,
        'AA': 0, 'AO': 0, 'OW': 0, 'UH': 0, 'UW': 0
    }
    
    for word in words:
        phones_list = pronouncing.phones_for_word(word)
        if phones_list:
            phonemes = phones_list[0].split()
            for ph in phonemes:
                base = re.sub(r'[0-2]', '', ph)
                if base in vowel_counts:
                    vowel_counts[base] += 1
    
    # Normalize by total vowels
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
    syllable_count = sum(count_syllables(w) for w in re.findall(r'\b\w+\b', text))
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
    words = re.findall(r'\b\w+\b', text.lower())
    
    return {
        'syllable_count': sum(count_syllables(w) for w in re.findall(r'\b\w+\b', text)),
        'stress_pattern': stress_pattern,
        'stress_notation': get_stress_notation(text),
        'meter': classify_meter(stress_pattern),
        'alliteration_score': detect_alliteration(text),
        'final_phoneme': get_final_phoneme(text),
        'rhyme_part': get_rhyme_phones(words[-1]) if words else None,
        'vowel_pattern': compute_vowel_pattern(text).tolist(),
        'prosody_vector': create_prosody_vector(text, include_phoneme_sequence).tolist(),
        'vector_dim': len(create_prosody_vector(text, include_phoneme_sequence))
    }


def find_rhymes(word: str, limit: int = 10) -> List[str]:
    """Find words that rhyme with the given word."""
    return pronouncing.rhymes(word.lower())[:limit]


def lines_rhyme(line1: str, line2: str) -> bool:
    """Check if two lines rhyme (based on final word)."""
    words1 = re.findall(r'\b\w+\b', line1.lower())
    words2 = re.findall(r'\b\w+\b', line2.lower())
    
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
