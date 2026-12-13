# pip install cmudict g2p_en --break-system-packages
# python3 -c "import nltk; nltk.download('averaged_perceptron_tagger_eng')"
# python3 annotate_prosody.py prosody_seed.jsonl prosody_seed.annotated.jsonl
#
# TRAINING PIPELINE — Step 1 (after ScansionDesk Create Dataset export).
# Next: python -m training.pipeline build <annotated>.jsonl --out training/out/
# Full map: training/pipeline.py module docstring.

"""
Runs a jsonl of line/link prosody records through CMUdict (with a g2p_en
fallback for out-of-vocabulary words) and adds a computed phonemic
transcription alongside whatever was hand-annotated.

It never overwrites your original `phonemes` field or your hand-tagged
`feet` / `phenomena`. It adds:
  - computed_phonemes: word-by-word ARPABET from CMUdict/g2p_en
  - oov_words: words that weren't in CMUdict and needed the neural fallback
    (lower confidence — check these by ear)

Note: there's no automatic flag comparing computed stress to your `feet`
count. CMUdict gives dictionary-level word stress, and in running verse
function words keep that dictionary stress even when the meter demotes
them -- so a naive stressed-syllable-vs-feet-count comparison flags nearly
everything and isn't trustworthy. Use `computed_phonemes` as a reference
to check by ear, not as a pass/fail signal.

Usage:
    python3 annotate_prosody.py prosody_seed.jsonl prosody_seed.annotated.jsonl
"""

import sys
import json
import re
import cmudict
from g2p_en import G2p

CMU = cmudict.dict()
G2P = G2p()


def clean_word(w: str) -> str:
    return re.sub(r"[^a-zA-Z']", "", w).lower()


def phonemes_for_word(word: str):
    """Return (phoneme_list, is_oov) for one word."""
    key = clean_word(word)
    if not key:
        return [], False
    if key in CMU:
        return CMU[key][0], False
    # fallback: run g2p on just this word, strip any stray spaces it emits
    raw = G2P(word)
    phones = [
        token
        for item in raw
        for token in str(item).split()
        if token
    ]
    return phones, True


def annotate_line(record: dict) -> dict:
    text = record.get("text", "")
    words = text.split()
    all_phones = []
    oov = []

    for w in words:
        phones, is_oov = phonemes_for_word(w)
        if is_oov:
            oov.append(clean_word(w))
        all_phones.extend(phones)

    record["computed_phonemes"] = " ".join(all_phones)
    record["oov_words"] = oov

    return record


def main(in_path: str, out_path: str):
    n_lines = 0
    n_oov = 0

    with open(in_path, "r", encoding="utf-8") as fin, \
         open(out_path, "w", encoding="utf-8") as fout:
        for raw_line in fin:
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            record = json.loads(raw_line)

            if record.get("record_type") == "line":
                record = annotate_line(record)
                n_lines += 1
                if record["oov_words"]:
                    n_oov += 1

            fout.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Processed {n_lines} line records")
    print(f"  {n_oov} contained at least one OOV word (used g2p_en fallback -- check these by ear)")
    print(f"Wrote: {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python3 annotate_prosody.py <input.jsonl> <output.jsonl>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])