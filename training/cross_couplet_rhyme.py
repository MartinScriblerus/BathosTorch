"""Cross-couplet rhyme versus sense, on canonical exploratory lines.

The reserved fifth is not loaded. Sound, in every report from this file, is
the end word only. Slant rhyme, eye rhyme, interior rhyme, alliteration,
assonance, stress, and meter are not computed.

Declared before any cosine in this design is read. The sound effect is
supported only if, for R1 and for R2, the matched effect has a poem-group
interval above zero and a standardized effect of at least 0.05, and that
still holds with end-word similarity in the model, in the bottom tercile of
end-word similarity, with the Iliad left out, with no shared content word,
and above 95 percent of the word-type permutation nulls.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Optional

import numpy as np

MIN_EFFECT_SD = 0.05
N_BOOT = 1000
N_PERM = 1000
CROSS_CAP = 1000
CONTROLS_PER = 4
CONTROL_TRIES = 50
RUN_SEED = 18102026 + 46
REPRINT_COSINE = 0.95
REPRINT_JACCARD = 0.9
FAMILY_MIN = 20

SOUND_LIMIT = (
    "Sound here is the end word only. Slant rhyme, eye rhyme, interior rhyme, "
    "alliteration, assonance, stress, and meter are not computed."
)
CLOSING = (
    "What this design cannot answer: cross-couplet rhymes are coincidences, "
    "not the poets' choices; CMUdict mismatches period pronunciation; no sound "
    "features beyond the end word are computed. " + SOUND_LIMIT
)

_SUFFIXES = ("tion", "ness", "ing", "ed", "ly")
_IRREGULAR = (
    ("slay", "slays", "slew", "slain"),
    ("die", "dies", "died", "dying"),
    ("lead", "leads", "led"),
    ("feed", "feeds", "fed"),
    ("see", "sees", "saw", "seen"),
    ("go", "goes", "went", "gone"),
    ("be", "am", "is", "are", "was", "were", "been"),
    ("lie", "lies", "lay", "lain"),
    ("rise", "rises", "rose", "risen"),
    ("take", "takes", "took", "taken"),
    ("give", "gives", "gave", "given"),
    ("know", "knows", "knew", "known"),
    ("grow", "grows", "grew", "grown"),
    ("throw", "throws", "threw", "thrown"),
    ("draw", "draws", "drew", "drawn"),
    ("fly", "flies", "flew", "flown"),
    ("fall", "falls", "fell", "fallen"),
    ("write", "writes", "wrote", "written"),
    ("speak", "speaks", "spoke", "spoken"),
    ("break", "breaks", "broke", "broken"),
    ("choose", "chooses", "chose", "chosen"),
    ("wear", "wears", "wore", "worn"),
    ("bear", "bears", "bore", "borne", "born"),
    ("swear", "swears", "swore", "sworn"),
    ("tear", "tears", "tore", "torn"),
    ("steal", "steals", "stole", "stolen"),
    ("drive", "drives", "drove", "driven"),
    ("ride", "rides", "rode", "ridden"),
    ("hide", "hides", "hid", "hidden"),
    ("sing", "sings", "sang", "sung"),
    ("ring", "rings", "rang", "rung"),
    ("drink", "drinks", "drank", "drunk"),
    ("sink", "sinks", "sank", "sunk"),
    ("blow", "blows", "blew", "blown"),
    ("come", "comes", "came"),
    ("run", "runs", "ran"),
    ("do", "does", "did", "done"),
    ("say", "says", "said"),
    ("make", "makes", "made"),
    ("have", "has", "had"),
    ("leave", "leaves", "left"),
    ("keep", "keeps", "kept"),
    ("sleep", "sleeps", "slept"),
    ("meet", "meets", "met"),
    ("bleed", "bleeds", "bled"),
    ("breed", "breeds", "bred"),
    ("speed", "speeds", "sped"),
    ("find", "finds", "found"),
    ("bind", "binds", "bound"),
    ("stand", "stands", "stood"),
    ("hold", "holds", "held"),
    ("win", "wins", "won"),
    ("sit", "sits", "sat"),
    ("shoot", "shoots", "shot"),
    ("sell", "sells", "sold"),
    ("tell", "tells", "told"),
    ("buy", "buys", "bought"),
    ("fight", "fights", "fought"),
    ("seek", "seeks", "sought"),
    ("think", "thinks", "thought"),
    ("bring", "brings", "brought"),
    ("catch", "catches", "caught"),
    ("teach", "teaches", "taught"),
)


def _irregular_map() -> dict[str, frozenset[str]]:
    found: dict[str, frozenset[str]] = {}
    for group in _IRREGULAR:
        pack = frozenset(group)
        for word in pack:
            found[word] = pack
    return found


_IRREG = _irregular_map()
_FORM_CACHE: dict[str, frozenset[str]] = {}


def grammar_suffix(word: str) -> Optional[str]:
    """A shared -ed/-ing/-ly/-ness/-tion ending with a real stem. Not sound."""
    text = (word or "").lower()
    for suffix in _SUFFIXES:
        if text.endswith(suffix) and len(text) - len(suffix) >= 2:
            return suffix
    return None


def word_forms(word: str) -> frozenset[str]:
    from training.sound_sense_hypothesis import lemma_forms, rhyme_surface

    key = (word or "").lower()
    cached = _FORM_CACHE.get(key)
    if cached is not None:
        return cached
    surface = rhyme_surface(key)
    found = set(lemma_forms(surface))
    found.add(surface)
    found.add(key)
    extra = _IRREG.get(surface) or _IRREG.get(key)
    if extra:
        found.update(extra)
    if surface.endswith("ied") and len(surface) > 4:
        found.add(surface[:-3] + "y")
    if surface.endswith("ed") and len(surface) >= 5:
        found.add(surface[:-2])
        found.add(surface[:-2] + "e")
    if surface.endswith("ing") and len(surface) > 5:
        stem = surface[:-3]
        found.add(stem)
        found.add(stem + "e")
    pack = frozenset(found)
    _FORM_CACHE[key] = pack
    return pack


def same_lemma(left: str, right: str) -> bool:
    if not left or not right:
        return False
    if left == right:
        return True
    return bool(word_forms(left) & word_forms(right))


def grammar_pair(left: str, right: str) -> bool:
    """Identical word, same lemma, or the same grammatical suffix."""
    if not left or not right or left == right:
        return True
    if same_lemma(left, right):
        return True
    one = grammar_suffix(left)
    return one is not None and one == grammar_suffix(right)


def distance_bin(dist: int) -> Optional[int]:
    """Same-poem bins. A gap under 3 is inside the couplet neighborhood."""
    if dist < 3:
        return None
    if dist <= 6:
        return 0
    if dist <= 15:
        return 1
    if dist <= 40:
        return 2
    return 3


def frequency_band(count: int) -> int:
    if count <= 1:
        return 0
    if count <= 4:
        return 1
    if count <= 19:
        return 2
    if count <= 99:
        return 3
    return 4


def length_match(left_a: int, left_b: int, right_a: int, right_b: int) -> bool:
    """Each control line is within two tokens of a rhyming line, in either order."""
    one = abs(left_a - right_a) <= 2 and abs(left_b - right_b) <= 2
    other = abs(left_a - right_b) <= 2 and abs(left_b - right_a) <= 2
    return one or other


def content_jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    union = len(left | right)
    if union == 0:
        return 0.0
    return len(left & right) / union


def choose_canonical(members: list[int], sort_keys: list[tuple]) -> int:
    return min(members, key=lambda i: sort_keys[i])


def cluster_reprints(
    signatures: list[tuple],
    contents: list[frozenset[str]],
    cosine_hits: list[tuple[int, int]],
    jaccard_hits: list[tuple[int, int]],
    sort_keys: list[tuple],
    good: np.ndarray,
) -> np.ndarray:
    """One line per reprint cluster. Exact tokens, cosine, or content Jaccard."""
    n = len(signatures)
    parent = np.arange(n, dtype=np.int32)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if sort_keys[ra] <= sort_keys[rb]:
            parent[rb] = ra
        else:
            parent[ra] = rb

    buckets: dict[tuple, list[int]] = defaultdict(list)
    for i, sig in enumerate(signatures):
        if good[i] and sig:
            buckets[sig].append(i)
    for ids in buckets.values():
        head = ids[0]
        for other in ids[1:]:
            union(head, other)
    for a, b in cosine_hits:
        union(a, b)
    for a, b in jaccard_hits:
        union(a, b)
    keep = np.zeros(n, dtype=bool)
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        if good[i]:
            groups[find(i)].append(i)
    for members in groups.values():
        keep[choose_canonical(members, sort_keys)] = True
    return keep


def effect_holds(block: dict[str, Any]) -> bool:
    return (
        isinstance(block.get("ci_low"), float)
        and block["ci_low"] > 0
        and isinstance(block.get("effect_sd"), float)
        and block["effect_sd"] >= MIN_EFFECT_SD
    )


def design_supported(arms: dict[str, dict[str, Any]]) -> bool:
    """Both rhyme definitions must clear A, B, C, and D."""
    for arm in arms.values():
        if not effect_holds(arm["A"]):
            return False
        if not effect_holds(arm["B"]):
            return False
        if not effect_holds(arm["B_tercile"]):
            return False
        if not effect_holds(arm["C_iliad"]):
            return False
        if not effect_holds(arm["C_overlap"]):
            return False
        if not arm["D"].get("holds"):
            return False
    return True


def _phone_parts(phones: Optional[str]) -> tuple[Optional[str], tuple[str, ...]]:
    from training.end_rhyme_structure import _phone_parts as parts

    return parts(phones)


def _features(word: str) -> tuple[Optional[str], Optional[str], tuple[str, ...]]:
    import prosody_analyzer
    from training.sound_sense_hypothesis import rhyme_key, rhyme_surface

    surface = rhyme_surface(word or "")
    key = rhyme_key(word)
    phones = prosody_analyzer.phones_for_word_safe(surface) or prosody_analyzer.phones_for_word_safe(word or "")
    vowel, coda = _phone_parts(phones)
    return key, vowel, coda


def phonetic_buffer(left: tuple, right: tuple) -> str:
    """Far pairs share neither the last stressed vowel nor the final consonants."""
    _key_a, vowel_a, coda_a = left
    _key_b, vowel_b, coda_b = right
    if not vowel_a or not vowel_b:
        return "unpronounced"
    if vowel_a == vowel_b or (bool(coda_a) and coda_a == coda_b):
        return "near"
    return "far"


def _std(values: np.ndarray) -> Optional[float]:
    if values.size < 2:
        return None
    sd = float(np.std(values, ddof=1))
    if sd < 1e-8:
        return None
    return sd


def matched_block(rows: list[dict], rng: np.random.Generator) -> dict[str, Any]:
    """Mean matched contrast, in SD units of the line-pair cosine. Poem groups are resampled."""
    used = [row for row in rows if row["controls"]]
    senses = [float(row["sense"]) for row in used]
    for row in used:
        senses.extend(float(score) for score in row["control_sense"])
    sense = np.asarray(senses, dtype=np.float64)
    diffs = np.asarray(
        [float(row["sense"]) - float(np.mean(row["control_sense"])) for row in used],
        dtype=np.float64,
    )
    sd = _std(sense)
    groups = sorted({g for row in used for g in row["groups"]})
    index = {g: i for i, g in enumerate(groups)}
    out = {
        "n_pairs": len(used),
        "n_families": len({row["family"] for row in used}),
        "n_groups": len(groups),
        "effect": float(diffs.mean()) if diffs.size else None,
        "sd": sd,
        "effect_sd": None if sd is None or not diffs.size else float(diffs.mean()) / sd,
        "ci_low": None,
        "ci_high": None,
    }
    if sd is None or diffs.size == 0 or len(groups) < 2:
        return out
    draws = np.empty(N_BOOT, dtype=np.float64)
    filled = 0
    n = len(groups)
    membership = [(index[row["groups"][0]], index[row["groups"][-1]]) for row in used]
    for _ in range(N_BOOT):
        pick = rng.integers(0, n, size=n)
        counts = np.bincount(pick, minlength=n)
        num = 0.0
        den = 0.0
        for (g1, g2), diff in zip(membership, diffs):
            weight = int(counts[g1]) if g1 == g2 else int(counts[g1]) * int(counts[g2])
            if not weight:
                continue
            num += weight * float(diff)
            den += weight
        if den > 0:
            draws[filled] = (num / den) / sd
            filled += 1
    if filled >= 20:
        out["ci_low"] = float(np.percentile(draws[:filled], 2.5))
        out["ci_high"] = float(np.percentile(draws[:filled], 97.5))
    return out


def _design(y: np.ndarray, rhyme: np.ndarray, cov: np.ndarray) -> np.ndarray:
    return np.column_stack([rhyme.astype(np.float64), cov, np.ones(y.size)])


def rhyme_coefficient(y: np.ndarray, rhyme: np.ndarray, cov: np.ndarray, weight: Optional[np.ndarray] = None) -> Optional[float]:
    if y.size < 8 or np.unique(rhyme).size < 2:
        return None
    x = _design(y, rhyme, cov)
    target = y
    if weight is not None:
        mask = weight > 0
        if int(mask.sum()) < 8 or np.unique(rhyme[mask]).size < 2:
            return None
        sw = np.sqrt(weight[mask])
        x = x[mask] * sw[:, None]
        target = y[mask] * sw
    beta, *_ = np.linalg.lstsq(x, target, rcond=None)
    return float(beta[0])


def regression_block(
    y: np.ndarray,
    rhyme: np.ndarray,
    cov: np.ndarray,
    groups: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Rhyme coefficient with the covariates in the model, divided by the cosine SD."""
    sd = _std(y)
    beta = rhyme_coefficient(y, rhyme, cov)
    poems = np.unique(groups)
    out = {
        "n_pairs": int(y.size),
        "n_families": None,
        "effect": beta,
        "sd": sd,
        "effect_sd": None if beta is None or sd is None else beta / sd,
        "ci_low": None,
        "ci_high": None,
    }
    if beta is None or sd is None or poems.size < 2:
        return out
    # A cross-poem row carries two group ids in `groups` as a packed pair of columns.
    draws = []
    n = poems.size
    poem_index = {int(p): i for i, p in enumerate(poems)}
    g1 = np.array([poem_index[int(g)] for g in groups[:, 0]])
    g2 = np.array([poem_index[int(g)] for g in groups[:, 1]])
    for _ in range(N_BOOT):
        pick = rng.integers(0, n, size=n)
        counts = np.bincount(pick, minlength=n)
        weight = np.where(g1 == g2, counts[g1], counts[g1] * counts[g2]).astype(np.float64)
        fit = rhyme_coefficient(y, rhyme, cov, weight)
        if fit is not None:
            draws.append(fit / sd)
    if len(draws) >= 20:
        out["ci_low"] = float(np.percentile(draws, 2.5))
        out["ci_high"] = float(np.percentile(draws, 97.5))
    return out


def permute_labels(labels: np.ndarray, bands: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Shuffle class labels inside each frequency band. Class sizes stay."""
    out = labels.copy()
    for band in np.unique(bands):
        idx = np.flatnonzero(bands == band)
        if idx.size < 2:
            continue
        out[idx] = labels[idx][rng.permutation(idx.size)]
    return out


def permutation_effect(
    sense: np.ndarray,
    cell: np.ndarray,
    word_a: np.ndarray,
    word_b: np.ndarray,
    labels: np.ndarray,
    buffer_far: np.ndarray,
    sd: float,
) -> Optional[float]:
    """Cell contrast after a word-type relabeling. Not a shuffle of pair rows."""
    rhyme = (labels[word_a] >= 0) & (labels[word_a] == labels[word_b])
    control = (~rhyme) & buffer_far
    num = 0.0
    den = 0.0
    for key in np.unique(cell):
        mask = cell == key
        rh = sense[mask & rhyme]
        ct = sense[mask & control]
        if rh.size == 0 or ct.size == 0:
            continue
        diff = float(rh.mean() - ct.mean())
        num += rh.size * diff
        den += rh.size
    if den == 0 or sd <= 0:
        return None
    return (num / den) / sd


def permutation_null(
    sense: np.ndarray,
    cell: np.ndarray,
    word_a: np.ndarray,
    word_b: np.ndarray,
    labels: np.ndarray,
    bands: np.ndarray,
    buffer_far: np.ndarray,
    sd: float,
    rng: np.random.Generator,
) -> dict[str, Any]:
    observed = permutation_effect(sense, cell, word_a, word_b, labels, buffer_far, sd)
    nulls = []
    if observed is None:
        return {"observed": None, "n_perm": 0, "percentile": None, "holds": False}
    for _ in range(N_PERM):
        shuffled = permute_labels(labels, bands, rng)
        value = permutation_effect(sense, cell, word_a, word_b, shuffled, buffer_far, sd)
        if value is not None:
            nulls.append(value)
    if len(nulls) < 20:
        return {"observed": observed, "n_perm": len(nulls), "percentile": None, "holds": False}
    arr = np.asarray(nulls, dtype=np.float64)
    below = int(np.sum(arr < observed))
    return {
        "observed": observed,
        "n_perm": int(arr.size),
        "null_mean": float(arr.mean()),
        "percentile": 100.0 * below / arr.size,
        "holds": below / arr.size >= 0.95,
    }


def family_table(rows: list[dict]) -> dict[str, Any]:
    """Unweighted mean of family effects. A family is one rhyme class."""
    by: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row["controls"]:
            by[row["family"]].append(row)
    effects = []
    ranked = []
    for family, group in by.items():
        diffs = [float(row["sense"]) - float(np.mean(row["control_sense"])) for row in group]
        senses = [float(row["sense"]) for row in group]
        for row in group:
            senses.extend(float(score) for score in row["control_sense"])
        sd = _std(np.asarray(senses, dtype=np.float64))
        effect = float(np.mean(diffs))
        effect_sd = None if sd is None else effect / sd
        ranked.append({"family": family, "n": len(group), "effect_sd": effect_sd})
        if len(group) >= FAMILY_MIN and effect_sd is not None:
            effects.append(effect_sd)
    ranked.sort(key=lambda item: (-item["n"], item["family"]))
    return {
        "n_families": len(effects),
        "average": float(np.mean(effects)) if effects else None,
        "largest": ranked[:10],
        "top5_share": _top_share(ranked, 5),
    }


def _top_share(ranked: list[dict], k: int) -> Optional[float]:
    total = sum(item["n"] for item in ranked)
    if not total:
        return None
    return sum(item["n"] for item in ranked[:k]) / total


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _print_block(title: str, block: dict[str, Any]) -> None:
    print(
        f"{title}: effect {_fmt(block.get('effect_sd'))} SD "
        f"CI {_fmt(block.get('ci_low'))} to {_fmt(block.get('ci_high'))} "
        f"pairs {block.get('n_pairs')} families {block.get('n_families')} "
        f"groups {block.get('n_groups')}",
        flush=True,
    )
    print(SOUND_LIMIT, flush=True)


def _content_of(text: str, end: str) -> frozenset[str]:
    from training.sound_sense_hypothesis import FUNCTION_WORDS, tokens_of

    return frozenset(tok for tok in tokens_of(text) if tok not in FUNCTION_WORDS and tok != end and len(tok) > 2)


def _reprint_hits(index, mat: np.ndarray, good: np.ndarray, contents: list[frozenset[str]]) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    ids = np.flatnonzero(good)
    sub = mat[ids]
    cosine_hits: list[tuple[int, int]] = []
    jaccard_hits: list[tuple[int, int]] = []
    block = 512
    for start in range(0, ids.size, block):
        sims = sub[start : start + block] @ sub.T
        for row in range(sims.shape[0]):
            left = int(ids[start + row])
            for col in np.flatnonzero(sims[row] >= REPRINT_COSINE):
                right = int(ids[int(col)])
                if right <= left:
                    continue
                cosine_hits.append((left, right))
            near = np.flatnonzero((sims[row] >= 0.90) & (sims[row] < REPRINT_COSINE))
            for col in near:
                right = int(ids[int(col)])
                if right <= left:
                    continue
                if content_jaccard(set(contents[left]), set(contents[right])) >= REPRINT_JACCARD:
                    jaccard_hits.append((left, right))
    return cosine_hits, jaccard_hits


def _sentence_index(order: list[int], ends: np.ndarray):
    prefix = np.cumsum(ends).astype(np.int32)
    position = {int(line): pos for pos, line in enumerate(order)}
    return prefix, position


def _same_sentence(prefix: np.ndarray, position: dict[int, int], a: int, b: int) -> int:
    pa, pb = position[a], position[b]
    lo, hi = (pa, pb) if pa < pb else (pb, pa)
    before = int(prefix[lo - 1]) if lo else 0
    return int(int(prefix[hi - 1]) - before == 0) if hi > lo else 0


def _arm(rows: list[dict], kind: str) -> list[dict]:
    flag = "r1" if kind == "R1" else "r2"
    return [row for row in rows if row[flag] and row["controls"]]


def _regression_frame(rows: list[dict]) -> dict[str, np.ndarray]:
    y, rhyme, end_sim, sentence, overlap, g1, g2 = [], [], [], [], [], [], []
    for row in rows:
        y.append(row["sense"])
        rhyme.append(1.0)
        end_sim.append(row["end_sim"])
        sentence.append(row["sentence"])
        overlap.append(row["overlap"])
        g1.append(row["groups"][0])
        g2.append(row["groups"][1])
        for ctrl in row["controls"]:
            y.append(ctrl["sense"])
            rhyme.append(0.0)
            end_sim.append(ctrl["end_sim"])
            sentence.append(ctrl["sentence"])
            overlap.append(ctrl["overlap"])
            g1.append(row["groups"][0])
            g2.append(row["groups"][1])
    return {
        "y": np.asarray(y, dtype=np.float64),
        "rhyme": np.asarray(rhyme, dtype=np.float64),
        "end_sim": np.asarray(end_sim, dtype=np.float64),
        "sentence": np.asarray(sentence, dtype=np.float64),
        "overlap": np.asarray(overlap, dtype=np.float64),
        "groups": np.column_stack([np.asarray(g1), np.asarray(g2)]),
    }


def _cell_code(row: dict) -> tuple:
    b1, b2 = row["bands"]
    return (row["stratum"], row["dist_bin"], min(b1, b2), max(b1, b2))


def _perm_pool(rows: list[dict], word_id: dict[str, int]) -> dict[str, np.ndarray]:
    sense, cell, wa, wb, far = [], [], [], [], []
    codes: dict[tuple, int] = {}
    for row in rows:
        for piece in [row] + list(row["controls"]):
            key = _cell_code(row)
            codes.setdefault(key, len(codes))
            sense.append(piece["sense"])
            cell.append(codes[key])
            wa.append(word_id[piece["words"][0]])
            wb.append(word_id[piece["words"][1]])
            far.append(piece["buffer"] == "far")
    return {
        "sense": np.asarray(sense, dtype=np.float64),
        "cell": np.asarray(cell, dtype=np.int32),
        "wa": np.asarray(wa, dtype=np.int32),
        "wb": np.asarray(wb, dtype=np.int32),
        "far": np.asarray(far, dtype=bool),
    }


def _analyze_arm(kind: str, rows: list[dict], pack: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    arm = _arm(rows, kind)
    print(f"{kind}: matched pairs {len(arm)}", flush=True)
    block_a = matched_block(arm, rng)
    same = matched_block([row for row in arm if row["stratum"] == "same"], np.random.default_rng(rng.integers(1 << 31)))
    cross = matched_block([row for row in arm if row["stratum"] == "different"], np.random.default_rng(rng.integers(1 << 31)))
    frame = _regression_frame(arm) if arm else None
    if frame is None:
        empty = {"n_pairs": 0, "effect_sd": None, "ci_low": None, "ci_high": None, "n_families": 0, "n_groups": 0}
        return {"A": empty, "B": empty, "B_tercile": empty, "C_iliad": empty, "C_overlap": empty, "D": {"holds": False}, "families": {}}
    without = regression_block(
        frame["y"], frame["rhyme"], np.column_stack([frame["sentence"], frame["overlap"]]), frame["groups"], rng
    )
    with_end = regression_block(
        frame["y"],
        frame["rhyme"],
        np.column_stack([frame["end_sim"], frame["sentence"], frame["overlap"]]),
        frame["groups"],
        rng,
    )
    tercile = float(np.percentile([row["end_sim"] for row in arm], 100 / 3))
    low_rows = []
    for row in arm:
        if row["end_sim"] > tercile:
            continue
        kept = [ctrl for ctrl in row["controls"] if ctrl["end_sim"] <= tercile]
        if not kept:
            continue
        low_rows.append({**row, "controls": kept, "control_sense": [ctrl["sense"] for ctrl in kept]})
    tercile_block = matched_block(low_rows, rng)
    iliad_rows = []
    for row in arm:
        if row["iliad"]:
            continue
        kept = [ctrl for ctrl in row["controls"] if not ctrl["iliad"]]
        if not kept:
            continue
        iliad_rows.append({**row, "controls": kept, "control_sense": [ctrl["sense"] for ctrl in kept]})
    iliad = matched_block(iliad_rows, rng)
    no_share = []
    for row in arm:
        if row["overlap"] != 0:
            continue
        kept = [ctrl for ctrl in row["controls"] if ctrl["overlap"] == 0]
        if not kept:
            continue
        no_share.append({**row, "controls": kept, "control_sense": [ctrl["sense"] for ctrl in kept]})
    overlap_block = matched_block(no_share, rng)
    pool = _perm_pool(arm, pack["word_id"])
    labels = pack["r2_labels"] if kind == "R2" else pack["r1_slots"]
    sd = block_a["sd"] or 1.0
    null = _labeled_null(pool, labels, pack["word_band"], pack, kind, sd, rng)
    families = family_table(arm)
    _print_block(f"{kind} A matched, both strata", block_a)
    _print_block(f"{kind} A same poem, distance at least 3", same)
    _print_block(f"{kind} A different poems", cross)
    _print_block(f"{kind} regression without end-word similarity", without)
    _print_block(f"{kind} B regression with end-word similarity", with_end)
    print(f"{kind} B unrelated end words are at or below {_fmt(tercile)}", flush=True)
    _print_block(f"{kind} B bottom tercile", tercile_block)
    _print_block(f"{kind} C Iliad excluded", iliad)
    _print_block(f"{kind} C no shared content word", overlap_block)
    print(
        f"{kind} D word-type null: observed {_fmt(null.get('observed'))} "
        f"percentile {_fmt(null.get('percentile'), 1)} holds {null.get('holds')} "
        f"perms {null.get('n_perm')}. " + SOUND_LIMIT,
        flush=True,
    )
    print(f"{kind} family average {_fmt(families.get('average'))} over {families.get('n_families')} families", flush=True)
    for item in families["largest"]:
        print(f"  {item['family']}: n {item['n']} effect {_fmt(item.get('effect_sd'))} SD", flush=True)
    print(
        f"{kind} share from the five largest families {_fmt(families.get('top5_share'), 3)}. " + SOUND_LIMIT,
        flush=True,
    )
    return {
        "A": block_a,
        "B": with_end,
        "B_tercile": tercile_block,
        "C_iliad": iliad,
        "C_overlap": overlap_block,
        "D": null,
        "families": families,
        "audit": arm,
    }


def _rhyme_mask(kind: str, current: np.ndarray, wa: np.ndarray, wb: np.ndarray, pack: dict[str, Any]) -> np.ndarray:
    left = current[wa]
    right = current[wb]
    if kind == "R2":
        return (left >= 0) & (left == right)
    lo = np.minimum(left, right).astype(np.int64)
    hi = np.maximum(left, right).astype(np.int64)
    coded = lo * int(pack["n_words"]) + hi
    return np.isin(coded, pack["r1_codes"])


def _cell_contrast(sense: np.ndarray, cell: np.ndarray, rhyme: np.ndarray, far: np.ndarray, sd: float) -> Optional[float]:
    control = (~rhyme) & far
    ncell = int(cell.max()) + 1 if cell.size else 0
    if ncell == 0 or sd <= 0:
        return None
    rhyme_f = rhyme.astype(np.float64)
    control_f = control.astype(np.float64)
    rhyme_sum = np.bincount(cell, weights=sense * rhyme_f, minlength=ncell)
    rhyme_n = np.bincount(cell, weights=rhyme_f, minlength=ncell)
    control_sum = np.bincount(cell, weights=sense * control_f, minlength=ncell)
    control_n = np.bincount(cell, weights=control_f, minlength=ncell)
    ok = (rhyme_n > 0) & (control_n > 0)
    if not np.any(ok):
        return None
    diff = rhyme_sum[ok] / rhyme_n[ok] - control_sum[ok] / control_n[ok]
    return float(np.sum(rhyme_n[ok] * diff) / np.sum(rhyme_n[ok]) / sd)


def _labeled_null(pool, labels, bands, pack, kind: str, sd: float, rng: np.random.Generator) -> dict[str, Any]:
    wa, wb = pool["wa"], pool["wb"]
    observed = _cell_contrast(pool["sense"], pool["cell"], _rhyme_mask(kind, labels, wa, wb, pack), pool["far"], sd)
    nulls = []
    if observed is None:
        return {"observed": None, "n_perm": 0, "percentile": None, "holds": False}
    for _ in range(N_PERM):
        shuffled = permute_labels(labels, bands, rng)
        value = _cell_contrast(
            pool["sense"], pool["cell"], _rhyme_mask(kind, shuffled, wa, wb, pack), pool["far"], sd
        )
        if value is not None:
            nulls.append(value)
    if len(nulls) < 20:
        return {"observed": observed, "n_perm": len(nulls), "percentile": None, "holds": False}
    arr = np.asarray(nulls, dtype=np.float64)
    below = int(np.sum(arr < observed))
    return {
        "observed": observed,
        "n_perm": int(arr.size),
        "null_mean": float(arr.mean()),
        "percentile": 100.0 * below / arr.size,
        "holds": below / arr.size >= 0.95,
    }


def _pair_record(
    i: int,
    j: int,
    *,
    stratum: str,
    dist_bin: int,
    index,
    feat: dict,
    partners: set,
    sentence: int,
    overlap: int,
    masked: np.ndarray,
    words_vec: dict[str, np.ndarray],
    bands: dict[str, int],
    lengths: dict[int, int],
) -> Optional[dict]:
    from training.sound_sense_hypothesis import ILIAD_SOURCE

    a = index.lines[i]
    b = index.lines[j]
    if grammar_pair(a.end_word, b.end_word):
        return None
    fa, fb = feat[a.end_word], feat[b.end_word]
    r2 = bool(fa[0]) and fa[0] == fb[0]
    r1 = frozenset((a.end_word, b.end_word)) in partners
    if not r1 and not r2:
        return None
    va = words_vec.get(a.end_word)
    vb = words_vec.get(b.end_word)
    if va is None or vb is None:
        return None
    family = fa[0] if r2 and fa[0] else "R1:" + "/".join(sorted((a.end_word, b.end_word)))
    return {
        "i": i,
        "j": j,
        "stratum": stratum,
        "dist_bin": dist_bin,
        "r1": r1,
        "r2": r2,
        "family": family,
        "words": (a.end_word, b.end_word),
        "bands": (bands[a.end_word], bands[b.end_word]),
        "lengths": (lengths[i], lengths[j]),
        "groups": (a.group, b.group if stratum == "different" else a.group),
        "sense": float(masked[i] @ masked[j]),
        "end_sim": float(va @ vb),
        "sentence": sentence,
        "overlap": overlap,
        "buffer": phonetic_buffer(fa, fb),
        "iliad": bool(a.source == ILIAD_SOURCE or b.source == ILIAD_SOURCE),
        "controls": [],
        "control_sense": [],
        "text": (a.text, b.text),
        "where": (
            f"{a.source} | {a.category} | book {a.book} | L{a.line_number}",
            f"{b.source} | {b.category} | book {b.book} | L{b.line_number}",
        ),
    }


def _accept_control(i: int, j: int, feat, partners: set, unit_of: dict[int, int]) -> bool:
    wa = feat["end"][i]
    wb = feat["end"][j]
    if grammar_pair(wa, wb):
        return False
    if frozenset((wa, wb)) in partners:
        return False
    fa, fb = feat["phone"][wa], feat["phone"][wb]
    if fa[0] and fa[0] == fb[0]:
        return False
    if phonetic_buffer(fa, fb) != "far":
        return False
    unit = unit_of.get(i, 0)
    return not unit or unit != unit_of.get(j, 0)


def _fill_controls(rows: list[dict], draw, rng: np.random.Generator, accept) -> None:
    """Up to four controls per rhyming pair. `accept` is the stratum filter."""
    for n, row in enumerate(rows):
        if n and n % 4000 == 0:
            print(f"  controls {n} of {len(rows)}", flush=True)
        found = []
        seen = set()
        for _ in range(CONTROL_TRIES * CONTROLS_PER):
            if len(found) >= CONTROLS_PER:
                break
            ctrl = draw(row, rng)
            if ctrl is None:
                continue
            mark = (ctrl["i"], ctrl["j"]) if ctrl["i"] < ctrl["j"] else (ctrl["j"], ctrl["i"])
            if mark in seen or mark == (min(row["i"], row["j"]), max(row["i"], row["j"])):
                continue
            if not accept(ctrl):
                continue
            seen.add(mark)
            found.append(ctrl)
        row["controls"] = found
        row["control_sense"] = [ctrl["sense"] for ctrl in found]


def _print_audit(rows: list[dict], rng: np.random.Generator) -> None:
    rhyme = [row for row in rows if row["controls"]]
    if not rhyme:
        print("Audit: no matched pairs. " + SOUND_LIMIT, flush=True)
        return
    take = min(30, len(rhyme))
    pick = rng.choice(len(rhyme), size=take, replace=False)
    print(f"Audit, {take} rhyming pairs. " + SOUND_LIMIT, flush=True)
    for n, idx in enumerate(pick, start=1):
        row = rhyme[int(idx)]
        print(
            f"R{n} {row['family']} {row['stratum']} {'/'.join(row['words'])} "
            f"cosine {_fmt(row['sense'])} end {_fmt(row['end_sim'])} overlap {row['overlap']} "
            f"{row['where'][0]} || {row['where'][1]}",
            flush=True,
        )
        print(f"    {row['text'][0]}", flush=True)
        print(f"    {row['text'][1]}", flush=True)
    controls = [ctrl for row in rhyme for ctrl in row["controls"]]
    take_c = min(30, len(controls))
    cpick = rng.choice(len(controls), size=take_c, replace=False)
    print(f"Audit, {take_c} matched controls. " + SOUND_LIMIT, flush=True)
    for n, idx in enumerate(cpick, start=1):
        ctrl = controls[int(idx)]
        print(
            f"C{n} {ctrl['stratum']} {'/'.join(ctrl['words'])} cosine {_fmt(ctrl['sense'])} "
            f"end {_fmt(ctrl['end_sim'])} overlap {ctrl['overlap']} {ctrl['where'][0]} || {ctrl['where'][1]}",
            flush=True,
        )
        print(f"    {ctrl['text'][0]}", flush=True)
        print(f"    {ctrl['text'][1]}", flush=True)


def _control_how() -> str:
    return (
        "Controls are different under both R1 and R2, and they do not share the last "
        "stressed vowel or the final consonant cluster. Each rhyming pair draws up to "
        "four. Same-poem controls use the same distance bin. Both arms match the "
        "end-word frequency bands (1, 2–4, 5–19, 20–99, 100+) and line length within "
        "two tokens. End-word part of speech is not stored, so it is not a match key. "
        "Same-sentence and content-word overlap are covariates, not match keys. "
        "Same-couplet is identically zero because those pairs are excluded. "
        + SOUND_LIMIT
    )


def _masked_lines(index, keep: np.ndarray) -> np.ndarray:
    import ml
    from training.sound_sense_hypothesis import tokens_of

    ids = np.flatnonzero(keep)
    texts = []
    for i in ids:
        rec = index.lines[int(i)]
        kept = [tok for tok in tokens_of(rec.text) if tok != rec.end_word]
        texts.append(" ".join(kept) if kept else rec.text)
    dim = None
    out = None
    batch = 256
    for start in range(0, len(texts), batch):
        encoded = ml.embed(texts[start : start + batch]).detach().cpu().numpy().astype(np.float32)
        norms = np.linalg.norm(encoded, axis=1, keepdims=True)
        encoded = encoded / np.clip(norms, 1e-8, None)
        if out is None:
            dim = encoded.shape[1]
            out = np.zeros((len(index.lines), dim), dtype=np.float32)
        out[ids[start : start + batch]] = encoded
        if start and start % 4096 == 0:
            print(f"  re-embedded {start} lines", flush=True)
    return out if out is not None else np.zeros((len(index.lines), 1), dtype=np.float32)


def _build(index, mat, good, rng: np.random.Generator):
    from training.end_rhyme_structure import _rhyme_units, sentence_ends
    from training.sound_sense_hypothesis import embed_seed_matrix, rhyme_key, tokens_of

    print("Collapsing reprints on exploratory lines.", flush=True)
    n = len(index.lines)
    contents = [_content_of(ln.text, ln.end_word) if good[i] else frozenset() for i, ln in enumerate(index.lines)]
    signatures = [tuple(tokens_of(ln.text)) if good[i] else tuple() for i, ln in enumerate(index.lines)]
    sort_keys = [
        (ln.source, ln.category, ln.book if ln.book is not None else -1, ln.line_number if ln.line_number is not None else 10**12, ln.id)
        for ln in index.lines
    ]
    cosine_hits, jaccard_hits = _reprint_hits(index, mat, good, contents)
    keep = cluster_reprints(signatures, contents, cosine_hits, jaccard_hits, sort_keys, good)
    print(
        f"Canonical lines {int(keep.sum())} of {int(good.sum())} indexed. "
        f"Reprint cosine links {len(cosine_hits)}. Jaccard links {len(jaccard_hits)}.",
        flush=True,
    )
    feat_phone = {}
    ends = {}
    lengths = {}
    for i, ln in enumerate(index.lines):
        if not keep[i] or not ln.end_word:
            continue
        ends[i] = ln.end_word
        lengths[i] = len(tokens_of(ln.text))
        if ln.end_word not in feat_phone:
            feat_phone[ln.end_word] = _features(ln.end_word)
    counts = Counter(ends.values())
    bands = {word: frequency_band(count) for word, count in counts.items()}
    print("Re-embedding lines with the end word deleted, and embedding the end words.", flush=True)
    masked = _masked_lines(index, keep)
    words_vec = embed_seed_matrix(sorted(feat_phone))
    _partners, unit_of = _rhyme_units(index, rhyme_key)
    partners = set(_partners)
    sent_prefix = {}
    for g, group in enumerate(index.groups):
        ordered = [i for i in group if keep[i] and index.lines[i].line_number is not None]
        ordered.sort(key=lambda i: index.lines[i].line_number)
        if not ordered:
            continue
        flags = np.array([sentence_ends(index.lines[i].text) for i in ordered], dtype=np.int32)
        sent_prefix[g] = _sentence_index(ordered, flags)
    by_key = defaultdict(list)
    by_word = defaultdict(list)
    for i, word in ends.items():
        by_word[word].append(i)
        key = feat_phone[word][0]
        if key:
            by_key[key].append(i)
    seen = set()
    rows = []

    def add(i: int, j: int, stratum: str, dist_bin: int) -> bool:
        mark = (i, j) if i < j else (j, i)
        if mark in seen:
            return False
        if unit_of.get(i, 0) and unit_of.get(i) == unit_of.get(j, 0):
            return False
        sentence = 0
        if stratum == "same":
            packed = sent_prefix.get(index.lines[i].group)
            sentence = _same_sentence(packed[0], packed[1], i, j) if packed and i in packed[1] and j in packed[1] else 0
        overlap = len(contents[i] & contents[j])
        row = _pair_record(
            i, j, stratum=stratum, dist_bin=dist_bin, index=index, feat=feat_phone, partners=partners,
            sentence=sentence, overlap=overlap, masked=masked, words_vec=words_vec, bands=bands, lengths=lengths,
        )
        if row is None:
            return False
        seen.add(mark)
        rows.append(row)
        return True

    print("Pairing same-poem lines at distance 3 or more.", flush=True)
    for key, ids in by_key.items():
        poems = defaultdict(list)
        for i in ids:
            poems[index.lines[i].group].append(i)
        family = []
        for lines in poems.values():
            lines.sort(key=lambda i: index.lines[i].line_number or 0)
            for x in range(len(lines)):
                nx = index.lines[lines[x]].line_number
                if nx is None:
                    continue
                for y in range(x + 1, len(lines)):
                    ny = index.lines[lines[y]].line_number
                    if ny is None:
                        continue
                    dist_bin = distance_bin(ny - nx)
                    if dist_bin is None:
                        continue
                    before = len(rows)
                    add(lines[x], lines[y], "same", dist_bin)
                    if len(rows) > before:
                        family.append(rows[-1])
        if len(family) > 4000:
            keep_ids = set(int(k) for k in rng.choice(len(family), size=4000, replace=False))
            drop = {id(family[k]) for k in range(len(family)) if k not in keep_ids}
            rows[:] = [row for row in rows if id(row) not in drop]
            print(f"  capped same-poem family {key} at 4000", flush=True)
    print(f"Same-poem rhyming pairs {sum(1 for row in rows if row['stratum']=='same')}.", flush=True)
    print("Sampling different-poem pairs, at most 1000 per rhyme family.", flush=True)
    for key, ids in by_key.items():
        if len(ids) < 2:
            continue
        got = 0
        tries = 0
        while got < CROSS_CAP and tries < CROSS_CAP * 40:
            tries += 1
            x = int(ids[int(rng.integers(0, len(ids)))])
            y = int(ids[int(rng.integers(0, len(ids)))])
            if x == y or index.lines[x].group == index.lines[y].group:
                continue
            if add(x, y, "different", -1):
                got += 1
    for pair in partners:
        w1, w2 = tuple(pair)
        left, right = by_word.get(w1) or [], by_word.get(w2) or []
        if not left or not right:
            continue
        got = 0
        tries = 0
        while got < 40 and tries < 400:
            tries += 1
            x = int(left[int(rng.integers(0, len(left)))])
            y = int(right[int(rng.integers(0, len(right)))])
            nx = index.lines[x].line_number
            ny = index.lines[y].line_number
            if index.lines[x].group == index.lines[y].group:
                if nx is None or ny is None:
                    continue
                dist = distance_bin(abs(nx - ny))
                if dist is None:
                    continue
                added = add(x, y, "same", dist)
            else:
                added = add(x, y, "different", -1)
            if added:
                got += 1
    print(f"Rhyming pairs before controls {len(rows)}.", flush=True)
    by_band = defaultdict(list)
    by_poem_band = defaultdict(list)
    for i, word in ends.items():
        by_band[bands[word]].append(i)
        by_poem_band[(index.lines[i].group, bands[word])].append(i)
    feat = {"end": ends, "phone": feat_phone}

    def draw(row: dict, gen: np.random.Generator) -> Optional[dict]:
        b1, b2 = row["bands"]
        order = [(b1, b2), (b2, b1)]
        gen.shuffle(order) if False else None
        ba, bb = order[int(gen.integers(0, 2))]
        pool = by_band.get(ba) or []
        if not pool:
            return None
        i = int(pool[int(gen.integers(0, len(pool)))])
        if row["stratum"] == "same":
            mates = by_poem_band.get((index.lines[i].group, bb)) or []
            if not mates:
                return None
            j = int(mates[int(gen.integers(0, len(mates)))])
            if i == j or index.lines[i].line_number is None or index.lines[j].line_number is None:
                return None
            dist_bin = distance_bin(abs(index.lines[i].line_number - index.lines[j].line_number))
            if dist_bin != row["dist_bin"]:
                return None
        else:
            other = by_band.get(bb) or []
            if not other:
                return None
            j = int(other[int(gen.integers(0, len(other)))])
            if index.lines[i].group == index.lines[j].group:
                return None
        if not length_match(row["lengths"][0], row["lengths"][1], lengths[i], lengths[j]):
            return None
        if not _accept_control(i, j, feat, partners, unit_of):
            return None
        va = words_vec.get(ends[i])
        vb = words_vec.get(ends[j])
        if va is None or vb is None:
            return None
        sentence = 0
        if row["stratum"] == "same":
            packed = sent_prefix.get(index.lines[i].group)
            sentence = _same_sentence(packed[0], packed[1], i, j) if packed and i in packed[1] and j in packed[1] else 0
        return {
            "i": i,
            "j": j,
            "words": (ends[i], ends[j]),
            "sense": float(masked[i] @ masked[j]),
            "end_sim": float(va @ vb),
            "sentence": sentence,
            "overlap": len(contents[i] & contents[j]),
            "buffer": "far",
            "iliad": bool(index.lines[i].source == "pope_iliad" or index.lines[j].source == "pope_iliad"),
            "stratum": row["stratum"],
            "where": (
                f"{index.lines[i].source} | {index.lines[i].category} | book {index.lines[i].book} | L{index.lines[i].line_number}",
                f"{index.lines[j].source} | {index.lines[j].category} | book {index.lines[j].book} | L{index.lines[j].line_number}",
            ),
            "text": (index.lines[i].text, index.lines[j].text),
        }

    print("Drawing matched controls. " + _control_how(), flush=True)
    _fill_controls(rows, draw, rng, lambda ctrl: True)
    word_list = sorted(feat_phone)
    word_id = {word: n for n, word in enumerate(word_list)}
    key_code: dict[str, int] = {}
    for word in word_list:
        key = feat_phone[word][0]
        if key and key not in key_code:
            key_code[key] = len(key_code)
    r2_labels = np.array(
        [key_code[feat_phone[word][0]] if feat_phone[word][0] else -(n + 1) for n, word in enumerate(word_list)],
        dtype=np.int64,
    )
    r1_slots = np.arange(len(word_list), dtype=np.int64)
    r1_codes = np.array(
        sorted(
            min(word_id[a], word_id[b]) * len(word_list) + max(word_id[a], word_id[b])
            for a, b in (tuple(pair) for pair in partners)
            if a in word_id and b in word_id
        ),
        dtype=np.int64,
    )
    pack = {
        "word_id": word_id,
        "word_band": np.array([bands[word] for word in word_list], dtype=np.int16),
        "r2_labels": r2_labels,
        "r1_slots": r1_slots,
        "r1_codes": r1_codes,
        "n_words": len(word_list),
        "r1_edges": {frozenset(tuple(pair)) for pair in partners},
    }
    return rows, pack


def main() -> None:
    from db import SessionLocal
    from training.rhyme_pair_sense import load_explore

    print(SOUND_LIMIT, flush=True)
    print("Exploratory rows only. The reserved fifth is not loaded. " + _control_how(), flush=True)
    db = SessionLocal()
    try:
        index, mat, good, n_rows, n_explore = load_explore(db)
    finally:
        db.close()
    print(f"Exploratory rows {n_explore} of {n_rows}. Confirmation fifth not scored.", flush=True)
    rng = np.random.default_rng(RUN_SEED)
    rows, pack = _build(index, mat, good, rng)
    matched = [row for row in rows if row["controls"]]
    print(
        f"Matched {len(matched)} of {len(rows)}. Same couplet pairs in the analysis: 0. " + SOUND_LIMIT,
        flush=True,
    )
    arms = {
        "R1": _analyze_arm("R1", rows, pack, np.random.default_rng(RUN_SEED + 1)),
        "R2": _analyze_arm("R2", rows, pack, np.random.default_rng(RUN_SEED + 2)),
    }
    _print_audit(matched, np.random.default_rng(RUN_SEED + 3))
    verdict = "supported" if design_supported(arms) else "not supported"
    print(f"Pre-declared criterion: {verdict}.", flush=True)
    print(CLOSING, flush=True)


if __name__ == "__main__":
    main()
