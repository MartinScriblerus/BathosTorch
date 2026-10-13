"""Compiled LangGraph for Ask: sequential Sense improvement, not topic tables.

Live path: dispatch → intent → search → language → topic → echo → reassess ⇄ widen/narrow → brief.
The next Sense query is mined from the last retrieve (then MiniLM neighbors of the motif).
"""

from __future__ import annotations

import json
import os
import re
import uuid
from types import SimpleNamespace
from typing import Any, Literal, Optional, TypedDict

import httpx
from dotenv import load_dotenv

load_dotenv()

import scriblerus_search
import scriblerus_sound
import literary_works

OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.1")
OLLAMA_BASE = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
TARGET_HITS = 12
MAX_LOOPS = 3  # extra Sense passes when the first retrieve is thin or scattershot
# Sterile Ask: up to N quality synonym fans — never freeze after one probe (scourge).
STERILE_FANOUT_MAX = 3
STERILE_FANOUT_MIN_SIM = 0.52  # tighter MiniLM bar for those synonym fans
# Probe-held lines must still be near the *Ask*; desk Sense stays Ask-cosine.
PROBE_HOLD_ASK_FLOOR = 0.38
# Empty Matches: admit nearest Ask-scored neighbors ≥ this bar (Ask-cosine on desk).
# 0.40 ≈ “pretty good” modern-Ask neighbors; below that stays Not followed (not junk padding).
SOFT_FILL_FLOOR = 0.40
SOFT_FILL_TARGET = 5
SOFT_FILL_MIN_N = 3
# Comparable top hits (e.g. ribald → Chaucer + Tibbalds): Sense each path, then
# keep the elite score band across paths. 0.05 ≈ “within .02 or a bit higher.”
BEAR_DOWN_PEER_BAND = 0.05
MERGE_SCORE_BAND = 0.05
MAX_BEAR_DOWN_PATHS = 3

Phase = Literal[
    "intent", "search", "language", "topic", "echo", "reassess",
    "widen", "narrow", "bear_down", "need_focus", "brief", "guide", "done",
]
IntentKind = Literal["direct", "research"]
Verdict = Literal["narrow", "wide", "on_target", "off_target", "bear_down", "need_focus"]


class ResearchState(TypedDict, total=False):
    phase: Phase
    awaiting_user: bool
    reply: str
    agent: str
    messages: list[dict[str, str]]
    user_message: str
    intent_kind: IntentKind | str
    research_interest: str
    focus: str
    sense_query: str
    sound_query: str
    survey_queries: list[str]
    out_of_corpus: list[str]
    sources: list[str]
    works: list[str]
    relation: str
    min_syllables: int | None
    max_syllables: int | None
    survey: list[dict[str, str]]
    sense_hits: list[dict[str, Any]]
    sound_hits: list[dict[str, Any]]
    hits: list[dict[str, Any]]
    approved_hits: list[dict[str, Any]]
    # Sense retrieve this pass — kept so we can show lines considered but not held.
    _pass_hits: list[dict[str, Any]]
    # Broader Sense neighbors this pass (over-fetch) — source of Not Followed asides.
    _sense_pool: list[dict[str, Any]]
    # Accumulated across widen loops: retrieved, not approved (retune bait).
    _unfollowed: list[dict[str, Any]]
    stats: dict[str, Any]
    topic_note: str
    language_note: str
    echo_note: str
    quote_setup: str
    topic: str
    qualitative: str
    verdict: str
    loop_count: int
    target_n: int
    tried_queries: list[str]
    emphasize: list[str]
    # Explicit period Sense candidates when the Ask has no archive claim.
    sense_forks: list[str]
    # Inspectable fork points: widen / bear_down / need_focus / brief
    decision_trail: list[dict[str, Any]]
    _user_logged: bool
    _nearby_queries: list[str]
    _vector_backend: str
    _next_query: str
    _bore_down: bool
    # Remaining bear-down Sense seeds (comparable top hits); empty when done.
    _bear_down_queue: list[str]
    # How many bear-down paths we launched this Ask (for elite merge).
    _bear_down_paths: int
    preview: str
    _preview_i: int


_threads: dict[str, ResearchState] = {}


def _ollama_ok() -> bool:
    try:
        r = httpx.get(f"{OLLAMA_BASE}/api/tags", timeout=2.0)
        r.raise_for_status()
        names = [m.get("name", "") for m in r.json().get("models", [])]
        return any(OLLAMA_MODEL in n or n.startswith(OLLAMA_MODEL) for n in names)
    except Exception:
        return False


def _chat(system: str, user: str, *, json_mode: bool = False, timeout: float = 45.0) -> str:
    if not _ollama_ok():
        return ""
    payload: dict[str, Any] = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "options": {"temperature": 0.3},
    }
    if json_mode:
        payload["format"] = "json"
    r = httpx.post(f"{OLLAMA_BASE}/api/chat", json=payload, timeout=timeout)
    r.raise_for_status()
    msg = r.json().get("message") or {}
    return str(msg.get("content") or "").strip()


def _append(state: ResearchState, agent: str, text: str) -> None:
    """User-facing turn (Agent 1)."""
    state.setdefault("messages", []).append({"role": "assistant", "agent": agent, "text": text})
    state["reply"] = text
    state["agent"] = agent


def _note(state: ResearchState, agent: str, text: str) -> None:
    """Specialist log — does not replace the user-facing reply."""
    state.setdefault("messages", []).append({"role": "assistant", "agent": agent, "text": text})


def _log_user(state: ResearchState) -> None:
    if state.get("_user_logged"):
        return
    msg = (state.get("user_message") or "").strip()
    state.setdefault("messages", []).append({"role": "user", "agent": "user", "text": msg})
    state["_user_logged"] = True


INTENT = (
    "You are Agent 1 at the first turn of ScriblerBot. Classify the utterance.\n"
    "kind=direct: they are addressing YOU — greetings, who you are, how Ask works.\n"
    "kind=research: they want lines from the Scriblerus archive.\n"
    "JSON only, one of:\n"
    '{"kind":"direct","answer":"brief reply"}\n'
    '{"kind":"research","interest":"short motif or topic label, not the whole sentence"}'
)

_CAP_STOP = {
    "the", "and", "but", "for", "with", "from", "this", "that", "when", "then",
    "thus", "yet", "nor", "not", "his", "her", "him", "their", "our", "your",
    "all", "some", "such", "these", "those", "while", "where", "what", "who",
    "whose", "which", "into", "upon", "over", "under", "after", "before",
    "great", "high", "more", "than", "they", "them", "she", "you", "its",
    "how", "why", "let", "now", "nor", "each", "both", "once", "here", "there",
    "still", "even", "ever", "never", "only", "also", "most", "many", "much",
    "like", "through", "against", "among", "between", "without", "within",
}

_COMMON_NOUNS = {
    "lives", "life", "death", "fate", "love", "time", "nature", "heaven",
    "earth", "world", "man", "men", "king", "kings", "god", "gods", "soul",
    "souls", "heart", "night", "day", "war", "peace", "fire", "blood", "hand",
    "hands", "eyes", "arms", "head", "mind", "name", "power", "rage", "pain",
    "joy", "fear", "hope", "care", "woe", "woes", "tears", "voice", "word",
    "words", "lines", "verse", "poem", "book",
}

_NAME_GAZETTEER: dict[str, tuple[str, str]] = {
    "jove": ("Jove", "god"),
    "jupiter": ("Jove", "god"),
    "zeus": ("Zeus", "god"),
    "apollo": ("Apollo", "god"),
    "phoebus": ("Phoebus", "god"),
    "minerva": ("Minerva", "god"),
    "pallas": ("Pallas", "god"),
    "athene": ("Athene", "god"),
    "athena": ("Athena", "god"),
    "juno": ("Juno", "god"),
    "hera": ("Hera", "god"),
    "venus": ("Venus", "god"),
    "mars": ("Mars", "god"),
    "neptune": ("Neptune", "god"),
    "pluto": ("Pluto", "god"),
    "hades": ("Hades", "god"),
    "dis": ("Dis", "god"),
    "styx": ("Styx", "place"),
    "tartarus": ("Tartarus", "place"),
    "acheron": ("Acheron", "place"),
    "erebus": ("Erebus", "place"),
    "proserpine": ("Proserpine", "god"),
    "persephone": ("Persephone", "god"),
    "cerberus": ("Cerberus", "thing"),
    "elysium": ("Elysium", "place"),
    "phlegethon": ("Phlegethon", "place"),
    "cocytus": ("Cocytus", "place"),
    "mercury": ("Mercury", "god"),
    "diana": ("Diana", "god"),
    "cupid": ("Cupid", "god"),
    "thetis": ("Thetis", "god"),
    "vulcan": ("Vulcan", "god"),
    "bacchus": ("Bacchus", "god"),
    "achilles": ("Achilles", "person"),
    "hector": ("Hector", "person"),
    "agamemnon": ("Agamemnon", "person"),
    "menelaus": ("Menelaus", "person"),
    "ulysses": ("Ulysses", "person"),
    "odysseus": ("Odysseus", "person"),
    "priam": ("Priam", "person"),
    "helen": ("Helen", "person"),
    "paris": ("Paris", "person"),
    "aeneas": ("Aeneas", "person"),
    "ajax": ("Ajax", "person"),
    "nestor": ("Nestor", "person"),
    "patroclus": ("Patroclus", "person"),
    "diomed": ("Diomed", "person"),
    "diomedes": ("Diomedes", "person"),
    "sarpedon": ("Sarpedon", "person"),
    "andromache": ("Andromache", "person"),
    "homer": ("Homer", "person"),
    "pope": ("Pope", "person"),
    "dulness": ("Dulness", "god"),
    "cibber": ("Cibber", "person"),
    "theobald": ("Theobald", "person"),
    "belinda": ("Belinda", "person"),
    "scriblerus": ("Scriblerus", "person"),
    "martinus": ("Martinus Scriblerus", "person"),
    "gulliver": ("Gulliver", "person"),
    "olympus": ("Olympus", "place"),
    "troy": ("Troy", "place"),
    "trojan": ("Trojans", "person"),
    "trojans": ("Trojans", "person"),
    "ilium": ("Ilium", "place"),
    "argos": ("Argos", "place"),
    "greece": ("Greece", "place"),
    "ida": ("Ida", "place"),
    "scamander": ("Scamander", "place"),
    "lilliput": ("Lilliput", "place"),
    "grubstreet": ("Grub Street", "place"),
    "fossile": ("Fossile", "person"),
    "plotwell": ("Plotwell", "person"),
    "plotw": ("Plotwell", "person"),
    "clink": ("Clink", "person"),
    "lemnos": ("Lemnos", "place"),
    "nereid": ("Nereid", "god"),
    "nereids": ("Nereids", "god"),
    "gorgon": ("Gorgon", "thing"),
}

_KIND_PROTOTYPES = (
    ("god", "an Olympian god or goddess, Jove Apollo Minerva, a divine epithet"),
    ("person", "a named mortal king hero poet or speaker"),
    ("place", "a city land river mountain or kingdom"),
    ("event", "a battle feast voyage quarrel or judgment"),
    ("thing", "a weapon ship crown altar or physical object"),
)

_STORY_SHAPES = (
    "a god appears, is invoked, or displays awful power",
    "mortal kings are compared with a god or king of kings",
    "a hero speaks in anger, pride, or vengeance",
    "a battle or contest is joined",
    "counsel, embassy, or court speech",
    "lament, prayer, or supplication",
    "satire of dullness, false sublime, or Grub Street",
    "precepts on writing, criticism, taste, or how to judge a poem",
    "moral character, virtue, vice, or advice to a living patron",
)
_SHAPE_SAY = (
    "divine presence or invocation",
    "kings set against a god",
    "anger, pride, or vengeance",
    "a battle or contest",
    "counsel or court speech",
    "lament or prayer",
    "satire of dullness",
    "critical precept",
    "moral precept",
)
_SHAPE_FLOOR = 0.42
_SHAPE_MARGIN = 0.08

_KIND_VECS = None
_SHAPE_VECS = None

ASK_GUIDANCE = (
    "Ask the literary corpus. Sense retrieval runs on your question; "
    "then you can Provide context or Explore sound on a line."
)

DIRECT_FALLBACK = ASK_GUIDANCE

# On-target / dig bar — not a discard gate. Holdable Matches use SOFT_FILL_FLOOR
# (~0.40): MiniLM mid-0.4 Motif neighbors are literarily real; do not strip them.
RESEARCH_MIN_SIM = 0.56
# Contrary Matches: Ask-cosine must be at or below this (more negative = stronger antithesis).
# Near-zero noise (−0.04…−0.09) is unrelated text, not an opposite idea — park it.
# Abstract Motifs (scary) rarely go deeply negative in MiniLM; use antithesis
# probes (_MOTIF_ANTONYMS) for real contrary holds rather than easing this bar.
RESEARCH_MAX_SIM_OPPOSITE = -0.10
# Antithesis-probe claim: strong hit on a period opposite, while Ask-cosine is
# *not* a Similar claim (MiniLM almost never goes deeply negative on abstracts).
RESEARCH_ANTITHESIS_PROBE_MIN = RESEARCH_MIN_SIM
RESEARCH_RANGE_MIN = 0.35
RESEARCH_ON_TARGET_MEAN = 0.60
NEIGHBOR_PROBE_MIN = 0.12  # still MiniLM/torch; too weak to keep, used to seed synonym passes
FAN_NODE = 12
FAN_EDGE = 4

# Period antitheses for Contrary Asks — Club/period poles, not WordNet.
# Used as *probes* (retrieve as Similar to the opposite word); desk Sense stays
# Ask-cosine. Claim = strong probe + Ask below Similar bar (see claim helper).
_MOTIF_ANTONYMS: dict[str, tuple[str, ...]] = {
    "intelligence": (
        "dulness",
        "dullness",
        "folly",
        "ignorance",
        "stupidity",
        "blockhead",
    ),
    "wit": ("dulness", "dullness", "folly", "dunce", "blockhead"),
    "sense": ("dulness", "dullness", "folly", "nonsense"),
    "reason": ("folly", "passion", "madness", "enthusiasm"),
    "virtue": ("vice", "folly", "corruption"),
    "vice": ("virtue",),
    "wisdom": ("folly", "dulness", "dullness", "ignorance"),
    "learning": ("ignorance", "dulness", "dullness", "illiteracy"),
    "knowledge": ("ignorance", "dulness", "dullness"),
    "truth": ("falsehood", "lying", "flattery"),
    "pride": ("humility", "modesty"),
    "vanity": ("modesty", "humility"),
    "ambition": ("contentment", "retirement"),
    "war": ("peace",),
    "peace": ("war",),
    "light": ("darkness", "night", "gloom"),
    "day": ("night",),
    "heaven": ("hell",),  # literary pole only — not a religion dump seed alone
    "hope": ("despair", "fear"),
    "love": ("hate", "indifference"),
    "beauty": ("ugliness", "deformity"),
    "order": ("chaos", "confusion", "anarchy"),
    "nature": ("art", "affectation"),
    # Fear / scary Motif → period calm, courage, ease (not near-zero prose noise).
    "scary": (
        "courage",
        "boldness",
        "valour",
        "valor",
        "safety",
        "security",
        "calm",
        "ease",
        "delight",
        "mirth",
        "joy",
        "confidence",
        "undaunted",
    ),
    "scared": (
        "courage",
        "boldness",
        "valour",
        "safety",
        "calm",
        "ease",
        "delight",
    ),
    "afraid": (
        "courage",
        "boldness",
        "valour",
        "safety",
        "calm",
        "undaunted",
        "confidence",
    ),
    "fright": (
        "courage",
        "boldness",
        "valour",
        "safety",
        "calm",
        "ease",
        "delight",
        "mirth",
    ),
    "fear": (
        "courage",
        "boldness",
        "valour",
        "safety",
        "hope",
        "confidence",
        "undaunted",
    ),
}

# Period / Scriblerian motif expansions when exact token is scarce in the archive.
# MiniLM WordPiece nearby-words often fail on rare lemmas like "automaton".
_MOTIF_SYNONYMS: dict[str, tuple[str, ...]] = {
    "automaton": (
        "automata",
        "clock-work",
        "clockwork",
        "engine",
        "engines",
        "machine",
        "machines",
        "machinery",
        "mechanic",
        "puppet",
        "puppets",
        "mechanism",
    ),
    "automata": (
        "automaton",
        "clock-work",
        "clockwork",
        "engine",
        "machine",
        "machines",
        "machinery",
        "mechanic",
        "puppet",
        "mechanism",
    ),
    # Modern sterile Asks → same Club machinery pole (word "robot" is not in archive).
    "robot": (
        "automaton",
        "automata",
        "clock-work",
        "clockwork",
        "engine",
        "engines",
        "machine",
        "machines",
        "machinery",
        "mechanic",
        "puppet",
        "puppets",
        "mechanism",
    ),
    "robots": (
        "automaton",
        "automata",
        "machine",
        "machines",
        "machinery",
        "engine",
        "puppet",
        "mechanism",
    ),
    "android": (
        "automaton",
        "automata",
        "machine",
        "machines",
        "puppet",
        "mechanism",
        "clock-work",
    ),
    "androids": (
        "automaton",
        "machine",
        "machines",
        "puppet",
        "mechanism",
    ),

    # British/American + near-period doubt lexicon — NOT religious antonyms like "faith".
    "skepticism": (
        "scepticism",
        "sceptical",
        "skeptical",
        "sceptic",
        "skeptic",
        "doubt",
        "doubting",
        "incredulity",
        "unbelief",
    ),
    "scepticism": (
        "skepticism",
        "sceptical",
        "skeptical",
        "sceptic",
        "skeptic",
        "doubt",
        "doubting",
        "incredulity",
        "unbelief",
    ),
    "skeptical": ("sceptical", "skepticism", "scepticism", "doubt", "sceptic", "skeptic"),
    "sceptical": ("skeptical", "skepticism", "scepticism", "doubt", "sceptic", "skeptic"),
    # Modern emotion Asks → period fright / fear lexicon (scary ̸∈ archive).
    "scary": (
        "fright",
        "frights",
        "frighted",
        "frightened",
        "affright",
        "affrighted",
        "fear",
        "fears",
        "fearful",
        "terror",
        "terrors",
        "dread",
        "dreadful",
        "horror",
        "horrors",
        "awful",
        "awfuls",
    ),
    "scared": (
        "fright",
        "frighted",
        "frightened",
        "affright",
        "affrighted",
        "fear",
        "fearful",
        "terror",
        "dread",
    ),
    "frightening": (
        "fright",
        "frighted",
        "affright",
        "terror",
        "dread",
        "dreadful",
        "horror",
        "awful",
    ),
    "afraid": (
        "fright",
        "frighted",
        "affright",
        "fear",
        "fearful",
        "terror",
        "dread",
    ),
}

# Single-token widen bait that too easily becomes a keyword dump in this corpus.
_WIDEN_BLOCKLIST = {
    "faith", "god", "gods", "lord", "christ", "heaven", "hell", "soul", "souls",
    "love", "man", "men", "nature", "world", "life", "death", "time", "truth",
    "power", "king", "queen", "heart", "mind", "good", "evil", "sin", "grace",
    # High-frequency verse glue — never a Sense probe (floods the desk).
    "another", "others", "other", "thing", "things", "place", "places",
    "great", "little", "every", "never", "still", "first", "last",
    "people", "nothing", "something", "everything", "anything", "someone",
    "anyone", "myself", "himself", "herself", "itself", "without", "within",
    "before", "after", "under", "about", "those", "these", "their", "there",
    "where", "which", "while", "whose", "would", "could", "should", "shall",
}


def _motif_synonym_queries(query: str) -> list[str]:
    """Hand period near-synonyms for short motif Asks (not WordNet)."""
    q = _interest_label(query).strip().lower()
    if not q:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for span in re.findall(r"[a-z]+(?:-[a-z]+)?", q):
        for syn in _MOTIF_SYNONYMS.get(span, ()):
            low = syn.lower()
            if low == q or low in seen:
                continue
            seen.add(low)
            out.append(syn)
    return out


def _motif_antonym_queries(query: str) -> list[str]:
    """Hand period antitheses for Contrary Asks (not WordNet, not MiniLM negation)."""
    q = _interest_label(query).strip().lower()
    if not q:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for span in re.findall(r"[a-z]+(?:-[a-z]+)?", q):
        for ant in _MOTIF_ANTONYMS.get(span, ()):
            low = ant.lower()
            if low == q or low in seen:
                continue
            seen.add(low)
            out.append(ant)
    return out


_PERIOD_FORK_PROMPT = (
    "You suggest Sense search motifs for an 18th-century Scriblerus Club archive "
    "(Pope, Swift, Gay, Arbuthnot). The reader's Ask has no close archive match. "
    "Return 2–4 short period words or phrases they might Sense instead — "
    "concrete period nouns (automaton, machine, clock-work, dulness, vanity…). "
    "No modern words. No commentary. JSON only: {\"forks\":[\"...\"]}"
)


def _llm_period_forks(ask: str) -> list[str]:
    """Optional Ollama period motifs when the hand map has nothing for this Ask."""
    q = _interest_label(ask).strip()
    if not q or len(q) > 64:
        return []
    raw = _chat(_PERIOD_FORK_PROMPT, q, json_mode=True, timeout=20.0)
    data = _parse_json(raw)
    forks = data.get("forks") if isinstance(data, dict) else None
    if not isinstance(forks, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    ask_l = q.lower()
    for item in forks:
        t = " ".join(str(item or "").split()).strip()
        if not t or len(t) > 40:
            continue
        low = t.lower()
        if low == ask_l or low in seen:
            continue
        if len(t.split()) > 4:
            continue
        seen.add(low)
        out.append(t)
        if len(out) >= 4:
            break
    return out


def _period_sense_forks(ask: str) -> list[str]:
    """
    Explicit period Sense candidates for the reader — not auto-widened, not a
    per-Ask hard map. Ask Ollama for period motifs when the archive has no claim.
    """
    return _llm_period_forks(ask)


_STOP_EMPHASIS = {
    "that", "this", "with", "from", "have", "were", "been", "their", "them",
    "which", "when", "what", "your", "into", "then", "than", "some", "upon",
}

_INTEREST_LEAD = re.compile(
    r"(?i)^(i(?:'m| am) (?:interested in|curious about|looking (?:for|into)|wondering about)|"
    r"i want to (?:know|read|explore|find)|tell me about|what(?:'s| is) (?:about )?|"
    r"can you (?:find|search|show)|looking for)\s+"
)

# Long pastes (headlines, sentences) dilute MiniLM against line embeddings.
_LONG_ASK_CHARS = 72
_LONG_ASK_CONTENT_WORDS = 8
_MOTIF_MAX_WORDS = 4

_MOTIF_COMPRESS = (
    "You extract a Sense search motif for an 18th-century Scriblerus Club archive "
    "(Pope, Swift, Gay, and related satire). "
    "Given a long Ask or news-like paste, return ONE short motif: 1–4 words, "
    "concrete nouns preferred (pride, dulness, famine, vanity, war, court, wit). "
    "No full sentence. No commentary. JSON only: {\"motif\":\"...\"}"
)

_NEWSY_STOP = {
    "says", "said", "amid", "after", "before", "during", "today", "yesterday",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "june", "july", "august", "september",
    "october", "november", "december", "breaking", "update", "report", "reports",
    "officials", "government", "president", "minister", "police", "according",
    "could", "would", "should", "about", "against", "between", "through",
    "people", "years", "year", "week", "weeks", "month", "months", "new",
    "first", "last", "next", "also", "still", "just", "over", "under", "into",
    "global", "leaders", "leader", "conflict", "diplomacy", "diplomatic",
    "rising", "warn", "warns", "warning", "fail", "fails", "failed", "failure",
    "official", "nation", "nations", "world", "international", "crisis",
}

# Prefer these when they appear in a long paste (Sense motifs that fit the archive).
_LITERARY_BOOST = {
    "pride", "vanity", "dulness", "dullness", "famine", "wit", "court", "war",
    "ambition", "folly", "vice", "virtue", "satire", "dunce", "dunciad",
    "spleen", "rage", "avarice", "luxury", "corruption", "hypocrisy",
    "affectation", "pedant", "pedantry", "dull", "knave", "coxcomb",
    "beau", "belle", "toilet", "lock", "sylph", "gulliver", "yahoo",
    "houyhnhnm", "laputa", "lagado", "struldbrug", "beggar", "opera",
}


def _ask_is_long(text: str) -> bool:
    msg = (text or "").strip()
    if not msg:
        return False
    if len(msg) >= _LONG_ASK_CHARS:
        return True
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", msg)
    content = [
        w
        for w in words
        if w.lower() not in _CAP_STOP
        and w.lower() not in _STOP_EMPHASIS
        and w.lower() not in _NEWSY_STOP
        and len(w) >= 3
    ]
    return len(content) >= _LONG_ASK_CONTENT_WORDS


def _motif_heuristic(text: str) -> str:
    """
    Offline fallback when Ollama is down: pick a few contentful tokens.
    Prefer literary / period nouns over news filler.
    """
    msg = (text or "").strip()
    segment = re.split(r"[.!?;:\n|/]+", msg, maxsplit=1)[0].strip() or msg
    tokens = re.findall(r"[A-Za-z][A-Za-z'-]{2,}", segment)
    scored: list[tuple[float, str]] = []
    seen: set[str] = set()
    for i, tok in enumerate(tokens):
        low = tok.lower()
        if low in seen:
            continue
        if low in _CAP_STOP or low in _STOP_EMPHASIS or low in _NEWSY_STOP:
            continue
        if low in _COMMON_NOUNS and len(low) < 5 and low not in _LITERARY_BOOST:
            continue
        seen.add(low)
        score = len(low) * 1.1 - i * 0.2
        if low in _LITERARY_BOOST or low in _MOTIF_SYNONYMS:
            score += 8.0
        if tok[:1].isupper() and i < 6 and low in _LITERARY_BOOST:
            score += 1.0
        scored.append((score, low))
    scored.sort(key=lambda t: (-t[0], t[1]))
    literary = [w for s, w in scored if s >= 8.0]
    if literary:
        return " ".join(literary[:2])
    picks = [w for _, w in scored[:_MOTIF_MAX_WORDS]]
    if not picks:
        for tok in tokens:
            low = tok.lower()
            if low in _CAP_STOP or low in _STOP_EMPHASIS or low in _NEWSY_STOP:
                continue
            picks.append(low)
            if len(picks) >= 2:
                break
    return " ".join(picks[:_MOTIF_MAX_WORDS]).strip()


def _compress_to_sense_motif(text: str) -> tuple[str, str]:
    """
    Return (motif, how) where how is 'as-is' | 'ollama' | 'heuristic'.
    Short Asks pass through; long pastes compress before MiniLM embed.
    """
    label = _interest_label(text)
    if not label:
        return "", "as-is"
    if not _ask_is_long(label):
        return label, "as-is"
    if _ollama_ok():
        raw = _chat(_MOTIF_COMPRESS, label, json_mode=True, timeout=20.0)
        data = _parse_json(raw)
        motif = re.sub(r"\s+", " ", str(data.get("motif") or "")).strip().strip("\"'")
        words = motif.split()
        if 1 <= len(words) <= 6 and len(motif) <= 64:
            return motif, "ollama"
    heuristic = _motif_heuristic(label)
    return (heuristic or label.split()[0]), "heuristic"


_META_QUESTION = re.compile(
    r"(?i)\b("
    r"who are you|what are you|what can you do|how do you work|"
    r"how does (this|ask|the (tool|app|bot|desk)) work|how does this|what is this|"
    r"how do i (use|search|ask)|help( me)?( use| with this)?|"
    r"your (name|role|job)|are you (an |a )?(ai|bot|agent|llm)|"
    r"what (is|are) (sense|sound|ask)|difference between sense and sound|"
    r"ask tab|this (tool|app|bot|desk)|"
    r"do i need ollama|is ollama|what is chroma|what is langgraph|"
    r"can you (hear|understand) me"
    r")\b"
)
_GREETING_ONLY = re.compile(
    r"(?i)^(hi|hello|hey|thanks|thank you|good (morning|evening|afternoon)|ok|okay)\W*$"
)


def classify_intent(message: str) -> tuple[IntentKind, str]:
    """Greetings and 'how does this work' are chat. Everything else is a corpus search."""
    msg = (message or "").strip()
    print("message is... ", message)
    if not msg:
        return "direct", ""
    if _GREETING_ONLY.match(msg) or _META_QUESTION.search(msg):
        return "direct", ""
    return "research", _interest_label(msg)


def _interest_label(text: str) -> str:
    """Strip 'I'm interested in…' so Sense is a motif, not the whole utterance."""
    msg = (text or "").strip()
    stripped = _INTEREST_LEAD.sub("", msg).strip(" .?!,")
    return stripped or msg


def _emphasize_words(hits: list[dict[str, Any]], extra: list[str] | None = None) -> list[str]:
    """Charged words in Sense lines — seeds for Sound ripples."""
    found: list[str] = []
    seen: set[str] = set()

    def add(word: str) -> None:
        w = (word or "").strip()
        if len(w) < 4:
            return
        key = w.lower()
        if key in _STOP_EMPHASIS or key in seen:
            return
        seen.add(key)
        found.append(w)

    for item in extra or []:
        add(item)
    for h in hits[:6]:
        text = h.get("text") or ""
        for tok in re.findall(r"[A-Z][A-Za-z']{3,}|[A-Za-z']{5,}", text):
            add(tok)
            if len(found) >= 8:
                return found
    return found


_WORD_BANK: list[str] | None = None
_WORD_VECS = None


def _content_words(text: str) -> list[str]:
    return [
        w for w in re.findall(r"[A-Za-z']{4,}", text or "")
        if w.lower() not in _STOP_EMPHASIS
    ]


def _hf_word_bank() -> tuple[list[str], Any] | tuple[None, None]:
    """MiniLM tokenizer vocab — Hugging Face language corpus already on disk."""
    global _WORD_BANK, _WORD_VECS
    if _WORD_BANK is not None and _WORD_VECS is not None:
        return _WORD_BANK, _WORD_VECS
    try:
        import ml

        model = ml.load_model()
        vocab = model.tokenizer.get_vocab()
        words = [
            tok
            for tok, _idx in sorted(vocab.items(), key=lambda kv: kv[1])
            if tok.isalpha()
            and tok.islower()
            and 4 <= len(tok) <= 14
            and not tok.startswith("#")
        ][:3500]
        vecs = ml.embed(words).detach().cpu()
        _WORD_BANK, _WORD_VECS = words, vecs
        return _WORD_BANK, _WORD_VECS
    except Exception:
        return None, None


def _hf_nearby_words(query: str, k: int = 8, *, min_sim: float = 0.42) -> list[str]:
    """Nearest vocab tokens to the query in all-MiniLM-L6-v2 space.

    This *is* the sterile-Ask synonym fan-out seed (period_vocab / semantic_cousin).
    Must use ``semantic=True`` on the widen guard — stem overlap would drop
    horror/fear for terrifying and leave only hand ``_MOTIF_SYNONYMS`` working.
    min_sim still drops weak topic drift; blocklist still blocks faith dumps.
    """
    q = (query or "").strip()
    if not q:
        return []
    try:
        import torch
        import ml

        words, vecs = _hf_word_bank()
        if not words or vecs is None:
            return []
        qv = ml.embed([q])[0].detach().cpu()
        sims = torch.nn.functional.cosine_similarity(qv.unsqueeze(0), vecs)
        take = min(k + 24, len(words))
        vals, idx = torch.topk(sims, take)
        skip = {w.lower() for w in _content_words(q)} | _STOP_EMPHASIS | _WIDEN_BLOCKLIST
        out: list[str] = []
        for score, i in zip(vals.tolist(), idx.tolist()):
            if float(score) < min_sim:
                break
            w = words[i]
            if w.lower() in skip:
                continue
            # Cosine-gated neighbors — do not require stem overlap with the Ask.
            if not _widen_query_ok(q, w, semantic=True):
                continue
            out.append(w)
            if len(out) >= k:
                break
        return out
    except Exception:
        return []


def _stem_bucket(word: str) -> str:
    """Crude stem so skepticism / sceptical / skeptic collide; faith does not."""
    w = re.sub(r"[^a-z]", "", (word or "").lower())
    w = w.replace("scept", "skept")
    for suf in (
        "icism", "ical", "ism", "ist", "ive", "ion", "ing", "ness", "ment",
        "ous", "ied", "ies", "ed", "es", "s",
    ):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            w = w[: -len(suf)]
            break
    return w[:7] if len(w) >= 7 else w


def _widen_query_ok(
    original: str,
    candidate: str,
    *,
    semantic: bool = False,
) -> bool:
    """True when a widen query is still about the Ask — not a keyword dump to another topic.

    Stem overlap is the default guard (stops skepticism → faith from a weak line).
    ``semantic=True`` is for MiniLM-vetted vocab neighbors when the Ask has no
    claim yet — modern motifs often share no stem with period near-synonyms,
    and those must still be allowed to fan out.
    """
    orig = _interest_label(original).strip()
    cand = " ".join((candidate or "").split())
    if not orig or not cand:
        return False
    if cand.lower() == orig.lower():
        return False
    # Full verse lines as Sense queries are how "faith…" latches from a weak neighbor.
    if len(cand.split()) > 5 or len(cand) > 48:
        return False
    # Possessive / elided place crumbs (Tow'r's) are not motifs — steam→steams asides
    # were mining these and stomping better Ask neighbors.
    if re.search(r"['’]", cand):
        return False
    tokens = [t.lower() for t in re.findall(r"[a-z]+(?:-[a-z]+)?", cand.lower())]
    if not tokens:
        return False
    if any(t in _WIDEN_BLOCKLIST for t in tokens):
        return False
    o_stems = {_stem_bucket(t) for t in _content_words(orig)}
    c_stems = {_stem_bucket(t) for t in _content_words(cand)}
    if o_stems & c_stems:
        return True
    # Curated motif expansions are trusted.
    for span in re.findall(r"[a-z]+(?:-[a-z]+)?", orig.lower()):
        if cand.lower() in {s.lower() for s in _MOTIF_SYNONYMS.get(span, ())}:
            return True
    # MiniLM-near single motifs only — never mine this from a verse dump.
    if semantic and len(tokens) <= 3:
        return True
    return False


def _lexical_synonym_queries(
    query: str,
    *,
    k: int = 8,
    min_sim: float = 0.45,
    limit: int = 8,
) -> list[str]:
    """Sense queries from MiniLM nearby words — not WordNet/NLTK.

    Typed widen label: ``semantic_cousin`` (no period attestation gate).
    """
    q = _interest_label(query)
    terms = _content_words(q)
    nearby: list[str] = []
    seen: set[str] = set()
    for w in _hf_nearby_words(q, k=k, min_sim=min_sim):
        low = w.lower()
        if low not in seen:
            seen.add(low)
            nearby.append(w)
    out: list[str] = []
    used: set[str] = set()

    def push(text: str) -> None:
        t = " ".join((text or "").split())
        if not t or t.lower() == q.lower() or t.lower() in used:
            return
        # HF neighbors are already cosine-gated; allow non-stem period near-synonyms.
        if not _widen_query_ok(q, t, semantic=True):
            return
        used.add(t.lower())
        out.append(t)

    for nb in nearby:
        replaced = False
        for term in terms:
            if term.lower() == nb.lower():
                continue
            if re.search(rf"\b{re.escape(term)}\b", q, re.I):
                push(re.sub(rf"\b{re.escape(term)}\b", nb, q, count=1, flags=re.I))
                replaced = True
                break
        if not replaced:
            push(nb)
        if len(out) >= limit:
            break
    return out


def _period_vocab_queries(
    query: str,
    *,
    k: int = 12,
    min_sim: float = STERILE_FANOUT_MIN_SIM,
    limit: int = 8,
) -> list[str]:
    """MiniLM neighbors ∩ ECCO attestation — typed ``period_vocab`` widen bait.

    Does not change Club Postgres retrieve; only which probe we try next.
    """
    q = _interest_label(query)
    if not q:
        return []
    try:
        from training import period_vocab
    except ImportError:
        return []
    # Prefer local cache; never block Ask on a network fetch mid-loop.
    period_vocab.ensure_cached(download=False)
    neighbors = _hf_nearby_words(q, k=k, min_sim=min_sim)
    if not neighbors:
        return []
    ranked = period_vocab.rank_period_candidates(neighbors, limit=max(limit * 2, 8))
    out: list[str] = []
    used: set[str] = set()
    for row in ranked:
        w = str(row.get("word") or "").strip()
        if not w or w.lower() in used:
            continue
        if not _widen_query_ok(q, w, semantic=True):
            continue
        used.add(w.lower())
        out.append(w)
        if len(out) >= limit:
            break
    return out


def _note_widen_meta(
    state: ResearchState,
    queries: list[str],
    relation: str,
    *,
    ecco_n: dict[str, int] | None = None,
) -> None:
    """Stamp typed fan-out labels; first writer wins (higher-priority bucket)."""
    meta = dict(state.get("_widen_meta") or {})
    for q in queries:
        key = (q or "").strip().lower()
        if not key or key in meta:
            continue
        entry: dict[str, Any] = {"relation": relation}
        if ecco_n and key in ecco_n:
            entry["ecco_n"] = int(ecco_n[key])
        elif relation == "period_vocab":
            try:
                from training import period_vocab

                n = period_vocab.ecco_freq(q)
                if n:
                    entry["ecco_n"] = n
            except Exception:
                pass
        meta[key] = entry
    state["_widen_meta"] = meta


def _widen_meta_for(state: ResearchState, query: str) -> dict[str, Any]:
    key = (query or "").strip().lower()
    if not key:
        return {}
    return dict((state.get("_widen_meta") or {}).get(key) or {})


def node_guidance() -> str:
    return ASK_GUIDANCE


def _parse_json(raw: str) -> dict[str, Any]:
    if not raw:
        return {}
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return {}
    return {}


def _first_line(hit: dict[str, Any]) -> str:
    """Full first line — identity for Matches vs Not Followed."""
    t = (hit.get("match_text") or hit.get("text") or hit.get("full_text") or "").strip()
    return t.split("\n")[0].strip()


def _seed_line(hit: dict[str, Any]) -> str:
    """Short display seed (Ask chip / focus move)."""
    return " ".join(_first_line(hit).split()[:18])


def _sense_item(hit: dict[str, Any], *, channel: str, role: str) -> dict[str, Any]:
    seed = hit.get("match_text") or ""
    display = hit.get("full_text") or hit.get("text") or seed
    if not seed:
        seed = (hit.get("text") or "").split("\n")[0]
    item = {
        "table": hit.get("table") or "",
        "id": hit.get("id"),
        "source": hit.get("source") or "",
        "category": hit.get("category") or "",
        "text": display,
        "full_text": display,
        "match_text": seed or display,
        "similarity": float(hit.get("similarity") or 0.0),
        "channel": channel,
        "role": role,
        "speaker": hit.get("speaker") or "",
        "context": hit.get("context") or "",
        "work_title": literary_works.stamp_work_title(hit),
    }
    if hit.get("display_unit"):
        item["display_unit"] = hit["display_unit"]
    for key in (
        "sound_to_ask",
        "sound_role",
        "sound_label",
        "sound_bind",
        "sound_bind_n",
        "sound_boxes",
        "poetic",
        "exact_match",
        "widen_probe",
        "probe_similarity",
        "sense_claim",
        "sense_claim_form",
        "sense_claim_note",
    ):
        if hit.get(key) is not None:
            item[key] = hit[key]
    return item


def _queries_from_vector_hits(
    hits: list[dict[str, Any]],
    original: str,
    *,
    semantic: bool = False,
) -> list[str]:
    """Next widen queries from strong MiniLM neighbors only — not 0.12 probe ghosts.

    ``semantic=True`` (sterile Ask, no claim yet): allow short motifs that do not
    share a stem with the Ask, still blocklisted against faith/power dumps.
    """
    orig = _interest_label(original)
    orig_low = orig.lower()
    terms = _content_words(orig)
    out: list[str] = []
    seen: set[str] = set()

    def push(text: str) -> None:
        t = " ".join((text or "").split())
        if not t or t.lower() == orig_low or t.lower() in seen:
            return
        if not _widen_query_ok(orig, t, semantic=semantic):
            return
        seen.add(t.lower())
        out.append(t)

    # Ignore weak probe rows — they are how skepticism latched onto "faith".
    strong = [
        h
        for h in hits
        if float(h.get("similarity") or 0) >= RESEARCH_RANGE_MIN
    ][:8]
    for h in strong:
        # Prefer short motif words from the line, not the whole verse as a Sense query.
        span = h.get("text") or h.get("full_text") or ""
        words = _content_words(span)
        if semantic:
            # Sterile fan-out: fewer, longer tokens — skip verse glue.
            words = [w for w in words if len(w) >= 6][:2]
        else:
            words = words[:6]
        for w in words:
            if w.lower() in orig_low:
                continue
            if len(w) < 5:
                continue
            push(w)
            if semantic:
                # Don't expand every aside-token through the HF bank on a sterile Ask.
                continue
            for nb in _hf_nearby_words(w, k=2, min_sim=0.48):
                push(nb)
                for term in terms:
                    if term.lower() == nb.lower():
                        continue
                    if re.search(rf"\b{re.escape(term)}\b", orig, re.I):
                        push(re.sub(rf"\b{re.escape(term)}\b", nb, orig, count=1, flags=re.I))
        if len(out) >= 8:
            break
    return out


def _keep_sense(item: dict[str, Any], *, min_sim: float = 0.0) -> bool:
    if min_sim and float(item.get("similarity") or 0) < min_sim:
        return False
    text = item.get("full_text") or item.get("text") or ""
    return scriblerus_search.is_searchable_sense_text(text)


def _surface_phone_false_sense(ask: str, hit: dict[str, Any]) -> bool:
    """True when Sound name-echo explains proximity without a lexical Ask token.

    Uses live ``name_echo_score`` + ``lexical_match_score`` — no word lists.
    High phone/surface kinship with no token motif is Sound leakage, not Sense.
    """
    ask0 = _interest_label(ask).strip()
    if not ask0:
        return False
    if hit.get("exact_match") or _exact_claim_hit(ask0, hit):
        return False
    text = hit.get("match_text") or hit.get("full_text") or hit.get("text") or ""
    if not text:
        return False
    try:
        lex = float(scriblerus_search.lexical_match_score(ask0, str(text)))
        if lex < 0.5 and len(scriblerus_search.content_keyword_spans(ask0)) >= 2:
            lex = max(
                lex, float(scriblerus_search.content_stem_match_score(ask0, str(text)))
            )
    except Exception:
        lex = 0.0
    if lex >= 0.5:
        return False
    try:
        import prosody_analyzer

        ne = float(prosody_analyzer.name_echo_score(ask0, str(text)))
    except Exception:
        return False
    # Same floor Sound uses for name-echo ranking.
    return ne >= 0.55


def _hit_claim_worthy(
    hit: dict[str, Any],
    *,
    ask: str = "",
    floor: float = RESEARCH_MIN_SIM,
) -> bool:
    """Hard claim / on-target — dig & Sense % labels, not Match membership.

    Soft-fill stamps never count as a hard claim. Match retention uses
    ``_hit_hold_worthy`` (hold floor = RESEARCH_RANGE_MIN).
    """
    if hit.get("soft_fill"):
        return False
    ask0 = (ask or str(hit.get("sense_ask") or "")).strip()
    if ask0 and _surface_phone_false_sense(ask0, hit):
        return False
    if hit.get("exact_match"):
        return True
    ask_sim = float(hit.get("similarity") or 0)
    if ask_sim >= floor:
        return True
    # Sterile desk: better Ask-cosine neighbor kept over a weaker probe hold.
    if hit.get("sterile_ask_keep") and ask_sim >= PROBE_HOLD_ASK_FLOOR:
        return True
    probe = str(hit.get("widen_probe") or "").strip()
    if not probe:
        return False
    if ask_sim < PROBE_HOLD_ASK_FLOOR:
        return False
    if _exact_claim_hit(probe, hit) or _exact_sense_hit(probe, hit):
        return True
    ps = hit.get("probe_similarity")
    return ps is not None and float(ps) >= RESEARCH_MIN_SIM


def _hit_hold_worthy(
    hit: dict[str, Any],
    *,
    ask: str = "",
    floor: float = RESEARCH_RANGE_MIN,
) -> bool:
    """May stay on Matches — Motif neighbors at/above the range hold floor.

    MiniLM ~0.35–0.50 is often a real period Motif neighbor for a modern Ask.
    The 0.56 claim bar is for on-target dig, not for stripping those lines.
    """
    ask0 = (ask or str(hit.get("sense_ask") or "")).strip()
    if ask0 and _surface_phone_false_sense(ask0, hit):
        return False
    if hit.get("exact_match"):
        return True
    if _hit_claim_worthy(hit, ask=ask0):
        return True
    ask_sim = float(hit.get("similarity") or 0)
    return ask_sim >= float(floor)


def _hit_contrary_claim_worthy(
    hit: dict[str, Any],
    *,
    ceiling: float = RESEARCH_MAX_SIM_OPPOSITE,
) -> bool:
    """Contrary Matches require Ask-cosine ≤ ceiling (real opposition).

    Antithesis Motif probes (courage for scary) only *retrieve* candidates;
    they must not claim on near-zero / positive Ask cosine just because the
    probe token is on the line — that hardcodes Motif theatre, not contrary Sense.
    """
    if hit.get("soft_fill"):
        return False
    ask_sim = float(hit.get("similarity") or 0)
    return ask_sim <= float(ceiling)


def _has_sense_claim(
    hits: list[dict[str, Any]],
    *,
    relation: str = "similar",
    ask: str = "",
) -> bool:
    rel = (relation or "similar").lower()
    if rel in {"opposite", "contrary"}:
        return any(_hit_contrary_claim_worthy(h) for h in hits)
    return any(_hit_claim_worthy(h, ask=ask) for h in hits)


def _probe_claim_worthy(hit: dict[str, Any], probe: str) -> bool:
    """True when a widen-probe retrieve earned a hold for that period motif."""
    p = (probe or "").strip()
    if not p:
        return False
    if _exact_claim_hit(p, hit) or _exact_sense_hit(p, hit):
        return True
    ps = hit.get("probe_similarity")
    if ps is not None:
        return float(ps) >= RESEARCH_MIN_SIM
    # Not re-anchored yet — similarity is still the probe cosine.
    return float(hit.get("similarity") or 0) >= RESEARCH_MIN_SIM


def _prepare_probe_claim_hits(
    hits: list[dict[str, Any]],
    probe: str,
    *,
    ask: str = "",
) -> list[dict[str, Any]]:
    """Stamp fan-out rows; desk Sense stays Ask-cosine (never probe lexical 1.00)."""
    p = (probe or "").strip()
    if not p:
        return []
    ask0 = (ask or "").strip()
    out: list[dict[str, Any]] = []
    for h in hits:
        if not _probe_claim_worthy(h, p):
            continue
        tagged = dict(h)
        # Do not overwrite Ask ``similarity`` with probe fitness.
        if tagged.get("probe_similarity") is None and tagged.get("similarity") is not None:
            tagged["probe_similarity"] = float(tagged["similarity"])
        tagged["widen_probe"] = p
        tagged["probe_exact"] = bool(
            _exact_claim_hit(p, tagged) or _exact_sense_hit(p, tagged)
        )
        if ask0:
            tagged["exact_match"] = bool(_exact_claim_hit(ask0, tagged))
        ask_sim = float(tagged.get("similarity") or 0)
        if ask_sim < PROBE_HOLD_ASK_FLOOR and not tagged.get("exact_match"):
            continue
        if ask0 and _surface_phone_false_sense(ask0, tagged):
            continue
        out.append(tagged)
    return out


def _sterile_ask_rivals(
    state: ResearchState,
    probe_hits: list[dict[str, Any]],
    *,
    ask: str,
    floor: float = PROBE_HOLD_ASK_FLOOR,
) -> list[dict[str, Any]]:
    """Ask-cosine neighbors better than the probe holds — keep them on Matches.

    Sterile widen (steam-carriage → Tow'r's via steams) must not replace a stronger
    first-pass Trivia/carts hit with a weaker probe-exact line.
    """
    if not probe_hits:
        return []
    best_probe = max(float(h.get("similarity") or 0) for h in probe_hits)
    ask0 = (ask or "").strip()
    probe_keys = {_hit_key(h) for h in probe_hits}
    pool = (
        list(state.get("_unfollowed") or [])
        + list(state.get("_sense_pool") or [])
        + list(state.get("_pass_hits") or [])
        + list(state.get("hits") or [])
    )
    rivals: list[dict[str, Any]] = []
    seen: set[str] = set(probe_keys)
    for h in pool:
        key = _hit_key(h)
        if key in seen:
            continue
        seen.add(key)
        if h.get("legible") is False or h.get("valid") is False:
            continue
        sim = float(h.get("similarity") or 0)
        if sim < floor or sim <= best_probe:
            continue
        if ask0 and _surface_phone_false_sense(ask0, h):
            continue
        text = str(h.get("match_text") or h.get("text") or h.get("full_text") or "")
        if not scriblerus_search.is_searchable_sense_text(text):
            continue
        tagged = dict(h)
        tagged["sterile_ask_keep"] = True
        tagged.pop("widen_probe", None)
        tagged.pop("probe_exact", None)
        rivals.append(tagged)
    rivals.sort(key=lambda h: float(h.get("similarity") or 0), reverse=True)
    return scriblerus_search.diversify_by_source(
        rivals, 8, max_share=0.45, min_cap=1
    )


# Keep enough asides that first-pass near-misses survive later widen floods.
_UNFOLLOWED_CAP = 80


def _trim_unfollowed(
    rows: list[dict[str, Any]],
    *,
    relation: str = "similar",
    cap: int = _UNFOLLOWED_CAP,
) -> list[dict[str, Any]]:
    """Retain the most inspectable asides — not merely the newest widen noise."""
    if len(rows) <= cap:
        return list(rows)
    rel = (relation or "similar").lower()
    if rel in {"opposite", "contrary"}:
        ranked = sorted(
            rows,
            key=lambda h: float(h.get("similarity") or 0),
        )
    else:
        # Similar: highest Ask cosine near-misses stay visible in Not followed.
        ranked = sorted(
            rows,
            key=lambda h: float(h.get("similarity") or 0),
            reverse=True,
        )
    return ranked[:cap]


def _park_as_unfollowed(
    state: ResearchState,
    hits: list[dict[str, Any]],
    *,
    reason: str,
) -> int:
    """Send rows to Not followed without stamping them as Matches."""
    if not hits:
        return 0
    prior = list(state.get("_unfollowed") or [])
    seen = {_hit_key(h) for h in prior}
    seen_fp = {_text_fingerprint(h) for h in prior if _text_fingerprint(h)}
    for h in state.get("approved_hits") or []:
        seen.add(_hit_key(h))
        fp = _text_fingerprint(h)
        if fp:
            seen_fp.add(fp)
    n = 0
    for h in hits:
        key = _hit_key(h)
        fp = _text_fingerprint(h)
        if key in seen or (fp and fp in seen_fp):
            continue
        seen.add(key)
        if fp:
            seen_fp.add(fp)
        tagged = dict(h)
        tagged["followed"] = False
        tagged["aside_reason"] = reason
        tagged.pop("approved", None)
        prior.append(tagged)
        n += 1
    relation = (state.get("relation") or "similar").lower()
    state["_unfollowed"] = _trim_unfollowed(prior, relation=relation)
    return n


def _relinquish_unclaimed_holds(state: ResearchState) -> int:
    """Drop only true weak / non-contrary holds — not mid-0.4 Motif neighbors.

    Similar: keep anything hold-worthy (≥ SOFT_FILL_FLOOR / exact / claim).
    Contrary: still require the contrary ceiling. Name-echo stays out.
    """
    relation = (state.get("relation") or "similar").lower()
    ask = str(state.get("research_interest") or state.get("focus") or "").strip()
    if relation == "similar":

        def worthy(h: dict[str, Any]) -> bool:
            return _hit_hold_worthy(h, ask=ask)

    elif relation in {"opposite", "contrary"}:
        worthy = _hit_contrary_claim_worthy
    else:
        return 0
    approved = [h for h in (state.get("approved_hits") or []) if h.get("approved")]
    if not approved:
        return 0
    keep: list[dict[str, Any]] = []
    drop_echo: list[dict[str, Any]] = []
    drop_weak: list[dict[str, Any]] = []
    for h in approved:
        if worthy(h):
            keep.append(h)
        elif relation == "similar" and ask and _surface_phone_false_sense(ask, h):
            drop_echo.append(h)
        else:
            drop_weak.append(h)
    if not drop_echo and not drop_weak:
        return 0
    state["approved_hits"] = _rank_hits_by_sense(keep, relation=relation) if keep else []
    n = 0
    if drop_echo:
        n += _park_as_unfollowed(state, drop_echo, reason="name_echo_not_motif")
    if drop_weak:
        reason = (
            "below_claim"
            if relation in {"opposite", "contrary"}
            else "below_floor"
        )
        n += _park_as_unfollowed(state, drop_weak, reason=reason)
    return n


def _anchor_hits_to_ask(
    hits: list[dict[str, Any]],
    ask: str,
    *,
    probe_query: str = "",
) -> None:
    """
    Re-score hits against the original Ask (research_interest).

    Widen / bear-down retrieve with a *different* Sense query; their raw
    cosine is to that probe, not the Ask. Ranking and elite-merge on probe
    scores clobbers earlier Ask-relative holds and drops them without an aside.
    """
    ask_l = (ask or "").strip()
    if not ask_l or not hits:
        return
    probe_l = (probe_query or "").strip()
    if probe_l and probe_l.lower() == ask_l.lower():
        return
    texts = [
        str(h.get("match_text") or h.get("text") or h.get("full_text") or "")[:480]
        for h in hits
    ]
    try:
        import torch

        model = scriblerus_search.load_model()
        with torch.no_grad():
            tvs = model.encode(texts, convert_to_tensor=True).detach().cpu()
        if tvs.ndim == 1:
            tvs = tvs.unsqueeze(0)
        motif_vecs = scriblerus_search.motif_query_embeddings(ask_l)
        if motif_vecs is not None and getattr(motif_vecs, "shape", (0,))[0] > 1:
            sims = scriblerus_search.max_motif_cosine(motif_vecs, tvs)
        else:
            import torch.nn.functional as F

            qv = motif_vecs[0] if motif_vecs is not None and motif_vecs.numel() else (
                model.encode([ask_l], convert_to_tensor=True)[0].detach().cpu()
            )
            sims = F.cosine_similarity(qv.unsqueeze(0), tvs)
        for i, h in enumerate(hits):
            old = float(h.get("similarity") or 0)
            if h.get("probe_similarity") is None:
                h["probe_similarity"] = old
            if probe_l:
                h["probe_query"] = probe_l
            h["similarity"] = float(sims[i])
    except Exception as exc:
        print(f"[research_graph] ask re-score skipped: {type(exc).__name__}: {exc}")
        return


def _exact_sense_hit(query: str, hit: dict[str, Any]) -> bool:
    """True when the Ask’s lexical anchor is present in the line (exact token hit)."""
    q = (query or "").strip()
    if not q:
        return False
    text = hit.get("match_text") or hit.get("full_text") or hit.get("text") or ""
    try:
        return scriblerus_search.lexical_match_score(q, str(text)) >= 1.0
    except Exception:
        return False


def _curated_motif_forms(ask: str) -> list[str]:
    """Ask tokens + inflection + hand period synonyms from `_MOTIF_SYNONYMS`."""
    ask0 = _interest_label(ask).strip()
    if not ask0:
        return []
    out: list[str] = []
    seen: set[str] = set()

    def push(form: str) -> None:
        f = (form or "").strip()
        if not f or f.lower() in seen:
            return
        seen.add(f.lower())
        out.append(f)

    for span in re.findall(r"[a-z]+(?:-[a-z]+)?", ask0.lower()):
        for form in scriblerus_search._english_inflection_variants(span):
            push(form)
        for syn in _MOTIF_SYNONYMS.get(span, ()):
            push(syn)
            for form in scriblerus_search._english_inflection_variants(syn):
                push(form)
    return out


def _matched_motif_form(ask: str, hit: dict[str, Any]) -> str:
    """Which Ask token or curated synonym is lexically on the line (else \"\")."""
    ask0 = _interest_label(ask).strip()
    if not ask0:
        return ""
    text = hit.get("match_text") or hit.get("full_text") or hit.get("text") or ""
    if not text:
        return ""
    try:
        content = scriblerus_search.content_keyword_spans(ask0)
        # Multi-word Motifs: exact only when every stem is on the line.
        # A single stem (tribal→tribe) must not stamp Ask 1.00 / exact-claim
        # and crowd out meaning neighbors — those use max Motif cosine.
        if len(content) >= 2:
            if scriblerus_search.lexical_match_score(ask0, str(text)) >= 1.0:
                return ask0
            return ""
        if scriblerus_search.lexical_match_score(ask0, str(text)) >= 1.0:
            return ask0
        for form in _curated_motif_forms(ask0):
            if form.lower() == ask0.lower():
                continue
            if scriblerus_search.lexical_match_score(form, str(text)) >= 1.0:
                return form
    except Exception:
        return ""
    return ""


def _exact_claim_hit(ask: str, hit: dict[str, Any]) -> bool:
    """Claim-worthy lexical hit: Ask token or a curated period synonym of the Ask.

    Probe queries like \"another\" never stamp exact — only the Ask and its
    hand-map synonyms (e.g. automaton → machine).
    """
    return bool(_matched_motif_form(ask, hit))


def _stamp_sense_claim_meta(hit: dict[str, Any], ask: str) -> None:
    """Desk-facing claim note: exact · machine / probe · clock-work / cosine."""
    ask0 = _interest_label(ask).strip()
    form = _matched_motif_form(ask0, hit) if ask0 else ""
    if form:
        hit["exact_match"] = True
        hit["sense_claim"] = "exact"
        hit["sense_claim_form"] = form
        hit["sense_claim_note"] = f"exact · {form}"
        return
    probe = str(hit.get("widen_probe") or hit.get("probe_query") or "").strip()
    if probe and float(hit.get("probe_similarity") or 0) >= RESEARCH_MIN_SIM:
        hit["sense_claim"] = "probe"
        hit["sense_claim_form"] = probe
        hit["sense_claim_note"] = f"probe · {probe}"
        return
    if float(hit.get("similarity") or 0) >= RESEARCH_MIN_SIM:
        hit["sense_claim"] = "cosine"
        hit["sense_claim_note"] = "Ask cosine"
        return
    hit.pop("sense_claim", None)
    hit.pop("sense_claim_form", None)
    hit.pop("sense_claim_note", None)


def _shortlist_probe_fanout(
    candidates: list[dict[str, Any]],
    probe: str,
    limit: int,
    relation: str,
) -> list[dict[str, Any]]:
    """
    Desk shortlist for a sterile-Ask widen: rank by *probe* fitness.

    Ask-cosine ranking after re-anchor was keeping one lucky row and parking the
    rest of a solid period retrieve into Not followed.
    """
    if not candidates:
        return []
    rel = (relation or "similar").lower()
    probe_q = (probe or "").strip()
    ranked = sorted(
        candidates,
        key=lambda h: (
            1
            if (
                rel == "similar"
                and probe_q
                and (
                    _exact_claim_hit(probe_q, h)
                    or _exact_sense_hit(probe_q, h)
                )
            )
            else 0,
            float(h.get("probe_similarity") or h.get("similarity") or 0),
        ),
        reverse=True,
    )
    desk_n = max(int(limit), 1)
    desk = scriblerus_search.diversify_by_source(
        ranked,
        desk_n,
        max_share=0.30,
        min_cap=2,
    )
    if rel != "similar" or not probe_q:
        return desk
    exacts = [
        h
        for h in ranked
        if _exact_claim_hit(probe_q, h) or _exact_sense_hit(probe_q, h)
    ]
    picked: list[dict[str, Any]] = []
    seen: set[tuple[Any, Any]] = set()
    for h in desk:
        key = _hit_key(h)
        if key in seen:
            continue
        seen.add(key)
        picked.append(h)
    if exacts:
        overflow_cap = max(desk_n * 3, len(exacts))
        fair_exacts = scriblerus_search.diversify_by_source(
            exacts,
            overflow_cap,
            max_share=0.40,
            min_cap=2,
        )
        for h in fair_exacts + exacts:
            key = _hit_key(h)
            if key in seen:
                continue
            seen.add(key)
            picked.append(h)
    return picked


def _shortlist_with_exacts(
    candidates: list[dict[str, Any]],
    query: str,
    limit: int,
    relation: str,
) -> list[dict[str, Any]]:
    """
    Desk shortlist by Sense fitness, with source fairness.

    On Similar, exact Ask/motif hits may expand past ``limit``. Contrary and
    Orthogonal keep fitness order only — lexical presence of the Ask is not a
    claim there (it often marks the pole you are turning away from).
    """
    if not candidates:
        return []
    rel = (relation or "similar").lower()
    for h in candidates:
        # Always recompute against the Ask (or Ask+motifs). Never keep a sticky
        # exact_match from a widen probe like \"another\".
        h["exact_match"] = _exact_claim_hit(query, h) if rel == "similar" else False
    ranked = _rank_hits_by_sense(candidates, relation=rel)
    desk_n = max(int(limit), 1)
    desk = scriblerus_search.diversify_by_source(
        ranked,
        desk_n,
        max_share=0.30,
        min_cap=2,
    )
    if rel != "similar":
        return _rank_hits_by_sense(desk, relation=rel)

    exacts = [h for h in ranked if h.get("exact_match")]
    picked: list[dict[str, Any]] = []
    seen: set[tuple[Any, Any]] = set()
    for h in desk:
        key = _hit_key(h)
        if key in seen:
            continue
        seen.add(key)
        picked.append(h)
    # Overflow exacts: keep all, but interleave sources (not Iliad-id order).
    if exacts:
        overflow_cap = max(desk_n * 3, len(exacts))
        fair_exacts = scriblerus_search.diversify_by_source(
            exacts,
            overflow_cap,
            max_share=0.40,
            min_cap=2,
        )
        for h in fair_exacts:
            key = _hit_key(h)
            if key in seen:
                continue
            seen.add(key)
            picked.append(h)
        for h in exacts:
            key = _hit_key(h)
            if key in seen:
                continue
            seen.add(key)
            picked.append(h)
    return _rank_hits_by_sense(picked, relation=rel)


def _sense_floor(state: ResearchState) -> float:
    """Later synonym passes accept slightly weaker MiniLM neighbors."""
    loops = int(state.get("loop_count") or 0)
    return max(0.22, RESEARCH_RANGE_MIN - 0.03 * loops)


def _sense_scan_phase(table: str) -> str:
    """Map Sense corpus table → live desk strip segment (not a graph node)."""
    return {
        "poem_nodes": "search",
        "play_nodes": "search_plays",
        "short_general_nodes": "search_short",
        "chapter_prose_nodes": "search_prose",
    }.get((table or "").strip(), "search")

def _goodness(sim: float, relation: str) -> float:
    if relation == "opposite":
        return -sim
    if relation == "orthogonal":
        return -abs(sim)
    return sim

def _run_sense(db, query: str, state: ResearchState, limit: int) -> list[dict[str, Any]]:
    if not (query or "").strip():
        state["_sense_pool"] = []
        return []
    relation = (state.get("relation") or "similar").lower()
    floor = _sense_floor(state) if relation == "similar" else None
    hold_floor = floor
    # Weaker collect floor pads Not Followed; hold_floor still gates approval.
    collect_floor = (
        min(floor, NEIGHBOR_PROBE_MIN) if floor is not None else NEIGHBOR_PROBE_MIN
    )
    known_keys = _known_hit_keys(state)
    known_texts = _known_text_fingerprints(state)
    # Always over-fetch so Not Followed has real edges (not only the held shortlist).
    raw_limit = max(limit * 4, 32)
    candidates: list[dict[str, Any]] = []
    neighbors: list[dict[str, Any]] = []
    seen_this: set[str] = set()

    def on_progress(info: dict[str, Any]) -> None:
        msg = str(info.get("message") or "").strip()
        if not msg:
            return
        if neighbors:
            state["_sense_pool"] = neighbors[:48]
            short = _shortlist_with_exacts(candidates, query, limit, relation)
            if short:
                state["_pass_hits"] = list(short)
        state["preview"] = msg
        # Advance the desk strip through corpus tables — otherwise phase stays
        # "search" for the whole Sense scan and the counter never leaves bar 2.
        # Do not map post-scan steps (rank / enrich) back to "search" — that
        # rewinds the strip's current highlight to Scan verse after prose.
        table = str(info.get("table") or "").strip()
        if table in {
            "poem_nodes",
            "play_nodes",
            "short_general_nodes",
            "chapter_prose_nodes",
        }:
            state["phase"] = _sense_scan_phase(table)
        _emit_custom_progress(
            state,
            step=info.get("step"),
            # Preview-only during table scan — full citation partials melt the desk.
            partial=False,
        )

    for hit in scriblerus_search.search_literature(
        db,
        query=query.strip(),
        sources=state.get("sources") or None,
        works=state.get("works") or None,
        limit=raw_limit,
        relation=relation,
        # Collect below the hold floor so Not Followed has real edges; only
        # in-floor rows become approval candidates.
        min_similarity=collect_floor,
        name_lock=False,
        on_progress=on_progress,
    ):
        item = _sense_item(hit, channel="sense", role="node")
        neighbors.append(item)
        if _is_known_hit(item, known_keys, known_texts):
            continue
        fp = _text_fingerprint(item)
        if fp and fp in seen_this:
            continue
        if fp:
            seen_this.add(fp)
        if _keep_sense(item, min_sim=(hold_floor if hold_floor is not None else 0.0)):
            ask0 = str(state.get("research_interest") or query).strip()
            item["exact_match"] = (
                _exact_claim_hit(ask0, item) if relation == "similar" else False
            )
            candidates.append(item)
        # Do not break early — finish the over-fetch so Not Followed has real asides.

    seed_q: list[str] = []
    motif_q: list[str] = []
    # Always cache typed widen bait — not only when the first retrieve is empty
    # (otherwise a mediocre MiniLM hit set never tries period cues).
    # Order: curated_motif → period_vocab → semantic_cousin.
    if (
        relation == "similar"
        and int(state.get("loop_count") or 0) == 0
        and scriblerus_search.query_is_lexical_anchor(
            str(state.get("research_interest") or query)
        )
    ):
        ask0 = str(state.get("research_interest") or query).strip()
        motif_q = _motif_synonym_queries(ask0)
        period_q = _period_vocab_queries(ask0)
        cousin_q = _lexical_synonym_queries(ask0)
        _note_widen_meta(state, motif_q, "curated_motif")
        _note_widen_meta(state, period_q, "period_vocab")
        _note_widen_meta(state, cousin_q, "semantic_cousin")
        seed_q = motif_q + period_q + cousin_q

    if (
        not candidates
        and relation == "similar"
        and int(state.get("loop_count") or 0) == 0
        and scriblerus_search.query_is_lexical_anchor(query)
    ):
        if not seed_q:
            motif_q = _motif_synonym_queries(query)
            period_q = _period_vocab_queries(query)
            cousin_q = _lexical_synonym_queries(query)
            _note_widen_meta(state, motif_q, "curated_motif")
            _note_widen_meta(state, period_q, "period_vocab")
            _note_widen_meta(state, cousin_q, "semantic_cousin")
            seed_q = motif_q + period_q + cousin_q
        for hit in scriblerus_search.search_literature(
            db,
            query=query.strip(),
            sources=state.get("sources") or None,
            works=state.get("works") or None,
            limit=raw_limit,
            relation=relation,
            min_similarity=NEIGHBOR_PROBE_MIN,
            name_lock=False,
            lexical_strict=False,
        ):
            item = _sense_item(hit, channel="sense", role="probe")
            if _is_known_hit(item, known_keys, known_texts):
                continue
            neighbors.append(item)

    # Modern sterile Motif (scary): MiniLM under-ranks period fright lines.
    # Probe curated Motif synonyms on pass 0 before aside-mining drifts to
    # execution / jail from a weak first hit.
    ask_motif = str(state.get("research_interest") or query).strip()
    if (
        relation == "similar"
        and int(state.get("loop_count") or 0) == 0
        and motif_q
        and ask_motif
        and not any(
            bool(h.get("exact_match"))
            or float(h.get("similarity") or 0) >= RESEARCH_MIN_SIM
            for h in candidates
        )
    ):
        motif_seen: set[str] = set(seen_this)
        for mq in motif_q[:5]:
            state["preview"] = f"Motif · probing period cue “{mq}”…"
            _emit_custom_progress(state, step="motif-synonym", partial=False)
            batch: list[dict[str, Any]] = []
            for hit in scriblerus_search.search_literature(
                db,
                query=mq,
                sources=state.get("sources") or None,
                works=state.get("works") or None,
                limit=min(raw_limit, 28),
                relation="similar",
                min_similarity=NEIGHBOR_PROBE_MIN,
                name_lock=False,
                lexical_strict=False,
            ):
                item = _sense_item(hit, channel="sense", role="probe")
                if _is_known_hit(item, known_keys, known_texts):
                    continue
                fp = _text_fingerprint(item)
                if fp and fp in motif_seen:
                    continue
                if fp:
                    motif_seen.add(fp)
                item["widen_probe"] = mq
                item["probe_query"] = mq
                batch.append(item)
                neighbors.append(item)
            if batch and ask_motif:
                _anchor_hits_to_ask(batch, ask_motif, probe_query=mq)
            for item in batch:
                item["exact_match"] = _exact_claim_hit(ask_motif, item)
                ask_sim = float(item.get("similarity") or 0)
                probe_sim = float(item.get("probe_similarity") or 0)
                if (
                    item.get("exact_match")
                    or ask_sim >= (hold_floor if hold_floor is not None else 0.0)
                    or probe_sim >= RESEARCH_MIN_SIM
                ):
                    fp = _text_fingerprint(item)
                    if fp and fp in seen_this and item not in candidates:
                        continue
                    if fp and fp not in seen_this:
                        seen_this.add(fp)
                    if item not in candidates:
                        candidates.append(item)

    # Contrary: MiniLM almost never yields Ask-cosine ≤ −0.10 on abstracts.
    # Fan period antitheses (dulness / folly for “intelligence”) as Similar
    # probes, then re-anchor to Ask — without promoting near-zero noise.
    ask_contrary = str(state.get("research_interest") or query).strip()
    if (
        relation in {"opposite", "contrary"}
        and int(state.get("loop_count") or 0) == 0
        and scriblerus_search.query_is_lexical_anchor(ask_contrary or query)
    ):
        ant_q = _motif_antonym_queries(ask_contrary or query)
        if ant_q:
            _note_widen_meta(state, ant_q, "antithesis_motif")
            seed_q = list(dict.fromkeys(list(seed_q) + ant_q))
            need_ant = not any(_hit_contrary_claim_worthy(c) for c in candidates)
            if need_ant:
                ant_seen: set[str] = set(seen_this)
                for aq in ant_q[:5]:
                    state["preview"] = f"Contrary · probing antithesis “{aq}”…"
                    _emit_custom_progress(state, step="contrary-antithesis", partial=False)
                    for hit in scriblerus_search.search_literature(
                        db,
                        query=aq,
                        sources=state.get("sources") or None,
                        works=state.get("works") or None,
                        limit=min(raw_limit, 24),
                        relation="similar",
                        min_similarity=NEIGHBOR_PROBE_MIN,
                        name_lock=False,
                        lexical_strict=False,
                    ):
                        item = _sense_item(hit, channel="sense", role="probe")
                        if _is_known_hit(item, known_keys, known_texts):
                            continue
                        fp = _text_fingerprint(item)
                        if fp and fp in ant_seen:
                            continue
                        if fp:
                            ant_seen.add(fp)
                        # Probe cosine lives on similarity until Ask re-anchor.
                        item["probe_similarity"] = float(item.get("similarity") or 0)
                        item["probe_query"] = aq
                        item["widen_probe"] = aq
                        item["contrary_via"] = "antithesis_probe"
                        neighbors.append(item)
                # Re-score antithesis rows against the Ask (desk Sense stays Ask-cosine).
                ant_batch = [
                    h
                    for h in neighbors
                    if h.get("contrary_via") == "antithesis_probe"
                ]
                if ant_batch and ask_contrary:
                    # Group by probe so probe_query stamp stays accurate.
                    by_probe: dict[str, list[dict[str, Any]]] = {}
                    for h in ant_batch:
                        pq = str(h.get("probe_query") or "")
                        by_probe.setdefault(pq, []).append(h)
                    for pq, batch in by_probe.items():
                        _anchor_hits_to_ask(batch, ask_contrary, probe_query=pq)
                    for h in ant_batch:
                        fp = _text_fingerprint(h)
                        if fp and fp in seen_this and h not in candidates:
                            # Already had a non-probe copy — keep probe stamp on the neighbor.
                            continue
                        if fp and fp not in seen_this:
                            seen_this.add(fp)
                        if _hit_contrary_claim_worthy(h) or float(
                            h.get("probe_similarity") or 0
                        ) >= NEIGHBOR_PROBE_MIN:
                            candidates.append(h)

    ask_for_nearby = str(state.get("research_interest") or state.get("focus") or query).strip()
    # Ask-level synonyms always. With a claim, mine stem-related cues from hits.
    # Sterile Ask (no claim): still fan from range-floor neighbors, but only via
    # semantic short motifs + blocklist — not raw 0.12 probes, not faith dumps.
    if _has_sense_claim(candidates, ask=ask_for_nearby or query):
        mined = _queries_from_vector_hits(
            neighbors, ask_for_nearby or query, semantic=False
        )
        nearby = seed_q + mined
    else:
        mined = _queries_from_vector_hits(
            neighbors or candidates, ask_for_nearby or query, semantic=True
        )
        nearby = list(seed_q) + mined
    if mined:
        _note_widen_meta(state, mined, "aside_motif")
    prev = list(state.get("_nearby_queries") or [])
    state["_nearby_queries"] = _unused_queries(state, prev + nearby)
    state["_vector_backend"] = "postgres-minilm-torch"

    # Rank against the original Ask — not the widen/bear-down probe query.
    # Exception: sterile Ask + widen probe — keep strong *probe* hits in the
    # shortlist (ask-only ranking was dropping the solid offshoot down to 1).
    ask = str(state.get("research_interest") or state.get("focus") or "").strip()
    probe_fanout_retrieve = False
    if ask and ask.lower() != query.strip().lower():
        _anchor_hits_to_ask(neighbors, ask, probe_query=query)
        floor_ask = hold_floor if relation == "similar" else None
        rescored: list[dict[str, Any]] = []
        seen_r: set[str] = set()
        for item in neighbors:
            if _is_known_hit(item, known_keys, known_texts):
                continue
            fp = _text_fingerprint(item)
            if fp and fp in seen_r:
                continue
            if fp:
                seen_r.add(fp)
            if not _keep_sense(item, min_sim=0.0):
                continue
            ask_sim = float(item.get("similarity") or 0)
            probe_sim = float(item.get("probe_similarity") or 0)
            probe_lex = relation == "similar" and (
                _exact_claim_hit(query, item) or _exact_sense_hit(query, item)
            )
            ask_ok = floor_ask is None or ask_sim >= floor_ask
            probe_ok = probe_lex or probe_sim >= RESEARCH_MIN_SIM
            if not (ask_ok or probe_ok):
                continue
            # Ask claim flags stay Ask-relative; probe lexical is separate.
            item["exact_match"] = (
                _exact_claim_hit(ask, item) if relation == "similar" else False
            )
            rescored.append(item)
        candidates = rescored
        rank_q = ask
        probe_fanout_retrieve = relation == "similar" and not _has_sense_claim(
            candidates, ask=ask
        )
    else:
        rank_q = ask or query
        for item in candidates:
            item["exact_match"] = (
                _exact_claim_hit(rank_q, item) if relation == "similar" else False
            )

    # Full neighbor list (incl. below hold floor) → Not Followed; shortlist → Matches.
    if probe_fanout_retrieve:
        hits = _shortlist_probe_fanout(candidates, query, limit, relation)
    else:
        hits = _shortlist_with_exacts(candidates, rank_q, limit, relation)
    held_keys = {_hit_key(h) for h in hits}
    leftovers = [h for h in neighbors if _hit_key(h) not in held_keys]
    # When the retrieve is tiny, every row would become a Match and Not Followed
    # goes blank — hold back only *below range* non-exact tail as retune bait.
    # Never spill exact Motif hits or hold-floor neighbors (0.35–0.50 Motif kin).
    if (
        not probe_fanout_retrieve
        and len(leftovers) < 6
        and len(hits) > 6
    ):
        head, tail = hits[:6], hits[6:]
        spill = [
            h
            for h in tail
            if not h.get("exact_match")
            and float(h.get("similarity") or 0) < RESEARCH_RANGE_MIN
        ]
        keep_tail = [
            h
            for h in tail
            if h.get("exact_match")
            or float(h.get("similarity") or 0) >= RESEARCH_RANGE_MIN
        ]
        hits = head + keep_tail
        for h in spill:
            tagged = dict(h)
            tagged.setdefault("aside_reason", "held_back")
            leftovers.append(tagged)
    state["_sense_pool"] = list(hits) + list(leftovers)
    state["_pass_hits"] = list(hits)
    exact_n = sum(1 for h in hits if h.get("exact_match"))
    if exact_n > limit:
        state["target_n"] = max(int(state.get("target_n") or limit), exact_n)
        _note(
            state,
            "validator",
            f"Exact lexical hits ({exact_n}) exceed limit {limit} — holding all of them.",
        )
    return hits


def _run_sound(db, query: str, state: ResearchState, limit: int) -> list[dict[str, Any]]:
    if not (query or "").strip():
        return []
    req = SimpleNamespace(
        query=query.strip(),
        sources=state.get("sources") or None,
        works=state.get("works") or None,
        categories=None,
        limit=limit,
        relation=state.get("relation") or "similar",
        meter_filter=None,
        min_syllables=state.get("min_syllables"),
        max_syllables=state.get("max_syllables"),
    )
    payload = scriblerus_sound.run_sound_search(db, req)
    out = []
    for hit in payload.get("results") or []:
        item = dict(hit)
        item["channel"] = "sound"
        item["role"] = "sound"
        item["text"] = item.get("match_text") or item.get("text") or ""
        out.append(item)
    return out


def corpus_search(state: ResearchState) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Retrieve-only: Sense (+ Sound if sound_query is set). No fan-out."""
    from database import SessionLocal

    db = SessionLocal()
    try:
        sense = _run_sense(db, state.get("sense_query") or state.get("focus") or "", state, int(state.get("target_n") or TARGET_HITS))
        sound = _run_sound(db, state.get("sound_query") or "", state, int(state.get("target_n") or TARGET_HITS))
        return sense, sound
    finally:
        db.close()


def archive_graph_search(state: ResearchState) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Sense node, then Sound edges + Sense umbrella from that line."""
    from database import SessionLocal

    node_q = (state.get("sense_query") or "").strip()
    explicit_sound = (state.get("sound_query") or "").strip()
    limit_n = min(FAN_NODE, int(state.get("target_n") or TARGET_HITS))
    nodes: list[dict[str, Any]] = []
    sound_hits: list[dict[str, Any]] = []
    umbrella: list[dict[str, Any]] = []
    db = SessionLocal()
    try:
        nodes = _run_sense(db, node_q, state, limit_n)
        seed = nodes[0] if nodes else None
        seed_line = _seed_line(seed) if seed else ""
        sound_q = explicit_sound or seed_line
        if sound_q:
            sound_hits = _run_sound(db, sound_q, state, FAN_EDGE)
        if seed_line and seed_line.lower() != node_q.lower():
            for hit in scriblerus_search.search_literature(
                db,
                query=seed_line,
                sources=state.get("sources") or None,
                works=state.get("works") or None,
                limit=FAN_EDGE,
                relation=state.get("relation") or "similar",
                name_lock=False,
            ):
                item = _sense_item(hit, channel="sense", role="sense-umbrella")
                item["channel"] = "sense"
                if not _keep_sense(item, min_sim=RESEARCH_RANGE_MIN):
                    continue
                umbrella.append(item)
    finally:
        db.close()
    seen = {(n.get("table"), n.get("id")) for n in nodes}
    sound_hits = [h for h in sound_hits if (h.get("table"), h.get("id")) not in seen]
    seen |= {(h.get("table"), h.get("id")) for h in sound_hits}
    umbrella = [h for h in umbrella if (h.get("table"), h.get("id")) not in seen]
    return nodes, sound_hits, umbrella


DISTINCTIVE_MIN = {"similar": 0.60, "opposite": 0.20, "orthogonal": 0.05}
# Opposite goodness = −sim; claim bar −0.15 → goodness ≥ 0.15; on-target aims a bit higher.
ON_TARGET_GOODNESS = {"similar": 0.60, "opposite": 0.20, "orthogonal": 0.05}

def _unique_high_matches(
    hits: list[dict[str, Any]], *, relation: str = "similar", gap: float = 0.07
) -> list[dict[str, Any]]:
    """Hits whose similarity stands apart — possible quotation, parody, or formula."""
    # ranked = sorted(hits, key=lambda h: float(h.get("similarity") or 0), reverse=True)
    min_sim = DISTINCTIVE_MIN.get(relation, DISTINCTIVE_MIN["similar"])
    score = lambda h: _goodness(float(h.get("similarity") or 0), relation)
    ranked = sorted(hits, key=score, reverse=True)
    if not ranked:
        return []
    out: list[dict[str, Any]] = []
    for i, h in enumerate(ranked):
        # sim = float(h.get("similarity") or 0)
        sim = score(h)
        if sim < min_sim:
            continue
        # nxt = float(ranked[i + 1].get("similarity") or 0) if i + 1 < len(ranked) else 0.0
        nxt = score(ranked[i + 1]) if i + 1 < len(ranked) else 0.0
        if i == 0 or (sim - nxt) >= gap or sim >= min_sim + 0.08:
            tagged = dict(h)
            tagged["role"] = tagged.get("role") or "echo"
            out.append(tagged)
        if len(out) >= 4:
            break
    return out


def _drop_junk(hits: list[dict[str, Any]], junk_i: set[int]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    kept, dropped = [], []
    for i, h in enumerate(hits, 1):
        (dropped if i in junk_i else kept).append(h)
    return kept, dropped


def _index_set(raw: Any) -> set[int]:
    out: set[int] = set()
    if not isinstance(raw, list):
        return out
    for x in raw:
        if isinstance(x, bool):
            continue
        if isinstance(x, int) or str(x).isdigit():
            out.add(int(x))
    return out


def _hit_text(hit: dict[str, Any]) -> str:
    return (hit.get("full_text") or hit.get("text") or "").strip()


def _heuristic_legible(hit: dict[str, Any]) -> bool:
    text = _hit_text(hit)
    if not scriblerus_search.is_searchable_sense_text(text):
        return False
    letters = re.sub(r"[^A-Za-z]", "", text)
    if len(letters) < 8:
        return False
    if letters.isupper() and len(text.split()) <= 8:
        return False
    vowels = len(re.findall(r"[aeiouAEIOU]", letters))
    return vowels / max(len(letters), 1) >= 0.18


def _heuristic_valid(hit: dict[str, Any]) -> bool:
    return bool(hit.get("legible"))


def _apply_yes_no(hits: list[dict[str, Any]], flag: str, yes_i: set[int], no_i: set[int], default_fn) -> None:
    for i, h in enumerate(hits, 1):
        if i in no_i:
            h[flag] = False
        elif i in yes_i:
            h[flag] = True
        elif yes_i:
            h[flag] = False
        else:
            h[flag] = bool(default_fn(h))


def _apply_language(hits: list[dict[str, Any]], *, interest: str = "") -> str:
    """Language reader: heuristic legibility (no LLM on the Ask path)."""
    if not hits:
        return "No lines for a language pass."
    for h in hits:
        h["legible"] = _heuristic_legible(h)
    n_ok = sum(1 for h in hits if h.get("legible"))
    return f"{n_ok}/{len(hits)} lines legible."


def _apply_topic_validity(hits: list[dict[str, Any]], extra: dict[str, Any]) -> None:
    """Topical reader: sign off on textual validity."""
    yes_i = _index_set(extra.get("valid"))
    no_i = _index_set(extra.get("junk") or extra.get("invalid"))
    _apply_yes_no(hits, "valid", yes_i, no_i, _heuristic_valid)
    for h in hits:
        if not h.get("legible"):
            h["valid"] = False


def _eligible_hits(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [h for h in hits if h.get("legible") and h.get("valid")]


def _hit_key(hit: dict[str, Any]) -> tuple[Any, Any]:
    return (hit.get("table"), hit.get("id"))


def _text_fingerprint(hit: dict[str, Any]) -> str:
    """Normalize line text so near-duplicate rows (same verse, different id) collide."""
    t = (hit.get("match_text") or hit.get("text") or hit.get("full_text") or "").strip().lower()
    t = re.sub(r"\s+", " ", t)
    return t[:180]


def _known_hit_keys(state: ResearchState) -> set[tuple[Any, Any]]:
    """Already held or already left aside — do not Sense them again on widen."""
    keys: set[tuple[Any, Any]] = set()
    for h in state.get("approved_hits") or []:
        keys.add(_hit_key(h))
    for h in state.get("_unfollowed") or []:
        keys.add(_hit_key(h))
    return keys


def _known_text_fingerprints(state: ResearchState) -> set[str]:
    fps: set[str] = set()
    for h in state.get("approved_hits") or []:
        fp = _text_fingerprint(h)
        if fp:
            fps.add(fp)
    for h in state.get("_unfollowed") or []:
        fp = _text_fingerprint(h)
        if fp:
            fps.add(fp)
    return fps


def _is_known_hit(hit: dict[str, Any], keys: set[tuple[Any, Any]], texts: set[str]) -> bool:
    if _hit_key(hit) in keys:
        return True
    fp = _text_fingerprint(hit)
    return bool(fp) and fp in texts


def _approve_hits(state: ResearchState, hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Agent 4 stamp — only dual-signed lines. Keep list ordered by Sense fitness."""
    approved = list(state.get("approved_hits") or [])
    seen = {_hit_key(h) for h in approved}
    fresh: list[dict[str, Any]] = []
    echo_drop: list[dict[str, Any]] = []
    below_drop: list[dict[str, Any]] = []
    relation = (state.get("relation") or "similar").lower()
    floor = _sense_floor(state) if relation == "similar" else None
    ask = str(state.get("research_interest") or state.get("focus") or "").strip()
    for h in hits:
        if not (h.get("legible") and h.get("valid")):
            continue
        sim = float(h.get("similarity") or 0)
        # Soft-fill may sit below the Sense floor; claim holds still need the floor.
        if (
            floor is not None
            and sim < floor
            and not h.get("exact_match")
            and not h.get("soft_fill")
        ):
            continue
        if relation == "similar" and ask and _surface_phone_false_sense(ask, h):
            echo_drop.append(dict(h))
            continue
        tagged = dict(h)
        tagged["approved"] = True
        tagged["approvals"] = int(tagged.get("approvals") or 0) + 1
        key = _hit_key(tagged)
        if key in seen:
            for existing in approved:
                if _hit_key(existing) == key:
                    existing["approvals"] = int(existing.get("approvals") or 1) + 1
                    existing["approved"] = True
                    if sim > float(existing.get("similarity") or 0):
                        existing["similarity"] = tagged.get("similarity")
                    if tagged.get("exact_match"):
                        existing["exact_match"] = True
                    if tagged.get("soft_fill"):
                        existing["soft_fill"] = True
                    break
            continue
        seen.add(key)
        approved.append(tagged)
        fresh.append(tagged)
    state["approved_hits"] = _rank_hits_by_sense(approved, relation=relation)
    if echo_drop:
        _park_as_unfollowed(state, echo_drop, reason="name_echo_not_motif")
        _note(
            state,
            "validator",
            (
                f"Parked {len(echo_drop)} name-echo hit(s) — Sound-shaped "
                f"kinship without a Sense token motif."
            ),
        )
    if below_drop:
        _park_as_unfollowed(state, below_drop, reason="below_claim")
    return fresh


def _soft_fill_nearest_ask_hits(
    state: ResearchState,
    ask: str,
    *,
    want: int = SOFT_FILL_TARGET,
    floor: float = SOFT_FILL_FLOOR,
    min_n: int = SOFT_FILL_MIN_N,
) -> int:
    """When Matches are empty/thin: hold nearest Ask neighbors ≥ ``floor``.

    Only rows at/above the soft-fill bar (default ~0.40). Weaker asides stay in
    Not followed — do not pad with next-best junk below the bar.
    """
    if (state.get("relation") or "similar").lower() != "similar":
        return 0
    approved = [h for h in (state.get("approved_hits") or []) if h.get("approved")]
    if len(approved) >= min_n:
        return 0
    need = max(want - len(approved), 0)
    if need <= 0:
        return 0
    seen = {_hit_key(h) for h in approved}
    pool: list[dict[str, Any]] = []
    for h in (
        list(state.get("_unfollowed") or [])
        + list(state.get("_sense_pool") or [])
        + list(state.get("_pass_hits") or [])
    ):
        key = _hit_key(h)
        if key in seen:
            continue
        if h.get("legible") is False or h.get("valid") is False:
            continue
        if float(h.get("similarity") or 0) < floor:
            continue
        if not scriblerus_search.is_searchable_sense_text(
            str(h.get("match_text") or h.get("text") or h.get("full_text") or "")
        ):
            continue
        if ask and _surface_phone_false_sense(ask, h):
            continue
        pool.append(h)
        seen.add(key)
    if not pool:
        return 0
    pool.sort(key=lambda h: float(h.get("similarity") or 0), reverse=True)
    pick = list(pool[:need])
    if not pick:
        return 0
    fair = scriblerus_search.diversify_by_source(
        pick, max(want, min_n), max_share=0.45, min_cap=1
    )
    if not fair:
        fair = pick
    stamped = []
    for h in fair[:need]:
        row = dict(h)
        row["soft_fill"] = True
        row["aside_reason"] = "soft_fill"
        if row.get("legible") is None:
            row["legible"] = True
        if row.get("valid") is None:
            row["valid"] = True
        stamped.append(row)
    fresh = _approve_hits(state, stamped)
    held = {_hit_key(h) for h in (state.get("approved_hits") or [])}
    state["_unfollowed"] = _trim_unfollowed(
        [h for h in (state.get("_unfollowed") or []) if _hit_key(h) not in held],
        relation="similar",
    )
    if fresh:
        _note(
            state,
            "validator",
            (
                f"Soft-filled {len(fresh)} nearest Ask neighbor(s) "
                f"≥ {floor:.2f} (Sense % still Ask-cosine — not a hard claim)."
            ),
        )
    return len(fresh)


def _prune_below_floor_holds(state: ResearchState) -> int:
    """
    Drop accumulated Matches that sit below the Ask floor into Not Followed.

    Widen / ask-rescoring can leave low ask-cosine rows stamped approved; they
    drag mean_sim under the floor and look like Not Followed outliers on the desk.
    Soft-fill nearest rows are kept until a real claim arrives.
    """
    relation = (state.get("relation") or "similar").lower()
    if relation != "similar":
        return 0
    floor = _sense_floor(state)
    approved = [h for h in (state.get("approved_hits") or []) if h.get("approved")]
    keep: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for h in approved:
        sim = float(h.get("similarity") or 0)
        if h.get("exact_match") or h.get("soft_fill") or sim >= floor:
            keep.append(h)
            continue
        tagged = dict(h)
        tagged["followed"] = False
        tagged["aside_reason"] = "below_floor"
        tagged.pop("approved", None)
        dropped.append(tagged)
    if not dropped:
        return 0
    state["approved_hits"] = _rank_hits_by_sense(keep, relation=relation)
    prior = list(state.get("_unfollowed") or [])
    seen = {_hit_key(h) for h in prior}
    seen_fp = {_text_fingerprint(h) for h in prior if _text_fingerprint(h)}
    for h in dropped:
        key = _hit_key(h)
        fp = _text_fingerprint(h)
        if key in seen or (fp and fp in seen_fp):
            continue
        seen.add(key)
        if fp:
            seen_fp.add(fp)
        prior.append(h)
    state["_unfollowed"] = _trim_unfollowed(prior, relation=relation)
    return len(dropped)


def _exact_admit_ok(hit: dict[str, Any]) -> bool:
    """Exact Motif lines may be short verse — do not reject on crumb char floor alone."""
    text = hit.get("full_text") or hit.get("text") or hit.get("match_text") or ""
    cleaned = scriblerus_search.clean_display_text(str(text))
    if not cleaned:
        return False
    if scriblerus_search.is_apparatus_line(cleaned):
        return False
    if scriblerus_search.is_title_or_contents_line(cleaned):
        return False
    if scriblerus_search.is_searchable_sense_text(cleaned):
        return True
    # Short exact verse (Hermit "Horror of horrors…") — word count is enough.
    words = re.findall(r"[a-zA-Z']+", cleaned)
    return len(words) >= 4


def _admit_exact_matches(state: ResearchState, query: str) -> int:
    """
    Promote exact lexical hits from the Sense pool into approved even when they
    fell outside the usual target_n shortlist. Returns how many were newly held.

    Similar only — on Contrary/Orthogonal, Ask-token presence is not a claim.
    """
    q = (query or "").strip()
    if not q:
        return 0
    if (state.get("relation") or "similar").lower() != "similar":
        return 0
    pool = list(state.get("_sense_pool") or []) + list(state.get("_pass_hits") or [])
    # Also rescue exacts wrongly parked in Not followed earlier this thread.
    pool = pool + list(state.get("_unfollowed") or [])
    exacts = [h for h in pool if _exact_claim_hit(q, h) and _exact_admit_ok(h)]
    if not exacts:
        return 0
    for h in exacts:
        h["exact_match"] = True
        # Exact lines that never ran language/topic still need dual-sign stamps
        # to clear _approve_hits — treat as signed when the token is exact.
        if h.get("legible") is None or h.get("legible") is False:
            h["legible"] = True
        if h.get("valid") is None or h.get("valid") is False:
            h["valid"] = True
    before = len([h for h in (state.get("approved_hits") or []) if h.get("approved")])
    _approve_hits(state, exacts)
    after = len([h for h in (state.get("approved_hits") or []) if h.get("approved")])
    added = max(0, after - before)
    if added:
        # Pull admitted keys out of Not followed so they do not linger as asides.
        held = {_hit_key(h) for h in (state.get("approved_hits") or [])}
        held_fp = {
            _text_fingerprint(h)
            for h in (state.get("approved_hits") or [])
            if _text_fingerprint(h)
        }
        state["_unfollowed"] = [
            h
            for h in (state.get("_unfollowed") or [])
            if _hit_key(h) not in held
            and (
                not _text_fingerprint(h)
                or _text_fingerprint(h) not in held_fp
            )
        ]
        _note(
            state,
            "validator",
            f"Admitted {added} exact lexical hit(s) beyond the usual shortlist.",
        )
    return added


def _rank_hits_by_sense(
    hits: list[dict[str, Any]], *, relation: str = "similar"
) -> list[dict[str, Any]]:
    """Global fitness order — not table/author scan order, not widen-pass order."""
    rel = (relation or "similar").lower()
    if rel in {"opposite", "contrary"}:
        return sorted(
            hits,
            key=lambda h: (
                1 if _hit_contrary_claim_worthy(h) else 0,
                float(h.get("probe_similarity") or 0)
                if h.get("contrary_via") == "antithesis_probe"
                else 0.0,
                _goodness(float(h.get("similarity") or 0), "opposite"),
            ),
            reverse=True,
        )
    return sorted(
        hits,
        key=lambda h: (
            _goodness(float(h.get("similarity") or 0), rel),
            float(h.get("similarity") or 0),
        ),
        reverse=True,
    )


def _with_sound_revision(
    hits: list[dict[str, Any]],
    state: ResearchState,
    *,
    score: bool = True,
) -> list[dict[str, Any]]:
    """Sense order first. Sound labels/groups for the desk — never blends rank."""
    relation = (state.get("relation") or "similar").lower()
    ranked = _rank_hits_by_sense(hits, relation=relation)
    ask = (state.get("sense_query") or state.get("research_interest") or "").strip()
    cache_key = (
        ask,
        relation,
        bool(score),
        tuple((h.get("table"), h.get("id")) for h in ranked[:32]),
    )
    if state.get("_sound_rev_key") == cache_key:
        cached = state.get("_sound_rev_hits")
        if isinstance(cached, list):
            return cached
    try:
        from training.dual_space import annotate_sense_hits_with_sound

        revised = annotate_sense_hits_with_sound(
            ask, ranked, relation=relation, score=score
        )
    except Exception as exc:
        print(f"sound revision skipped: {exc}")
        revised = ranked
    state["_sound_rev_key"] = cache_key
    state["_sound_rev_hits"] = revised
    return revised


def _stats(hits: list[dict[str, Any]], target_n: int) -> dict[str, Any]:
    n = len(hits)
    sims = [float(h.get("similarity") or 0) for h in hits]
    mean = sum(sims) / n if n else 0.0
    sources = {h.get("source") for h in hits if h.get("source")}
    channels = {h.get("channel") for h in hits if h.get("channel")}
    return {
        "count": n,
        "target": target_n,
        "mean_similarity": round(mean, 3),
        "source_n": len(sources),
        "channels": sorted(str(c) for c in channels),
    }


def _stat_verdict(stats: dict[str, Any], *, outside: list[str] | None = None) -> Verdict:
    n, mean = stats["count"], stats["mean_similarity"]
    if n == 0:
        return "narrow"
    if mean < RESEARCH_ON_TARGET_MEAN:
        return "wide" if n >= 6 else "narrow"
    if n < 3:
        return "narrow"
    return "on_target"


def _intent(state: ResearchState) -> ResearchState:
    """Agent 1: question to me, or a research interest? Skip Ollama on research Asks."""
    msg = (state.get("user_message") or "").strip()
    _log_user(state)
    kind, interest = classify_intent(msg)
    state["intent_kind"] = kind
    print("question kind: ", kind)
    if kind == "direct":
        raw = _chat(INTENT, msg, json_mode=True)
        data = _parse_json(raw)
        parsed_kind = str(data.get("kind") or "").strip().lower()
        print("current state check: ", state)
        if parsed_kind == "research":
            kind = "research"
            interest = str(data.get("interest") or interest or msg).strip()
            state["intent_kind"] = kind
        else:
            state["research_interest"] = ""
            state["phase"] = "intent"
            state["awaiting_user"] = True
            answer = str(data.get("answer") or "").strip()
            if not answer and raw:
                answer = raw[:800]
            _append(state, "framer", answer or DIRECT_FALLBACK)
            return state
    interest = _interest_label(interest or msg)
    print("research interest: ", interest)
    incoming = (state.get("sense_query") or "").strip()
    # Prefer an explicit short sense_query from the client; else compress long pastes.
    raw_for_motif = incoming or interest or msg
    motif, how = _compress_to_sense_motif(raw_for_motif)
    if how != "as-is" and motif:
        print(f"sense motif compressed ({how}): {motif!r} ← {raw_for_motif[:80]!r}")
        _note(
            state,
            "framer",
            f"Long Ask compressed to motif {motif!r} ({how}).",
        )
    state["research_interest"] = motif or interest
    if not state.get("focus"):
        state["focus"] = state["research_interest"]
    state["sense_query"] = motif or _node_from_ask(raw_for_motif)
    if not (state.get("sense_query") or "").strip():
        state["phase"] = "brief"
        state["awaiting_user"] = False
        return state
    state["phase"] = "search"
    state["awaiting_user"] = False
    return state


def _node_from_ask(text: str) -> str:
    """Sense query is a short motif — long pastes are compressed first."""
    motif, _how = _compress_to_sense_motif(text)
    return motif


def _sense_node(state: ResearchState, msg: str) -> str:
    box = (state.get("sense_query") or "").strip()
    interest = (state.get("research_interest") or msg or "").strip()
    return _node_from_ask(box or interest)


def _emit_custom_progress(
    state: ResearchState,
    *,
    step: Any = None,
    partial: bool = False,
) -> None:
    """Push a live SSE tick from inside a long node (search batches, etc.).

    When ``partial`` is True (or held shortlist grew), also attach ``citations``
    so the desk can paint matches before reassess finishes.
    """
    try:
        from langgraph.config import get_stream_writer

        writer = get_stream_writer()
    except Exception:
        return
    if writer is None:
        return
    if step is not None:
        state["_progress_step"] = step
    ev = _status_event(state)
    approved = _with_sound_revision(
        [h for h in (state.get("approved_hits") or []) if h.get("approved")],
        state,
        score=False,
    )
    pass_hits = _with_sound_revision(
        list(state.get("_pass_hits") or state.get("hits") or []),
        state,
        score=False,
    )
    loops = int(state.get("loop_count") or 0)
    relation = (state.get("relation") or "similar").lower()
    # Live desk: first-retrieve shortlist streams as provisional Matches so far
    # (approved_n=0 so the UI does not stamp them authoritative). Widen/bear-down
    # loops skip this — they must not wipe a good first pass. Contrary still
    # filters near-zero noise (claim bar is negative cosine).
    if approved:
        held = approved
    elif partial and loops == 0 and pass_hits:
        if relation in {"opposite", "contrary"}:
            held = [h for h in pass_hits if _hit_contrary_claim_worthy(h)]
        else:
            held = pass_hits
    else:
        held = []
    want_partial = bool(held) and (bool(approved) or partial)
    payload = {
        **ev,
        "type": "partial" if want_partial else "preview",
        "step": step if step is not None else state.get("_progress_step"),
    }
    if want_partial and held:
        payload["citations"] = held
        # Only stamp approved_n when Agent 4 has claimed — else the desk treats
        # the provisional shortlist as authoritative Matches.
        payload["approved_n"] = len(approved) if approved else 0
        if not approved:
            payload["pass_n"] = len(held)
    try:
        writer(payload)
    except Exception:
        pass


def _search(state: ResearchState) -> ResearchState:
    """Sense range first — no confirm, no user-facing echo of the query."""
    from database import SessionLocal

    node_q = (state.get("sense_query") or "").strip()
    tried = list(state.get("tried_queries") or [])
    if node_q and node_q.lower() not in {t.lower() for t in tried}:
        tried.append(node_q)
        state["tried_queries"] = tried
    limit_n = min(FAN_NODE, int(state.get("target_n") or TARGET_HITS))
    state["phase"] = "search"
    state["preview"] = _preview_for("search", state)
    # Emit tried_queries immediately so the desk can block duplicate retunes.
    _emit_custom_progress(state, step="search-start")
    nodes: list[dict[str, Any]] = []
    db = SessionLocal()
    try:
        nodes = _run_sense(db, node_q, state, limit_n)
    finally:
        db.close()
    state["sense_hits"] = nodes
    state["sound_hits"] = []
    state["hits"] = list(nodes)
    state["_pass_hits"] = list(nodes)
    # Keep last scan segment until language stamps itself — avoids skipping prose bar.
    if not str(state.get("phase") or "").startswith("search"):
        state["phase"] = "search"
    state["awaiting_user"] = False
    _note(
        state,
        "archivist",
        f"Sense MiniLM/torch for {node_q!r}: {len(nodes)} lines at floor {_sense_floor(state):.2f} "
        f"({len(state.get('_nearby_queries') or [])} vector-neighbor queries cached).",
    )
    scoring_n = len(_under_consideration(state))
    state["preview"] = (
        f"{len(nodes)} on shortlist · {scoring_n} still scoring"
        if scoring_n
        else f"{len(nodes)} candidate lines"
    )
    _emit_custom_progress(state, step="search-done", partial=True)
    return state


def _language(state: ResearchState) -> ResearchState:
    """Language reader: sign off on legibility before Agent 4 may approve."""
    state["phase"] = "language"
    state["preview"] = _preview_for("language", state)
    _emit_custom_progress(state, step="language-start")
    hits = list(state.get("hits") or [])
    note = _apply_language(hits, interest=str(state.get("research_interest") or ""))
    state["hits"] = hits
    state["_pass_hits"] = list(hits)
    state["language_note"] = note
    state["awaiting_user"] = False
    n_ok = sum(1 for h in hits if h.get("legible"))
    n_drop = len(hits) - n_ok
    _note(state, "language", note or f"Language reader: {n_ok}/{len(hits)} legible.")
    state["preview"] = (
        f"{n_ok} legible"
        + (f" · {n_drop} dropped as illegible" if n_drop else "")
    )
    _emit_custom_progress(state, step="language-done", partial=True)
    return state


def _topic(state: ResearchState) -> ResearchState:
    """Agent 2: heuristic textual validity; no global topical summary."""
    state["phase"] = "topic"
    state["preview"] = _preview_for("topic", state)
    _emit_custom_progress(state, step="topic-start")
    hits = list(state.get("hits") or [])
    if not hits or not any(h.get("legible") for h in hits):
        for h in hits:
            h["valid"] = False
        state["topic"] = ""
        state["topic_note"] = "No legible Sense lines to sign."
        state["quote_setup"] = ""
        state["awaiting_user"] = False
        _note(state, "topic", state["topic_note"])
        state["preview"] = state["topic_note"]
        _emit_custom_progress(state, step="topic-empty")
        return state
    readable = [h for h in hits if h.get("legible")]
    for h in hits:
        h["valid"] = bool(h.get("legible"))
    n_valid = sum(1 for h in hits if h.get("valid"))
    n_legible = sum(1 for h in hits if h.get("legible"))
    state["emphasize"] = _emphasize_words(readable, list(state.get("emphasize") or []))
    note = f"{n_valid}/{n_legible} textually valid."
    state["topic"] = ""
    state["quote_setup"] = ""
    state["topic_note"] = note
    state["hits"] = hits
    state["_pass_hits"] = list(hits)
    state["sense_hits"] = [h for h in hits if h.get("channel") == "sense"]
    state["sound_hits"] = [h for h in hits if h.get("channel") == "sound"]
    state["awaiting_user"] = False
    _note(state, "topic", note)
    state["preview"] = note
    _emit_custom_progress(state, step="topic-done", partial=True)
    return state


def _echo(state: ResearchState) -> ResearchState:
    """Tag distinctive Sense lines as Sound seeds. Do not run Sound on Ask."""
    state["phase"] = "echo"
    state["preview"] = _preview_for("echo", state)
    _emit_custom_progress(state, step="echo-start")
    sense_hits = [
        h for h in (state.get("hits") or [])
        if h.get("channel") != "sound" and h.get("legible") and h.get("valid")
    ]
    if not sense_hits:
        state["echo_note"] = "No dual-signed Sense lines."
        state["awaiting_user"] = False
        _note(state, "echo", state["echo_note"])
        state["preview"] = state["echo_note"]
        _emit_custom_progress(state, step="echo-empty")
        return state
    echoes = _unique_high_matches(sense_hits, relation=(state.get("relation") or "similar").lower())
    echo_ids = {_hit_key(h) for h in echoes}
    for h in sense_hits:
        if _hit_key(h) in echo_ids:
            h["role"] = "echo"
    state["emphasize"] = _emphasize_words(sense_hits, list(state.get("emphasize") or []))
    state["hits"] = sense_hits
    state["_pass_hits"] = list(sense_hits)
    state["sense_hits"] = sense_hits
    state["sound_hits"] = []
    state["echo_note"] = f"{len(echoes)} distinctive line(s) tagged as Sound seeds."
    state["awaiting_user"] = False
    _note(state, "echo", state["echo_note"])
    state["preview"] = state["echo_note"]
    _emit_custom_progress(state, step="echo-done", partial=True)
    return state


def _unused_queries(state: ResearchState, candidates: list[str]) -> list[str]:
    tried = {t.lower() for t in (state.get("tried_queries") or [])}
    out: list[str] = []
    seen: set[str] = set()
    for raw in candidates:
        q = (raw or "").strip()
        if not q:
            continue
        key = q.lower()
        if key in tried or key in seen:
            continue
        seen.add(key)
        out.append(q)
    return out


def _next_sense_query(state: ResearchState) -> str:
    """Next Sense query by typed fan-out priority.

    curated_motif → period_vocab → semantic_cousin / aside (from cache).
    Never latch onto an unrelated keyword dump (skepticism → faith) from hit text.
    Lexical / period neighbors may widen without stem overlap (semantic).
    """
    orig = (state.get("research_interest") or state.get("focus") or "").strip()
    orig_forms = {
        f.lower()
        for span in re.findall(r"[a-z]+(?:-[a-z]+)?", orig.lower())
        for f in scriblerus_search._english_inflection_variants(span)
    }
    state.pop("_widen_pick_relation", None)
    state.pop("_widen_pick_ecco_n", None)

    def usable(q: str, *, semantic: bool) -> bool:
        if not _widen_query_ok(orig, q, semantic=semantic):
            return False
        # Don't burn a widen loop on Ask inflection variants (already lexical).
        if q.strip().lower() in orig_forms:
            return False
        return True

    def pick(q: str, relation: str) -> str:
        meta = _widen_meta_for(state, q)
        state["_widen_pick_relation"] = relation or meta.get("relation") or ""
        if meta.get("ecco_n") is not None:
            state["_widen_pick_ecco_n"] = meta.get("ecco_n")
        elif relation == "period_vocab":
            try:
                from training import period_vocab

                n = period_vocab.ecco_freq(q)
                if n:
                    state["_widen_pick_ecco_n"] = n
            except Exception:
                pass
        return q

    curated = _unused_queries(
        state,
        [q for q in _motif_synonym_queries(orig) if usable(q, semantic=True)],
    )
    if curated:
        _note_widen_meta(state, curated, "curated_motif")
        return pick(curated[0], "curated_motif")

    period = _unused_queries(
        state,
        [q for q in _period_vocab_queries(orig) if usable(q, semantic=True)],
    )
    if period:
        _note_widen_meta(state, period, "period_vocab")
        return pick(period[0], "period_vocab")

    cousins = _unused_queries(
        state,
        [q for q in _lexical_synonym_queries(orig) if usable(q, semantic=True)],
    )
    if cousins:
        _note_widen_meta(state, cousins, "semantic_cousin")
        return pick(cousins[0], "semantic_cousin")

    # Cached seed_q / aside-mined cues — relation from earlier stamp when present.
    from_cache = _unused_queries(
        state,
        [
            q
            for q in (state.get("_nearby_queries") or [])
            if usable(q, semantic=True)
        ],
    )
    if from_cache:
        meta = _widen_meta_for(state, from_cache[0])
        return pick(from_cache[0], str(meta.get("relation") or "semantic_cousin"))
    return ""


def _bear_down_seed(state: ResearchState) -> str:
    """Best unused approved line — Sense that verse to hunt a higher cosine."""
    seeds = _comparable_bear_down_seeds(state, limit=1)
    return seeds[0] if seeds else ""


def _comparable_bear_down_seeds(
    state: ResearchState,
    *,
    band: float = BEAR_DOWN_PEER_BAND,
    limit: int = MAX_BEAR_DOWN_PATHS,
) -> list[str]:
    """
    Top held lines within ``band`` of the best score (echo preferred).

    When two exact/strong hits are peers (ribald → Chaucer + Tibbalds), return
    both so reassess can Sense each path instead of latching onto one work.
    """
    approved = [h for h in (state.get("approved_hits") or []) if h.get("approved")]
    if not approved:
        return []
    relation = (state.get("relation") or "similar").lower()
    ranked = sorted(
        approved,
        key=lambda h: (
            1 if h.get("role") == "echo" else 0,
            _goodness(float(h.get("similarity") or 0), relation),
        ),
        reverse=True,
    )
    best_g = _goodness(float(ranked[0].get("similarity") or 0), relation)
    peers: list[str] = []
    seen_work: set[str] = set()
    for h in ranked:
        g = _goodness(float(h.get("similarity") or 0), relation)
        if best_g - g > band:
            break
        line = _bear_down_probe(h, ask=str(state.get("research_interest") or ""))
        if not line:
            continue
        work = _hit_work(h).lower()
        # Prefer one seed per work so peer paths actually diverge.
        if work and work in seen_work and len(peers) >= 1:
            continue
        if work:
            seen_work.add(work)
        peers.append(line)
        if len(peers) >= limit:
            break
    return _unused_queries(state, peers)


def _bear_down_probe(hit: dict[str, Any], *, ask: str = "") -> str:
    """Short Sense probe from a held line — never paste an 18-word verse dump.

    Prefer a motif word from the line that is not already the Ask; fall back to
    a tight phrase (≤6 words) only when that still looks like a search term.
    """
    ask_l = (ask or "").strip().lower()
    ask_forms = {
        f.lower()
        for span in re.findall(r"[a-z]+(?:-[a-z]+)?", ask_l)
        for f in scriblerus_search._english_inflection_variants(span)
    }
    span = " ".join(
        str(hit.get("match_text") or hit.get("text") or hit.get("full_text") or "")
        .split("\n")[0]
        .split()
    )
    if not span:
        return ""
    # Short Ask that's already exact — do not dig with a paragraph.
    if ask_l and len(ask_l.split()) <= 2 and len(ask_l) <= 16:
        words = _content_words(span)
        for w in words:
            wl = w.lower()
            if wl in ask_forms or len(wl) < 5:
                continue
            if scriblerus_search.query_is_lexical_anchor(w):
                return w
        return ""
    # Longer Ask: keep a short phrase, not a whole clause.
    words = span.split()
    if len(words) <= 6 and len(span) <= 48:
        return span
    # Motif word from the line.
    for w in _content_words(span)[:8]:
        wl = w.lower()
        if wl in ask_forms or len(wl) < 5:
            continue
        return w
    return " ".join(words[:5]).strip()


def _elite_merge_hits(
    hits: list[dict[str, Any]],
    *,
    relation: str = "similar",
    band: float = MERGE_SCORE_BAND,
    floor_n: int = 6,
) -> list[dict[str, Any]]:
    """Keep the top score cluster across paths; always keep exact lexical hits."""
    if not hits:
        return []
    ranked = _rank_hits_by_sense(hits, relation=relation)
    best = _goodness(float(ranked[0].get("similarity") or 0), relation)
    elite = [
        h
        for h in ranked
        if best - _goodness(float(h.get("similarity") or 0), relation) <= band
        or h.get("exact_match")
    ]
    # Dedup while preserving fitness order.
    seen: set[tuple[Any, Any]] = set()
    out: list[dict[str, Any]] = []
    for h in _rank_hits_by_sense(elite, relation=relation):
        key = _hit_key(h)
        if key in seen:
            continue
        seen.add(key)
        out.append(h)
    if len(out) >= floor_n:
        return out
    for h in ranked:
        key = _hit_key(h)
        if key in seen:
            continue
        seen.add(key)
        out.append(h)
        if len(out) >= max(floor_n, min(len(ranked), TARGET_HITS)):
            break
    return out


def _hit_work(hit: dict[str, Any]) -> str:
    return str(hit.get("work_title") or "").strip() or _work_label(hit) or "Untitled"


def _work_clusters(
    hits: list[dict[str, Any]], *, relation: str = "similar"
) -> list[tuple[str, list[dict[str, Any]], float]]:
    by: dict[str, list[dict[str, Any]]] = {}
    for h in hits:
        by.setdefault(_hit_work(h), []).append(h)
    out: list[tuple[str, list[dict[str, Any]], float]] = []
    for work, group in by.items():
        # mean = sum(float(x.get("similarity") or 0) for x in group) / len(group)
        mean = sum(_goodness(float(x.get("similarity") or 0), relation) for x in group) / len(group)
        out.append((work, group, mean))
    out.sort(key=lambda row: (row[2], len(row[1])), reverse=True)
    return out


def _focus_move(hits: list[dict[str, Any]], *, ask: str = "", relation: str = "similar") -> str:
    """Next narrowing taken from the retrieve: strongest work, and a line already on the list."""
    clusters = _work_clusters(hits, relation=relation)
    if not clusters:
        return ""
    multi = [c for c in clusters if len(c[1]) >= 2]
    work, group, _mean = (multi[0] if multi and multi[0][2] >= clusters[0][2] - 0.04 else clusters[0])
    best = max(group, key=lambda h: _goodness(float(h.get("similarity") or 0), relation))
    line = _seed_line(best)
    ask_n = re.sub(r"\s+", " ", ask or "").strip().lower()
    line_n = re.sub(r"\s+", " ", line).strip().lower()
    usable_line = bool(line) and line_n != ask_n and not (ask_n and ask_n in line_n)
    speaker = str(best.get("speaker") or "").strip()
    if speaker.lower() in {"", "no speaker", "none", "narrator"}:
        speaker = ""
    alt = ""
    if len(clusters) >= 2 and clusters[1][0] != work:
        alt = clusters[1][0]
    if speaker and alt:
        return f"Narrow to {work}, {speaker}, or {alt}."
    if speaker:
        return f"Narrow to {work}, or {speaker}."
    if usable_line and alt:
        return f"Narrow to {work}, or {alt} — closest: \u201c{line}\u201d."
    if usable_line:
        return f"Narrow to {work} — closest: \u201c{line}\u201d."
    if alt:
        return f"Narrow to {work}, or {alt}."
    return f"Narrow to {work}."


def _quality_note(hits: list[dict[str, Any]], *, ask: str = "", relation: str = "similar") -> str:
    """Free quality verdict plus a next move mined from the hits. No LLM."""
    n = len(hits)
    if not n:
        return "No close lines."
    # sims = [float(h.get("similarity") or 0) for h in hits]
    # mean = sum(sims) / n
    # hi = max(sims)
    # clusters = _work_clusters(hits)
    # ranked = [c[0] for c in clusters]
    # top_work, top_group, _ = clusters[0]
    # share = len(top_group) / n
    raw_sims = [float(h.get("similarity") or 0) for h in hits]
    goodness = [_goodness(s, relation) for s in raw_sims]
    mean_goodness = sum(goodness) / n
    best_i = max(range(n), key=lambda i: goodness[i])
    hi = raw_sims[best_i]
    mean = sum(raw_sims) / n
    clusters = _work_clusters(hits, relation=relation)
    ranked = [c[0] for c in clusters]
    top_work, top_group, _ = clusters[0]
    share = len(top_group) / n
    if len(ranked) > 3:
        works = f"{_join_names(ranked[:3])}, and {len(ranked) - 3} more"
    else:
        works = _join_names(ranked)
    on_target = ON_TARGET_GOODNESS.get(relation, ON_TARGET_GOODNESS["similar"])
    weak = mean_goodness < on_target
    # weak = mean < RESEARCH_ON_TARGET_MEAN
    split = len(ranked) >= 3 or (len(ranked) >= 2 and share < 0.6)
    # Qualitative only — raw MiniLM % is ranking glue, not a claim to defend.
    if n < 3:
        where = ranked[0] if len(ranked) == 1 else works
        head = f"Thin: {n} hits in {where}."
    elif weak and split:
        head = f"Scatter across {works} ({n} hits)."
    elif weak:
        head = f"Unfocused in {top_work} ({n} hits)."
    elif len(ranked) == 1:
        head = f"Held in {top_work} ({n} hits)."
    else:
        head = f"Held across {works} ({n} hits)."
    if weak or n < 3 or split:
        move = _focus_move(hits, ask=ask, relation=relation)
        if move:
            return f"{head} {move}"
    elif len(ranked) >= 2:
        return f"{head} Closest sit in {top_work}."
    return head


def _reassess(state: ResearchState) -> ResearchState:
    """Approve this pass. Widen, wait for a tighter focus, or bear down on a good line."""
    state["phase"] = "reassess"
    state["preview"] = _preview_for("reassess", state)
    _emit_custom_progress(state, step="reassess-start")
    hits = list(state.get("hits") or [])
    relation = (state.get("relation") or "similar").lower()
    this_pass = _eligible_hits(hits)
    this_n = len(this_pass)
    this_mean_goodness = (
        sum(_goodness(float(h.get("similarity") or 0), relation) for h in this_pass) / this_n
        if this_n else 0.0
    )
    target = int(state.get("target_n") or TARGET_HITS)
    ask_q = str(state.get("research_interest") or state.get("sense_query") or "")
    probe_q = str(state.get("sense_query") or "").strip()
    # Hold floor ≠ claim bar. Matches keep Motif neighbors ≥ SOFT_FILL_FLOOR;
    # RESEARCH_MIN_SIM is on-target / dig only. Contrary still needs the ceiling.
    # Widen probes: if the Ask is sterile but the probe itself claimed archive
    # lines, keep those — do not re-score-wipe the offshoot.
    if relation == "similar":
        claim_pass = _has_sense_claim(this_pass, relation="similar", ask=ask_q)
    elif relation in {"opposite", "contrary"}:
        claim_pass = _has_sense_claim(this_pass, relation="opposite")
    else:
        claim_pass = bool(this_pass)
    probe_fanout = (
        relation == "similar"
        and bool(probe_q)
        and bool(ask_q.strip())
        and probe_q.strip().lower() != ask_q.strip().lower()
        and int(state.get("loop_count") or 0) > 0
    )
    if this_pass and relation in {"opposite", "contrary"}:
        strong = [h for h in this_pass if _hit_contrary_claim_worthy(h)]
        if strong:
            _approve_hits(state, strong)
            held_keys = {_hit_key(h) for h in strong}
            rest = [h for h in this_pass if _hit_key(h) not in held_keys]
            if rest:
                _park_as_unfollowed(state, rest, reason="below_claim")
            _note(
                state,
                "validator",
                (
                    f"Contrary claim: held {len(strong)} line(s) with Ask-cosine "
                    f"≤ {RESEARCH_MAX_SIM_OPPOSITE:.2f}."
                ),
            )
        else:
            parked = _park_as_unfollowed(state, this_pass, reason="below_claim")
            if parked:
                best = min(float(h.get("similarity") or 0) for h in this_pass)
                _note(
                    state,
                    "validator",
                    (
                        f"Parked {parked} weak contrary neighbor(s) in Not followed "
                        f"(best {best:.2f} > {RESEARCH_MAX_SIM_OPPOSITE:.2f}; "
                        f"near-zero is not an opposite idea)."
                    ),
                )
    elif this_pass and (claim_pass or relation == "orthogonal"):
        _approve_hits(state, this_pass)
    elif this_pass and relation == "similar":
        probe_hits = (
            _prepare_probe_claim_hits(this_pass, probe_q, ask=ask_q)
            if probe_fanout
            else []
        )
        if probe_hits:
            rivals = _sterile_ask_rivals(state, probe_hits, ask=ask_q)
            if rivals:
                best_rival = max(float(h.get("similarity") or 0) for h in rivals)
                # Keep probes only when they stay competitive with better Ask hits.
                probe_hits = [
                    h
                    for h in probe_hits
                    if float(h.get("similarity") or 0) >= best_rival - 0.02
                ]
                hold = rivals + probe_hits
                _approve_hits(state, hold)
                held_keys = {_hit_key(h) for h in hold}
                _note(
                    state,
                    "validator",
                    (
                        f"Kept {len(rivals)} stronger Ask neighbor(s) over weaker "
                        f"probe hold(s) via {probe_q!r} "
                        f"(best Ask {best_rival:.2f})."
                    ),
                )
            else:
                hold = probe_hits
                _approve_hits(state, hold)
                held_keys = {_hit_key(h) for h in hold}
                _note(
                    state,
                    "validator",
                    (
                        f"Period fan-out via {probe_q!r}: held {len(probe_hits)} "
                        f"line(s) with Ask-proximity ≥ {PROBE_HOLD_ASK_FLOOR:.2f} "
                        f"(Ask {ask_q!r}; Sense % is Ask-cosine)."
                    ),
                )
            rest = [h for h in this_pass if _hit_key(h) not in held_keys]
            if rest:
                _park_as_unfollowed(state, rest, reason="below_floor")
            tried = list(state.get("_sterile_probes_tried") or [])
            if probe_q and probe_q.lower() not in {t.lower() for t in tried}:
                tried.append(probe_q)
                state["_sterile_probes_tried"] = tried[-STERILE_FANOUT_MAX:]
        else:
            # No hard claim yet — still hold Motif neighbors at the range floor.
            holdable = [
                h for h in this_pass if _hit_hold_worthy(h, ask=ask_q)
            ]
            if holdable:
                _approve_hits(state, holdable)
                held_keys = {_hit_key(h) for h in holdable}
                rest = [h for h in this_pass if _hit_key(h) not in held_keys]
                if rest:
                    _park_as_unfollowed(state, rest, reason="below_floor")
                best = max(float(h.get("similarity") or 0) for h in holdable)
                _note(
                    state,
                    "validator",
                    (
                        f"Held {len(holdable)} Ask neighbor(s) ≥ {RESEARCH_RANGE_MIN:.2f} "
                        f"(best {best:.2f}; hard claim still exact or "
                        f"≥ {RESEARCH_MIN_SIM:.2f})."
                    ),
                )
            else:
                parked = _park_as_unfollowed(state, this_pass, reason="below_floor")
                if parked:
                    best = max(float(h.get("similarity") or 0) for h in this_pass)
                    _note(
                        state,
                        "validator",
                        (
                            f"Parked {parked} weak neighbor(s) in Not followed "
                            f"(best {best:.2f} < {RESEARCH_RANGE_MIN:.2f})."
                        ),
                    )
    # Exact lexical hits that sat outside the usual shortlist still get held —
    # and expand target_n so “enough” / desk size match that reality.
    exact_extra = _admit_exact_matches(state, ask_q)
    pruned_n = _prune_below_floor_holds(state)
    if pruned_n:
        _note(
            state,
            "validator",
            f"Moved {pruned_n} below-floor hold(s) into Not followed (Ask floor {_sense_floor(state):.2f}).",
        )
    approved = list(state.get("approved_hits") or [])
    if exact_extra:
        target = max(target, len(approved))
        state["target_n"] = target
    pass_pool = list(
        state.get("_sense_pool") or state.get("_pass_hits") or hits
    )
    # Hold-floor Motif neighbors belong on Matches — not Not followed as "below claim".
    if relation == "similar" and ask_q:
        held_now = {_hit_key(h) for h in approved}
        held_fp = {
            _text_fingerprint(h) for h in approved if _text_fingerprint(h)
        }
        promote = []
        for h in pass_pool:
            key = _hit_key(h)
            fp = _text_fingerprint(h)
            if key in held_now or (fp and fp in held_fp):
                continue
            if not _hit_hold_worthy(h, ask=ask_q):
                continue
            if h.get("legible") is False or h.get("valid") is False:
                continue
            promote.append(h)
            held_now.add(key)
            if fp:
                held_fp.add(fp)
        if promote:
            _approve_hits(state, promote)
            approved = list(state.get("approved_hits") or [])
            target = max(target, len(approved))
            state["target_n"] = target
            _note(
                state,
                "validator",
                (
                    f"Promoted {len(promote)} hold-floor neighbor(s) "
                    f"(≥ {RESEARCH_RANGE_MIN:.2f}) onto Matches."
                ),
            )
    # Lines Sense scored this pass but Agent 4 did not hold — retune bait.
    # Prefer the over-fetch pool; the shortlist alone is almost always all approved.
    approved_keys = {_hit_key(h) for h in approved}
    approved_texts = {_text_fingerprint(h) for h in approved if _text_fingerprint(h)}
    approved_lines = {_first_line(h).lower() for h in approved if _first_line(h)}
    skipped = []
    for h in pass_pool:
        if _hit_key(h) in approved_keys:
            continue
        fp = _text_fingerprint(h)
        if fp and fp in approved_texts:
            continue
        line = _first_line(h).lower()
        if line and line in approved_lines:
            continue
        tagged = dict(h)
        if h.get("legible") is False:
            tagged["aside_reason"] = "illegible"
        elif h.get("valid") is False:
            tagged["aside_reason"] = "unsigned"
        elif relation in {"opposite", "contrary"}:
            # Do not reuse Similar's "below floor" — positive Ask cosine is
            # simply not contrary enough.
            tagged["aside_reason"] = (
                "not_contrary"
                if not _hit_contrary_claim_worthy(h)
                else "not_held"
            )
        elif float(h.get("similarity") or 0) < _sense_floor(state):
            tagged["aside_reason"] = "below_floor"
        elif relation == "similar" and ask_q and _surface_phone_false_sense(ask_q, h):
            tagged["aside_reason"] = "name_echo_not_motif"
        elif relation == "similar" and _hit_hold_worthy(h, ask=ask_q):
            # Should have been promoted; never lie "below claim" on hold-floor kin.
            tagged["aside_reason"] = "not_held"
        elif relation == "similar":
            tagged["aside_reason"] = "below_floor"
        else:
            tagged["aside_reason"] = "not_held"
        skipped.append(tagged)
    prior = list(state.get("_unfollowed") or [])
    seen_skip = {_hit_key(h) for h in prior}
    seen_skip_text = {_text_fingerprint(h) for h in prior if _text_fingerprint(h)}
    for h in skipped:
        key = _hit_key(h)
        fp = _text_fingerprint(h)
        if key in seen_skip or (fp and fp in seen_skip_text):
            continue
        seen_skip.add(key)
        if fp:
            seen_skip_text.add(fp)
        tagged = dict(h)
        tagged["followed"] = False
        prior.append(tagged)
    state["_unfollowed"] = _trim_unfollowed(prior, relation=relation)
    # Push asides to the live desk as soon as this pass decides.
    state["preview"] = (
        f"{len(approved)} matches · {len(state['_unfollowed'])} not followed"
        if state["_unfollowed"]
        else f"{len(approved)} matches"
    )
    _emit_custom_progress(state, step="reassess-asides", partial=True)
    loops = int(state.get("loop_count") or 0)
    state["hits"] = approved
    state["sense_hits"] = [h for h in approved if h.get("channel") == "sense"]
    state["sound_hits"] = [h for h in approved if h.get("channel") == "sound"]
    state["stats"] = _stats(approved, target)
    state["stats"]["approved"] = len(approved)
    state["stats"]["unfollowed"] = len(state["_unfollowed"])
    state["stats"]["backend"] = state.get("_vector_backend") or "postgres-minilm-torch"
    state["stats"]["nearby_queries"] = len(state.get("_nearby_queries") or [])
    state["stats"]["loop"] = loops
    nxt = _next_sense_query(state)
    enough = len(approved) >= min(target, 8)
    on_target = ON_TARGET_GOODNESS.get(relation, ON_TARGET_GOODNESS["similar"])
    approved_mean = (
        sum(_goodness(float(h.get("similarity") or 0), relation) for h in approved) / len(approved)
        if approved
        else 0.0
    )
    has_claim = (
        _has_sense_claim(approved, relation=relation, ask=ask_q)
        if relation in {"similar", "opposite", "contrary"}
        else bool(approved)
    )
    probe_held = any(str(h.get("widen_probe") or "").strip() for h in approved)
    # Hard Ask claim (exact or Ask-cosine ≥ bar) — soft probe holds must not
    # spend the whole sterile synonym budget on one fan-out.
    # Name-echo without a lexical motif is not a hard claim.
    ask_hard_claim = any(
        (
            bool(h.get("exact_match"))
            or float(h.get("similarity") or 0) >= RESEARCH_MIN_SIM
        )
        and not _surface_phone_false_sense(ask_q, h)
        for h in approved
    ) if relation == "similar" else (
        _has_sense_claim(approved, relation="opposite")
        if relation in {"opposite", "contrary"}
        else bool(approved)
    )
    sterile_tried = list(state.get("_sterile_probes_tried") or [])
    sterile_budget = (
        relation == "similar"
        and not ask_hard_claim
        and len(sterile_tried) < STERILE_FANOUT_MAX
    )
    # Dig / chase only once something has cleared the claim bar.
    chase_gold = bool(approved) and approved_mean < on_target and has_claim
    scatter = this_n >= 6 and this_mean_goodness < on_target
    if (
        relation == "similar"
        and len(approved) >= 6
        and approved_mean < on_target
        and has_claim
    ):
        scatter = True
    queue = list(state.get("_bear_down_queue") or [])
    # Dig only after Ask claim — not after a single synonym probe hold.
    needs_dig = has_claim and ((not enough) or chase_gold) and not sterile_budget
    if needs_dig and not queue and not state.get("_bore_down") and approved:
        peers = _comparable_bear_down_seeds(state)
        if peers:
            queue = list(peers)
            state["_bear_down_queue"] = queue
            state["_bear_down_paths"] = len(peers)

    # Not enough Matches → widen (curated motifs / period probes).
    # Dig still needs a claim — you cannot bear down on an empty hold.
    # Sterile Asks keep a 2–3 synonym budget; one probe must not freeze fan-out.
    want_widen = (not enough or chase_gold) and (sterile_budget or not probe_held)
    # Sterile Ask: refresh typed fans — period_vocab before aside glue / forks.
    if want_widen and not nxt and sterile_budget and loops < MAX_LOOPS:
        refreshed: list[str] = []
        fan_relation = ""
        period_q = _unused_queries(
            state,
            [
                q
                for q in _period_vocab_queries(
                    ask_q,
                    k=STERILE_FANOUT_MAX + 4,
                    min_sim=STERILE_FANOUT_MIN_SIM,
                    limit=STERILE_FANOUT_MAX,
                )
                if _widen_query_ok(ask_q, q, semantic=True)
            ],
        )
        if period_q:
            refreshed = period_q[:STERILE_FANOUT_MAX]
            fan_relation = "period_vocab"
            _note_widen_meta(state, refreshed, "period_vocab")
        if not refreshed:
            refreshed = _unused_queries(
                state,
                [
                    q
                    for q in _lexical_synonym_queries(
                        ask_q,
                        k=STERILE_FANOUT_MAX + 2,
                        min_sim=STERILE_FANOUT_MIN_SIM,
                        limit=STERILE_FANOUT_MAX,
                    )
                    if _widen_query_ok(ask_q, q, semantic=True)
                ],
            )
            if refreshed:
                fan_relation = "semantic_cousin"
                _note_widen_meta(state, refreshed, "semantic_cousin")
        if not refreshed:
            # Mine short motifs from Not followed / this-pass range-floor hits.
            pool = list(state.get("_unfollowed") or []) + list(this_pass)
            refreshed = _unused_queries(
                state,
                _queries_from_vector_hits(pool, ask_q, semantic=True),
            )[:STERILE_FANOUT_MAX]
            if refreshed:
                fan_relation = "aside_motif"
                _note_widen_meta(state, refreshed, "aside_motif")
        if not refreshed:
            # Last resort: Ollama period forks — auto Sense before giving up.
            forks = _period_sense_forks(ask_q)
            state["sense_forks"] = forks
            refreshed = _unused_queries(
                state,
                [q for q in forks if _widen_query_ok(ask_q, q, semantic=True)],
            )[:STERILE_FANOUT_MAX]
            if refreshed:
                fan_relation = "period_fork"
                _note_widen_meta(state, refreshed, "period_fork")
        if refreshed:
            prev_nb = list(state.get("_nearby_queries") or [])
            state["_nearby_queries"] = _unused_queries(state, prev_nb + refreshed)
            nxt = refreshed[0]
            state["_widen_pick_relation"] = fan_relation or _widen_meta_for(
                state, nxt
            ).get("relation")
            meta = _widen_meta_for(state, nxt)
            if meta.get("ecco_n") is not None:
                state["_widen_pick_ecco_n"] = meta.get("ecco_n")
    if want_widen and nxt and loops < MAX_LOOPS:
        state["_next_query"] = nxt
        state["loop_count"] = loops + 1
        state["verdict"] = "widen"
        state["phase"] = "widen"
        state["awaiting_user"] = False
        state["qualitative"] = f"{len(approved)} lines."
        _note(state, "validator", state["qualitative"])
        why = (
            f"Only {len(approved)} held (want ~{min(target, 8)}); "
            f"try unused neighbor query before giving up."
            if not enough
            else (
                f"Held mean {approved_mean:.2f} is below on-target {on_target:.2f}; "
                f"widen toward {nxt!r} before settling."
            )
        )
        meta = _widen_meta_for(state, nxt)
        rel = str(
            state.get("_widen_pick_relation") or meta.get("relation") or ""
        ).strip()
        if rel:
            why = f"[{rel}] {why}"
        _record_decision(
            state,
            decision="widen",
            why=why,
            next_query=nxt,
            relation=rel,
            ecco_n=state.get("_widen_pick_ecco_n") or meta.get("ecco_n"),
        )
        return state
    if needs_dig and queue:
        seed = queue.pop(0)
        state["_bear_down_queue"] = queue
        state["_next_query"] = seed
        if not queue:
            state["_bore_down"] = True
        state["verdict"] = "bear_down"
        state["phase"] = "bear_down"
        state["awaiting_user"] = False
        n_paths = int(state.get("_bear_down_paths") or 1)
        left = len(queue)
        state["qualitative"] = (
            f"{len(approved)} lines; bear down on a hit"
            + (f" (path {n_paths - left}/{n_paths})" if n_paths > 1 else "")
            + "."
        )
        _note(state, "validator", state["qualitative"])
        _record_decision(
            state,
            decision="bear_down",
            why=(
                "Re-Sense a strong held line to hunt a tighter cosine match."
                if n_paths <= 1
                else (
                    f"Peer top hits — Sense path {n_paths - left} of {n_paths} "
                    f"(scores within {BEAR_DOWN_PEER_BAND:.2f}); merge elite band after."
                )
            ),
            next_query=seed,
        )
        return state
    # Gold Ask: drop any leftover dig queue so we don't Sense verse dumps.
    if queue and not needs_dig:
        state["_bear_down_queue"] = []
        state["_bore_down"] = True    # After multi-path bear-down, keep the elite score cluster across paths.
    if int(state.get("_bear_down_paths") or 0) > 1 and approved:
        merged = _elite_merge_hits(
            approved, relation=relation, band=MERGE_SCORE_BAND
        )
        if merged and len(merged) < len(approved):
            kept_keys = {_hit_key(h) for h in merged}
            prior = list(state.get("_unfollowed") or [])
            seen_skip = {_hit_key(h) for h in prior}
            seen_skip_text = {_text_fingerprint(h) for h in prior if _text_fingerprint(h)}
            for h in approved:
                if _hit_key(h) in kept_keys:
                    continue
                key = _hit_key(h)
                fp = _text_fingerprint(h)
                if key in seen_skip or (fp and fp in seen_skip_text):
                    continue
                seen_skip.add(key)
                if fp:
                    seen_skip_text.add(fp)
                tagged = dict(h)
                tagged["followed"] = False
                tagged["aside_reason"] = "elite_merge"
                tagged.pop("approved", None)
                prior.append(tagged)
            state["_unfollowed"] = _trim_unfollowed(prior, relation=relation)
            dropped = len(approved) - len(merged)
            state["approved_hits"] = merged
            approved = merged
            state["hits"] = merged
            _note(
                state,
                "validator",
                (
                    f"Elite merge across {state.get('_bear_down_paths')} bear-down paths: "
                    f"kept {len(merged)} within {MERGE_SCORE_BAND:.2f} of best "
                    f"({dropped} lower ranks → Not followed)."
                ),
            )
            state["stats"] = _stats(approved, target)
            state["stats"]["approved"] = len(approved)
            state["stats"]["unfollowed"] = len(state["_unfollowed"])
            _emit_custom_progress(state, step="elite-merge-asides", partial=True)
    # Settle: drop only below hold floor / non-contrary — not mid-range Motif hits.
    if relation in {"similar", "opposite", "contrary"}:
        dropped_claim = _relinquish_unclaimed_holds(state)
        approved = list(state.get("approved_hits") or [])
        state["hits"] = approved
        if dropped_claim:
            bar = (
                f"≤{RESEARCH_MAX_SIM_OPPOSITE:.2f}"
                if relation in {"opposite", "contrary"}
                else f"≥{RESEARCH_RANGE_MIN:.2f} hold floor"
            )
            _note(
                state,
                "validator",
                f"Relinquished {dropped_claim} weak hold(s) (need {bar}).",
            )
            state["stats"] = _stats(approved, target)
            state["stats"]["approved"] = len(approved)
            state["stats"]["unfollowed"] = len(state.get("_unfollowed") or [])
            _emit_custom_progress(state, step="claim-prune-asides", partial=True)
        has_claim = _has_sense_claim(approved, relation=relation, ask=ask_q)
    if scatter and has_claim:
        state["verdict"] = "need_focus"
        state["phase"] = "need_focus"
        state["awaiting_user"] = True
        note = _quality_note(
            approved or this_pass,
            ask=ask_q,
            relation=relation,
        )
        state["qualitative"] = note
        _append(state, "framer", note)
        _note(state, "validator", note)
        _record_decision(
            state,
            decision="need_focus",
            why=(
                f"Scatter: {this_n} this pass with mean fitness "
                f"{this_mean_goodness:.2f} below on-target {on_target:.2f}."
            ),
        )
        return state
    if not has_claim and relation == "similar":
        # Sterile / far Ask: soft-fill Matches with Ask neighbors ≥ SOFT_FILL_FLOOR.
        if len(approved) < SOFT_FILL_MIN_N:
            _soft_fill_nearest_ask_hits(state, ask_q)
            approved = [h for h in (state.get("approved_hits") or []) if h.get("approved")]
            state["hits"] = approved
            state["sense_hits"] = [h for h in approved if h.get("channel") == "sense"]
            state["stats"] = _stats(approved, target)
            state["stats"]["approved"] = len(approved)
            state["stats"]["unfollowed"] = len(state.get("_unfollowed") or [])
        soft_n = sum(1 for h in approved if h.get("soft_fill"))
        curated = _motif_synonym_queries(ask_q)
        llm_forks = _period_sense_forks(ask_q)
        forks: list[str] = []
        seen_f: set[str] = set()
        for f in curated + llm_forks:
            low = f.lower()
            if low in seen_f or low == (ask_q or "").strip().lower():
                continue
            seen_f.add(low)
            forks.append(f)
            if len(forks) >= 6:
                break
        state["sense_forks"] = forks
        if approved and soft_n:
            note = (
                f"Nearest available for “{ask_q or 'this Ask'}” "
                f"({soft_n} Ask-neighbor(s) ≥ {SOFT_FILL_FLOOR:.2f}; "
                f"hard claim still exact or ≥{RESEARCH_MIN_SIM:.2f}). "
                f"Sense % is Ask-cosine"
                + (
                    f". Try a period Sense: {', '.join(forks[:4])}."
                    if forks
                    else "."
                )
            )
            state["verdict"] = "off_target"
            state["phase"] = "brief"
            state["qualitative"] = note
            state["reply"] = note
            state["awaiting_user"] = bool(forks)
            _append(state, "framer", note)
            _note(state, "validator", note)
            _record_decision(
                state,
                decision="off_target",
                why=note,
                next_query=", ".join(forks[:4]) if forks else "",
            )
            return state
        if forks:
            note = (
                f"No close Sense for “{ask_q or 'this Ask'}” "
                f"(need exact or ≥{RESEARCH_MIN_SIM:.2f}). "
                f"Weak neighbors are in Not followed. "
                f"Try a period Sense below (archive vocabulary for this Ask)."
            )
        else:
            note = (
                f"No close Sense for “{ask_q or 'this Ask'}” "
                f"(need exact or ≥{RESEARCH_MIN_SIM:.2f}). "
                f"Weak neighbors are in Not followed."
            )
        state["verdict"] = "off_target"
        state["phase"] = "brief"
        state["qualitative"] = note
        state["reply"] = note
        state["awaiting_user"] = bool(forks)
        _append(state, "framer", note)
        _note(state, "validator", note)
        _record_decision(
            state,
            decision="off_target",
            why=note,
            next_query=", ".join(forks[:4]) if forks else "",
        )
        return state
    if not has_claim and relation in {"opposite", "contrary"}:
        # No soft-fill Matches for contrary — near-zero noise must not look like antithesis.
        note = (
            f"No strong contrary Sense for “{ask_q or 'this Ask'}” "
            f"(need Ask-cosine ≤ {RESEARCH_MAX_SIM_OPPOSITE:.2f}). "
            f"Near-zero neighbors are in Not followed — MiniLM rarely inverts "
            f"abstract motifs into true antitheses."
        )
        state["verdict"] = "off_target"
        state["phase"] = "brief"
        state["qualitative"] = note
        state["reply"] = note
        state["sense_forks"] = []
        state["awaiting_user"] = False
        _append(state, "framer", note)
        _note(state, "validator", note)
        _record_decision(state, decision="off_target", why=note)
        return state
    state["verdict"] = "bear_down" if approved else "off_target"
    state["phase"] = "brief"
    state["qualitative"] = f"{len(approved)} lines."
    state["sense_forks"] = []
    state["awaiting_user"] = False
    _note(state, "validator", state["qualitative"])
    _record_decision(
        state,
        decision="brief" if approved else "off_target",
        why=(
            f"Stop searching — {len(approved)} held."
            if approved
            else "No dual-signed lines after available loops."
        ),
    )
    return state


def _record_decision(
    state: ResearchState,
    *,
    decision: str,
    why: str,
    next_query: str = "",
    relation: str = "",
    ecco_n: Any = None,
) -> None:
    """Append one fork-point the reader can step through after the Ask."""
    approved = [h for h in (state.get("approved_hits") or []) if h.get("approved")]
    sims = [float(h.get("similarity") or 0) for h in approved]
    works = _work_breakdown(approved, limit=4)
    entry: dict[str, Any] = {
        "i": len(state.get("decision_trail") or []) + 1,
        "loop": int(state.get("loop_count") or 0),
        "decision": decision,
        "why": why,
        "sense_query": str(state.get("sense_query") or "").strip(),
        "next_query": (next_query or "").strip(),
        "held_n": len(approved),
        "aside_n": len(state.get("_unfollowed") or []),
        "mean_sim": round(sum(sims) / len(sims), 3) if sims else 0.0,
        "best_sim": round(max(sims), 3) if sims else 0.0,
        "works": [w.get("title") for w in works],
        "phase": str(state.get("phase") or ""),
    }
    rel = (relation or "").strip()
    if rel:
        entry["relation"] = rel
    if ecco_n is not None:
        try:
            entry["ecco_n"] = int(ecco_n)
        except (TypeError, ValueError):
            pass
    trail = list(state.get("decision_trail") or [])
    trail.append(entry)
    state["decision_trail"] = trail[-24:]


def _widen(state: ResearchState) -> ResearchState:
    """Clear work filters; Sense the next unused query from the last retrieve."""
    state["sources"] = []
    state["works"] = []
    nxt = (state.get("_next_query") or "").strip()
    if nxt:
        state["sense_query"] = nxt
    _note(
        state,
        "validator",
        f"Widen loop {state.get('loop_count')}: Sense {state.get('sense_query')!r}.",
    )
    state["phase"] = "search"
    state["awaiting_user"] = False
    return state


def _narrow(state: ResearchState) -> ResearchState:
    """Ask the reader for a tighter motif. Does not pick a Club work from a table."""
    state["phase"] = "need_focus"
    state["verdict"] = "need_focus"
    state["awaiting_user"] = True
    _append(
        state,
        "framer",
        _quality_note(
            list(state.get("approved_hits") or state.get("hits") or []),
            ask=str(state.get("research_interest") or state.get("sense_query") or ""),
            relation=(state.get("relation") or "similar").lower(),
        ),
    )
    return state


def _bear_down(state: ResearchState) -> ResearchState:
    """One more Sense pass on a good hit line, looking for a higher cosine."""
    nxt = (state.get("_next_query") or "").strip()
    if nxt:
        state["sense_query"] = nxt
    _note(state, "validator", f"Bear down: Sense {state.get('sense_query')!r}.")
    state["phase"] = "search"
    state["awaiting_user"] = False
    return state


def _work_label(hit: dict[str, Any], seed: dict[str, Any] | None = None) -> str:
    return literary_works.stamp_work_title(hit, seed)


def _embed_texts(texts: list[str]):
    import ml
    import torch

    cleaned = [t.strip() or " " for t in texts]
    vecs = ml.embed(cleaned).detach().cpu()
    if vecs.ndim == 1:
        vecs = vecs.unsqueeze(0)
    return vecs


def _kind_vecs():
    global _KIND_VECS
    if _KIND_VECS is None:
        _KIND_VECS = _embed_texts([p for _, p in _KIND_PROTOTYPES])
    return _KIND_VECS


def _shape_vecs():
    global _SHAPE_VECS
    if _SHAPE_VECS is None:
        _SHAPE_VECS = _embed_texts(list(_STORY_SHAPES))
    return _SHAPE_VECS


def _cosine(a, b) -> float:
    import torch.nn.functional as F
    if a.ndim == 1:
        a = a.unsqueeze(0)
    if b.ndim == 1:
        b = b.unsqueeze(0)
    return float(F.cosine_similarity(a, b).item())


def _cos_rows(query_vecs, proto_vecs):
    """Rows of query_vecs vs rows of proto_vecs → [N, K] cosine."""
    import torch.nn.functional as F
    q = F.normalize(query_vecs, dim=1)
    p = F.normalize(proto_vecs, dim=1)
    return q @ p.T


def _language_ok(text: str) -> bool:
    return _heuristic_legible({"text": text})


def _span_mean_to_seed(rows: list[dict[str, Any]], seed_vec, vec_of: dict) -> float:
    sims = []
    for row in rows:
        nv = vec_of.get(id(row))
        if nv is None:
            continue
        sims.append(_cosine(nv, seed_vec))
    return sum(sims) / len(sims) if sims else 0.0


def _circle_out(
    seed_text: str,
    before_pool: list[dict[str, Any]],
    after_pool: list[dict[str, Any]],
    *,
    min_each: int = 2,
    max_each: int = 8,
    ask: str = "",
    unit: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Language-signed rhyme units; Agent 4 keeps adding spans until relevance drops, then cuts."""
    import scriblerus_search as ss

    before_ok = [r for r in before_pool if _language_ok(r.get("text") or "")][:max_each]
    after_ok = [r for r in after_pool if _language_ok(r.get("text") or "")][:max_each]
    if not before_ok and not after_ok:
        return [], []

    if unit is None:
        neighborhood = (
            [str(r.get("text") or "") for r in reversed(before_ok)]
            + [seed_text or ""]
            + [str(r.get("text") or "") for r in after_ok]
        )
        period, _scheme = ss.infer_rhyme_unit(neighborhood)
        unit = period
    unit = max(2, min(int(unit), max_each))

    candidates = before_ok + after_ok
    try:
        blob = [seed_text or " "] + [str(r.get("text") or " ") for r in candidates]
        if ask.strip():
            blob.append(ask.strip())
        vecs = _embed_texts(blob)
        seed_vec = vecs[0]
        vec_of = {id(row): vecs[1 + i] for i, row in enumerate(candidates)}
        ask_vec = vecs[-1] if ask.strip() else None
    except Exception:
        n = max(min_each, unit)
        return before_ok[:n], after_ok[:n]

    def span_rel(rows: list[dict[str, Any]]) -> float:
        to_seed = _span_mean_to_seed(rows, seed_vec, vec_of)
        if ask_vec is None or not rows:
            return to_seed
        to_ask = _span_mean_to_seed(rows, ask_vec, vec_of)
        return 0.75 * to_seed + 0.25 * to_ask

    taken_b: list[dict[str, Any]] = []
    taken_a: list[dict[str, Any]] = []
    last_rel: float | None = None
    bi = ai = 0

    while bi < len(before_ok) or ai < len(after_ok):
        cb = before_ok[bi : bi + unit]
        ca = after_ok[ai : ai + unit]
        if not cb and not ca:
            break
        proposed = cb + ca
        rel = span_rel(proposed)
        # First language-signed unit-pair is the baseline span.
        # Further spans must not drop relevance, or Agent 4 cuts.
        if last_rel is not None and rel < last_rel:
            break
        taken_b.extend(cb)
        taken_a.extend(ca)
        bi += len(cb)
        ai += len(ca)
        last_rel = rel
        if len(taken_b) >= max_each and len(taken_a) >= max_each:
            break
    if not taken_b and not taken_a:
        n = max(min_each, unit)
        return before_ok[:n], after_ok[:n]
    return taken_b, taken_a


def _resolve_epithets(text: str, source: str, category: str) -> list[tuple[str, str]]:
    blob = f"{source} {category}"
    iliad = "iliad" in blob.lower()
    messiah = "messiah" in blob.lower()
    found: list[tuple[str, str]] = []
    if re.search(r"(?i)\bking of kings\b", text):
        if iliad:
            found.append(("Jove", "god"))
        elif messiah:
            found.append(("God", "god"))
        else:
            found.append(("the king of kings", "god"))
    if re.search(r"(?i)\bcloud[- ]compeller\b", text):
        found.append(("Jove", "god"))
    if re.search(r"(?i)\bfar[- ]darter\b", text):
        found.append(("Apollo", "god"))
    if re.search(r"(?i)\bgrey[- ]eyed\b", text):
        found.append(("Minerva", "god"))
    return found


def _extract_mentions(text: str, source: str = "", category: str = "") -> list[tuple[str, str]]:
    """People, gods, places, events, things — gazetteer first, then MiniLM kinds."""
    found: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add(name: str, kind: str) -> None:
        key = name.lower().strip()
        if not key or key in seen or key in _CAP_STOP:
            return
        seen.add(key)
        found.append((name.strip(), kind))

    for name, kind in _resolve_epithets(text, source, category):
        add(name, kind)

    for tok in re.findall(r"\b[A-Z][A-Za-z']+(?:[ -][A-Z][A-Za-z']+){0,3}\b", text):
        parts = re.split(r"[ -]", tok)
        while parts and parts[0].lower() in _CAP_STOP:
            parts.pop(0)
        if not parts:
            continue
        tok = " ".join(parts)
        tok = re.sub(r"'s$", "", tok)
        if tok.lower() in _CAP_STOP:
            continue
        gaz = _NAME_GAZETTEER.get(re.sub(r"[^a-z]", "", tok.lower()))
        if gaz is None:
            gaz = _NAME_GAZETTEER.get(tok.lower())
        if gaz:
            add(gaz[0], gaz[1])
        elif len(tok) >= 4 and tok.lower() not in _STOP_EMPHASIS:
            add(tok, "")

    unclassified = [(n, k) for n, k in found if not k]
    classified = [(n, k) for n, k in found if k]
    if unclassified:
        try:
            vecs = _embed_texts([n for n, _ in unclassified])
            sims = _cos_rows(vecs, _kind_vecs())
            for i, (name, _) in enumerate(unclassified):
                j = int(sims[i].argmax().item())
                score = float(sims[i, j].item())
                kind = _KIND_PROTOTYPES[j][0] if score >= 0.28 else "thing"
                classified.append((name, kind))
        except Exception:
            classified.extend((n, "thing") for n, _ in unclassified)
    return classified


def _story_shape(
    passage: str,
    mentions: list[tuple[str, str]] | None = None,
    passage_vec=None,
) -> str:
    say, _ = _story_shape_scored(passage, mentions, passage_vec)
    return say


def _story_shape_scored(
    passage: str,
    mentions: list[tuple[str, str]] | None = None,
    passage_vec=None,
) -> tuple[str, float]:
    """Nearest shape only if it clearly wins — otherwise silence, not a false lament."""
    try:
        pv = passage_vec if passage_vec is not None else _embed_texts([passage])
        if pv.ndim == 1:
            pv = pv.unsqueeze(0)
        sims = _cos_rows(pv, _shape_vecs())[0]
        ranked = sorted(
            ((float(sims[i].item()), i) for i in range(len(_STORY_SHAPES))),
            reverse=True,
        )
        best, j = ranked[0][0], ranked[0][1]
        second = ranked[1][0] if len(ranked) > 1 else 0.0
        if best < _SHAPE_FLOOR or (best - second) < _SHAPE_MARGIN:
            return "", 0.0
        return _SHAPE_SAY[j], best
    except Exception:
        pass
    return "", 0.0


def _name_relation(passage: str, figures: list[tuple[str, str]]) -> tuple[str, float]:
    names = [n for n, _ in figures if n][:3]
    if len(names) < 2:
        return "", 0.0
    a, b = names[0], names[1]
    probes = [
        f"{a} laments {b}",
        f"{a} addresses {b}",
        f"{a} fights {b}",
        f"{a} invokes {b}",
        f"{b} is named at death or ruin",
    ]
    try:
        vecs = _embed_texts([passage] + probes)
        sims = _cos_rows(vecs[0:1], vecs[1:])[0]
        j = int(sims.argmax().item())
        score = float(sims[j].item())
        if score >= 0.40:
            s = probes[j]
            return s[0].upper() + s[1:] + ".", score
    except Exception:
        pass
    return "", 0.0


def _figure_headnote(figures: list[tuple[str, str]], speaker: str) -> str:
    """Compact scholarly headnote — names and places, no padded prose."""
    people = [n for n, k in figures if k in {"person", "god"}]
    places = [n for n, k in figures if k == "place"]
    bits: list[str] = []
    if speaker:
        bits.append(speaker)
        people = [n for n in people if n.lower() != speaker.lower()]
    if people:
        bits.append(_join_names(people))
    if places:
        bits.append(_join_names(places))
    return " · ".join(b for b in bits if b)


def _figure_sentence(figures: list[tuple[str, str]], speaker: str) -> str:
    """Legacy sentence form; prefer `_figure_headnote` for reader-facing notes."""
    head = _figure_headnote(figures, speaker)
    if not head:
        return ""
    return head + "."


def _scene_sentence(passage: str, figures: list[tuple[str, str]]) -> str:
    """One MiniLM-picked hint — not a verse dump and not a motif table."""
    shape, shape_s = _story_shape_scored(passage, figures)
    rel, rel_s = _name_relation(passage, figures)
    picks: list[tuple[float, str]] = []
    if rel:
        picks.append((rel_s, rel))
    if shape:
        picks.append((shape_s, shape))
    if not picks:
        return ""
    return max(picks, key=lambda x: x[0])[1]


def _join_names(names: list[str]) -> str:
    names = [n for n in names if n][:4]
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return ", ".join(names[:-1]) + f", and {names[-1]}"


def _is_gazetteer_name(name: str) -> bool:
    key = re.sub(r"[^a-z]", "", (name or "").lower())
    return bool(key) and (key in _NAME_GAZETTEER or (name or "").lower() in _NAME_GAZETTEER)


def _known_figures(mentions: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Gazetteer / epithet names only — not verse-initial caps treated as subjects."""
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for name, kind in mentions:
        if not name or not _is_gazetteer_name(name):
            continue
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append((name, kind or "name"))
    return out[:6]


def _speaker_nearby(seed: dict[str, Any], before: list[dict[str, Any]]) -> str:
    raw = str(seed.get("speaker") or "").strip()
    if raw and raw.lower() not in {"no speaker", "none", "narrator"}:
        return raw
    for row in before:
        sp = str(row.get("speaker") or "").strip()
        if sp and sp.lower() not in {"no speaker", "none", "narrator"}:
            return sp
    return ""


def _line_quote(text: str) -> str:
    from text_clean import clean_display_text

    t = re.sub(r"\s+", " ", clean_display_text(text or "")).strip()
    if not t:
        return ""
    t = t.strip("“”\"")
    return f"“{t}”"


def _evidence_lines(
    seed: dict[str, Any],
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
) -> str:
    """Neighboring verse from the cut window — checkable, not a MiniLM gloss."""
    seed_n = re.sub(r"\s+", " ", str(seed.get("text") or "")).strip().lower()
    shown: list[str] = []
    for row in (before[:1] + after[:1]):
        t = re.sub(r"\s+", " ", str(row.get("text") or "")).strip()
        if not t or t.lower() == seed_n:
            continue
        q = _line_quote(t)
        if q and q not in shown:
            shown.append(q)
    return "\n".join(shown)


def _note_has_verse_evidence(note: str) -> bool:
    """Refuse title-only / paratext stubs: a usable note carries neighboring verse quotes."""
    raw = (note or "").strip()
    if not raw:
        return False
    return bool(re.search(r"[“\"][^”\"]{12,}[”\"]", raw))


def _compose_situation(
    hit: dict[str, Any],
    seed: dict[str, Any],
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
    *,
    ask: str = "",
    with_figures: bool = True,
) -> str:
    """Work label, optional compact headnote, then neighboring evidence — no padded prose."""
    del ask
    where = _work_label(hit, seed)
    bits: list[str] = [where]
    if with_figures:
        ordered = [r["text"] for r in reversed(before)] + [seed.get("text") or ""] + [r["text"] for r in after]
        passage = " ".join(t for t in ordered if t)
        source = str(hit.get("source") or "")
        category = str(hit.get("category") or "")
        speaker = _speaker_nearby(seed, before)
        figures = _known_figures(_extract_mentions(passage, source, category))
        head = _figure_headnote(figures, speaker)
        if head:
            bits.append(head)
        else:
            scene = _scene_sentence(passage, figures)
            if scene:
                bits.append(scene)
    evidence = _evidence_lines(seed, before, after)
    if evidence:
        bits.append(evidence)
    return "\n".join(bits).strip()


def _language_signs_context(
    note: str,
    seed: dict[str, Any],
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
) -> bool:
    """Language reader: refuse unless the note has verse evidence and window lines are legible."""
    if not _note_has_verse_evidence(note):
        return False
    neighbors = [r for r in list(before) + list(after) if str(r.get("text") or "").strip()]
    if neighbors:
        return all(_language_ok(str(r.get("text") or "")) for r in neighbors)
    return bool(str(seed.get("text") or "").strip())


def _validator_signs_context(
    note: str,
    seed: dict[str, Any],
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
) -> bool:
    """Agent 4: note must carry verse evidence and still sit on the cut window."""
    if not _note_has_verse_evidence(note):
        return False
    seed_text = str(seed.get("text") or "").strip() or " "
    window = [seed_text] + [str(r.get("text") or "") for r in reversed(before)] + [
        str(r.get("text") or "") for r in after
    ]
    blob = " ".join(t for t in window if t) or seed_text
    try:
        vecs = _embed_texts([note, blob])
        return _cosine(vecs[0], vecs[1]) >= 0.18
    except Exception:
        return True


def _submit_context(
    hit: dict[str, Any],
    seed: dict[str, Any],
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
    *,
    ask: str = "",
) -> str:
    """Final context only after language + Agent 4 both sign (work + verse evidence)."""
    note = _compose_situation(hit, seed, before, after, ask=ask, with_figures=True)
    if note and _language_signs_context(note, seed, before, after) and _validator_signs_context(
        note, seed, before, after
    ):
        return note
    note = _compose_situation(hit, seed, before, after, ask=ask, with_figures=False)
    if note and _language_signs_context(note, seed, before, after) and _validator_signs_context(
        note, seed, before, after
    ):
        return note
    return ""


def _situate_hits(hits: list[dict[str, Any]], *, ask: str = "") -> None:
    """On-demand: language-signed couplets, Agent 4 cuts on a relevance drop, then dual-signed note."""
    if not hits:
        return
    from database import SessionLocal

    db = SessionLocal()
    try:
        for h in hits[:14]:
            packed = scriblerus_search.passage_neighbors_for_hit(db, h, before=12, after=12)
            seed = packed.get("seed") or {
                "text": (h.get("match_text") or h.get("text") or "").strip()
            }
            seed_text = str(seed.get("text") or "").strip()
            work_unit = None
            try:
                work_unit, _lab = scriblerus_search.rhyme_unit_for_work(
                    db,
                    str(h.get("table") or ""),
                    str(h.get("source") or ""),
                    h.get("category"),
                )
            except Exception:
                work_unit = None
            taken_b, taken_a = _circle_out(
                seed_text,
                list(packed.get("before") or []),
                list(packed.get("after") or []),
                min_each=2,
                max_each=max(8, work_unit or 8),
                ask=ask,
                unit=work_unit,
            )
            h["context"] = _submit_context(h, seed, taken_b, taken_a, ask=ask)
    finally:
        db.close()


def situate_hit(hit: dict[str, Any], *, ask: str = "") -> dict[str, str]:
    """On-demand situating (click). Dual-signed after the window is cut."""
    _situate_hits([hit], ask=ask)
    return {"context": str(hit.get("context") or "").strip()}


def _guide(state: ResearchState) -> ResearchState:
    """End of round: quality verdict on the list, then the cards."""
    hits = [h for h in (state.get("approved_hits") or state.get("hits") or []) if h.get("approved")]
    state["hits"] = hits
    state["approved_hits"] = hits
    state["phase"] = "guide"
    state["awaiting_user"] = True
    if not hits:
        asked = state.get("research_interest") or state.get("sense_query") or "that Ask"
        tried = ", ".join(state.get("tried_queries") or []) or asked
        forks = [str(f).strip() for f in (state.get("sense_forks") or []) if str(f).strip()]
        prior = str(state.get("qualitative") or state.get("reply") or "").strip()
        relation = (state.get("relation") or "similar").lower()
        # Prefer reassess's off_target note (esp. contrary claim bar) over the
        # generic “reply with a work” prompt.
        if prior:
            note = prior
        elif forks:
            note = (
                f"No close Sense for “{asked}” "
                f"(need exact or ≥{RESEARCH_MIN_SIM:.2f}). "
                f"Weak neighbors are in Not followed. "
                f"Try a period Sense: {', '.join(forks[:4])}."
            )
        elif relation in {"opposite", "contrary"}:
            note = (
                f"No strong contrary Sense for “{asked}” "
                f"(need Ask-cosine ≤ {RESEARCH_MAX_SIM_OPPOSITE:.2f}). "
                f"Near-zero neighbors are in Not followed — MiniLM rarely inverts "
                f"abstract motifs into true antitheses."
            )
        else:
            note = (
                f"No close lines for {tried!r} yet. "
                f"Reply with a work, speaker, or a line from the archive."
            )
        state["qualitative"] = note
        state["reply"] = note
        _append(state, "framer", note)
        return state
    note = _quality_note(
        hits,
        ask=str(state.get("research_interest") or state.get("sense_query") or ""),
        relation=(state.get("relation") or "similar").lower(),
    )
    state["qualitative"] = note
    # Ranked Matches already carry the story — keep the prose off the reply.
    _note(state, "framer", note)
    state["reply"] = ""
    return state


def _followup(state: ResearchState) -> ResearchState:
    """User replied after a briefing or a scatter pause."""
    msg = (state.get("user_message") or "").strip()
    focusing = state.get("phase") == "need_focus" or state.get("verdict") == "need_focus"
    _log_user(state)
    kind, interest = classify_intent(msg)
    if kind == "direct":
        state["phase"] = "intent"
        state["awaiting_user"] = False
        return state
    node = _node_from_ask(msg)
    label = interest or _interest_label(msg)
    if node:
        state["sense_query"] = node
    elif label:
        state["sense_query"] = label
    if label:
        state["research_interest"] = label
        state["focus"] = label
    if focusing:
        # Still a new Sense pass — never keep prior held cards / scores.
        # (Keeping them contaminated the desk with stale 1.00 ranks from the last Ask.)
        state["loop_count"] = 0
        state["_bore_down"] = False
        state["approved_hits"] = []
        state["tried_queries"] = []
        state["_nearby_queries"] = []
        state["_widen_meta"] = {}
        state.pop("_widen_pick_relation", None)
        state.pop("_widen_pick_ecco_n", None)
        state.pop("_sterile_probes_tried", None)
        state["_pass_hits"] = []
        state["_sense_pool"] = []
        state["_unfollowed"] = []
        state["decision_trail"] = []
        state["_bear_down_queue"] = []
        state["_bear_down_paths"] = 0
    else:
        state["loop_count"] = 0
        state["approved_hits"] = []
        state["tried_queries"] = []
        state["_bore_down"] = False
        state["_nearby_queries"] = []
        state["_widen_meta"] = {}
        state.pop("_widen_pick_relation", None)
        state.pop("_widen_pick_ecco_n", None)
        state.pop("_sterile_probes_tried", None)
        state["_pass_hits"] = []
        state["_sense_pool"] = []
        state["_unfollowed"] = []
        state["decision_trail"] = []
        state["_bear_down_queue"] = []
        state["_bear_down_paths"] = 0
    state["phase"] = "search"
    state["awaiting_user"] = False
    return state


def _run_until_wait(state: ResearchState) -> ResearchState:
    """Drive one user turn through the compiled LangGraph (including widen cycles)."""
    out = _compiled_graph().invoke(dict(state), {"recursion_limit": 48})
    return out if out else state  # type: ignore[return-value]


# Spinner copy is the live graph node, not a metaphor. Search has three entries
# because that node is reused: first retrieve, after widen, after bear_down.
# Intent / plain Sense scan have no chant — Ask is already on screen.
_PREVIEW: dict[str, str] = {
    "intent": "",
    "search": "",
    "search_plays": "",
    "search_short": "",
    "search_prose": "",
    "search_wide": "Wider",
    "search_hit": "Tightening",
    "language": "Language pass",
    "topic": "Signing lines",
    "echo": "Echo pass",
    "reassess": "Reassess",
    "widen": "Widen search",
    "bear_down": "Bear down",
    "need_focus": "Need a focus",
    "narrow": "Need a focus",
    "brief": "Setting the list",
    "guide": "Setting the list",
    "followup": "Follow-up",
}


def _scope_label(state: ResearchState) -> str:
    """Human label for the active works/sources filter."""
    names: list[str] = []
    for wid in state.get("works") or []:
        work = literary_works.LITERARY_WORKS.get(str(wid)) or {}
        title = str(work.get("title") or "").strip()
        if title:
            names.append(title)
        else:
            names.append(str(wid).replace("_", " "))
    for sid in state.get("sources") or []:
        title = literary_works.SOURCE_TITLES.get(str(sid)) or str(sid).replace("_", " ").title()
        if title and title not in names:
            names.append(title)
    if not names:
        return ""
    if len(names) <= 3:
        return _join_names(names)
    return f"{_join_names(names[:3])} (+{len(names) - 3})"


def _latest_specialist_note(state: ResearchState) -> str:
    for msg in reversed(list(state.get("messages") or [])):
        if msg.get("role") != "assistant":
            continue
        agent = str(msg.get("agent") or "")
        if agent in {"archivist", "language", "topic", "echo", "validator"}:
            text = str(msg.get("text") or "").strip()
            if text:
                return text
    return str(state.get("qualitative") or "").strip()


def _motive_for(node: str, state: ResearchState) -> str:
    """Why this step is running — prioritization / expectation for the UI."""
    name = (node or "").lstrip("_") or str(state.get("phase") or "")
    q = str(state.get("sense_query") or "").strip()
    interest = str(state.get("research_interest") or "").strip()
    scope = _scope_label(state)
    approved_n = len(state.get("approved_hits") or [])
    loops = int(state.get("loop_count") or 0)
    if name == "intent":
        return "Classify whether this is a research Ask or a direct question."
    if name == "search":
        if state.get("_bore_down"):
            return f"Re-Sense a strong hit line to tighten the match{f' within {scope}' if scope else ''}."
        if loops > 0:
            return (
                f"Widen with unused neighbor {q!r} "
                f"(loop {loops}; keep reader scope{f' — {scope}' if scope else ''})."
            )
        return (
            # f"Retrieve lines for {q or interest or 'the Ask'!r}"
            f"{f' limited to {scope}' if scope else ''}."
        )
    if name == "language":
        return "Drop illegible / non-verse noise before topical sign-off."
    if name == "topic":
        return "Sign lines that still look on-motif after the language pass."
    if name == "echo":
        return "Tag distinctive lines as Sound seeds."
    if name == "reassess":
        return f"Judge whether {approved_n} approved line(s) are enough, or widen / bear down."
    if name == "widen":
        nxt = str(state.get("_next_query") or q or "").strip()
        return f"Try unused neighbor query {nxt!r} without leaving the selected works."
    if name == "bear_down":
        return f"One more Sense pass on a promising line{f' in {scope}' if scope else ''}."
    if name in {"need_focus", "narrow"}:
        return "Ask the reader for a tighter motif; results are scattershot."
    if name in {"brief", "guide"}:
        return "Package the approved list for the reader."
    if name == "followup":
        return "Incorporate the reader's reply into the next Sense pass."
    return ""


def _preview_for(node: str, state: ResearchState) -> str:
    name = (node or "").lstrip("_")
    if name == "search":
        if state.get("_bore_down"):
            base = _PREVIEW["search_hit"]
        elif int(state.get("loop_count") or 0) > 0:
            base = _PREVIEW["search_wide"]
        else:
            base = _PREVIEW["search"]
    else:
        base = _PREVIEW.get(name) or _PREVIEW.get(str(state.get("phase") or ""), "Working")
    q = str(state.get("sense_query") or "").strip()
    if name == "search" and q:
        short = q if len(q) <= 42 else q[:39] + "…"
        # Prefer the motif itself over "Sense retrieve: …" theatre.
        return f"{base}: {short!r}" if base else short
    return base


def _preview_bank(node: str, state: ResearchState) -> tuple[str, ...]:
    return (_preview_for(node, state),)


def _stamp_preview(state: ResearchState, node: str) -> ResearchState:
    if node in {"_dispatch", "dispatch"}:
        return state
    state["preview"] = _preview_for(node, state)
    return state


def _aside_pool(st: dict[str, Any]) -> list[dict[str, Any]]:
    """True drops only (reassess stamped). Never the mid-search scoring pool."""
    return list(st.get("_unfollowed") or [])


def _under_consideration(st: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Sense neighbors scored this pass that are not on the shortlist yet.
    These are *not* Not-Followed — they are still in flight until reassess.
    """
    phase = str(st.get("phase") or "")
    inflight = phase in {
        "search",
        "language",
        "topic",
        "echo",
        "widen",
        "bear_down",
    } or phase.startswith("search_")
    if not inflight:
        return []
    shortlist = list(st.get("_pass_hits") or st.get("hits") or [])
    held = [h for h in (st.get("approved_hits") or []) if h.get("approved")]
    skip_keys = {_hit_key(h) for h in shortlist + held}
    skip_fps = {
        _text_fingerprint(h)
        for h in shortlist + held
        if _text_fingerprint(h)
    }
    out: list[dict[str, Any]] = []
    for h in st.get("_sense_pool") or []:
        if _hit_key(h) in skip_keys:
            continue
        fp = _text_fingerprint(h)
        if fp and fp in skip_fps:
            continue
        tagged = dict(h)
        tagged.setdefault("aside_reason", "scoring")
        tagged["followed"] = False
        out.append(tagged)
    return out


def _retrieval_snapshot(st: dict[str, Any]) -> dict[str, Any]:
    """Live cutoffs + held fitness — not gold Precision (no Ask labels)."""
    relation = (st.get("relation") or "similar").lower()
    floor = _sense_floor(st) if relation == "similar" else None
    on_target = ON_TARGET_GOODNESS.get(relation, ON_TARGET_GOODNESS["similar"])
    held = [h for h in (st.get("approved_hits") or []) if h.get("approved")]
    if not held:
        held = list(st.get("_pass_hits") or st.get("hits") or [])
    sims_all = [float(h.get("similarity") or 0) for h in held]
    if relation in {"opposite", "contrary"}:
        # Ask-cosine: lower / more negative = more contrary. Do not drop s ≤ 0.
        sims = list(sims_all)
        mean = sum(sims) / len(sims) if sims else 0.0
        best = min(sims_all) if sims_all else 0.0  # most contrary
        claim_ok = sum(
            1 for h in held if _hit_contrary_claim_worthy(h)
        )
        return {
            "floor": None,
            "on_target": on_target,
            "claim_sim": RESEARCH_MAX_SIM_OPPOSITE,
            "mean_sim": round(mean, 3),
            "best_sim": round(best, 3),
            "held_n": len(held),
            "above_floor_n": claim_ok,
            "above_floor_share": (
                round(claim_ok / len(held), 3) if held else None
            ),
            "score_axis": "ask_cosine",
            "score_note": "contrary: lower Ask cosine is better",
        }
    if relation == "orthogonal":
        sims = list(sims_all)
        mean = sum(sims) / len(sims) if sims else 0.0
        # Closest to zero Ask cosine.
        best = min(sims_all, key=lambda s: abs(s)) if sims_all else 0.0
        return {
            "floor": None,
            "on_target": on_target,
            "claim_sim": None,
            "mean_sim": round(mean, 3),
            "best_sim": round(best, 3),
            "held_n": len(held),
            "above_floor_n": len(held),
            "above_floor_share": 1.0 if held else None,
            "score_axis": "ask_cosine",
            "score_note": "neither: Ask cosine near 0",
        }
    # Similar: mean Matches that clear the floor — asides must not drag the headline.
    sims = [
        s
        for s in sims_all
        if s > 0 and (floor is None or s >= floor)
    ]
    if not sims:
        sims = [s for s in sims_all if s > 0]
    mean = sum(sims) / len(sims) if sims else 0.0
    best = max(sims_all) if sims_all else 0.0
    above_floor = (
        sum(1 for s in sims_all if floor is None or s >= floor) if sims_all else 0
    )
    return {
        "floor": round(floor, 3) if floor is not None else None,
        "on_target": on_target,
        "claim_sim": RESEARCH_MIN_SIM,
        "mean_sim": round(mean, 3),
        "best_sim": round(best, 3),
        "held_n": len(held),
        "above_floor_n": above_floor,
        "above_floor_share": round(above_floor / len(sims_all), 3) if sims_all else None,
        "score_axis": "ask_cosine",
        "score_note": "similar: higher Ask cosine is better",
    }


def _status_event(st: dict[str, Any], *, fallback_phase: str = "") -> dict[str, Any]:
    """Rich progress payload for SSE (preview + semantic observability)."""
    phase = str(st.get("phase") or fallback_phase or "")
    preview = str(st.get("preview") or _preview_for(phase, st) or "").strip()
    approved = [h for h in (st.get("approved_hits") or []) if h.get("approved")]
    pass_hits = list(st.get("_pass_hits") or st.get("hits") or [])
    asides = _aside_pool(st)
    scoring = _under_consideration(st)
    relation = (st.get("relation") or "similar").lower()
    # Prefer strongest Ask near-misses in the ticker (not newest widen junk).
    if relation in {"opposite", "contrary"}:
        glance_src = sorted(asides, key=lambda h: float(h.get("similarity") or 0))[
            :40
        ]
        scoring_src = sorted(scoring, key=lambda h: float(h.get("similarity") or 0))[
            :24
        ]
    else:
        glance_src = sorted(
            asides, key=lambda h: float(h.get("similarity") or 0), reverse=True
        )[:40]
        scoring_src = sorted(
            scoring, key=lambda h: float(h.get("similarity") or 0), reverse=True
        )[:24]
    held_src = approved or pass_hits
    return {
        "type": "status",
        "preview": preview,
        "phase": phase,
        "loop": int(st.get("loop_count") or 0),
        "sense_query": str(st.get("sense_query") or ""),
        "research_interest": str(st.get("research_interest") or ""),
        "motive": _motive_for(phase, st),  # type: ignore[arg-type]
        "scope": _scope_label(st),  # type: ignore[arg-type]
        "sources": list(st.get("sources") or []),
        "works": list(st.get("works") or []),
        "approved_n": len(approved),
        "pass_n": len(pass_hits),
        "unfollowed_n": len(asides),
        "scoring_n": len(scoring),
        "note": _latest_specialist_note(st),  # type: ignore[arg-type]
        "tried_queries": list(st.get("tried_queries") or [])[-8:],
        "looking_at": _work_breakdown(scoring),
        "aside_works": _work_breakdown(asides),
        "glances": _glance_lines(glance_src, limit=32, followed=False, stage="aside"),
        "scoring": _glance_lines(scoring_src, limit=20, followed=False, stage="scoring"),
        "held_preview": _glance_lines(held_src, limit=8, followed=True, stage="held"),
        "retrieval": _retrieval_snapshot(st),
        "decision_trail": list(st.get("decision_trail") or []),
    }


def _work_breakdown(hits: list[dict[str, Any]], *, limit: int = 8) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for h in hits:
        # Lump by source collection so nested features (Modest Proposal, Tub
        # sections, Essay epistles) are not counted beside their parent.
        title = literary_works.lump_title_for_hit(h)
        counts[title] = counts.get(title, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
    return [{"title": t, "n": n} for t, n in ranked]


def _glance_lines(
    hits: list[dict[str, Any]],
    *,
    limit: int = 6,
    followed: bool | None = None,
    stage: str | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for h in hits:
        line = _first_line(h)
        if not line:
            continue
        key = line.lower()
        if key in seen:
            continue
        seen.add(key)
        reason = str(h.get("aside_reason") or "").strip() or None
        if not reason and stage == "aside":
            if h.get("legible") is False:
                reason = "illegible"
            elif h.get("valid") is False:
                reason = "unsigned"
            else:
                reason = "not_held"
        row: dict[str, Any] = {
            "text": line,
            "work": str(h.get("work_title") or "").strip() or _work_label(h) or "",
            "similarity": round(float(h.get("similarity") or 0), 3),
            "table": h.get("table"),
            "id": h.get("id"),
        }
        if followed is not None:
            row["followed"] = followed
        elif "followed" in h:
            row["followed"] = bool(h.get("followed"))
        if stage:
            row["stage"] = stage
        if reason:
            row["reason"] = reason
        out.append(row)
        if len(out) >= limit:
            break
    return out


def new_state(payload: dict[str, Any]) -> ResearchState:
    return ResearchState(
        phase="intent",
        awaiting_user=False,
        reply="",
        agent="framer",
        messages=[],
        user_message=str(payload.get("question") or ""),
        intent_kind="",
        research_interest="",
        focus="",
        sense_query=str(payload.get("sense_query") or "").strip(),
        sound_query=str(payload.get("sound_query") or "").strip(),
        survey_queries=[],
        out_of_corpus=[],
        sources=list(payload.get("sources") or []),
        works=list(payload.get("works") or []),
        relation=str(payload.get("relation") or "similar"),
        min_syllables=payload.get("min_syllables"),
        max_syllables=payload.get("max_syllables"),
        survey=[],
        sense_hits=[],
        sound_hits=[],
        hits=[],
        approved_hits=[],
        _pass_hits=[],
        _sense_pool=[],
        _unfollowed=[],
        stats={},
        qualitative="",
        verdict="",
        sense_forks=[],
        topic_note="",
        language_note="",
        echo_note="",
        quote_setup="",
        topic="",
        loop_count=0,
        tried_queries=[],
        emphasize=[],
        target_n=int(payload.get("limit") or TARGET_HITS),
        decision_trail=[],
        _user_logged=False,
        _nearby_queries=[],
        _widen_meta={},
        _vector_backend="",
        _next_query="",
        _bore_down=False,
        _bear_down_queue=[],
        _bear_down_paths=0,
        preview="",
        _preview_i=0,
    )


def _prepare_turn(thread_id: Optional[str], payload: dict[str, Any]) -> tuple[str, ResearchState]:
    tid = thread_id or str(uuid.uuid4())
    incoming = str(payload.get("question") or "").strip()
    if tid not in _threads:
        state = new_state(payload)
        _threads[tid] = state
    else:
        state = _threads[tid]
        state["user_message"] = incoming
        if payload.get("sense_query") is not None:
            incoming_sense = str(payload.get("sense_query") or "").strip()
            derived = _node_from_ask(incoming_sense or incoming)
            if derived:
                state["sense_query"] = derived
            elif incoming_sense:
                state["sense_query"] = _interest_label(incoming_sense)
        if payload.get("sound_query") is not None:
            state["sound_query"] = str(payload.get("sound_query") or "").strip()
        if payload.get("sources") is not None:
            state["sources"] = list(payload.get("sources") or [])
        if payload.get("works") is not None:
            state["works"] = list(payload.get("works") or [])
        if state.get("phase") == "done":
            prev_sense, prev_sound = state.get("sense_query"), state.get("sound_query")
            state = new_state(payload)
            if prev_sense and not state.get("sense_query"):
                state["sense_query"] = prev_sense
            if prev_sound and not state.get("sound_query"):
                state["sound_query"] = prev_sound
            _threads[tid] = state
    state["_user_logged"] = False
    state["awaiting_user"] = False
    return tid, state


def _snapshot(tid: str, state: ResearchState) -> dict[str, Any]:
    relation = (state.get("relation") or "similar").lower()
    hits = _with_sound_revision(
        [h for h in (state.get("approved_hits") or state.get("hits") or []) if h.get("approved")],
        state,
        score=True,
    )
    asides = _aside_pool(state)
    # Strongest Ask near-misses first so widen floods do not hide them.
    if relation in {"opposite", "contrary"}:
        asides_view = sorted(asides, key=lambda h: float(h.get("similarity") or 0))
    else:
        asides_view = sorted(
            asides, key=lambda h: float(h.get("similarity") or 0), reverse=True
        )
    return {
        "thread_id": tid,
        "phase": state.get("phase") or "",
        "awaiting_user": bool(state.get("awaiting_user")),
        "intent_kind": state.get("intent_kind") or "",
        "research_interest": state.get("research_interest") or "",
        "answer": state.get("reply") or "",
        "focus": state.get("focus") or "",
        "verdict": state.get("verdict") or "",
        "stats": state.get("stats") or {},
        "preview": state.get("preview") or "",
        "survey": state.get("survey") or [],
        "sense_forks": list(state.get("sense_forks") or []),
        "qualitative": state.get("qualitative") or "",
        "analysis": {
            "themes": [],
            "motifs": [],
            "devices": [],
            "question_focus": "",
        },
        "citations": hits,
        # Paths Sense opened but did not hold — why the reader should scan the desk.
        "unfollowed": _glance_lines(
            asides_view, limit=48, followed=False, stage="aside"
        ),
        "sense_query": state.get("sense_query") or "",
        "sound_query": state.get("sound_query") or "",
        "relation": relation,
        "messages": state.get("messages") or [],
        "tried_queries": list(state.get("tried_queries") or []),
        "loop_count": int(state.get("loop_count") or 0),
        "decision_trail": list(state.get("decision_trail") or []),
        "retrieval": _retrieval_snapshot(state),
        # Held Matches by work (not asides — those confused the desk as “Matches so far”).
        "looking_at": _work_breakdown(hits),
        "aside_works": _work_breakdown(asides),
    }


def step_research(thread_id: Optional[str], payload: dict[str, Any]) -> dict[str, Any]:
    """Advance one user turn. Returns UI-facing snapshot."""
    tid, state = _prepare_turn(thread_id, payload)
    state = _run_until_wait(state)
    _threads[tid] = state
    return _snapshot(tid, state)


def iter_research(thread_id: Optional[str], payload: dict[str, Any]):
    """Yield status/preview/partial events, then a final snapshot (`type=done`)."""
    tid, state = _prepare_turn(thread_id, payload)
    last: dict[str, Any] = dict(state)
    seen_key = ""
    seen_approved = 0
    tick = 0

    def emit_status(st: dict[str, Any], fallback_phase: str = "", *, force: bool = False):
        nonlocal seen_key, tick
        ev = _status_event(st, fallback_phase=fallback_phase)
        preview = str(ev.get("preview") or "").strip()
        looking = ev.get("looking_at") or []
        glance0 = (ev.get("glances") or [{}])[0].get("text") if ev.get("glances") else ""
        tick += 1
        # Include tick when force (custom mid-search heartbeats) so each batch lands.
        key = "|".join(
            [
                preview,
                str(ev.get("phase") or ""),
                str(ev.get("approved_n") or 0),
                str(ev.get("pass_n") or 0),
                str(ev.get("unfollowed_n") or 0),
                str(ev.get("scoring_n") or 0),
                str((ev.get("retrieval") or {}).get("mean_sim") or ""),
                str(ev.get("sense_query") or ""),
                str(ev.get("note") or ""),
                ",".join(f"{w.get('title')}:{w.get('n')}" for w in looking[:5]),
                str(glance0 or ""),
                str(st.get("_progress_step") or ""),
                str(tick) if force else "",
            ]
        )
        if not preview or (not force and key == seen_key):
            return None
        seen_key = key
        return {**ev, "type": "preview", "step": st.get("_progress_step") or tick}

    opener = emit_status(
        {**last, "preview": _preview_for("intent", last), "phase": last.get("phase") or "intent"},
        "intent",
        force=True,
    )
    if opener:
        yield opener

    stream = _compiled_graph().stream(
        dict(state),
        {"recursion_limit": 48},
        stream_mode=["values", "custom"],
    )
    for item in stream:
        if isinstance(item, tuple) and len(item) == 2:
            mode, chunk = item
        else:
            mode, chunk = "values", item
        if mode == "custom":
            if isinstance(chunk, dict) and chunk.get("preview"):
                # Mid-node heartbeats from get_stream_writer (search batches).
                yield {**chunk, "type": chunk.get("type") or "preview"}
            continue
        last = chunk if chunk else last
        _threads[tid] = last  # type: ignore[assignment]
        ev = emit_status(last)  # type: ignore[arg-type]
        if ev:
            yield ev
        approved = _with_sound_revision(
            [h for h in (last.get("approved_hits") or []) if h.get("approved")],
            last,  # type: ignore[arg-type]
            score=False,
        )
        if len(approved) > seen_approved:
            seen_approved = len(approved)
            status = _status_event(last)  # type: ignore[arg-type]
            yield {
                **status,
                "type": "partial",
                "citations": approved,
                "approved_n": seen_approved,
            }
        if last.get("awaiting_user"):
            break
    _threads[tid] = last  # type: ignore[assignment]
    snap = _snapshot(tid, last)  # type: ignore[arg-type]
    snap["type"] = "done"
    yield snap


_COMPILED_GRAPH = None


def _lg_node(fn):
    """LangGraph dict schema drops a node that returns the same object or None."""
    def wrapped(state):
        payload = dict(state or {})
        name = getattr(fn, "__name__", "node")
        payload = _stamp_preview(payload, name)
        out = fn(payload)
        if out is None:
            return payload
        return dict(out)
    wrapped.__name__ = getattr(fn, "__name__", "node")
    return wrapped


def _dispatch(state: ResearchState) -> ResearchState:
    """No-op. Conditional edges resume at the paused phase."""
    return dict(state)  # type: ignore[return-value]


def _compiled_graph():
    global _COMPILED_GRAPH
    if _COMPILED_GRAPH is None:
        _COMPILED_GRAPH = build_langgraph()
    return _COMPILED_GRAPH


def build_langgraph():
    """Compile intent → search → … → reassess ⇄ widen → brief. Live Ask uses this."""
    from langgraph.graph import END, StateGraph

    g = StateGraph(ResearchState)
    g.add_node("dispatch", _lg_node(_dispatch))
    g.add_node("intent", _lg_node(_intent))
    g.add_node("search", _lg_node(_search))
    g.add_node("language", _lg_node(_language))
    g.add_node("topic", _lg_node(_topic))
    g.add_node("echo", _lg_node(_echo))
    g.add_node("reassess", _lg_node(_reassess))
    g.add_node("widen", _lg_node(_widen))
    g.add_node("narrow", _lg_node(_narrow))
    g.add_node("bear_down", _lg_node(_bear_down))
    g.add_node("brief", _lg_node(_guide))
    g.add_node("followup", _lg_node(_followup))

    def after_dispatch(s):
        s = s or {}
        phase = s.get("phase") or "intent"
        if phase in {"guide", "need_focus", "narrow"}:
            return "followup"
        if phase in {
            "intent", "search", "language", "topic", "echo",
            "reassess", "widen", "narrow", "bear_down", "brief",
        }:
            return phase
        return "intent"

    def after_intent(s):
        s = s or {}
        if s.get("phase") == "search":
            return "search"
        if s.get("phase") == "brief":
            return "brief"
        return END

    def after_reassess(s):
        s = s or {}
        phase = s.get("phase") or "brief"
        if phase == "bear_down":
            return "bear_down"
        if phase == "widen":
            return "widen"
        if phase == "narrow":
            return END
        if phase == "need_focus":
            return END
        return "brief"

    def after_followup(s):
        s = s or {}
        if s.get("phase") == "intent":
            return "intent"
        return "search"

    g.set_entry_point("dispatch")
    g.add_conditional_edges(
        "dispatch",
        after_dispatch,
        {
            "intent": "intent",
            "search": "search",
            "language": "language",
            "topic": "topic",
            "echo": "echo",
            "reassess": "reassess",
            "widen": "widen",
            "narrow": "narrow",
            "bear_down": "bear_down",
            "brief": "brief",
            "followup": "followup",
        },
    )
    g.add_conditional_edges("intent", after_intent, {"search": "search", "brief": "brief", END: END})
    g.add_edge("search", "language")
    g.add_edge("language", "topic")
    g.add_edge("topic", "echo")
    g.add_edge("echo", "reassess")
    g.add_conditional_edges(
        "reassess",
        after_reassess,
        {"brief": "brief", "widen": "widen", "bear_down": "bear_down", END: END},
    )
    g.add_edge("widen", "search")
    g.add_edge("bear_down", "search")
    g.add_edge("brief", END)
    g.add_conditional_edges(
        "followup",
        after_followup,
        {"intent": "intent", "search": "search"},
    )
    return g.compile()


def suggest_motifs_from_glances(
    *,
    ask: str = "",
    glances: list[str] | None = None,
    limit: int = 4,
) -> dict[str, Any]:
    """
    Ollama as a no-pollution HUD helper only.

    Input: Ask + Not-followed glance lines currently flitting past.
    Output: short motif chips the reader may click into Ask.
    Never writes to JSONL, Postgres, or training pairs.
    """
    if not _ollama_ok():
        return {"motifs": [], "ollama": False}
    lines = [re.sub(r"\s+", " ", str(g or "")).strip() for g in (glances or [])]
    lines = [g for g in lines if g][:10]
    if not lines and not (ask or "").strip():
        return {"motifs": [], "ollama": True}
    blob = "\n".join(f"- {g}" for g in lines) or "(no glances yet)"
    system = (
        "You help a Scriblerus Club researcher. From nearby verse lines that were "
        "retrieved but not followed, suggest short Sense motifs to try next. "
        "JSON only: {\"motifs\":[\"...\", \"...\"]}. "
        "Each motif is 2–5 words, Augustan-friendly, no quotes, no commentary."
    )
    user = f"Ask: {(ask or '').strip() or '(none)'}\nNot followed:\n{blob}"
    raw = _chat(system, user, json_mode=True, timeout=20.0)
    data = _parse_json(raw)
    motifs: list[str] = []
    for m in data.get("motifs") or []:
        t = re.sub(r"\s+", " ", str(m or "")).strip().strip("\"'")
        if 2 <= len(t.split()) <= 6 and t.lower() not in {x.lower() for x in motifs}:
            motifs.append(t)
        if len(motifs) >= max(1, min(limit, 6)):
            break
    return {"motifs": motifs, "ollama": True}


def status() -> dict[str, Any]:
    return {
        "ollama": _ollama_ok(),
        "model": OLLAMA_MODEL,
        "pipeline": "langgraph: intent → search → … → reassess ⇄ widen / bear_down / need_focus → brief",
        "search_backend": "postgres-minilm (sound on demand)",
        "survey": [],
        "langsmith": os.environ.get("LANGCHAIN_TRACING_V2", "false").lower() == "true",
        "training": "training/pipeline.py — JSONL → pairs; Ollama motifs are HUD-only",
    }
