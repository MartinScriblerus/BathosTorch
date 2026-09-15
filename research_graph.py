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
    _user_logged: bool
    _nearby_queries: list[str]
    _vector_backend: str
    _next_query: str
    _bore_down: bool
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

# First Sense drop keeps neighbors; 0.56 is for calling a hit on-target, not for discarding ripples.
RESEARCH_MIN_SIM = 0.56
RESEARCH_RANGE_MIN = 0.35
RESEARCH_ON_TARGET_MEAN = 0.60
NEIGHBOR_PROBE_MIN = 0.12  # still MiniLM/torch; too weak to keep, used to seed synonym passes
FAN_NODE = 12
FAN_EDGE = 4

_STOP_EMPHASIS = {
    "that", "this", "with", "from", "have", "were", "been", "their", "them",
    "which", "when", "what", "your", "into", "then", "than", "some", "upon",
}

_INTEREST_LEAD = re.compile(
    r"(?i)^(i(?:'m| am) (?:interested in|curious about|looking (?:for|into)|wondering about)|"
    r"i want to (?:know|read|explore|find)|tell me about|what(?:'s| is) (?:about )?|"
    r"can you (?:find|search|show)|looking for)\s+"
)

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


def _hf_nearby_words(query: str, k: int = 8) -> list[str]:
    """Nearest vocab tokens to the query in all-MiniLM-L6-v2 space."""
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
        take = min(k + 16, len(words))
        idx = torch.topk(sims, take).indices.tolist()
        skip = {w.lower() for w in _content_words(q)} | _STOP_EMPHASIS
        out: list[str] = []
        for i in idx:
            w = words[i]
            if w.lower() in skip:
                continue
            out.append(w)
            if len(out) >= k:
                break
        return out
    except Exception:
        return []


def _lexical_synonym_queries(query: str) -> list[str]:
    """Sense queries from MiniLM nearby words — not WordNet/NLTK."""
    q = _interest_label(query)
    terms = _content_words(q)
    nearby: list[str] = []
    seen: set[str] = set()
    for w in _hf_nearby_words(q, k=8):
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
        if len(out) >= 8:
            break
    return out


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


def _seed_line(hit: dict[str, Any]) -> str:
    t = (hit.get("match_text") or hit.get("text") or "").strip()
    line = t.split("\n")[0].strip()
    return " ".join(line.split()[:18])


def _sense_item(hit: dict[str, Any], *, channel: str, role: str) -> dict[str, Any]:
    text = hit.get("match_text") or hit.get("text") or ""
    return {
        "table": hit.get("table") or "",
        "id": hit.get("id"),
        "source": hit.get("source") or "",
        "category": hit.get("category") or "",
        "text": text,
        "full_text": hit.get("full_text") or hit.get("text") or "",
        "match_text": text,
        "similarity": float(hit.get("similarity") or 0.0),
        "channel": channel,
        "role": role,
        "speaker": hit.get("speaker") or "",
        "context": hit.get("context") or "",
        "work_title": literary_works.stamp_work_title(hit),
    }


def _queries_from_vector_hits(hits: list[dict[str, Any]], original: str) -> list[str]:
    """Next Sense pebbles from actual MiniLM neighbors (lines + words in those lines)."""
    orig = _interest_label(original)
    orig_low = orig.lower()
    terms = _content_words(orig)
    out: list[str] = []
    seen: set[str] = set()

    def push(text: str) -> None:
        t = " ".join((text or "").split())
        if not t or t.lower() == orig_low or t.lower() in seen:
            return
        seen.add(t.lower())
        out.append(t)

    for h in hits[:8]:
        push(_seed_line(h))
        span = h.get("text") or h.get("full_text") or ""
        for w in _content_words(span)[:6]:
            if w.lower() in orig_low:
                continue
            if len(w) < 6 and not w[:1].isupper():
                continue
            push(w)
            for nb in _hf_nearby_words(w, k=2):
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
    return scriblerus_search.is_searchable_sense_text(item.get("full_text") or item.get("text") or "")


def _sense_floor(state: ResearchState) -> float:
    """Later synonym passes accept slightly weaker MiniLM neighbors."""
    loops = int(state.get("loop_count") or 0)
    return max(0.22, RESEARCH_RANGE_MIN - 0.03 * loops)

def _goodness(sim: float, relation: str) -> float:
    if relation == "opposite":
        return -sim
    if relation == "orthogonal":
        return -abs(sim)
    return sim

def _run_sense(db, query: str, state: ResearchState, limit: int) -> list[dict[str, Any]]:
    if not (query or "").strip():
        return []
    relation = (state.get("relation") or "similar").lower()
    floor = _sense_floor(state) if relation == "similar" else None
    raw_limit = max(limit, 16)
    hits: list[dict[str, Any]] = []
    neighbors: list[dict[str, Any]] = []
    for hit in scriblerus_search.search_literature(
        db,
        query=query.strip(),
        sources=state.get("sources") or None,
        works=state.get("works") or None,
        limit=raw_limit,
        # relation=state.get("relation") or "similar",
        relation=relation,
        min_similarity=floor,
        name_lock=False,
    ):
        item = _sense_item(hit, channel="sense", role="node")
        neighbors.append(item)
        if _keep_sense(item, min_sim=(floor or 0.0)):
            hits.append(item)
    nearby = _queries_from_vector_hits(neighbors, query)
    prev = list(state.get("_nearby_queries") or [])
    state["_nearby_queries"] = _unused_queries(state, prev + nearby)
    state["_vector_backend"] = "postgres-minilm-torch"
    return hits[:limit]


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


DISTINCTIVE_MIN = {"similar": 0.60, "opposite": 0.10, "orthogonal": 0.05}
ON_TARGET_GOODNESS = {"similar": 0.60, "opposite": 0.10, "orthogonal": 0.05}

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


def _approve_hits(state: ResearchState, hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Agent 4 stamp — only dual-signed lines."""
    approved = list(state.get("approved_hits") or [])
    seen = {_hit_key(h) for h in approved}
    fresh: list[dict[str, Any]] = []
    for h in hits:
        if not (h.get("legible") and h.get("valid")):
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
                    break
            continue
        seen.add(key)
        approved.append(tagged)
        fresh.append(tagged)
    state["approved_hits"] = approved
    return fresh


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
    state["research_interest"] = interest
    if not state.get("focus"):
        state["focus"] = interest
    state["sense_query"] = _node_from_ask((state.get("sense_query") or "").strip() or interest or msg)
    if not (state.get("sense_query") or "").strip():
        state["phase"] = "brief"
        state["awaiting_user"] = False
        return state
    state["phase"] = "search"
    state["awaiting_user"] = False
    return state


def _node_from_ask(text: str) -> str:
    """Sense query is the Ask motif itself — not a mapped Club handle."""
    return _interest_label(text)


def _sense_node(state: ResearchState, msg: str) -> str:
    box = (state.get("sense_query") or "").strip()
    interest = (state.get("research_interest") or msg or "").strip()
    return _node_from_ask(box or interest)


def _search(state: ResearchState) -> ResearchState:
    """Sense range first — no confirm, no user-facing echo of the query."""
    from database import SessionLocal

    node_q = (state.get("sense_query") or "").strip()
    tried = list(state.get("tried_queries") or [])
    if node_q and node_q.lower() not in {t.lower() for t in tried}:
        tried.append(node_q)
        state["tried_queries"] = tried
    limit_n = min(FAN_NODE, int(state.get("target_n") or TARGET_HITS))
    nodes: list[dict[str, Any]] = []
    db = SessionLocal()
    try:
        nodes = _run_sense(db, node_q, state, limit_n)
    finally:
        db.close()
    state["sense_hits"] = nodes
    state["sound_hits"] = []
    state["hits"] = list(nodes)
    state["phase"] = "language"
    state["awaiting_user"] = False
    _note(
        state,
        "archivist",
        f"Sense MiniLM/torch for {node_q!r}: {len(nodes)} lines at floor {_sense_floor(state):.2f} "
        f"({len(state.get('_nearby_queries') or [])} vector-neighbor queries cached).",
    )
    return state


def _language(state: ResearchState) -> ResearchState:
    """Language reader: sign off on legibility before Agent 4 may approve."""
    hits = list(state.get("hits") or [])
    print("state in legibility: ", state)
    note = _apply_language(hits, interest=str(state.get("research_interest") or ""))
    state["hits"] = hits
    state["language_note"] = note
    state["phase"] = "topic"
    state["awaiting_user"] = False
    n_ok = sum(1 for h in hits if h.get("legible"))
    _note(state, "language", note or f"Language reader: {n_ok}/{len(hits)} legible.")
    return state


def _topic(state: ResearchState) -> ResearchState:
    """Agent 2: heuristic textual validity; no global topical summary."""
    hits = list(state.get("hits") or [])
    print("state in topic: ", state)
    if not hits or not any(h.get("legible") for h in hits):
        for h in hits:
            h["valid"] = False
        state["topic"] = ""
        state["topic_note"] = "No legible Sense lines to sign."
        state["quote_setup"] = ""
        state["phase"] = "echo"
        state["awaiting_user"] = False
        _note(state, "topic", state["topic_note"])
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
    state["sense_hits"] = [h for h in hits if h.get("channel") == "sense"]
    state["sound_hits"] = [h for h in hits if h.get("channel") == "sound"]
    state["phase"] = "echo"
    state["awaiting_user"] = False
    _note(state, "topic", note)
    return state


def _echo(state: ResearchState) -> ResearchState:
    """Tag distinctive Sense lines as Sound seeds. Do not run Sound on Ask."""
    sense_hits = [
        h for h in (state.get("hits") or [])
        if h.get("channel") != "sound" and h.get("legible") and h.get("valid")
    ]
    print("state check in echo: ", state)
    if not sense_hits:
        state["echo_note"] = "No dual-signed Sense lines."
        state["phase"] = "reassess"
        state["awaiting_user"] = False
        _note(state, "echo", state["echo_note"])
        return state
    echoes = _unique_high_matches(sense_hits, relation=(state.get("relation") or "similar").lower())
    echo_ids = {_hit_key(h) for h in echoes}
    for h in sense_hits:
        if _hit_key(h) in echo_ids:
            h["role"] = "echo"
    state["emphasize"] = _emphasize_words(sense_hits, list(state.get("emphasize") or []))
    state["hits"] = sense_hits
    state["sense_hits"] = sense_hits
    state["sound_hits"] = []
    state["echo_note"] = f"{len(echoes)} distinctive line(s) tagged as Sound seeds."
    state["phase"] = "reassess"
    state["awaiting_user"] = False
    _note(state, "echo", state["echo_note"])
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
    """Sequential next pebble: unused lines/words from the last retrieve, then lexical neighbors of the original interest."""
    from_hits = _unused_queries(state, list(state.get("_nearby_queries") or []))
    if from_hits:
        return from_hits[0]
    orig = (state.get("research_interest") or state.get("focus") or "").strip()
    lexical = _unused_queries(state, _lexical_synonym_queries(orig))
    return lexical[0] if lexical else ""


def _bear_down_seed(state: ResearchState) -> str:
    """Best unused approved line — Sense that verse to hunt a higher cosine."""
    approved = list(state.get("approved_hits") or [])
    if not approved:
        return ""
    relation = (state.get("relation") or "similar").lower()
    ranked = sorted(
        approved,
        key=lambda h: (
            1 if h.get("role") == "echo" else 0,
            _goodness(float(h.get("similarity") or 0), relation),
        ),
        reverse=True,
    )
    cands = [_seed_line(h) for h in ranked]
    unused = _unused_queries(state, [c for c in cands if c])
    return unused[0] if unused else ""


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
    mean_s, hi_s = f"{mean:.0%}", f"{hi:.0%}"
    on_target = ON_TARGET_GOODNESS.get(relation, ON_TARGET_GOODNESS["similar"])
    weak = mean_goodness < on_target
    # weak = mean < RESEARCH_ON_TARGET_MEAN
    split = len(ranked) >= 3 or (len(ranked) >= 2 and share < 0.6)
    if n < 3:
        where = ranked[0] if len(ranked) == 1 else works
        head = f"Thin: {n} hits in {where}, mean {mean_s}."
    elif weak and split:
        head = f"Scatter across {works}: {n} hits, mean {mean_s}, top {hi_s}."
    elif weak:
        head = f"Unfocused in {top_work}: {n} hits, mean {mean_s}, top {hi_s}."
    elif len(ranked) == 1:
        head = f"Held in {top_work}: {n} hits, mean {mean_s}, top {hi_s}."
    else:
        head = f"Held across {works}: {n} hits, mean {mean_s}, top {hi_s}."
    if weak or n < 3 or split:
        move = _focus_move(hits, ask=ask, relation=relation)
        if move:
            return f"{head} {move}"
    elif len(ranked) >= 2:
        return f"{head} Closest sit in {top_work}."
    return head


def _reassess(state: ResearchState) -> ResearchState:
    """Approve this pass. Widen, wait for a tighter focus, or bear down on a good line."""
    hits = list(state.get("hits") or [])
    relation = (state.get("relation") or "similar").lower()
    this_pass = _eligible_hits(hits)
    this_n = len(this_pass)
    # this_mean = (
    #     sum(float(h.get("similarity") or 0) for h in this_pass) / this_n if this_n else 0.0
    # )
    this_mean_goodness = (
        sum(_goodness(float(h.get("similarity") or 0), relation) for h in this_pass) / this_n
        if this_n else 0.0
    )
    target = int(state.get("target_n") or TARGET_HITS)
    if this_pass:
        _approve_hits(state, this_pass)
    approved = list(state.get("approved_hits") or [])
    loops = int(state.get("loop_count") or 0)
    state["hits"] = approved
    state["sense_hits"] = [h for h in approved if h.get("channel") == "sense"]
    state["sound_hits"] = [h for h in approved if h.get("channel") == "sound"]
    state["stats"] = _stats(approved, target)
    state["stats"]["approved"] = len(approved)
    state["stats"]["backend"] = state.get("_vector_backend") or "postgres-minilm-torch"
    state["stats"]["nearby_queries"] = len(state.get("_nearby_queries") or [])
    state["stats"]["loop"] = loops
    nxt = _next_sense_query(state)
    enough = len(approved) >= min(target, 8)
    on_target = ON_TARGET_GOODNESS.get(relation, ON_TARGET_GOODNESS["similar"])
    # scatter = this_n >= 6 and this_mean < RESEARCH_ON_TARGET_MEAN
    scatter = this_n >= 6 and this_mean_goodness < on_target
    seed = _bear_down_seed(state) if approved else ""

    if (not enough) and nxt and loops < MAX_LOOPS:
        state["_next_query"] = nxt
        state["loop_count"] = loops + 1
        state["verdict"] = "widen"
        state["phase"] = "widen"
        state["awaiting_user"] = False
        state["qualitative"] = f"{len(approved)} lines."
        _note(state, "validator", state["qualitative"])
        return state
    if seed and not state.get("_bore_down"):
        state["_next_query"] = seed
        state["_bore_down"] = True
        state["verdict"] = "bear_down"
        state["phase"] = "bear_down"
        state["awaiting_user"] = False
        state["qualitative"] = f"{len(approved)} lines; bear down on a hit."
        _note(state, "validator", state["qualitative"])
        return state
    if scatter:
        state["verdict"] = "need_focus"
        state["phase"] = "need_focus"
        state["awaiting_user"] = True
        note = _quality_note(
            approved or this_pass,
            ask=str(state.get("research_interest") or state.get("sense_query") or ""),
            relation=relation
        )
        state["qualitative"] = note
        _append(state, "framer", note)
        _note(state, "validator", note)
        return state
    state["verdict"] = "bear_down" if approved else "off_target"
    state["phase"] = "brief"
    state["qualitative"] = f"{len(approved)} lines."
    state["awaiting_user"] = False
    _note(state, "validator", state["qualitative"])
    return state


def _widen(state: ResearchState) -> ResearchState:
    """Clear work filters; Sense the next unused query from the last retrieve."""
    state["sources"] = []
    state["works"] = []
    nxt = (state.get("_next_query") or "").strip()
    if nxt:
        state["sense_query"] = nxt
    _note(state, "validator", f"Widen loop {state.get('loop_count')}: Sense {state.get('sense_query')!r}.")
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
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Language-signed couplets; Agent 4 keeps adding spans until relevance drops, then cuts."""
    couplet = 2
    before_ok = [r for r in before_pool if _language_ok(r.get("text") or "")][:max_each]
    after_ok = [r for r in after_pool if _language_ok(r.get("text") or "")][:max_each]
    if not before_ok and not after_ok:
        return [], []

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
        n = max(min_each, couplet)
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
        cb = before_ok[bi:bi + couplet]
        ca = after_ok[ai:ai + couplet]
        if not cb and not ca:
            break
        proposed = cb + ca
        rel = span_rel(proposed)
        # First language-signed couplet-pair is the baseline span.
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
        n = max(min_each, couplet)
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


def _figure_sentence(figures: list[tuple[str, str]], speaker: str) -> str:
    people = [n for n, k in figures if k in {"person", "god"}]
    places = [n for n, k in figures if k == "place"]
    bits: list[str] = []
    if speaker:
        bits.append(f"{speaker} is speaking")
        people = [n for n in people if n.lower() != speaker.lower()]
    if people:
        who = _join_names(people)
        bits.append(f"{who} {'are' if (' and ' in who or ',' in who) else 'is'} named")
    if places:
        bits.append(f"set at {_join_names(places)}")
    if not bits:
        return ""
    body = "; ".join(bits)
    return body[0].upper() + body[1:] + "."


def _scene_sentence(passage: str, figures: list[tuple[str, str]]) -> str:
    """One MiniLM-picked hint — not a verse dump and not a motif table."""
    shape, shape_s = _story_shape_scored(passage, figures)
    rel, rel_s = _name_relation(passage, figures)
    picks: list[tuple[float, str]] = []
    if rel:
        picks.append((rel_s, rel))
    if shape:
        picks.append((shape_s, f"This reads as {shape}."))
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


def _compose_situation(
    hit: dict[str, Any],
    seed: dict[str, Any],
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
    *,
    ask: str = "",
    with_figures: bool = True,
) -> str:
    """Work title plus neighboring lines. Both. No scene gloss."""
    del ask
    where = _work_label(hit, seed)
    bits = [where]
    if with_figures:
        ordered = [r["text"] for r in reversed(before)] + [seed.get("text") or ""] + [r["text"] for r in after]
        passage = " ".join(t for t in ordered if t)
        source = str(hit.get("source") or "")
        category = str(hit.get("category") or "")
        speaker = _speaker_nearby(seed, before)
        figures = _known_figures(_extract_mentions(passage, source, category))
        fig = _figure_sentence(figures, speaker)
        if fig:
            bits.append(fig)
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
    """Language reader: refuse a note unless every window line already passed the language stamp."""
    if not (note or "").strip():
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
    """Agent 4: the submitted note must still sit on the cut window."""
    if not (note or "").strip():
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
    """Final context only after language + Agent 4 both sign."""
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
    where = _work_label(hit, seed)
    if _language_signs_context(where, seed, before, after):
        return where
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
            taken_b, taken_a = _circle_out(
                seed_text,
                list(packed.get("before") or []),
                list(packed.get("after") or []),
                min_each=2,
                max_each=8,
                ask=ask,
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
        _append(
            state,
            "framer",
            f"No close lines for {tried!r} yet. Reply with a work, speaker, or a line from the archive.",
        )
        return state
    note = _quality_note(
        hits,
        ask=str(state.get("research_interest") or state.get("sense_query") or ""),
        relation=(state.get("relation") or "similar").lower(),
    )
    state["qualitative"] = note
    _append(state, "framer", note)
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
        state["loop_count"] = 0
        state["_bore_down"] = False
        state["tried_queries"] = []
        state["_nearby_queries"] = []
    else:
        state["loop_count"] = 0
        state["approved_hits"] = []
        state["tried_queries"] = []
        state["_bore_down"] = False
        state["_nearby_queries"] = []
    state["phase"] = "search"
    state["awaiting_user"] = False
    return state


def _run_until_wait(state: ResearchState) -> ResearchState:
    """Drive one user turn through the compiled LangGraph (including widen cycles)."""
    out = _compiled_graph().invoke(dict(state), {"recursion_limit": 48})
    return out if out else state  # type: ignore[return-value]


# Spinner copy is the live graph node, not a metaphor. Search has three entries
# because that node is reused: first retrieve, after widen, after bear_down.
_PREVIEW: dict[str, str] = {
    "intent": "Parsing intent",
    "search": "Sense retrieve",
    "search_wide": "Sense, wider",
    "search_hit": "Sense a hit",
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


def _preview_for(node: str, state: ResearchState) -> str:
    name = (node or "").lstrip("_")
    if name == "search":
        if state.get("_bore_down"):
            return _PREVIEW["search_hit"]
        if int(state.get("loop_count") or 0) > 0:
            return _PREVIEW["search_wide"]
        return _PREVIEW["search"]
    return _PREVIEW.get(name) or _PREVIEW.get(str(state.get("phase") or ""), "Working")


def _preview_bank(node: str, state: ResearchState) -> tuple[str, ...]:
    return (_preview_for(node, state),)


def _stamp_preview(state: ResearchState, node: str) -> ResearchState:
    if node in {"_dispatch", "dispatch"}:
        return state
    state["preview"] = _preview_for(node, state)
    return state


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
        stats={},
        qualitative="",
        verdict="",
        topic_note="",
        language_note="",
        echo_note="",
        quote_setup="",
        topic="",
        loop_count=0,
        tried_queries=[],
        target_n=int(payload.get("limit") or TARGET_HITS),
        _bore_down=False,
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
    hits = [h for h in (state.get("approved_hits") or state.get("hits") or []) if h.get("approved")]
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
        "analysis": {
            "themes": [],
            "motifs": [],
            "devices": [],
            "question_focus": "",
        },
        "citations": hits,
        "sense_query": state.get("sense_query") or "",
        "sound_query": state.get("sound_query") or "",
        "messages": state.get("messages") or [],
    }


def step_research(thread_id: Optional[str], payload: dict[str, Any]) -> dict[str, Any]:
    """Advance one user turn. Returns UI-facing snapshot."""
    tid, state = _prepare_turn(thread_id, payload)
    state = _run_until_wait(state)
    _threads[tid] = state
    return _snapshot(tid, state)


def iter_research(thread_id: Optional[str], payload: dict[str, Any]):
    """Yield preview events, then a final snapshot (`type=done`)."""
    tid, state = _prepare_turn(thread_id, payload)
    last: dict[str, Any] = dict(state)
    seen = ""

    def emit(st: dict[str, Any], fallback_phase: str = ""):
        nonlocal seen
        phase = str(st.get("phase") or fallback_phase or "")
        preview = str(st.get("preview") or _preview_for(phase, st) or "").strip()
        if not preview or preview == seen:
            return None
        seen = preview
        return {
            "type": "preview",
            "preview": preview,
            "phase": phase,
            "loop": st.get("loop_count") or 0,
        }

    opener = emit(
        {**last, "preview": _preview_for("intent", last), "phase": last.get("phase") or "intent"},
        "intent",
    )
    if opener:
        yield opener
    for values in _compiled_graph().stream(dict(state), {"recursion_limit": 48}, stream_mode="values"):
        last = values if values else last
        _threads[tid] = last  # type: ignore[assignment]
        ev = emit(last)  # type: ignore[arg-type]
        if ev:
            yield ev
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


def status() -> dict[str, Any]:
    return {
        "ollama": _ollama_ok(),
        "model": OLLAMA_MODEL,
        "pipeline": "langgraph: intent → search → … → reassess ⇄ widen / bear_down / need_focus → brief",
        "search_backend": "postgres-minilm (sound on demand)",
        "survey": [],
        "langsmith": os.environ.get("LANGCHAIN_TRACING_V2", "false").lower() == "true",
    }
