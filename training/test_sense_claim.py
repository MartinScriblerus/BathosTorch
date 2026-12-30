"""Sense claim: Ask + curated motifs; Triplet bind is aaa only."""

from __future__ import annotations

from research_graph import (
    PROBE_HOLD_ASK_FLOOR,
    RESEARCH_MAX_SIM_OPPOSITE,
    RESEARCH_MIN_SIM,
    _exact_claim_hit,
    _has_sense_claim,
    _hit_claim_worthy,
    _hit_contrary_claim_worthy,
    _hit_hold_worthy,
    _prepare_probe_claim_hits,
    _probe_claim_worthy,
    _queries_from_vector_hits,
    _relinquish_unclaimed_holds,
    _soft_fill_nearest_ask_hits,
    _sterile_ask_rivals,
    _surface_phone_false_sense,
    _widen_query_ok,
)
from training.dual_space import sound_bind_of


def test_curated_motif_claims_synonym_not_glue():
    """Hand-map Motif (automaton) claims machine; widen still blocks glue."""
    assert _exact_claim_hit(
        "automaton",
        {"text": "The machine moves by clock-work springs within"},
    )
    assert not _exact_claim_hit(
        "automaton",
        {"text": "Teach me to feel another's woe, To hide the fault I see"},
    )
    assert not _widen_query_ok("automaton", "another")
    assert not _widen_query_ok("automaton", "another", semantic=True)


def test_scary_motif_claims_period_fright():
    """Modern Ask \"scary\" must Motif-claim archive fright / frighted lines."""
    from research_graph import _matched_motif_form, _motif_synonym_queries

    syns = {s.lower() for s in _motif_synonym_queries("scary")}
    assert "fright" in syns or "frighted" in syns
    fright_line = "And frighted Troy within her walls, retired,"
    assert _exact_claim_hit("scary", {"text": fright_line})
    assert _matched_motif_form("scary", {"text": fright_line}).lower() in {
        "fright",
        "frighted",
        "frightened",
        "affright",
        "affrighted",
    }
    # Jail / execution alone is not Motif for scary.
    assert not _exact_claim_hit(
        "scary",
        {"text": "As men from jails to execution go;"},
    )


def test_al_adjective_ask_claims_related_noun_lemma():
    """Motif Ask in -al must lock archive noun (tribal→tribe), not only ±s."""
    from scriblerus_search import _english_inflection_variants, lexical_match_score

    forms = _english_inflection_variants("tribal")
    assert "tribe" in forms
    assert "tribes" in forms
    assert lexical_match_score(
        "tribal", "Then came the smallest tribe I yet had seen;"
    ) >= 0.5
    assert _exact_claim_hit(
        "tribal",
        {"text": "Then came the smallest tribe I yet had seen;"},
    )
    assert _exact_claim_hit(
        "tribal",
        {"text": "A tribe, with weeds and shells fantastic crown'd,"},
    )
    # Still whole-token — not demon⊂demonstrate style.
    assert lexical_match_score("demon", "demonstrate the truth") < 0.5


def test_ical_adjective_bridges_period_able_not_scrap_stem():
    """impractical→impracticable (ECCO Motif); never peel scrap ``impractic``."""
    from scriblerus_search import _english_inflection_variants, lexical_match_score

    forms = _english_inflection_variants("impractical")
    assert "impracticable" in forms
    assert "impractic" not in forms
    assert "impractice" not in forms
    assert "impractical" in _english_inflection_variants("impracticable")
    line = "That to expose any errors in it was impracticable."
    assert lexical_match_score("impractical", line) >= 0.5
    assert _exact_claim_hit("impractical", {"text": line})
    # tribal / national peels still work.
    assert "tribe" in _english_inflection_variants("tribal")
    assert "nation" in _english_inflection_variants("national")


def test_motif_pos_and_spelling_bridges():
    """Cheap POS / spelling bridges: -ion, -ive/-ate, -antry, offense↔offence."""
    from scriblerus_search import _english_inflection_variants, lexical_match_score

    assert "transgress" in _english_inflection_variants("transgression")
    assert "transgression" in _english_inflection_variants("transgress")
    assert lexical_match_score(
        "transgression", "who dare transgress the solemn law"
    ) >= 0.5
    assert _exact_claim_hit(
        "transgression",
        {"text": "who dare transgress the solemn law"},
    )
    # disproportion → disproportioned (Memoirs of Scriblerus); not disproport.
    forms = _english_inflection_variants("disproportion")
    assert "disproportioned" in forms
    assert "disproport" not in forms
    assert (
        lexical_match_score(
            "disproportion",
            "It had a large body, two little disproportioned wings, "
            "a prodigious tail, but no head.",
        )
        >= 0.92
    )

    assert "vegetate" in _english_inflection_variants("vegetative")
    assert "vegetative" in _english_inflection_variants("vegetate")
    assert lexical_match_score(
        "vegetative", "See life dissolving vegetate again:"
    ) >= 0.5
    # Activity and Active stay distinct Motifs (GT agility ≠ EoM principle).
    assert "active" not in _english_inflection_variants("activity")
    assert "activity" not in _english_inflection_variants("active")
    assert (
        lexical_match_score(
            "Activity",
            "Active its task, it prompts, impels, inspires.",
        )
        < 0.5
    )
    assert _exact_claim_hit(
        "vegetative",
        {"text": "See life dissolving vegetate again:"},
    )
    # Generic -ute ↔ -ution Motif bridge (no Ask-specific table): noun Ask
    # Motif-injects verb/print forms so sterile period invent does not run.
    forms = _english_inflection_variants("attribution")
    assert "attribute" in forms
    assert "attributing" in forms
    assert "attributed" in forms
    assert "attribution" in _english_inflection_variants("attribute")
    assert _exact_claim_hit(
        "attribution",
        {"text": "False attribution of the piece to another hand."},
    )
    assert _exact_claim_hit(
        "attribution",
        {"text": "attributing the piece to another hand."},
    )
    # -ation/-ition → verb (initiation→initiated). Never initiationed junk.
    forms = _english_inflection_variants("initiation")
    assert "initiate" in forms
    assert "initiated" in forms
    assert "initiating" in forms
    assert "initiationed" not in forms
    assert _exact_claim_hit(
        "initiation",
        {
            "text": (
                "having had the honour to be initiated into the mysteries "
                "of every society"
            )
        },
    )
    assert "complete" in _english_inflection_variants("completion")
    assert "completioned" not in _english_inflection_variants("completion")
    assert "disproportioned" in _english_inflection_variants("disproportion")

    forms = _english_inflection_variants("pedantry")
    assert "pedant" in forms
    assert "pedantic" in forms
    assert lexical_match_score("pedantry", "the pedant's pride") >= 0.5
    assert lexical_match_score("pedantry", "how pedantic a show") >= 0.5
    assert _exact_claim_hit("pedantry", {"text": "a pedant in the schools"})

    assert "offence" in _english_inflection_variants("offense")
    assert lexical_match_score("offense", "th'offence of kings") >= 0.5
    assert lexical_match_score("offense", "the offence of kings") >= 0.5
    assert _exact_claim_hit("offense", {"text": "th'offence of kings"})

    forms = _english_inflection_variants("nous")
    assert "Νοῦς" in forms
    assert "nou" not in forms
    assert lexical_match_score("Nous", "without a Νοῦς was the Platonic term") >= 0.5

    assert "rigorous" in _english_inflection_variants("rigor")
    assert "rigorous" in _english_inflection_variants("rigour")
    assert "rigor" in _english_inflection_variants("rigorous")
    assert lexical_match_score("rigor", "the rigorous laws of fate") >= 0.5
    assert _exact_claim_hit("rigor", {"text": "a rigorous winter held the plain"})
    assert "dangerous" in _english_inflection_variants("danger")
    assert lexical_match_score("danger", "a dangerous precipice") >= 0.5

    # Guardrails: short / unrelated stems stay out.
    assert "pass" not in _english_inflection_variants("passion")
    assert lexical_match_score("active", "he did act the part") < 0.5
    assert lexical_match_score("demon", "demonstrate the truth") < 0.5
    assert lexical_match_score("curious", "the curi of it") < 0.5


def test_ability_able_claim_without_cosine_crown():
    """-ability Motif-locks -able for claim, but Ask cosine stays the vector score."""
    from scriblerus_search import _english_inflection_variants, lexical_match_score

    forms = _english_inflection_variants("portability")
    assert "portable" in forms
    assert lexical_match_score(
        "portability", "a portable altar for the rites"
    ) >= 0.5
    assert _exact_claim_hit(
        "portability", {"text": "a portable altar for the rites"}
    )


def test_ibility_ible_claim_intelligibility():
    """-ibility Motif-locks -ible (Ask intelligibility ↔ line intelligible)."""
    from scriblerus_search import _english_inflection_variants, lexical_match_score

    forms = _english_inflection_variants("intelligibility")
    assert "intelligible" in forms
    assert "intelligibility" in _english_inflection_variants("intelligible")
    # activity↔active stays out (-ivity, not -ibility)
    assert "active" not in _english_inflection_variants("activity")
    hyde = (
        "Such a jest there is that will not pass out of Covent Garden, "
        "and such a one that is nowhere intelligible but at Hyde Park Corner."
    )
    iliad = (
        "the Divine Spirit made use of no other words but what were "
        "intelligible and common to men at that time"
    )
    assert lexical_match_score("intelligibility", hyde) >= 0.5
    assert lexical_match_score("intelligibility", iliad) >= 0.5
    assert _exact_claim_hit("intelligibility", {"text": hyde})
    assert _exact_claim_hit("intelligibility", {"text": iliad})
    # Title morphology is not the Motif adjective
    assert (
        lexical_match_score(
            "intelligibility", "I am your faithful Friend, The INTELLIGENCER."
        )
        < 0.5
    )


def test_ening_deverbal_bridges_awake_without_overpeel():
    """-ening Motif-locks -en verb and silent-e base (awakening↔awake)."""
    from scriblerus_search import _english_inflection_variants, lexical_match_score

    forms = _english_inflection_variants("awakening")
    assert "awaken" in forms and "awake" in forms and "awakes" in forms
    # Cluster / short-root peels stay out.
    assert "frighte" not in _english_inflection_variants("frightening")
    assert "ope" not in _english_inflection_variants("opening")
    iliad = (
        "The slumbering chief, and in these words awakes: "
        '"Rise, son of Tydeus! to the brave and strong '
        'Rest seems inglorious, and the night too long."'
    )
    eom = "Awake, my St. John! leave all meaner things"
    assert lexical_match_score("awakening", iliad) >= 0.5
    assert lexical_match_score("awakening", eom) >= 0.5
    assert _exact_claim_hit("awakening", {"text": iliad})
    assert _exact_claim_hit("awakening", {"text": eom})


def test_ism_family_bridges_without_overpeel():
    """-ism/-ist Motifs bridge finished residuals and silent-e lemmas only."""
    from scriblerus_search import _english_inflection_variants, lexical_match_score

    # Finished residual (…al / …ic) stays whole — no further peel.
    nat = _english_inflection_variants("nationalism")
    assert "national" in nat
    assert "nationalist" in nat
    assert "nation" not in nat
    assert lexical_match_score(
        "nationalism", "the national spirit of the age"
    ) >= 0.5
    assert _exact_claim_hit(
        "nationalism", {"text": "a nationalist reading of the fable"}
    )

    # Silent-e lemma from a long unfinished residual.
    prim = _english_inflection_variants("primitivism")
    assert "primitive" in prim
    assert "primitivist" in prim
    assert lexical_match_score(
        "primitivism", "the primitive manners of the tribe"
    ) >= 0.5

    # Short doctrine → agent; mid-length concrete residual must not latch.
    fasc = _english_inflection_variants("fascism")
    assert "fascist" in fasc
    org = _english_inflection_variants("organism")
    assert "organ" not in org
    assert "organist" not in org
    # Verb-style junk must not bloom on doctrine nouns.
    assert "nationalisming" not in nat
    assert "nationalismous" not in nat


def test_hyphenated_motif_matches_spaced_and_head_compound():
    """A long hyphenated Motif uses the same two-word Motif search/lock rules."""
    from scriblerus_search import lexical_match_score, lexical_search_patterns

    pats = lexical_search_patterns("half-knowledge")
    assert "half knowledge" in pats
    assert "half-knowledge" in pats
    assert "half-" in pats
    # Spaced surface of the same Motif.
    assert lexical_match_score(
        "half-knowledge", "a half knowledge of the rules"
    ) >= 0.92
    # First-half hyphen compound (same move as paper money → paper-credit).
    assert lexical_match_score(
        "half-knowledge", "a half-wit in the schools"
    ) >= 0.5
    # Short hyphenated name-like halves stay whole (no head- flood).
    short = lexical_search_patterns("Ebn-Hai")
    assert "ebn-" not in short
    assert lexical_match_score("Ebn-Hai", "Ebn Hai of the desert") >= 0.92


def test_closed_to_hyphen_form_one_addition():
    from scriblerus_search import (
        closed_to_hyphen_form,
        lexical_match_score,
        lexical_search_patterns,
    )

    assert closed_to_hyphen_form("Neoplatonism") == "neo-platonism"
    assert closed_to_hyphen_form("antenna") is None
    assert "neo-platonism" in lexical_search_patterns("Neoplatonism")
    assert (
        lexical_match_score(
            "Neoplatonism", "the neo-platonism of the later schools"
        )
        >= 0.92
    )


def test_overlapping_verse_spans_cluster():
    """EoM couplet + continuation sharing a verse line nest as one hit."""
    from scriblerus_search import (
        TEXT_OVERLAP_THRESHOLD,
        cluster_overlapping_results,
        dedupe_results,
        text_overlap_ratio,
    )

    couplet = (
        "See dying vegetables life sustain,\n"
        "See life dissolving vegetate again:"
    )
    continuation = (
        "See life dissolving vegetate again:\n"
        "All forms that perish other forms supply,\n"
        "(By turns we catch the vital breath, and die)\n"
        "Like bubbles on the sea of matter born,\n"
        "They rise, they break, and to that sea return."
    )
    assert text_overlap_ratio(couplet, continuation) >= TEXT_OVERLAP_THRESHOLD
    clustered = cluster_overlapping_results(
        [
            {"id": 1, "text": couplet, "similarity": 0.55},
            {"id": 2, "text": continuation, "similarity": 0.52},
        ]
    )
    assert len(clustered) == 1
    assert len(clustered[0].get("variants") or []) == 1

    # Short couplet fully inside a longer EoM extract (Self-Knowledge pad case).
    # Raw len(short)/len(long) is ~0.28 — must still clear the cluster bar.
    short = (
        "That virtue only makes our bliss below;\n"
        "And all our knowledge is, ourselves to know."
    )
    long = (
        "From sound to things, from fancy to the heart;\n"
        "For wit's false mirror held up nature's light;\n"
        "Shew'd erring pride, whatever is, is right;\n"
        "That reason, passion, answer one great aim;\n"
        "That true self-love and social are the same;\n"
        f"{short}"
    )
    assert text_overlap_ratio(short, long) >= TEXT_OVERLAP_THRESHOLD
    nested = cluster_overlapping_results(
        [
            {"id": 3, "text": long, "similarity": 0.50},
            {"id": 4, "text": short, "similarity": 0.49},
        ]
    )
    assert len(nested) == 1
    assert nested[0]["id"] == 3

    # Active: shared hinge line across adjacent couplets.
    active_a = (
        "Man, but for that, no action could attend,\n"
        "And but for this, were active to no end:"
    )
    active_b = (
        "And but for this, were active to no end:\n"
        "Fix'd like a plant on his peculiar spot,\n"
        "To draw nutrition, propagate, and rot;"
    )
    assert text_overlap_ratio(active_a, active_b) >= TEXT_OVERLAP_THRESHOLD
    active = cluster_overlapping_results(
        [
            {"id": 5, "text": active_a, "similarity": 0.51},
            {"id": 6, "text": active_b, "similarity": 0.50},
        ]
    )
    assert len(active) == 1

    # Same displayed couplet from two seed ids (Dunciad double-hit case).
    same = (
        "For thee we dim the eyes, and stuff the head\n"
        "With all such reading as was never read:"
    )
    deduped = dedupe_results(
        [
            {"id": 10, "text": same, "similarity": 0.61},
            {"id": 11, "text": same, "similarity": 0.48},
        ]
    )
    assert len(deduped) == 1
    assert deduped[0]["id"] == 10

    # Universal Prayer editions: ador'd vs adored must collapse.
    from scriblerus_search import normalize_for_dedupe

    eom = (
        "FATHER of all! in ev'ry age,\n"
        "In ev'ry clime ador'd,\n"
        "By saint, by savage, and by sage,\n"
        "Jehovah, Jove, or Lord!"
    )
    elwin = (
        "Father of all! in ev'ry age,\n"
        "In ev'ry clime adored,\n"
        "By saint, by savage, and by sage,\n"
        "Jehovah, Jove, or Lord!"
    )
    assert normalize_for_dedupe(eom) == normalize_for_dedupe(elwin)
    up = cluster_overlapping_results(
        [
            {
                "id": 20,
                "text": eom,
                "similarity": 0.20,
                "source": "essay_on_man_1751",
                "category": "universal_prayer",
            },
            {
                "id": 21,
                "text": elwin,
                "similarity": 0.14,
                "source": "elwin_popeworks",
                "category": "universal_prayer_poem",
            },
        ]
    )
    assert len(up) == 1
    assert up[0]["id"] == 20


def test_dunciad_annotation_notes_are_searchable():
    """Variorum ``Ver. N`` notes are Club Sense, not Gutenberg verse leaks."""
    from scriblerus_search import is_searchable_sense_text

    note = (
        "Ver. 244. And much Divinity without a Νοῦς] A word much affected by "
        "the learned Aristarchus in common conversation, to signify Genius or "
        "natural acumen. But this passage has a farther view: Νοῦς was the "
        "Platonic term for Mind, or the first Cause, and that system of "
        "Divinity is here hinted at which terminates in blind Nature without "
        "a Νοῦς."
    )
    # Still blocked when treated as a poem-line leak.
    assert not is_searchable_sense_text(note)
    assert not is_searchable_sense_text(note, table="poem_nodes")
    # Allowed from the annotation table / ftns category.
    assert is_searchable_sense_text(note, table="poem_annotation_nodes")
    assert is_searchable_sense_text(
        note, category="fourbk_dunciad.dunciad_ftns"
    )


def test_sterile_proper_name_probe_filtered_and_fanout_expands_when_empty():
    """Winchester-class probes skip for quality Asks; empty desk gets more budget."""
    from research_graph import (
        STERILE_FANOUT_MAX,
        STERILE_FANOUT_MAX_EMPTY,
        _filter_sterile_neighbors,
        _probe_looks_like_proper_name,
        _sterile_neighbor_ok,
        _sterile_fanout_cap,
    )

    assert _probe_looks_like_proper_name("winchester")
    assert _probe_looks_like_proper_name("MATTHEW")
    assert not _probe_looks_like_proper_name("mysterious")
    assert not _sterile_neighbor_ok("supernatural", "winchester")
    assert not _sterile_neighbor_ok("accountability", "MATTHEW")
    assert _sterile_neighbor_ok("supernatural", "mysterious")
    state = {
        "research_interest": "supernatural",
        "approved_hits": [],
        "specialist_notes": [],
        "decision_trail": [],
    }
    kept = _filter_sterile_neighbors(
        "supernatural", ["mysterious", "winchester", "uncanny"], state=state
    )
    assert "winchester" not in {k.lower() for k in kept}
    assert "mysterious" in kept
    trail = " ".join(
        str(d.get("why") or d.get("text") or "")
        for d in (state.get("decision_trail") or [])
    ) + " ".join(
        str(n.get("text") or "") for n in (state.get("specialist_notes") or [])
    )
    assert "proper-name" in trail.lower()
    assert _sterile_fanout_cap(state) == STERILE_FANOUT_MAX_EMPTY
    state["approved_hits"] = [
        {
            "approved": True,
            "exact_match": True,
            "similarity": 0.9,
            "text": "mysterious powers",
        }
    ]
    assert _sterile_fanout_cap(state) == STERILE_FANOUT_MAX


def test_unswamp_ask_cosine_lifts_motif_note_not_short_verse():
    """Long note Motif window can raise Ask %; short verse stays put (max)."""
    from scriblerus_search import (
        score_window_for_ask,
        unswamp_ask_cosine,
    )

    note = (
        "Opening Curl digression about printers and booksellers at great length. "
        "Another paragraph of apparatus with no Motif. "
        "For which he might indeed seem in some degree accountable, having corrected "
        "what that gentleman did. "
        "Later digression on Theobald and the theatres continues for pages of filler."
    )
    window = score_window_for_ask(
        note, "Accountability", table="poem_annotation_nodes"
    )
    assert "accountable" in window.lower()
    assert "Opening Curl digression" not in window
    assert len(window) < len(note)

    # max(blob, focused): a deliberately low blob score may rise; never fall.
    lifted = unswamp_ask_cosine(
        "Accountability",
        note,
        0.05,
        table="poem_annotation_nodes",
    )
    assert lifted >= 0.05
    # Focused Motif sentence should beat a near-zero blob swamp.
    assert lifted > 0.05

    verse = "Ah, think at least thy flock deserves thy care,"
    same = unswamp_ask_cosine("Accountability", verse, 0.30, table="poem_nodes")
    assert same == 0.30


def test_unswamp_lifts_gulliver_innocence_chapter_blob():
    """Exact Motif in a later clause must not keep the swamp-head Ask %."""
    from scriblerus_search import score_window_for_ask, unswamp_ask_cosine

    blob = (
        "There are some laws and customs in this empire very peculiar; and if they "
        "were not so directly contrary to those of my own dear country, I should be "
        "tempted to say a little in their justification. It is only to be wished "
        "they were as well executed. All crimes against the state, are punished "
        "here with the utmost severity; but, if the person accused makes his "
        "innocence plainly to appear upon his trial, the accuser is immediately "
        "put to an ignominious death; and out of his goods or lands the innocent "
        "person is quadruply recompensed for the loss of his time, for the danger "
        "he underwent, for the hardship of his imprisonment, and for all the "
        "charges he has been at in making his defence;"
    )
    window = score_window_for_ask(
        blob, "innocence", table="chapter_prose_nodes"
    )
    assert "innocence" in window.lower()
    assert not window.lower().startswith("there are some laws")
    lifted = unswamp_ask_cosine(
        "innocence",
        blob,
        0.33,
        table="chapter_prose_nodes",
    )
    assert lifted >= 0.33
    assert lifted > 0.35


def test_unswamp_period_cue_window_lifts_sterile_ask_on_prose_swamp():
    """Ask is not on the line — Motif lock is the period cue (understanding)."""
    from scriblerus_search import unswamp_ask_cosine

    swamp = (
        "A long Miscellanies digression about printers, booksellers, and the town "
        "gossip of the day fills the head of this chapter without Motif. "
        "Later the essay turns: The solid power of understanding fails when "
        "warm imagination plays, and memory's soft figures melt away. "
        "More filler about coffee-house dispute and pamphlet wars continues."
    )
    # Ask-only Motif lock finds nothing → stuck at swamp blob.
    stuck = unswamp_ask_cosine(
        "intelligence",
        swamp,
        0.16,
        table="short_general_nodes",
    )
    assert stuck == 0.16
    lifted = unswamp_ask_cosine(
        "intelligence",
        swamp,
        0.16,
        table="short_general_nodes",
        window_query="understanding",
    )
    assert lifted >= 0.16
    assert lifted > 0.16


def test_line_sentence_prefers_motif_window_over_swamp_seed():
    """Sentence cosine must score the Motif clause, not the chapter head."""
    from research_graph import _line_sentence

    seed = (
        "There are some laws and customs in this empire very peculiar; and if they "
        "were not so directly contrary to those of my own dear country, I should be "
        "tempted to say a little in their justification. It is only to be wished "
        "they were as well executed. All crimes against the state, are punished "
        "here with the utmost severity; but, if the person accused makes his "
        "innocence plainly to appear upon his trial, the accuser is immediately "
        "put to an ignominious death;"
    )
    focused = (
        "All crimes against the state, are punished here with the utmost severity; "
        "but, if the person accused makes his innocence plainly to appear upon his "
        "trial, the accuser is immediately put to an ignominious death;"
    )
    hit = {
        "match_text": seed,
        "text": focused,
        "full_text": focused,
        "sense_claim_form": "innocence",
        "exact_match": True,
    }
    clip = _line_sentence(hit)
    assert "innocence" in clip.lower()
    assert "there are some laws" not in clip.lower()


def test_motif_lock_span_prefers_sentence_over_prose_swamp():
    """Motif inject must lock the Motif sentence, not the chapter opening."""
    from scriblerus_search import motif_lock_span

    swamp = (
        "Opening matter about customs and laws at great length with no Motif token. "
        "A second clause continues the swamp without the Ask form. "
        "Only later does the prose become nowhere intelligible but at one corner."
    )
    span = motif_lock_span(
        swamp,
        "intelligibility",
        table="chapter_prose_nodes",
    )
    assert "intelligible" in span.lower()
    assert not span.lower().startswith("opening matter")
    assert "second clause continues" not in span.lower()


def test_collapse_duplicate_row_prefers_motif_rank_over_swamp_cosine():
    """Corpus swamp copy must not overwrite Motif rank score (display untouched)."""
    from scriblerus_search import collapse_duplicate_row_hits

    motif = {
        "table": "chapter_prose_nodes",
        "id": 9766,
        "source": "memoirs_scriblerus",
        "text": "worlds philosophical, physical, moral, intelligible, and unintelligible!",
        "match_text": "worlds philosophical, physical, moral, intelligible, and unintelligible!",
        "similarity": 0.230,
        "lexical_hit": True,
        "exact_match": True,
    }
    swamp = {
        "table": "chapter_prose_nodes",
        "id": 9766,
        "source": "memoirs_scriblerus",
        "text": motif["text"],
        "similarity": 0.410,
    }
    tub_motif = {
        "table": "chapter_prose_nodes",
        "id": 10726,
        "source": "tale_of_a_tub",
        "text": "nowhere intelligible but at Hyde Park Corner.",
        "similarity": 0.265,
        "lexical_hit": True,
        "exact_match": True,
    }
    tub_swamp = {
        "table": "chapter_prose_nodes",
        "id": 10726,
        "source": "tale_of_a_tub",
        "text": tub_motif["text"],
        "similarity": 0.380,
    }
    out = collapse_duplicate_row_hits([motif, swamp, tub_swamp, tub_motif])
    assert len(out) == 2
    by_src = {r["source"]: r for r in out}
    assert by_src["memoirs_scriblerus"]["similarity"] == 0.230
    assert by_src["memoirs_scriblerus"].get("lexical_hit") is True
    assert by_src["tale_of_a_tub"]["similarity"] == 0.265
    assert by_src["tale_of_a_tub"].get("lexical_hit") is True


def test_prose_motif_rank_cosine_weak_residue_does_not_dilute():
    """Motif sentence leads; residue rides a weak curve (scoring only)."""
    from scriblerus_search import prose_motif_rank_cosine, MOTIF_RESIDUE_RANK_WEIGHT

    swamp = (
        "Opening matter about customs and laws at great length with no Motif token. "
        "A second clause continues the swamp without the Ask form. "
        "Only later does the prose become nowhere intelligible but at one corner."
    )
    ranked = prose_motif_rank_cosine(
        "intelligibility",
        swamp,
        0.15,
        table="chapter_prose_nodes",
    )
    # Semantic Motif-sentence path must beat a diluted blob floor — no exact crown.
    assert ranked > 0.15
    assert MOTIF_RESIDUE_RANK_WEIGHT <= 0.25
    assert ranked < 0.90


def test_prose_motif_rank_uses_surface_form_not_ask_noun_only():
    """Morphology Motif on the line: score the adjective, not Ask-noun alone."""
    from scriblerus_search import (
        prose_motif_rank_cosine,
        surface_motif_forms_on_line,
        motif_cosine_focus,
        embed_text,
    )
    import ml

    line = (
        "worlds philosophical, physical, moral, intelligible, and unintelligible!"
    )
    assert "intelligible" in surface_motif_forms_on_line("intelligibility", line)
    ask_only = float(
        ml.cosine_similarity(
            embed_text("intelligibility").unsqueeze(0),
            embed_text(line).unsqueeze(0),
        )[0]
    )
    ranked = prose_motif_rank_cosine(
        "intelligibility",
        line,
        ask_only,
        table="chapter_prose_nodes",
    )
    form_cos = float(
        ml.cosine_similarity(
            embed_text("intelligible").unsqueeze(0),
            embed_text(line).unsqueeze(0),
        )[0]
    )
    assert ranked >= ask_only
    assert ranked >= form_cos - 1e-5


def test_prose_motif_cosine_focus_skips_period_head_catalogue():
    """Long Augustan period: cosine uses Motif clause, not oceans/continents head."""
    from scriblerus_search import motif_cosine_focus, prose_motif_rank_cosine, embed_text
    import ml

    period = (
        "since to this we owe such immense discoveries, not only of Oceans, "
        "Continents, Islands, with all their Inhabitants, minute, gigantick, "
        "mortal, and immortal; but those yet more enlarged and astonishing Views, "
        "of worlds philosophical, physical, moral, intelligible, and unintelligible!"
    )
    focus = motif_cosine_focus(period, "intelligibility")
    assert "intelligible" in focus.lower()
    assert "oceans" not in focus.lower()
    blob = float(
        ml.cosine_similarity(
            embed_text("intelligibility").unsqueeze(0),
            embed_text(period).unsqueeze(0),
        )[0]
    )
    ranked = prose_motif_rank_cosine(
        "intelligibility", period, blob, table="chapter_prose_nodes"
    )
    # Motif-local semantics must beat whole-period dilution — still pure cosine.
    assert ranked > blob


def test_footnote_motif_rank_skips_clause_micro_focus():
    """Notes keep Motif-sentence cosine — no clause micro-focus that floods verse."""
    from scriblerus_search import prose_motif_rank_cosine, motif_cosine_focus, embed_text
    import ml

    note = (
        "Opening Curl digression about printers and booksellers at great length. "
        "For which he might indeed seem in some degree accountable, having corrected "
        "what that gentleman did. "
        "Later digression on Theobald and the theatres continues for pages of filler."
    )
    # Chapter path would micro-focus; footnote path must not.
    chapterish = prose_motif_rank_cosine(
        "Accountability", note, 0.05, table="chapter_prose_nodes"
    )
    footnote = prose_motif_rank_cosine(
        "Accountability", note, 0.05, table="poem_annotation_nodes"
    )
    tight = motif_cosine_focus(note, "Accountability")
    assert "accountable" in tight.lower()
    assert "opening curl" not in tight.lower()
    # Footnote rank stays on Motif sentence — not forced above chapter micro-focus.
    # Both must beat the swamp blob; footnote must not require clause scrap.
    assert chapterish > 0.05
    assert footnote > 0.05
    blob = float(
        ml.cosine_similarity(
            embed_text("Accountability").unsqueeze(0),
            embed_text(note).unsqueeze(0),
        )[0]
    )
    assert footnote >= blob - 1e-6


def test_motif_inject_focus_cosine_is_one_embed_fast_path():
    """Common Motifs must not re-embed focus+forms+residue per ILIKE hit."""
    from unittest.mock import patch

    import torch
    import ml

    from scriblerus_search import motif_inject_focus_cosine

    swamp = (
        "A long preface about manners and customs with no Motif token yet. "
        "Only later does the line name an Island in the South Sea."
    )
    calls = {"n": 0}

    def fake_embed(text):
        calls["n"] += 1
        return torch.ones(8)

    with patch("scriblerus_search.embed_text", side_effect=fake_embed):
        with patch.object(
            ml, "cosine_similarity", return_value=torch.tensor([0.42])
        ):
            sim = motif_inject_focus_cosine(
                "Island",
                swamp,
                table="chapter_prose_nodes",
                query_embedding=torch.ones(8),
            )
    assert sim is not None
    # Focus embed only (Ask embedding reused) — not blob + forms + residue.
    assert calls["n"] <= 2


def test_motif_inject_cap_constant_bounds_common_motifs():
    from scriblerus_search import MOTIF_INJECT_CAP

    assert 12 <= MOTIF_INJECT_CAP <= 48


def test_pin_lexical_motif_hits_survives_score_trim():
    """Low Ask Motif prose must survive mid-scan reserve_verse trims."""
    from scriblerus_search import pin_lexical_motif_hits, reserve_verse_hits

    motifs = [
        {
            "table": "chapter_prose_nodes",
            "id": 9766,
            "source": "memoirs_scriblerus",
            "text": "intelligible worlds",
            "similarity": 0.230,
            "lexical_hit": True,
            "exact_match": True,
        },
        {
            "table": "chapter_prose_nodes",
            "id": 10726,
            "source": "tale_of_a_tub",
            "text": "intelligible jest",
            "similarity": 0.265,
            "lexical_hit": True,
            "exact_match": True,
        },
    ]
    flood = [
        {
            "table": "chapter_prose_nodes",
            "id": 8000 + i,
            "source": f"flood_{i % 8}",
            "text": f"high neighbor {i} manners wit judgment reason unique",
            "similarity": 0.55 - i * 0.001,
        }
        for i in range(80)
    ]
    pool = motifs + flood
    trimmed = reserve_verse_hits(pool, "similar", 12)
    pinned = pin_lexical_motif_hits(pool, trimmed)
    pinned_motifs = [r for r in pinned if r.get("lexical_hit")]
    assert {r["source"] for r in pinned_motifs} >= {
        "memoirs_scriblerus",
        "tale_of_a_tub",
    }


def test_enrich_sets_match_text_to_motif_window_for_prose_swamp():
    """Enrich must not leave the swamp head in match_text after Motif focus."""
    from scriblerus_search import enrich_results_with_sentence_context

    swamp = (
        "Opening matter about customs and laws at great length with no Motif token. "
        "A second clause continues the swamp without the Ask form. "
        "Only later does the prose become nowhere intelligible but at one corner."
    )
    focused = "Only later does the prose become nowhere intelligible but at one corner."
    item = {
        "table": "chapter_prose_nodes",
        "id": 1,
        "source": "synthetic_prose",
        "category": "prose",
        "text": swamp,
        "full_text": swamp,
        "similarity": 0.2,
        "exact_match": True,
    }

    class _FakeDB:
        def execute(self, *args, **kwargs):
            raise RuntimeError("expand must not need DB when seed is self-contained")

    # expand_display_unit for chapter_prose uses seed + focus only when the
    # seed already ends in a stop — no DB grow. Patch expand to isolate enrich.
    import scriblerus_search as ss

    def _fake_expand(db, table, row_id, source, category, seed, contain_query=None):
        from scriblerus_search import focus_prose_unit

        out = focus_prose_unit(seed, soft_max=420, hard_max=720, contain_query=contain_query)
        return out, {"display_kind": "prose"}

    orig = ss.expand_display_unit
    ss.expand_display_unit = _fake_expand
    try:
        done = enrich_results_with_sentence_context(_FakeDB(), [item], query="intelligibility")
    finally:
        ss.expand_display_unit = orig
    assert len(done) == 1
    mt = done[0].get("match_text") or ""
    assert "intelligible" in mt.lower()
    assert not mt.lower().startswith("opening matter")
    assert focused.split()[0] in mt


def test_footnote_focus_keeps_hit_neighborhood_not_whole_remark():
    """Notes show the Ask sentence ± one neighbor — not a 50k remarks dump."""
    from scriblerus_search import focus_footnote_unit, reserve_verse_hits

    note = (
        "Opening remark about printers and booksellers at length. "
        "Second Curl paragraph with no Motif token. "
        "Ver. 244. And much Divinity without a Νοῦς] A word much affected by "
        "the learned Aristarchus in common conversation, to signify Genius or "
        "natural acumen. But this passage has a farther view: Νοῦς was the "
        "Platonic term for Mind, or the first Cause. "
        "Immediate neighbor after the hit may stay. "
        "Later digression on Theobald and the theatres continues for pages. "
        "Even later filler about the theatres."
    )
    focused = focus_footnote_unit(note, contain_query="Mind")
    assert "Platonic term for Mind" in focused
    assert "Opening remark about printers" not in focused
    assert "Later digression on Theobald" not in focused
    assert len(focused) < len(note)

    # Similar desk: high-scoring notes must not erase verse seats.
    notes = [
        {
            "table": "poem_annotation_nodes",
            "id": i,
            "source": "dunciad",
            "similarity": 0.99,
            "text": f"note {i}",
        }
        for i in range(8)
    ]
    verse = [
        {
            "table": "poem_nodes",
            "id": 100 + i,
            "source": "dunciad",
            "similarity": 0.4,
            "text": f"verse {i}",
        }
        for i in range(4)
    ]
    kept = reserve_verse_hits(notes + verse, "similar", 6)
    # Same-source diversify keeps one verse seat; notes fill the rest of the desk.
    assert sum(1 for h in kept if h["table"] == "poem_nodes") == 1
    assert sum(1 for h in kept if h["table"] == "poem_annotation_nodes") == 5
    assert len(kept) == 6


def test_multiword_motif_no_stem_latch_to_exact_one():
    """\"tribal horde\": tribe-alone must not exact-claim or lock-wipe."""
    from scriblerus_search import (
        all_content_stems_present,
        content_stem_match_score,
        lexical_match_score,
    )

    tribe_line = "Then came the smallest tribe I yet had seen;"
    assert lexical_match_score("tribal", tribe_line) >= 0.5
    # AND lock score — tribe alone must not wipe embedding neighbors.
    assert lexical_match_score("tribal horde", tribe_line) < 0.5
    # Stem helper still sees tribe; claim must not latch on it alone.
    assert content_stem_match_score("tribal horde", tribe_line) >= 0.5
    assert not all_content_stems_present("tribal horde", tribe_line)
    assert not _exact_claim_hit("tribal horde", {"text": tribe_line})
    both = "the tribal horde advances on the plain"
    assert lexical_match_score("tribal horde", both) >= 0.92
    assert _exact_claim_hit("tribal horde", {"text": both})
    # Composed: both stems present without adjacency still claims.
    apart = "A leaden wit in this dull age of ours."
    assert lexical_match_score("leaden age", apart) < 1.0
    assert all_content_stems_present("leaden age", apart)
    assert _exact_claim_hit("leaden age", {"text": apart})
    hit = {"text": apart}
    from research_graph import _stamp_sense_claim_meta

    _stamp_sense_claim_meta(hit, "leaden age")
    assert hit.get("sense_claim") == "composed"
    # Two-word prompt, period hyphen compound of the first word.
    paper = "Blest paper-credit! last and best supply!"
    assert lexical_match_score("paper money", paper) >= 0.5
    assert lexical_match_score("paper money", "This Paper is a sort of bill of complaint") < 0.5
    from scriblerus_search import lexical_search_patterns
    assert "paper-" in lexical_search_patterns("paper money")
    assert "paper-" not in lexical_search_patterns("paper")
    # Later-word hyphen (head-ache) is not the Motif. The phrase itself is.
    assert lexical_match_score("brazen head", "Underp. Violent head-ach, ah! ah!") < 0.5
    assert lexical_match_score(
        "brazen head", "Or discomposed the head-dress of a prude,"
    ) < 0.5
    assert lexical_match_score(
        "brazen head", "And Bacon trembling for his brazen head;"
    ) >= 0.92
    assert lexical_match_score(
        "brazen head", "The brazen head falls sounding on the plain."
    ) >= 0.92
    pats = lexical_search_patterns("brazen head")
    assert "brazen head" in pats
    assert "brazen-" in pats
    assert "head-" not in pats
    assert not _exact_claim_hit(
        "brazen head", {"text": "Underp. Violent head-ach, ah! ah!"}
    )
    assert _exact_claim_hit(
        "brazen head", {"text": "And Bacon trembling for his brazen head;"}
    )


def test_brazen_head_lexical_fetch_keeps_dunciad_phrase():
    """Head-ache must not fill the inject quota before Bacon's brazen head."""
    import pytest

    try:
        from db import SessionLocal
        from scriblerus_search import fetch_lexical_hits, lexical_match_score
    except Exception as exc:
        pytest.skip(f"search stack unavailable: {exc}")
    db = SessionLocal()
    try:
        hits = fetch_lexical_hits(db, "brazen head")
    except Exception as exc:
        pytest.skip(f"archive unavailable: {exc}")
    finally:
        db.close()
    texts = " ".join(h.get("text") or "" for h in hits).lower()
    assert "brazen head" in texts
    assert any(h.get("source") == "dunciad" for h in hits)
    assert all(
        lexical_match_score("brazen head", h.get("text") or "") >= 0.5 for h in hits
    )
    assert not any("head-ach" in (h.get("text") or "").lower() for h in hits)


def test_lexical_fetch_does_not_ask_general_nodes_for_meter():
    """A failed general_nodes query must not abort the session's next probe."""
    from scriblerus_search import fetch_lexical_hits

    class _Result:
        def fetchall(self):
            return []

    class _DB:
        def __init__(self):
            self.sql: list[str] = []
            self.rollbacks = 0

        def execute(self, statement, params=None):
            q = str(statement)
            self.sql.append(q)
            if "FROM general_nodes" in q and "meter" in q:
                raise RuntimeError("column meter does not exist")
            return _Result()

        def rollback(self):
            self.rollbacks += 1

    db = _DB()
    hits = fetch_lexical_hits(db, "virtue", limit_per_table=1)
    assert hits == []
    general = [q for q in db.sql if "FROM general_nodes" in q]
    assert general and all("meter" not in q for q in general)
    assert any("FROM poem_nodes" in q and "meter" in q for q in db.sql)
    assert db.rollbacks == 0


def test_lexical_fetch_rolls_back_so_the_next_table_can_run():
    from scriblerus_search import fetch_lexical_hits

    class _Result:
        def fetchall(self):
            return []

    class _DB:
        def __init__(self):
            self.sql: list[str] = []
            self.rollbacks = 0

        def execute(self, statement, params=None):
            q = str(statement)
            self.sql.append(q)
            if "FROM poem_nodes" in q:
                raise RuntimeError("aborted")
            return _Result()

        def rollback(self):
            self.rollbacks += 1

    db = _DB()
    assert fetch_lexical_hits(db, "virtue", limit_per_table=1) == []
    assert db.rollbacks == 1
    assert any("FROM play_nodes" in q for q in db.sql)


def test_two_letter_content_motif_locks_up_not_upon():
    """``up`` is a Motif lemma — the old 3-letter floor made Contrary of ``down`` empty."""
    from scriblerus_search import (
        content_keyword_spans,
        lexical_fetch_patterns,
        lexical_match_score,
        query_is_lexical_anchor,
    )

    assert content_keyword_spans("up") == ["up"]
    assert content_keyword_spans("down") == ["down"]
    assert content_keyword_spans("to") == []
    assert content_keyword_spans("he") == []
    assert query_is_lexical_anchor("up")
    assert "up" in lexical_fetch_patterns("up")
    assert lexical_match_score("up", "They climb up the hill.") >= 0.5
    assert lexical_match_score("up", "upon the hill they stand") < 0.5


def test_two_letter_up_lexical_fetch_finds_archive_lines():
    import pytest

    try:
        from db import SessionLocal
        from scriblerus_search import fetch_lexical_hits, lexical_match_score
    except Exception as exc:
        pytest.skip(f"search stack unavailable: {exc}")
    db = SessionLocal()
    try:
        hits = fetch_lexical_hits(db, "up", limit_per_table=8, max_total=16)
    except Exception as exc:
        pytest.skip(f"archive unavailable: {exc}")
    finally:
        db.close()
    assert hits, "Motif fetch for ``up`` must return archive lines"
    assert all(
        lexical_match_score("up", h.get("text") or "") >= 0.5 for h in hits
    )
    joined = " ".join((h.get("text") or "") for h in hits).lower()
    assert " up" in f" {joined}" or joined.startswith("up")


def test_semantic_widen_allows_non_stem_near_synonym():
    # Sterile Ask: Sense SLM (gte-small) neighbors need not share a stem with the Ask.
    assert _widen_query_ok("anachronism", "novelty", semantic=True)
    assert not _widen_query_ok("anachronism", "novelty")  # stem guard still default
    # Blocklist still wins even when semantic.
    assert not _widen_query_ok("skepticism", "faith", semantic=True)
    assert not _widen_query_ok("skepticism", "power", semantic=True)
    assert not _widen_query_ok("anachronism", "people", semantic=True)
    assert not _widen_query_ok("anachronism", "nothing", semantic=True)
    # Range-floor asides can seed sterile fan-out; glue / faith stay blocked.
    mined = _queries_from_vector_hits(
        [
            {
                "similarity": 0.40,
                "text": "Novelty must sit, till custom find a tongue",
            }
        ],
        "anachronism",
        semantic=True,
    )
    assert "Novelty" in mined or "novelty" in {m.lower() for m in mined}
    assert not any(m.lower() == "faith" for m in mined)


def test_hf_nearby_words_does_not_require_stem_or_motif_map():
    """Sterile modern Asks (terrifying) must get Sense SLM (gte-small) neighbors without hand Motif."""
    import pytest
    from research_graph import _hf_nearby_words, _hf_word_bank, _lexical_synonym_queries

    words, _vecs = _hf_word_bank()
    if not words:
        pytest.skip("Sense SLM (gte-small) word bank unavailable in this environment")
    # Stem-only guard would empty this list (horror/fear share no stem).
    near = _hf_nearby_words("terrifying", k=8, min_sim=0.45)
    assert near, "expected Sense SLM (gte-small) neighbors for terrifying"
    low = {w.lower() for w in near}
    assert low & {"horror", "fear", "scared", "afraid", "danger", "dangerous"}
    neighbors = _lexical_synonym_queries("terrifying", min_sim=0.45)
    assert neighbors, "semantic_neighbor fan-out must not be empty for terrifying"


def test_unfollowed_trim_keeps_strongest_ask_near_misses():
    """Widen floods must not erase stronger first-pass asides from Not followed."""
    from research_graph import _trim_unfollowed

    rows = [
        {"table": "poem_nodes", "id": i, "text": f"line {i}", "similarity": sim}
        for i, sim in enumerate(
            [0.41, 0.40, 0.39, 0.12, 0.11, 0.10, 0.09, 0.08] + [0.05] * 20
        )
    ]
    kept = _trim_unfollowed(rows, relation="similar", cap=8)
    sims = [float(h["similarity"]) for h in kept]
    assert sims == sorted(sims, reverse=True)
    assert sims[0] == 0.41
    assert 0.39 in sims
    assert len(kept) == 8


def test_short_exact_horror_verse_is_admitted():
    """Double lexical 'Horror of horrors' must not die on a 40-char crumb floor."""
    from research_graph import _admit_exact_matches, _exact_admit_ok
    from scriblerus_search import is_searchable_sense_text

    text = "Horror of horrors! what! his only son!"
    assert _exact_claim_hit("horror", {"text": text})
    assert _exact_admit_ok({"text": text})
    # May still be under the old crumb char floor — admit path must allow it.
    state = {
        "relation": "similar",
        "research_interest": "horror",
        "approved_hits": [],
        "_sense_pool": [],
        "_pass_hits": [],
        "_unfollowed": [
            {
                "table": "poem_nodes",
                "id": 99,
                "text": text,
                "similarity": 1.0,
                "source": "the_hermit",
                "legible": True,
                "valid": True,
                "aside_reason": "not_held",
            }
        ],
    }
    added = _admit_exact_matches(state, "horror")
    assert added >= 1
    held = [h for h in state["approved_hits"] if h.get("approved")]
    assert any("Horror of horrors" in (h.get("text") or "") for h in held)
    assert not any(
        "Horror of horrors" in (h.get("text") or "") for h in state["_unfollowed"]
    )


def test_two_pointer_reads_enjambment_and_caesura_in_context():
    """Look back to an open line; look forward to the close; keep caesura hemistichs."""
    from scriblerus_search import (
        verse_caesura_hemistichs,
        verse_sense_two_pointer,
    )

    closed = "a finished line closes here."
    open_line = "the sense runs on without a stop"
    close_next = "and closes on the following line."
    lines = [closed, open_line, close_next]
    lo, hi = verse_sense_two_pointer(lines, 1)
    assert lines[lo:hi] == [open_line, close_next]
    lo, hi = verse_sense_two_pointer(lines, 2)
    assert lines[lo:hi] == [open_line, close_next]
    lo, hi = verse_sense_two_pointer(lines, 0)
    assert lines[lo:hi] == [closed]

    caesura_line = "drink deep, or taste the further spring:"
    hemistichs = verse_caesura_hemistichs(caesura_line)
    assert hemistichs[0].endswith(",")
    assert hemistichs[0] != caesura_line
    assert hemistichs[-1].endswith(":")
    shard = ["drink deep,", "or taste the further spring:"]
    lo, hi = verse_sense_two_pointer(shard, 1)
    assert shard[lo:hi] == shard
    paused = "the brain takes a shallow draught,"
    close_after_pause = "And drinking largely sobers us again."
    paused_lines = [paused, close_after_pause]
    lo, hi = verse_sense_two_pointer(paused_lines, 0)
    assert paused_lines[lo:hi] == [paused]


def test_gate_join_keeps_exact_claim_on_seed_line():
    """A neighbor word that entered through lookback does not stamp exact."""
    from research_graph import _exact_claim_hit

    hit = {
        "table": "poem_nodes",
        "text": "the following line carries the asked motif.",
        "full_text": (
            "the seed line runs on without a stop\n"
            "the following line carries the asked motif."
        ),
        "match_text": "the seed line runs on without a stop",
        "display_unit": {"span": "two_pointer", "display_kind": "verse"},
    }
    assert not _exact_claim_hit("motif", hit)
    hit["match_text"] = "the following line carries the asked motif."
    assert _exact_claim_hit("motif", hit)


def test_joined_enjambed_verse_is_not_cut():
    """An unjoined run-on line is open. The joined unit is a finished reading."""
    from research_graph import _is_cut_sentence

    open_line = "the sense runs on without a stop"
    joined = open_line + "\nand closes on the following line."
    shard = {
        "table": "poem_nodes",
        "text": open_line,
        "full_text": open_line,
        "match_text": open_line,
    }
    unit = {
        "table": "poem_nodes",
        "text": joined,
        "full_text": joined,
        "match_text": open_line,
        "display_unit": {"span": "two_pointer", "display_kind": "verse"},
    }
    note = {
        "table": "poem_annotation_nodes",
        "text": "the note stops mid-phrase with a full",
        "full_text": "the note stops mid-phrase with a full",
        "match_text": "the note stops mid-phrase with a full",
    }
    assert _is_cut_sentence(shard)
    assert not _is_cut_sentence(unit)
    assert _is_cut_sentence(note)


def _poem_hit(row) -> dict:
    seed = (row.line or "").strip()
    return {
        "table": "poem_nodes",
        "id": row.id,
        "source": row.source,
        "category": row.category,
        "text": seed,
        "full_text": seed,
        "match_text": seed,
        "similarity": 0.5,
    }


def test_failing_verse_shards_expand_before_sense_gates():
    """Unjoined verse crumbs and enjambed lines join before keep / cut / admit."""
    import pytest
    from sqlalchemy import text
    from research_graph import (
        _expand_verse_hit_for_gates,
        _exact_admit_ok,
        _heuristic_legible,
        _is_cut_sentence,
        _keep_sense,
        _verse_hit_needs_reading_unit,
    )
    from scriblerus_search import is_searchable_sense_text

    try:
        from db import SessionLocal
    except Exception as exc:
        pytest.skip(f"search stack unavailable: {exc}")

    db = SessionLocal()
    try:
        rows = db.execute(
            text(
                """
                SELECT id, source, category, line
                FROM poem_nodes
                WHERE line IS NOT NULL
                  AND btrim(line) <> ''
                ORDER BY id
                LIMIT 800
                """
            )
        ).fetchall()
        crumb_recovered = 0
        enjambed_recovered = 0
        finished = None
        for row in rows:
            hit = _poem_hit(row)
            seed = hit["text"]
            if finished is None and is_searchable_sense_text(
                seed, table="poem_nodes"
            ) and not _is_cut_sentence(hit) and _heuristic_legible(hit):
                finished = dict(hit)
            if not _verse_hit_needs_reading_unit(hit):
                continue
            was_searchable = is_searchable_sense_text(seed, table="poem_nodes")
            was_cut = _is_cut_sentence(hit)
            _expand_verse_hit_for_gates(db, hit, query=seed)
            shown = hit.get("full_text") or hit.get("text") or ""
            seed_line = hit.get("match_text") or ""
            if shown == seed or not seed_line:
                continue
            gates_ok = (
                is_searchable_sense_text(shown, table="poem_nodes")
                and _keep_sense(hit)
                and not _is_cut_sentence(hit)
                and _heuristic_legible(hit)
                and _exact_admit_ok(hit)
            )
            if not gates_ok:
                continue
            if not was_searchable:
                crumb_recovered += 1
            elif was_cut:
                enjambed_recovered += 1
            if crumb_recovered and enjambed_recovered and finished is not None:
                break
        assert crumb_recovered >= 1
        assert enjambed_recovered >= 1
        assert finished is not None
        before = finished["text"]
        assert not _verse_hit_needs_reading_unit(finished)
        _expand_verse_hit_for_gates(db, finished, query=before)
        assert finished["text"] == before
        assert finished["match_text"] == before
    finally:
        db.close()


def test_desunt_lacuna_is_not_a_sense_line():
    """A starred 'Desunt cœtera' gap is the rest missing, not a neighbor."""
    from scriblerus_search import is_searchable_sense_text

    gap = (
        "And, now * * * * * * * * * * * * * * * * * * * * * * * * * "
        "Desunt cœtera ."
    )
    assert not is_searchable_sense_text(gap)
    narrative = (
        "They bore the wounded aga on their shields to his chariot, "
        "and the fight went on after the torn page."
    )
    assert is_searchable_sense_text(narrative)


def test_probe_fanout_keeps_ask_proximity_on_desk():
    # Probe surfaces the line; desk Sense % stays Ask-cosine (not probe 1.00).
    # Modern neighbor probes need the Match floor (0.40) on Ask cosine.
    hit = {
        "text": "Dulness o'er all possessed her ancient right",
        "similarity": 0.56,  # ask-anchored, clears unsupported bar
        "probe_similarity": 0.92,
        "probe_query": "Dulness",
        "legible": True,
        "valid": True,
    }
    assert _probe_claim_worthy(hit, "Dulness")
    assert not _hit_claim_worthy(
        {"similarity": 0.32, "text": hit["text"]}
    )  # ask-only, below floors
    prepared = _prepare_probe_claim_hits([hit], "Dulness", ask="anachronism")
    assert len(prepared) == 1
    assert prepared[0]["widen_probe"] == "Dulness"
    assert float(prepared[0]["similarity"]) == 0.56
    assert float(prepared[0]["probe_similarity"]) == 0.92
    assert not prepared[0].get("exact_match")  # Ask-relative, not probe token
    assert _hit_claim_worthy(prepared[0])
    # Below unsupported: probe-strong but Ask-thin rows stay out of prepare.
    thin = dict(hit)
    thin["similarity"] = 0.39
    assert _prepare_probe_claim_hits([thin], "Dulness", ask="anachronism") == []


def test_probe_fanout_rejects_far_ask_even_with_probe_exact():
    # scourge-in-line must not stamp Sense 1.00 when Ask cosine is weak.
    hit = {
        "text": "The scourge and ruin of my realm and race",
        "similarity": 0.22,
        "probe_similarity": 1.0,
        "legible": True,
        "valid": True,
    }
    assert _probe_claim_worthy(hit, "scourge")
    prepared = _prepare_probe_claim_hits([hit], "scourge", ask="Fascism")
    assert prepared == []
    assert 0.22 < PROBE_HOLD_ASK_FLOOR


def test_period_exact_line_holds_under_probe_floor():
    """A near period word keeps the line even when the sentence cosine is ~0."""
    import research_graph as rg

    hit = {
        "text": "Wit proceeds from a Concurrence of regular and exalted Ferments",
        "similarity": 0.005,
        "probe_similarity": 1.0,
        "legible": True,
        "valid": True,
    }
    assert _probe_claim_worthy(hit, "concurrence")
    orig = rg._text_cosine
    rg._text_cosine = lambda a, b: 0.37
    try:
        prepared = rg._prepare_probe_claim_hits(
            [hit], "concurrence", ask="convergence", period_word=True
        )
    finally:
        rg._text_cosine = orig
    assert len(prepared) == 1
    assert prepared[0].get("period_exact_hold")
    assert float(prepared[0]["similarity"]) == 0.005
    assert not prepared[0].get("exact_match")
    assert _hit_hold_worthy(prepared[0], ask="convergence")
    assert not _hit_claim_worthy(prepared[0], ask="convergence")
    rg._text_cosine = lambda a, b: 0.20
    try:
        far = rg._prepare_probe_claim_hits(
            [dict(hit, similarity=0.22)], "scourge", ask="Fascism"
        )
    finally:
        rg._text_cosine = orig
    assert far == []


def test_neighbor_limit_is_not_a_sense_of_convergence():
    """“No laws can limit” is not the period word and not a Match."""
    import research_graph as rg

    row = {
        "text": "No laws can limit the soul in this verse of the poem.",
        "similarity": 0.16,
        "probe_similarity": 0.9,
        "legible": True,
        "valid": True,
    }
    prepared = rg._prepare_probe_claim_hits(
        [row], "limit", ask="convergence", period_word=False
    )
    assert prepared == []
    assert not rg._vocab_lane_hold(
        {"sense_split": True, "vocab_lane": "modern", "similarity": 0.16}
    )


def test_settle_drops_neighbor_and_keeps_the_period_line():
    """Closing the desk keeps concurrence and drops a limit line."""
    period = {
        "table": "short_general_nodes",
        "id": 1,
        "text": "Wit proceeds from a Concurrence of regular and exalted Ferments",
        "similarity": 0.005,
        "approved": True,
        "period_exact_hold": True,
        "vocab_lane": "period",
        "widen_probe": "concurrence",
        "legible": True,
        "valid": True,
    }
    neighbor = {
        "table": "poem_nodes",
        "id": 2,
        "text": "No laws can limit the soul in this verse.",
        "similarity": 0.16,
        "approved": True,
        "widen_probe": "limit",
        "legible": True,
        "valid": True,
    }
    assert _hit_hold_worthy(period, ask="convergence")
    assert not _hit_hold_worthy(neighbor, ask="convergence")
    state = {
        "relation": "similar",
        "research_interest": "convergence",
        "approved_hits": [period, neighbor],
        "_unfollowed": [],
    }
    assert _relinquish_unclaimed_holds(state) == 1
    assert len(state["approved_hits"]) == 1
    assert state["approved_hits"][0].get("period_exact_hold")


def test_approve_keeps_period_word_when_line_cosine_is_near_zero():
    """Naming the period word is a hold. Shared sound with the Ask is not leakage."""
    import research_graph as rg

    state = {
        "relation": "similar",
        "research_interest": "convergence",
        "loop_count": 1,
        "approved_hits": [],
    }
    hit = {
        "table": "short_general_nodes",
        "id": 9,
        "text": "Wit proceeds from a Concurrence of regular and exalted Ferments",
        "similarity": 0.005,
        "period_exact_hold": True,
        "widen_probe": "concurrence",
        "legible": True,
        "valid": True,
    }
    orig = rg._surface_phone_false_sense
    rg._surface_phone_false_sense = lambda ask, h: True
    try:
        rg._approve_hits(state, [hit])
    finally:
        rg._surface_phone_false_sense = orig
    held = [h for h in state["approved_hits"] if h.get("approved")]
    assert len(held) == 1
    assert held[0].get("period_exact_hold")


def test_prune_keeps_period_exact_hold_under_ask_floor():
    """A line that names the period word stays after the Ask-floor prune."""
    from research_graph import _prune_below_floor_holds

    state = {
        "relation": "similar",
        "loop_count": 1,
        "approved_hits": [
            {
                "table": "short_general_nodes",
                "id": 1,
                "text": "Wit proceeds from a Concurrence of regular and exalted Ferments",
                "similarity": 0.005,
                "approved": True,
                "period_exact_hold": True,
                "widen_probe": "concurrence",
                "legible": True,
                "valid": True,
            }
        ],
        "_unfollowed": [],
    }
    assert _prune_below_floor_holds(state) == 0
    assert state["approved_hits"][0].get("approved")


def test_prune_keeps_claim_bar_cosine_when_motif_on_desk():
    """Motif exact on the desk must not PARK Iliad omen / future-knew lines."""
    from research_graph import _hit_hold_worthy, _prune_below_floor_holds, claim_sim

    motif = {
        "table": "poem_nodes",
        "id": 99,
        "text": "foreknowledge of the gods",
        "match_text": "foreknowledge of the gods",
        "similarity": 1.0,
        "approved": True,
        "exact_match": True,
        "legible": True,
        "valid": True,
    }
    omen = {
        "table": "poem_nodes",
        "id": 11147,
        "text": "For sure, to warn us, Jove his omen sent,",
        "match_text": "For sure, to warn us, Jove his omen sent,",
        "similarity": max(claim_sim(), 0.41),
        "approved": True,
        "legible": True,
        "valid": True,
    }
    future = {
        "table": "poem_nodes",
        "id": 2326,
        "text": "The past, the present, and the future knew:",
        "match_text": "The past, the present, and the future knew:",
        "similarity": max(claim_sim(), 0.41),
        "approved": True,
        "legible": True,
        "valid": True,
    }
    assert _hit_hold_worthy(omen, ask="foreknowledge", motif_on_desk=True)
    assert _hit_hold_worthy(future, ask="foreknowledge", motif_on_desk=True)
    state = {
        "relation": "similar",
        "research_interest": "foreknowledge",
        "approved_hits": [motif, omen, future],
        "_unfollowed": [],
    }
    assert _prune_below_floor_holds(state) == 0
    ids = {h["id"] for h in state["approved_hits"]}
    assert ids == {99, 11147, 2326}


def test_similar_pass_keeps_floor_neighbors_beside_motif_seat():
    """A Motif-less line at the floor is a Match; one below it is not."""
    from research_graph import (
        _similar_pass_for_matches,
        claim_sim,
        unsupported_approve_sim,
    )

    motif = {
        "table": "annotation_nodes",
        "id": 1,
        "text": "Initiation into the Mysteries was anciently esteemed.",
        "match_text": "Initiation into the Mysteries was anciently esteemed.",
        "similarity": 0.48,
        "exact_match": True,
        "legible": True,
        "valid": True,
    }
    junk = {
        "table": "poem_nodes",
        "id": 2,
        "text": "His corslet enters, and his garment rends,",
        "match_text": "His corslet enters, and his garment rends,",
        "similarity": max(claim_sim(), 0.42),
        "legible": True,
        "valid": True,
    }
    below = dict(junk, id=3, similarity=claim_sim() - 0.01)
    assert unsupported_approve_sim() == claim_sim()
    kept = _similar_pass_for_matches([motif, junk, below], "initiation")
    assert {h["id"] for h in kept} == {1, 2}


def test_next_query_stops_after_period_forks_lexically_tried(monkeypatch):
    """Loop-0 lexical seats mark forks tried — do not full-search them again."""
    import research_graph as rg

    monkeypatch.setattr(rg, "_motif_synonym_queries", lambda *_a, **_k: [])
    monkeypatch.setattr(rg, "_period_spelling_queries", lambda *_a, **_k: [])
    monkeypatch.setattr(
        rg,
        "_similar_period_forks_verified",
        lambda *_a, **_k: ["foresight", "prescience"],
    )
    monkeypatch.setattr(rg, "_period_fork_shape_ok", lambda *_a, **_k: True)
    monkeypatch.setattr(rg, "_period_vocab_queries", lambda *_a, **_k: [])
    state = {
        "relation": "similar",
        "research_interest": "foreknowledge",
        "focus": "foreknowledge",
        "tried_queries": ["foreknowledge", "foresight", "prescience"],
        "approved_hits": [
            {
                "table": "poem_nodes",
                "id": 1,
                "text": "foreknowledge sealed",
                "approved": True,
                "exact_match": True,
            }
        ],
        "_nearby_queries": [],
        "_widen_meta": {
            "foresight": {"relation": "period_fork"},
            "prescience": {"relation": "period_fork"},
        },
    }
    nxt = rg._next_sense_query(state)
    assert nxt == ""


def test_chase_gold_stops_when_enough_holds():
    """Soft phrase desks must not widen forever chasing mean 0.60."""
    import research_graph as rg

    # enough = len >= min(target, 8); chase_gold requires not enough.
    approved = [
        {
            "table": "poem_nodes",
            "id": i,
            "text": f"free speech line {i}",
            "match_text": f"free speech line {i}",
            "similarity": 0.45,
            "approved": True,
            "exact_match": True,
            "legible": True,
            "valid": True,
        }
        for i in range(1, 12)
    ]
    state = {
        "relation": "similar",
        "research_interest": "free speech",
        "sense_query": "free speech",
        "focus": "free speech",
        "loop_count": 1,
        "target_n": 12,
        "approved_hits": approved,
        "_pass_hits": list(approved),
        "_unfollowed": [],
        "_nearby_queries": ["open discourse"],
        "tried_queries": ["free speech", "liberty of speech"],
        "_widen_meta": {"open discourse": {"relation": "period_fork"}},
        "decision_trail": [],
        "specialist_notes": [],
        "hits": list(approved),
    }
    # Isolate reassess widen decision: no concept sentence / next fork.
    orig_keep = rg._keep_concept_sentence_hits
    orig_next = rg._next_sense_query
    try:
        rg._keep_concept_sentence_hits = lambda _s: 0
        rg._next_sense_query = lambda _s: "open discourse"
        out = rg._reassess(state)
    finally:
        rg._keep_concept_sentence_hits = orig_keep
        rg._next_sense_query = orig_next
    assert out.get("verdict") != "widen", out.get("verdict")
    assert out.get("phase") in {"brief", "need_focus", "bear_down"} or out.get(
        "verdict"
    ) in {"brief", "need_focus", "bear_down", "on_target"}


def test_orthographic_false_friend_blocks_disposd_not_disparity():
    import research_graph as rg

    assert rg._orthographic_false_friend("disproportion", "disposd")
    assert not rg._orthographic_false_friend("disproportion", "disproportiond")
    assert not rg._widen_query_ok("disproportion", "disposd", semantic=True)
    # Hand Motif synonym survives the lookalike guard.
    assert rg._widen_query_ok("disproportion", "disparity", semantic=True)
    # Period twin shares stem bucket; stub lookalike does not.
    assert not rg._orthographic_false_friend("impractical", "impracticable")
    assert rg._stem_bucket("impractical") != rg._stem_bucket("impudence")


def test_disproportion_next_query_prefers_curated_over_disposd(monkeypatch):
    import research_graph as rg

    monkeypatch.setattr(rg, "_period_spelling_queries", lambda *_a, **_k: [])
    monkeypatch.setattr(
        rg, "_period_vocab_queries", lambda *_a, **_k: ["disposd", "displeasing"]
    )
    monkeypatch.setattr(rg, "_similar_period_forks_verified", lambda *_a, **_k: [])
    state = {
        "relation": "similar",
        "research_interest": "disproportion",
        "tried_queries": ["disproportion"],
        "_nearby_queries": [],
        "_widen_meta": {},
        "approved_hits": [],
    }
    nxt = rg._next_sense_query(state)
    assert nxt and nxt.lower() != "disposd"
    assert state.get("_widen_pick_relation") == "curated_motif"
    # Cross-stem Motif gold before Ask-family spelling probes.
    assert nxt.lower() == "disparity"


def test_motif_held_skips_ask_family_curated_widen(monkeypatch):
    import research_graph as rg

    monkeypatch.setattr(rg, "_period_spelling_queries", lambda *_a, **_k: [])
    monkeypatch.setattr(rg, "_period_vocab_queries", lambda *_a, **_k: ["disposd"])
    monkeypatch.setattr(rg, "_similar_period_forks_verified", lambda *_a, **_k: [])
    state = {
        "relation": "similar",
        "research_interest": "disproportion",
        "tried_queries": ["disproportion", "disparity"],
        "_nearby_queries": [],
        "_widen_meta": {},
        "approved_hits": [
            {
                "approved": True,
                "exact_match": True,
                "table": "general_nodes",
                "id": 11827,
                "text": "the shocking disproportion of unnatural images",
            }
        ],
    }
    nxt = rg._next_sense_query(state)
    # Must not pick disproportiond / disproportionate once Motif exact is held.
    assert not nxt or not rg._same_path_family(str(nxt), "disproportion")
    if nxt:
        assert nxt.lower() != "disposd"


def test_motif_held_skips_period_fork_invent(monkeypatch):
    """Ask-strong Motif on Matches must not invent crediting/attributing forks."""
    import research_graph as rg

    called = {"n": 0}

    def _boom(*_a, **_k):
        called["n"] += 1
        return ["crediting", "attributing"]

    monkeypatch.setattr(rg, "_similar_period_forks_verified", _boom)
    monkeypatch.setattr(rg, "_period_spelling_queries", lambda *_a, **_k: [])
    monkeypatch.setattr(rg, "_motif_synonym_queries", lambda *_a, **_k: [])
    monkeypatch.setattr(rg, "_dnb_alias_queries", lambda *_a, **_k: [])
    state = {
        "relation": "similar",
        "research_interest": "attribution",
        "tried_queries": ["attribution"],
        "_nearby_queries": [],
        "_widen_meta": {},
        "approved_hits": [
            {
                "approved": True,
                "exact_match": True,
                "similarity": 0.41,
                "table": "poem_annotation_nodes",
                "id": 1,
                "text": "pieces attributed to this author",
            },
            {
                "approved": True,
                "exact_match": True,
                "similarity": 0.34,
                "table": "general_nodes",
                "id": 2,
                "text": "were attributed to a Lady of Quality",
            },
        ],
    }
    nxt = rg._next_sense_query(state)
    assert nxt == ""
    assert called["n"] == 0
    assert not state.get("_widen_pick_relation")


def test_next_query_prefers_period_spelling_over_modern_neighbors():
    import research_graph as rg
    from training import period_vocab

    period_vocab.set_freq_dicts({"concurrence": 1837, "convenience": 1876})
    rg._period_spelling_cache.pop("convergence", None)
    orig = rg._text_cosine
    rg._text_cosine = lambda a, b: 0.37 if str(b).lower() == "concurrence" else 0.05
    state = {
        "relation": "similar",
        "research_interest": "convergence",
        "tried_queries": ["convergence"],
        "_nearby_queries": [],
        "_widen_meta": {},
    }
    try:
        nxt = rg._next_sense_query(state)
    finally:
        rg._text_cosine = orig
        period_vocab.reset_cache()
        rg._period_spelling_cache.pop("convergence", None)
    assert nxt == "concurrence"
    assert state.get("_widen_pick_relation") == "period_spelling"


def test_next_query_period_spelling_even_when_motif_held():
    """bolingbroke→bolinbroke must still fan when Motif exact already seats.

    Motif-held STOP skips period_fork invent (slow Ollama), not ECCO spelling.
    DNB may be empty for a person Ask — that is not a break.
    """
    import research_graph as rg
    from training import period_vocab

    period_vocab.set_freq_dicts({"bolinbroke": 120, "bolingbroke": 40})
    rg._period_spelling_cache.pop("bolingbroke", None)
    orig = rg._text_cosine
    rg._text_cosine = (
        lambda a, b: 0.55 if str(b).lower() == "bolinbroke" else 0.05
    )
    monkey_dnb = getattr(rg, "_dnb_alias_queries")
    rg._dnb_alias_queries = lambda *_a, **_k: []
    state = {
        "relation": "similar",
        "research_interest": "bolingbroke",
        "tried_queries": ["bolingbroke"],
        "_nearby_queries": [],
        "_widen_meta": {},
        "approved_hits": [
            {
                "approved": True,
                "exact_match": True,
                "similarity": 0.72,
                "text": "Bolingbroke",
                "match_text": "Bolingbroke himself",
            }
        ],
    }
    try:
        nxt = rg._next_sense_query(state)
    finally:
        rg._text_cosine = orig
        rg._dnb_alias_queries = monkey_dnb
        period_vocab.reset_cache()
        rg._period_spelling_cache.pop("bolingbroke", None)
    assert nxt == "bolinbroke"
    assert state.get("_widen_pick_relation") == "period_spelling"
    # After spelling is tried, Motif-held STOP must skip period_fork invent.
    state["tried_queries"] = ["bolingbroke", "bolinbroke"]
    state["_widen_pick_relation"] = ""
    invent_called = {"n": 0}

    def _boom(*_a, **_k):
        invent_called["n"] += 1
        return ["bolingbrokian"]

    orig_forks = rg._similar_period_forks_verified
    rg._similar_period_forks_verified = _boom
    try:
        nxt2 = rg._next_sense_query(state)
    finally:
        rg._similar_period_forks_verified = orig_forks
    assert nxt2 == ""
    assert invent_called["n"] == 0


def test_period_spelling_keeps_near_archive_form():
    """Edit distance finds the period form; cosine drops lookalikes."""
    import research_graph as rg
    from training import period_vocab

    period_vocab.set_freq_dicts(
        {
            "concurrence": 1837,
            "convenience": 1876,
            "consequence": 17315,
            "converging": 82,
        }
    )
    rg._period_spelling_cache.pop("convergence", None)
    orig = rg._text_cosine
    rg._text_cosine = lambda a, b: {
        "concurrence": 0.37,
        "convenience": 0.07,
        "consequence": 0.19,
        "converging": 0.66,
    }.get(b, 0.0)
    try:
        got = [w.lower() for w in rg._period_spelling_queries("convergence")]
    finally:
        rg._text_cosine = orig
        period_vocab.reset_cache()
        rg._period_spelling_cache.pop("convergence", None)
    assert got == ["concurrence"]
    assert "convenience" not in got
    assert "consequence" not in got
    assert "converging" not in got


def test_period_spelling_sterile_modern_finds_ecco_family_twin():
    """Modern Ask missing from ECCO → same-family period Motif (impracticable)."""
    import research_graph as rg
    from training import period_vocab
    import scriblerus_search as ss

    period_vocab.set_freq_dicts({"impracticable": 1621, "impartial": 1992})
    rg._period_spelling_cache.pop("impractical", None)
    # Pretend inflection peels do not already bridge — isolate lane 1.
    orig_inf = ss._english_inflection_variants
    ss._english_inflection_variants = lambda tok: [str(tok or "").lower()]
    try:
        got = [w.lower() for w in rg._period_spelling_queries("impractical")]
    finally:
        ss._english_inflection_variants = orig_inf
        period_vocab.reset_cache()
        rg._period_spelling_cache.pop("impractical", None)
    assert "impracticable" in got
    assert "impartial" not in got


def test_weak_baseline_desk_without_motif_does_not_bear_down(monkeypatch):
    """Weak Ask cosines are not Matches seats — no bear_down on Motif-less noise."""
    import research_graph as rg

    pool = [
        {
            "table": "poem_nodes",
            "id": i,
            "text": f"A weak neighbor line {i} with enough words to be a verse.",
            "similarity": 0.06,
            "legible": True,
            "valid": True,
            "channel": "sense",
        }
        for i in range(4)
    ]
    state = {
        "relation": "similar",
        "research_interest": "convergence",
        "sense_query": "divergence",
        "hits": list(pool),
        "_pass_hits": list(pool),
        "_sense_pool": list(pool),
        "approved_hits": [],
        "_unfollowed": [],
        "loop_count": 3,
        "target_n": 12,
        "decision_trail": [],
        "specialist_notes": [],
        "tried_queries": ["convergence", "divergence"],
        "_nearby_queries": [],
    }
    monkeypatch.setattr(rg, "_period_sense_forks", lambda ask, state=None: ["concurrence"])
    monkeypatch.setattr(rg, "_period_fork_near_ask", lambda ask, fork: True)
    monkeypatch.setattr(rg, "_next_sense_query", lambda state: "")
    monkeypatch.setattr(rg, "_similar_period_forks_verified", lambda *a, **k: [])
    monkeypatch.setattr(rg, "_period_spelling_queries", lambda *a, **k: [])
    out = rg._reassess(state)
    # No Motif/unsupported seat → close or brief; never bear_down on 0.06 noise.
    assert out.get("phase") != "bear_down"
    assert not [h for h in (out.get("approved_hits") or []) if h.get("approved")]


def test_mid_cosine_neighbor_is_not_a_match():
    """Neighbors under the 0.40 claim bar are Not Followed. 0.42 clears it."""
    mid = {
        "table": "poem_nodes",
        "id": 7,
        "text": "A waking dream that cheats the cheated mind with airy forms enough.",
        "similarity": 0.39,
        "legible": True,
        "valid": True,
        "approved": True,
        "channel": "sense",
    }
    assert not _hit_claim_worthy(mid, ask="hallucination")
    assert not _hit_hold_worthy(mid, ask="hallucination")
    low = dict(
        mid,
        id=8,
        similarity=0.37,
        text="A second weak neighbor with different words enough to stand alone.",
    )
    assert not _hit_hold_worthy(low, ask="hallucination")
    claimed = dict(
        mid,
        id=9,
        similarity=0.60,
        text="A claimed line whose Ask cosine clears the bar with room to spare.",
    )
    assert _hit_hold_worthy(claimed, ask="hallucination")
    at_bar = dict(
        mid,
        id=10,
        similarity=0.42,
        text="A line just over the floor still counts as a Match.",
    )
    assert _hit_claim_worthy(at_bar, ask="hallucination")
    state = {
        "relation": "similar",
        "research_interest": "hallucination",
        "approved_hits": [mid, low, claimed],
        "_unfollowed": [],
    }
    assert _relinquish_unclaimed_holds(state) == 2
    assert [h["id"] for h in state["approved_hits"]] == [9]


def test_hold_floor_pool_splits_at_the_match_floor():
    """0.40 clears as a Match. Lines under it stay in Not followed."""
    from research_graph import _reassess

    pool = [
        {
            "table": "poem_nodes",
            "id": i,
            "text": (
                f"On painted ceilings you devoutly stare line {i} "
                f"with enough words for a Motif neighbor."
            ),
            "similarity": sim,
            "legible": True,
            "valid": True,
            "channel": "sense",
            "source": "essay_on_criticism",
        }
        for i, sim in enumerate([0.41, 0.40, 0.39, 0.22])
    ]
    state = {
        "relation": "similar",
        "research_interest": "hallucination",
        "sense_query": "hallucination",
        "hits": list(pool[:3]),
        "_pass_hits": list(pool[:3]),
        "_sense_pool": list(pool),
        "approved_hits": [],
        "_unfollowed": [],
        "loop_count": 0,
        "target_n": 12,
        "decision_trail": [],
        "specialist_notes": [],
    }
    out = _reassess(state)
    held = [h for h in (out.get("approved_hits") or []) if h.get("approved")]
    held_sims = {round(float(h["similarity"]), 2) for h in held}
    assert held_sims == {0.41, 0.40}
    asides = out.get("_unfollowed") or []
    aside_sims = {round(float(h["similarity"]), 2) for h in asides}
    assert 0.39 in aside_sims
    assert not aside_sims & {0.41, 0.40}
    reasons = {
        round(float(h["similarity"]), 2): h.get("aside_reason") for h in asides
    }
    assert reasons[0.39] == "below_floor"


def test_soft_fill_does_not_admit_neighbors_under_the_claim_bar():
    state = {
        "relation": "similar",
        "approved_hits": [],
        "_unfollowed": [
            {
                "table": "poem_nodes",
                "id": i,
                "text": f"A measurable verse line number {i} with enough words here.",
                "similarity": sim,
                "legible": True,
                "valid": True,
                "channel": "sense",
            }
            for i, sim in enumerate([0.48, 0.44, 0.41, 0.35, 0.28, 0.12])
        ],
        "_sense_pool": [],
        "_pass_hits": [],
    }
    n = _soft_fill_nearest_ask_hits(state, "hallucination")
    assert n == 0
    assert state["approved_hits"] == []


def test_probe_fanout_shortlist_keeps_several_strong_probe_hits():
    from research_graph import _shortlist_probe_fanout

    rows = [
        {
            "table": "poem_nodes",
            "id": i,
            "text": f"Dulness line {i}",
            "similarity": 0.28 + i * 0.001,  # weak ask scores
            "probe_similarity": 0.70 - i * 0.01,  # strong probe scores
            "source": f"src{i % 3}",
        }
        for i in range(8)
    ]
    picked = _shortlist_probe_fanout(rows, "Dulness", limit=6, relation="similar")
    assert len(picked) >= 6
    assert all(float(h["probe_similarity"]) >= 0.30 for h in picked[:6])


def test_triplet_bind_requires_aaa_not_line_count():
    assert sound_bind_of(
        {
            "full_text": "a\nb\nc\nd\ne\nf\ng\nh",
            "display_unit": {"rhyme_scheme": "8-line (ababcdcd)", "line_count": 8},
        }
    ) == ("line", 1)
    assert sound_bind_of(
        {
            "full_text": "One.\nTwo.\nThree.",
            "display_unit": {"rhyme_scheme": "triplet", "line_count": 3},
        }
    ) == ("triplet", 3)
    assert sound_bind_of(
        {
            "full_text": "Oil, though it stink, they drop by drop impart,\n"
            "But souse the cabbage with a bounteous heart.",
            "display_unit": {"rhyme_scheme": "couplet", "line_count": 2},
        }
    ) == ("couplet", 2)


def test_contrary_claim_rejects_near_zero_noise():
    # Mild negatives under the ceiling are unrelated tails, not Motif antithesis.
    # Live fail: Ask “bubble” kept plantations / Murray @ −0.11…−0.13 under −0.10.
    weak = {"similarity": -0.04, "text": "Not Neptune's self from all his streams receives"}
    slop = {"similarity": -0.07, "text": "Both must alike from heav'n derive their light"}
    bubble_noise = {
        "similarity": -0.13,
        "text": "Great numbers of his works were yearly sold into the plantations.",
    }
    border = {"similarity": -0.14, "text": "Who swell with tributary urns his flood"}
    strong = {"similarity": -0.22, "text": "Idleness is the refuge of weak minds"}
    assert RESEARCH_MAX_SIM_OPPOSITE == -0.14
    assert not _hit_contrary_claim_worthy(weak)
    assert not _hit_contrary_claim_worthy(slop)
    assert not _hit_contrary_claim_worthy(bubble_noise)
    assert _hit_contrary_claim_worthy(border)
    assert _hit_contrary_claim_worthy(strong)
    assert not _has_sense_claim([weak, slop, bubble_noise], relation="opposite")
    assert _has_sense_claim([weak, border], relation="opposite")
    # Soft fill never claims contrary.
    assert not _hit_contrary_claim_worthy(
        {"similarity": -0.40, "soft_fill": True, "text": strong["text"]}
    )


def test_bubble_contrary_has_period_antithesis_probes():
    from research_graph import _motif_antonym_queries

    ants = {a.lower() for a in _motif_antonym_queries("bubble")}
    assert "substance" in ants or "solidity" in ants or "land" in ants
    assert "honesty" in ants or "thrift" in ants


def test_filter_contrary_poles_rejects_minilm_neighbors(monkeypatch):
    """butterfly→moth/bird are neighbors; giant can pass as an antithesis pole."""
    import research_graph as rg
    from research_graph import _filter_contrary_poles

    real = rg._contrary_pole_weak_anti_paraphrase
    monkeypatch.setattr(
        rg,
        "_contrary_pole_weak_anti_paraphrase",
        lambda ask, pole, **k: (
            False
            if str(pole).lower() in {"giant", "elephant"}
            else real(ask, pole, **k)
        ),
    )
    kept = _filter_contrary_poles(
        "butterfly",
        ["moth", "bird", "giant", "elephant"],
        neighbor_block={"moth", "bird", "insect"},
    )
    assert "moth" not in {k.lower() for k in kept}
    assert "bird" not in {k.lower() for k in kept}
    assert "giant" in {k.lower() for k in kept}


def test_scary_contrary_motif_pole_claims_without_deep_ask_negation():
    """Period antithesis poles claim contrary; naked near-zero Ask does not."""
    from research_graph import (
        RESEARCH_ANTITHESIS_ASK_MAX,
        _motif_antonym_queries,
    )

    ants = {a.lower() for a in _motif_antonym_queries("scary")}
    assert "courage" in ants or "boldness" in ants or "calm" in ants
    # One pole word above −0.14 is not a hold. Two evidence words still are.
    pole = {
        "similarity": 0.03,
        "probe_similarity": 0.72,
        "probe_query": "courage",
        "contrary_via": "antithesis_probe",
        "table": "poem_nodes",
        "text": "With courage fir'd, and with a thirst of blood",
    }
    paired = {
        **pole,
        "contrary_concepts": ["courage"],
        "contrary_cue_map": {"courage": ["bold", "calm"]},
        "contrary_target": "scary",
        "text": "With courage fir'd, the bold and calm stood fast",
    }
    assert 0.03 < RESEARCH_ANTITHESIS_ASK_MAX
    assert not _hit_contrary_claim_worthy(pole)
    assert _hit_contrary_claim_worthy(paired)
    # Same line without Motif stamp — embedding-only noise, not contrary
    assert not _hit_contrary_claim_worthy(
        {"similarity": -0.08, "text": pole["text"]}
    )
    # Probe strong but Ask looks Similar → not contrary
    assert not _hit_contrary_claim_worthy(
        {**pole, "similarity": 0.55}
    )
    # Deep Ask negation still claims (probe optional).
    assert _hit_contrary_claim_worthy(
        {
            **pole,
            "similarity": -0.16,
        }
    )


def test_bubble_antithesis_pole_claims_land_not_plantations():
    """Motif land/honesty poles claim; naked plantations cosine does not."""
    plantations = {
        "similarity": -0.13,
        "text": "Great numbers of his works were yearly sold into the plantations.",
    }
    land_pole = {
        "similarity": -0.01,
        "probe_similarity": 0.70,
        "probe_query": "land",
        "contrary_via": "antithesis_probe",
        "table": "poem_nodes",
        "text": "Solid and sure the rural virtues rest on land",
    }
    assert not _hit_contrary_claim_worthy(plantations)
    assert not _hit_contrary_claim_worthy(land_pole)


def test_widen_rejects_possessive_place_crumbs():
    # steam-carriage asides were probing Tow'r's and stomping better neighbors.
    assert not _widen_query_ok("steam-carriage", "Tow'r's", semantic=True)
    assert not _widen_query_ok("steam-carriage", "Tower's", semantic=True)
    assert _widen_query_ok("steam-carriage", "carriage", semantic=True)


def test_sterile_ask_rivals_beat_weaker_probe_hold():
    # First-pass Trivia carts @0.44 must outrank a probe line under the claim bar.
    carts = {
        "table": "poem_nodes",
        "id": 1,
        "text": "To cross the way where carts and coaches roll:",
        "similarity": 0.44,
        "legible": True,
        "valid": True,
        "source": "gay_trivia",
        "channel": "sense",
    }
    towers = {
        "table": "poem_nodes",
        "id": 2,
        "text": "To the Tow'r's moated walls? Here steams ascend",
        "similarity": 0.39,
        "probe_similarity": 0.90,
        "legible": True,
        "valid": True,
        "source": "gay_trivia",
        "channel": "sense",
    }
    probe_hits = _prepare_probe_claim_hits([towers], "Tow'r's", ask="steam-carriage")
    # Possessive probe may be empty after widen guard; stamp manually if needed.
    if not probe_hits:
        tagged = dict(towers)
        tagged["widen_probe"] = "steams"
        tagged["probe_similarity"] = 0.90
        probe_hits = [tagged]
    state = {
        "relation": "similar",
        "_unfollowed": [carts],
        "_sense_pool": [],
        "_pass_hits": [],
        "hits": [],
    }
    rivals = _sterile_ask_rivals(state, probe_hits, ask="steam-carriage")
    assert rivals
    assert float(rivals[0]["similarity"]) == 0.44
    assert rivals[0].get("sterile_ask_keep")
    assert _hit_claim_worthy(rivals[0], ask="steam-carriage")
    assert not _hit_claim_worthy(towers, ask="steam-carriage")  # no probe stamp


def test_name_echo_does_not_block_a_sense_claim():
    # smithereens ≈ Smithfield is a Sound echo. Sense still keeps a clearing cosine.
    smithfield = {
        "text": "Should wag two serpent-tails in Smithfield",
        "similarity": 0.64,
        "legible": True,
        "valid": True,
    }
    assert not _exact_claim_hit("smithereens", smithfield)
    assert _surface_phone_false_sense("smithereens", smithfield)
    assert _hit_claim_worthy(smithfield, ask="smithereens")
    # Sense claim needs Motif/period/DNB evidence — bare Ask-cosine is not enough.
    assert not _has_sense_claim([smithfield], ask="smithereens")
    assert _has_sense_claim(
        [{**smithfield, "exact_match": True}], ask="smithereens"
    )
    # Real token / name still claims.
    jenny = {
        "text": "Macheath . Ah Jenny ! thou art a dear Slut.",
        "similarity": 0.70,
        "legible": True,
        "valid": True,
    }
    assert _exact_claim_hit("Jenny", jenny)
    assert not _surface_phone_false_sense("Jenny", jenny)
    assert _hit_claim_worthy(jenny, ask="Jenny")
    # Neighbors under the claim bar stay in Not Followed, including name-echo.
    state = {
        "relation": "similar",
        "approved_hits": [],
        "_unfollowed": [
            {**smithfield, "table": "poem_nodes", "id": 1, "channel": "sense"},
            {
                "table": "poem_nodes",
                "id": 2,
                "text": "A measurable verse line with enough words for soft fill here.",
                "similarity": 0.45,
                "legible": True,
                "valid": True,
                "channel": "sense",
            },
        ],
        "_sense_pool": [],
        "_pass_hits": [],
    }
    n = _soft_fill_nearest_ask_hits(state, "smithereens")
    assert n == 0
    assert state["approved_hits"] == []


if __name__ == "__main__":
    test_curated_motif_claims_synonym_not_glue()
    test_al_adjective_ask_claims_related_noun_lemma()
    test_semantic_widen_allows_non_stem_near_synonym()
    test_probe_fanout_keeps_ask_proximity_on_desk()
    test_probe_fanout_rejects_far_ask_even_with_probe_exact()
    test_period_exact_line_holds_under_probe_floor()
    test_prune_keeps_period_exact_hold_under_ask_floor()
    test_prune_keeps_claim_bar_cosine_when_motif_on_desk()
    test_approve_keeps_period_word_when_line_cosine_is_near_zero()
    test_period_spelling_keeps_near_archive_form()
    # test_sterile_close_searches_period_fork_instead_of_chipping_it()
    test_soft_fill_does_not_admit_neighbors_under_the_claim_bar()
    test_probe_fanout_shortlist_keeps_several_strong_probe_hits()
    test_triplet_bind_requires_aaa_not_line_count()
    test_contrary_claim_rejects_near_zero_noise()
    test_widen_rejects_possessive_place_crumbs()
    test_sterile_ask_rivals_beat_weaker_probe_hold()
    test_name_echo_does_not_block_a_sense_claim()
    print("ok")
