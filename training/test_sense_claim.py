"""Sense claim: Ask + curated motifs; Triplet bind is aaa only."""

from __future__ import annotations

from research_graph import _exact_claim_hit, _widen_query_ok
from training.dual_space import sound_bind_of


def test_farts_claims_stink_dung_not_another():
    assert _exact_claim_hit("farts", {"text": "Imbibes new life, and scours and stinks along"})
    assert _exact_claim_hit("farts", {"text": "a vessel full of ordure in his left"})
    assert _exact_claim_hit("farts", {"text": "There was a cow-dung in the path"})
    assert not _exact_claim_hit(
        "farts", {"text": "Teach me to feel another's woe, To hide the fault I see"}
    )
    assert not _widen_query_ok("farts", "another")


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


if __name__ == "__main__":
    test_farts_claims_stink_dung_not_another()
    test_triplet_bind_requires_aaa_not_line_count()
    print("ok")
