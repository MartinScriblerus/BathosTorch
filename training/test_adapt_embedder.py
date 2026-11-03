from __future__ import annotations

from training.adapt_embedder import excluded, ngrams, passages_from_text, _words


def test_club_authors_and_club_titles_are_kept_out():
    assert excluded("Pope, Alexander, 1688-1744.", "Anything")
    assert excluded("Gay, John, 1685-1732.", "Fables")
    assert excluded("Anon.", "The Dunciad, in four books")
    assert not excluded("Johnson, Samuel, 1709-1784.", "The Rambler")
    # "gay" in a surname must not catch unrelated authors
    assert not excluded("Gaynor, Thomas", "A sermon")


def test_passages_are_paragraph_sized_and_skip_gaps_and_headings():
    para = " ".join(["The merchant considered the price of wool at market."] * 4)
    text = f"---\ntitle: x\n---\n\n# Heading\n\n{para}\n\nshort one.\n\n[…] {para}\n"
    got = list(passages_from_text(text))
    assert len(got) == 1
    assert 20 <= len(got[0].split()) <= 100
    assert "[" not in got[0]


def test_ngram_overlap_detects_a_shared_eight_word_run():
    pad = ngrams(_words("blest paper-credit last and best supply that lends corruption lighter wings"))
    hit = ngrams(_words("he wrote blest paper-credit last and best supply that lends corruption lighter"))
    miss = ngrams(_words("the merchants of the city agreed on nothing at all that week"))
    assert pad & hit
    assert not (pad & miss)
