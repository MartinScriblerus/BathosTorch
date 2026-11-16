from wrapped_prose import join_wrapped_lines


def test_joins_wrapped_sentence():
    lines = [
        "whereas to a true satirist nothing is so",
        "odious as a libeller, for the same reason as to a man truly",
        "virtuous nothing is so hateful as a hypocrite.",
        "Uni aequus Virtuti atque ejus Amicis.",
    ]
    assert list(join_wrapped_lines(lines)) == [
        "whereas to a true satirist nothing is so odious as a libeller, "
        "for the same reason as to a man truly virtuous nothing is so hateful as a hypocrite.",
        "Uni aequus Virtuti atque ejus Amicis.",
    ]


def test_abbreviation_not_sentence_end_and_trailing_buffer():
    assert list(join_wrapped_lines(["versified by Dr.", "Donne at the desire", "of friends"])) == [
        "versified by Dr. Donne at the desire of friends"
    ]


def test_strip_note_markers():
    from text_clean import strip_note_markers

    assert strip_note_markers("authority of Horace [ 1 ] .") == "authority of Horace."
    assert strip_note_markers("an \"alacrity of sinking [ 2 ] ;\" and") == 'an "alacrity of sinking;" and'
    assert strip_note_markers("no marker here.") == "no marker here."
