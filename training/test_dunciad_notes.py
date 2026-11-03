import dunciad_notes as dn


def test_group_and_author():
    rows = [
        (1, 1, 5, "A note begins."),
        (2, 1, 5, "It continues. Scribl."),
        (3, 1, 6, "Other note."),
    ]
    out = dn.group_note_fragments(rows)
    assert len(out) == 2
    assert out[0][0:2] == (1, 5) and out[0][3] == "Scriblerus"
    assert out[1][3] is None
