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


def test_ver_marker_starts_a_new_note_under_one_line_number():
    import dunciad_notes as dn

    rows = [
        (0, 4, 0, "The Book has a long remark."),
        (1, 4, 0, "It goes on."),
        (2, 4, 0, "Ver. 55. Chromatic tortures] That species of music."),
        (3, 4, 0, "It was languid."),
        (4, 4, 0, "Ver . 71. Fame's posterior Trumpet] Her second mouth."),
    ]
    out = dn.group_note_fragments(rows)
    assert len(out) == 3
    assert out[1][2].startswith("Ver. 55. Chromatic") and "languid" in out[1][2]
    assert out[2][2].startswith("Ver . 71.")
