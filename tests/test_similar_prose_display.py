"""Similar desk stitches page-break Pope letter fragments at display time."""

from __future__ import annotations

from types import SimpleNamespace

import research_graph as rg
import scriblerus_search as ss


FRAGMENT = "uneasy with those which are not."
OPENER = (
    "I MAY with great Truth return your Speech, that I think of you daily; "
    "oftner indeed than is consistent with the character of a reasonable man; "
    "who is rather to make himself easy with the things and men that are about "
    "him, than"
)
RECORDS = [
    {
        "id": 9929,
        "source": "pope_letters",
        "category": "pope_letters",
        "text": OPENER,
    },
    {
        "id": 9930,
        "source": "pope_letters",
        "category": "pope_letters",
        "text": FRAGMENT,
    },
]


class _FakeResult:
    def __init__(self, rows):
        self.rows = rows

    def fetchall(self):
        return [SimpleNamespace(_mapping={"text": row["text"]}) for row in self.rows]

    def fetchone(self):
        if not self.rows:
            return None
        return SimpleNamespace(_mapping={"category": self.rows[0]["category"]})


class _FakeDb:
    def execute(self, statement, params):
        sql = str(statement)
        matches = [
            row
            for row in RECORDS
            if row["source"] == params.get("source")
            and (
                "category" not in params
                or row["category"] == params.get("category")
            )
        ]
        if "id < :id" in sql:
            matches = [row for row in matches if row["id"] < params["id"]]
            matches.sort(key=lambda row: row["id"], reverse=True)
        elif "id > :id" in sql:
            matches = [row for row in matches if row["id"] > params["id"]]
            matches.sort(key=lambda row: row["id"])
        else:
            matches = [row for row in matches if row["id"] == params.get("id")]
        return _FakeResult(matches[: params.get("lim", len(matches))])

    def close(self):
        return None


def test_similar_search_stitches_fragmented_prose_hit(monkeypatch):
    calls = []
    real_expand = ss.expand_display_unit

    def _spy_expand(*args, **kwargs):
        calls.append(args[2] if len(args) > 2 else kwargs.get("row_id"))
        return real_expand(*args, **kwargs)

    monkeypatch.setattr(ss, "expand_display_unit", _spy_expand)
    monkeypatch.setattr(ss, "_lexical_cache_for_table", lambda *a, **k: None)
    monkeypatch.setattr(
        "training.dual_space.annotate_sense_hits_with_sound",
        lambda ask, hits, relation="similar", score=True: hits,
    )

    import database

    monkeypatch.setattr(database, "SessionLocal", lambda: _FakeDb())

    state = {
        "relation": "similar",
        "research_interest": "unfamiliar",
        "sense_query": "unfamiliar",
        "approved_hits": [
            {
                "id": 9930,
                "table": "short_general_nodes",
                "source": "pope_letters",
                "category": "pope_letters",
                "text": FRAGMENT,
                "full_text": FRAGMENT,
                "match_text": FRAGMENT,
                "similarity": 0.42,
                "approved": True,
            }
        ],
    }
    snap = rg._snapshot("similar-prose", state)
    citation = snap["citations"][0]
    shown = citation.get("full_text") or citation.get("text") or ""

    assert calls == [9930]
    assert shown != FRAGMENT
    assert shown.startswith("I MAY with great Truth return your Speech")
    assert "uneasy with those which are not." in shown
    assert citation["similarity"] == 0.42
