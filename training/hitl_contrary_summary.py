"""Print what the Contrary HITL log holds so far.

    python -m training.hitl_contrary_summary

Per Ask: Keeps, Drops, reasons typed, runs logged, untouched foils (implicit
accepts). Warns when a held-out Ask (training/hitl_heldout_asks.txt) has any
steering events, since those must not be used for training.
"""

from __future__ import annotations

import sys

from training import hitl_contrary as hitl


def main() -> int:
    s = hitl.summarize()
    asks = s["asks"]
    if not asks:
        print("No events yet:", hitl.EVENTS_PATH)
        return 0
    print(f"{len(asks)} Ask(s) logged · {s['steered_asks']} steered (not held out) · "
          f"{s['heldout_listed']} held-out listed\n")
    head = f"{'Ask':<34} {'keep':>5} {'drop':>5} {'why':>4} {'runs':>5} {'untouched':>9}  note"
    print(head)
    print("-" * len(head))
    for key, a in sorted(asks.items()):
        note = "HELD OUT" if a["heldout"] else ""
        if a["heldout"] and (a["lock_in"] or a["kick_out"]):
            note = "HELD OUT but steered!"
        print(
            f"{(a['ask'] or key)[:34]:<34} {a['lock_in']:>5} {a['kick_out']:>5} "
            f"{a['reasons']:>4} {a['runs']:>5} {a['untouched']:>9}  {note}"
        )
    if s["heldout_leaks"]:
        print("\nWARNING: steering events on held-out Asks (exclude from training):")
        for k in s["heldout_leaks"]:
            print("  -", asks[k]["ask"] or k)
        return 1
    if not s["heldout_listed"]:
        print("\nNote: no held-out Asks listed in training/hitl_heldout_asks.txt yet.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
