# TOOL_METHODS

Running capture of how ScriblerBot actually works. Not Research UI copy. Not a wishlist.

Last updated: 2026-10-02 — Sound tape, shared-variation exam, poetic similarity on Explore-from-line. Intensity arch was already on the desk.

When a method changes, rewrite the relevant section. Do not treat this file as gold for scores.

---

## Under the hood (explain like I’m ten)

You have two flashlights, not one super-flashlight.

**Sense** is “what is this about?” It is MiniLM looking at meaning. Ask a motif, pick similar / contrary / neither (the Greimas square on the Research desk). That list is the fan of senses.

**Sound** is “how does this line *go*?” Beat, rhyme, mid-line cut, run-on, a crest on a word. The dictionary (CMU) knows how *words* are stressed. You, on the desk, know how the *verse* is stressed. When those disagree, you usually keep the verse. That is the spine.

We do not mash the two flashlights into one brightness. If cadence locks while the idea sits aside, that is interesting — we **label** it. We do not average it into a better meaning score.

A line is not one “atmosphere number.” Think of a **tape** running left to right (foot, then mid-line clause if you marked a caesura, then the line, then a run-on into the next). Down the tape sit parallel tracks:

1. the iambs you expected  
2. the breaks you allowed (trochee, spondee you marked, …)  
3. places the dictionary stomped and you kept the iamb  
4. intensity (level / rise / fall, or an **arch** peaking on one word)  
5. in-line chime (assonance, consonance, internal rhyme — equal)  
6. syntax joins (caesura, run-on)

**Poetic similarity** is: do two tapes share those tracks? Two regular couplet lines that only share “both iambic” score **zero** on unusual rhythm. Sharing a first-foot trochee, or sharing the places you refused a dictionary stomp, or sharing a run-on, *does* count.

Meter lets a line sit slightly off ordinary speech, so several spoken orders hover nearby; the beat then **narrows** which ones you hear. We do not score “how ambiguous.” We keep **boxes**: shared variation, shared spine, shared crest, shared join, carried chime, cadence-while-the-idea-pulls-aside. A box is a register you can find. Two boxes lighting together is tension.

The app never quotes that argument. Cards say things like “Shared variation” or “Couplet.”

---

## Stance

Pope: the Sound must *seem* an Echo to the Sense. Over this archive an Ask opens a **fan of senses**. Sound may echo one of them, fail, or bridge to another. The product marks those cases.

- Sense retrieves (MiniLM). Sound annotates and fans phonetically (CMU + desk).
- Do not fuse MiniLM with CMU. Do not average ranks. Do not treat Sound exams as Sense gold.
- The **desk is the Sound model.** Dictionary stress is a word-level proposal.

---

## Two engines

| Channel | Representation | Teacher | Live use |
|---|---|---|---|
| Sense | `all-MiniLM-L6-v2` in Postgres | optional Ask↔line; stock MiniLM by default | `POST /scriblerus/ask` |
| Sound | CMU ARPABET + tape + desk prior | ScansionDesk links and feet | labels on Sense hits; Explore sound from a held line |

Torch is MiniLM **runtime**. It is not a second literary model.

---

## Greimas UI (Sense axes)

Research Ask: **similar** / **contrary** / **orthogonal**. The square figure is on the Ask desk. Sound sits **on** those hits; it does not pick the axis.

`training/pipeline.py` `SEMIOTIC_AXES`. Dual policy: `training/dual_space.py`.

---

## Dual hops

- `echo_fit` — cadence locks with the Ask axis  
- `echo_contrary` — opposite idea, still sounds alike  
- `bridge_out` — idea sits aside, cadence still locks  
- `sense_only` / `muted_sound` — meaning without a lock  
- `aside_unfollowed` — Sense opened the line; the graph dropped it  

Ollama is a HUD only. It never writes gold.

---

## Create Data (ScansionDesk)

**Line facts:** expected meter, feet (your substitutions are real), run-on, caesura, feminine ending, **Intensity** (level / rising / falling; split at a caesura; **arch** = click a word so the line rises to it then falls). Intensity is not a second stress mark.

**Sound links:** end-rhyme family; in-line family (internal / assonance / consonance, equal). Figures optional.

Run-on and caesura do **not** enter the couplet-partner quiz. They **do** sit on the tape (syntax track).

---

## Sound scoring

`phonetic_similarity` still has end-rhyme, in-line equal-mean, shared phones, unique rhythm (shared *unusual* foot only).

**Spondee rule:** a spondee you marked is a spondee; a CMU spondee you balanced to the meter stays the meter. Live predictor = template, then a CMU disagreement only where this form marks that type at that place.

**Tape** (`training/sound_tape.py`): `line_tape` / `tape_overlap` / `poetic_similarity`. Explore-from-a-line blends **70% phonetic + 30% tape** when tape is non-zero. Ask Sense **order does not change**; boxes may appear on the card.

**Linear ranker** — numpy, couplet gold vs same-poem non-partners. Unique-rhythm weight stays tiny on a couplet quiz because most partners are two regular lines. That quiz is not the variation quiz.

**Chicago** — rarity of an end-chime, not mix gold.

---

## Assessment (Try quiz)

Each exam is one question.

1. **Couplet Sound** — chime vs mute in the whole poem; then this pair among other last-word chimes. Hidden gold is skipped, not a miss. Milton is a blank-verse check, not a couplet score.
2. **Dictionary vs desk (word)** — CMU rhyming-part vs marked end-rhyme.
3. **Line scansion** — always-iamb vs CMU-as-scanner vs live predictor. Desk spondee remains gold.
4. **Stressed chime** — in-line marks vs stress vs sitting with a substitution.
5. **Prosody features** — can end-rhyme / in-line / desk meter *rank* a marked partner?
6. **Shared variation (new)** — which other line shares this unusual foot? Gold = desk. Guessed maps on unmarked lines are in the pool, not gold.
7. **Work kinship** — same work vs other couplet works vs blank.

**Save mix** writes the ranker and the meter-and-words prior. Research uses the **last saved** round until you Save again. Try quiz does not persist.

---

## Torch / what is not trained

MiniLM is not fine-tuned on desk JSONL. Sound ranker is not a joint Sense+Sound net. Audio soft layer stays off.

---

## Research Ask (graph)

`research_graph.py`: MiniLM search → cards. Sound revises the list (couplet/triplet bind, cadence lock, tape boxes). It does not become the Sense score.

---

## Putting this build on the site

The UI and API must both be running **this code**. Old API + new UI will omit boxes; old UI + new API will still rank from-line with the tape but you will not see the labels.

1. **API** (repo root, venv on): restart `uvicorn main:app --reload` (or `./run_api.sh`). `training/sound_tape.py`, `scriblerus_sound.py`, and `training/dual_space.py` load at process start.
2. **Frontend:** `cd scribler-bot && npm run dev` (port 3000). Hard-refresh if Intensity/arch or Calibrate copy looks stale. Build stamp on Calibrate: `0.3.5-sound-tape`.
3. **Desk gold into live Sound:** Create Data → export JSONL → Calibrate → **Try quiz** (read the new “Shared variation” exam) → **Save mix** if you want this file’s prior and ranker in Research. Until Save, Research still uses the previous round.
4. **See the tape working:** Research Ask as usual (Sense order unchanged). Cards may show a gold line of box labels. **Explore sound** on a verse card ranks neighbors with phonetic + tape; `#n` is still Sound, not Sense. `tape 0.xx` in the small score row is the overlap.
5. **Intensity arch** is already on the desk (Intensity mode, click a word). Mark it if you want crests in the JSONL; the scanner reads contour when present. It does not need a re-scrape.
6. Do not re-embed MiniLM. Do not treat the new quiz as a couplet score.

---

## Still not a method (on purpose)

Clustering the whole corpus by tape and then reading Sense neighbors of each cluster — human join, not an auto-topic. No “ambiguity score.” No Empson (or anyone) quoted in the UI.

---

## How to extend this file

Dated rewrite when a quiz, desk mark, hop, or ranking piece changes. Ideas that are not live stay out or sit in “Still not a method.”
