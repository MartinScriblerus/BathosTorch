# TOOL_METHODS

Running capture of how ScriblerBot actually works — Greimas UI, two engines, desk gold, Sound scoring, torch use, assessment. Not a wishlist. Not Research UI copy.

Last updated: 2026-10-02 (desk Intensity arch peak; scansion template-plus-desk-gate; inversion quiz still not built).

When a method changes, append or rewrite the relevant section here. Do not treat this file as gold for Sense or Sound scores.

---

## Stance

Pope: “The Sound must seem an Echo to the Sense.” Over this archive a token or Ask opens a **fan of senses**. Sound may echo one of them, fail to echo, or bridge to another. The product **marks** those cases. It does not collapse them into one number.

- **Sense** retrieves (MiniLM).
- **Sound** annotates and fans phonetically (CMUdict + desk).
- Do not fuse MiniLM with CMU. Do not average the two ranks. Do not treat Sound exams as Sense gold. Do not LLM-label desk JSONL.
- The **desk is the Sound model**. Dictionary stress is a word-level proposal; verse rhythm is what you mark.

Poetry here is built on **multiple meanings, tension, irony**. Those are what Ask is for (a fan, not a topic). Sound is how cadence locks, sits aside, or fails on that fan.

---

## Two engines

| Channel | Representation | Teacher | Live use |
|---|---|---|---|
| Sense | `all-MiniLM-L6-v2` in Postgres (`embedding`) | human Ask ↔ line (optional; stock MiniLM by default) | `POST /scriblerus/ask` → LangGraph retrieve |
| Sound | CMU ARPABET + `prosody_analyzer` features; optional ScansionDesk prior | desk links + feet | labels on Sense hits; Explore sound from a held line |

Torch is the MiniLM **runtime** (embed + cosine). It is not a second literary model.

---

## Greimas UI (Sense axes)

Research Ask is a **semiotic square**, not a chatbot:

- **S1 similar** — lines near the motif
- **S2 contrary** — lines near the opposite
- **~S1 orthogonal** — neither motif nor contrary

The square figure lives on the Ask desk (`InputArea`). Scope (Works) is a filter, not an axis.

Sound sits **on** those hits. It does not pick the axis. A later hop can still fan Sound neighbors from a held line (`sound_fanout`).

Catalog (shared IDs): `training/pipeline.py` `SEMIOTIC_AXES`. Dual composition policy: `training/dual_space.py`.

---

## Dual hops (product thesis)

Named operators, not a mixed embedding:

- `sense_retrieve(M, axis)` — MiniLM fan for motif M
- `sound_fanout(L, feature)` — phonetic neighbors of line L
- `echo_fit` — Sound(N≈L) and Sense(N still near L or M)
- `ironic_sound` — Sound(N≈L) but Sense distant (cadence without kinship)
- `bridge_out` — Sound(N≈L) and Sense opens a second motif
- `aside_unfollowed` — Sense opened the line; the graph dropped it (fork bait)

A letter that *sounds* like a couplet while *sensing* elsewhere is an irony/bridge event, not a bug.

Ollama, if used, is a **HUD only** (motif suggestions). It never writes gold.

---

## Create Data (ScansionDesk)

Human gold for Sound. Export JSONL (lines + links + figures). Unpaired scanned lines still count for the line exam.

**Line facts**

- Expected meter (iambic pentameter, etc.) and **feet** (iamb / trochee / spondee / pyrrhic / …). Substitutions you mark are real.
- **Run-on** (checkbox) and **caesura** (gap strength). Syntax / line-join. They do not enter the Sound partner quiz.
- **Intensity (contour)** — line-level, not a second stress mark:
  - whole line: level / rising (last foot more) / falling (first foot more)
  - split at a marked caesura: independently on each side
  - **arch**: click a word; the line rises to that word, then falls (`type: "arch"`, `peak_word`, `peak_text`). Click again to clear.
- Feminine ending = extra unstressed after the last ictus (line fact). Feminine rhyme is when that extra syllable also chimes (link).

**Sound links** (pairs)

- End-rhyme family: end / feminine / semi / slant / eye / identical / echo
- In-line family, **equal** measurements: internal rhyme, assonance, consonance
- Figures of speech (optional technique + comparison); not Sound@k gold

CMU may **propose** finer rhyme kinds; **Download proposed kinds** writes a new file. The upload stays as marked until you correct it on the desk.

---

## Sound scoring (what is measured)

`prosody_analyzer.phonetic_similarity` — parts, not a mystery blend:

- **End-rhyme** — last-word CMU rhyming-part
- **In-line sound** — equal mean of internal rhyme, stressed-vowel overlap (assonance), stressed-consonance
- **Shared phones** — bigrams, onset, bag, vowel, repeats, rare coverage
- **Unique rhythm** — shared *unusual* foot only. Two default iambic lines score 0.

**Spondee rule (desk wins)**

- A spondee you marked is a spondee.
- A CMU spondee you balanced back to the meter stays the meter.
- Live predictor: start from the marked meter; keep a CMU disagreement only where this form marks that type at that place (or followed that CMU guess often enough).
- Ranker feature `unique_rhythm` is that shared-unusual-beat score. It will look tiny on a **couplet** quiz, because most marked partners are two regular lines. That is a quiz-target fact, not a claim that variation does not matter.

**Four mix bars** (Calibrate) — how Sound attention splits after a fit: end-rhyme / in-line / shared phone / unique rhythm. Not a grade. Blank verse does not set the couplet mix.

**Linear Sound ranker** (`training/sound_ranker.py`) — numpy, not a MiniLM fine-tune. Contrasts marked partners vs same-poem non-partners. Sense Ask stays stock MiniLM.

**Chicago** — couplet-density / rarity prior for how common an end-chime is. Rarity, not mix gold. Method figures: Calibrate “Show” panels (`SoundMethodPriors`).

---

## Torch, training, what is *not* trained

| Piece | What torch/numpy does | What it does not do |
|---|---|---|
| MiniLM | `ml.embed` + cosine (`torch`) | Fine-tune on desk JSONL |
| Sense eval | self-retrieval, motif probes (`training/eval_sense.py`) | Sound labels as Sense qrels |
| Sound ranker | small linear fit (numpy) | Joint Sense+Sound optimization |
| Scansion prior | tables P(foot \| position, form) + follow rates | Neural meter tagger |
| Audio soft layer | catalogued, default off | Replace desk gold |

Pipeline order (`training/pipeline.py`): mark JSONL → optional phone annotate → pairs → Calibrate (Try quiz / Save mix) → Research reads **last saved** round. Try quiz does not persist.

Two specialties, kept separate if they ever grow: **prosody generalist** (desk sound pairs) vs **comparative matcher** (work / author affinity). Do not joint-opt by default.

---

## Assessment (Try quiz)

Each exam answers **one question**. Do not read one number as another.

**Couplet Sound (per poem)** — pool = every verse line in that poem.

1. Last-word **chime vs mute** — can the last phones tell a rhyming line from a non-rhyming line? (phonology / rhyme class)
2. **This pair among other chimes** — among last-word twins (dance / ants / France), can we pick the marked partner? That is not Sense and not “any rhyme.” Hidden gold (partner not in the pool) is skipped, not Recall=0.
3. Changing the four bars often does not reorder: end-rhyme phones already decide.

Milton (blank verse) is a **check**, not a couplet score — no end-rhyme gold.

**Dictionary vs desk (word)** — does CMU rhyming-part agree with a marked end-rhyme pair? Not retrieval.

**Line scansion** — expected meter vs CMU-as-scanner vs live predictor (template, then desk-gated word variation). Reports CMU proposals (spondee / trochee / pyrrhic) as followed vs kept-meter. Desk spondee remains gold.

**Stressed chime** — in-line marks vs stressed syllables vs sitting with a substitution. Description, not a hunter.

**Prosody features** — can end-rhyme / in-line / desk meter / every-CMU-spondee **rank** a marked partner? Measure ≠ hunt. In-line can be 0% at picking a partner while still being a real mark.

**Work kinship** — do Sound scores know the same work from other couplet works, and couplet from blank? Formal identity, not meaning.

**Save mix** — writes ranker + `scansion_prior.json`. Research Sound uses that until the next Save. Sense Ask unchanged.

---

## Research Ask (graph)

`research_graph.py`: intent → MiniLM search → language/topic/echo tags → reassess (widen / bear down / need focus) → citations as the product. No topic table. Next Sense query is mined from the last retrieve, then MiniLM-nearby words of the motif. The user’s Ask is the first query.

Sound revises the Sense list (couplet / triplet grouping, cadence lock or miss). It does not become the Sense score.

---

## Agreed, not built yet

Keep these here so they are not forgotten; they are not live methods:

- **Inversion exam** — “which other line shares this first-foot trochee / marked spondee?” Gold = desk feet. Separate from the couplet exam.
- **Demotion vector** — places you kept the iamb where CMU stomped (verse spine), plus real substitutions, plus contour/arch when marked.
- **Guessed maps on unmarked verse** in the same poem — look; not gold.
- **Cluster** by shared inversion + contour + in-line texture, then **read** Sense neighbors. Human join. Two engines.

---

## How to extend this file

Add a dated subsection when a quiz, desk mark, hop, or training piece changes behavior. If it is only an idea, put it under “Agreed, not built” or leave it out. Literary questions that are not yet a method stay out of this file.
