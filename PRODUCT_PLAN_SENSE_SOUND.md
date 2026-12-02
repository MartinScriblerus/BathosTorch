# Product plan — Sense pad, sentence-sound, pandemonium

**Status:** design locks for product. Not live ranking code.  
**Last updated:** 2026-10-12  
**Near-term marking:** Dunciad Book 4 (Sense) + Essay on Man Epistle 2 (Sense).  
**Pointer from:** `TOOL_METHODS.md` (Sense@k pad / Worth next / Sense display units).

**Live product note:** Abbreviation periods (`cent.`, `Mr.`, …) are not verse Sense stops — see TOOL_METHODS **Sense display units**. Sir Balaam `cent. per cent.` must not amputate Echo cards.

This file keeps the plans that earned keep in design talk so they do not evaporate into chat.

---

## 1. Near-term human work (do this first)

| Work | Sense pad | Sound desk |
|---|---|---|
| **Dunciad Book 4** | Yes — verse gold + careful note handling | Later, same exact text when reusing one upload |
| **Essay on Man Epistle 2** | Yes — motif-rich Club verse | Later, same |
| Paradise Lost 2 | Only if lines are in the Club retrieve dump | Skip for Sense@k-on-Ask until in-corpus |

**Goal of this pass:** grow hermetic Sense gold toward pad quality gates (see `TOOL_METHODS.md` → Sense@k pad). Expert judgment lives in axis + unit + fan-out notes — not separate essay files.

**What the pad is:** Ask + Similar/Contrary + pasted passage + optional Club source. That record is durable. No annotator-facing train/test, “bridge words,” or private notes — not scientific join keys.

**Clarification:** ironic/earnest and work/play were **example Asks**, not pad metadata.

**Neither / orthogonal:** not a pad marking axis. Measure via constructed Sense@k negatives in eval. Research Ask may still retrieve on an orthogonal band as engineering.

**Marking checklist:** Ask · Similar/Contrary · paste passage · optional Club work from list.

Export for backup. One-poem desk attaches later (§3) — no Sense redo.

---

## 2. Architecture locks (Sound × Sense × form)

### Two flashlights, path composition (unchanged)

Sense (MiniLM) and Sound stay separate. Join at the **path** (hop labels), never one fused brightness. Pope’s echo only has force if it can fail.

### Sentence-sound (secondary Sound channel — planned, not built)

| Channel | Unit | Owns |
|---|---|---|
| **Sound-line** (live) | Poetic line + desk tape | Scansion, couplet Explore, end-rhyme *as structure*, Save-mix |
| **Sound-sentence** (planned) | Sentence = **period** | Transferable echoes: assonance, consonance, alliteration, stress clumps, soft near-rhyme — **including** terminal chime **without** line-end privilege |

**Enjambment:** heavily enjambed verse is **one sentence across lines** until a period (and kin). That is intentional — not a bug.

**End-rhyme:**

- **Line-demon** owns structural couplet rhyme on verse.  
- **Sentence-demon** may count terminal chime as *just another echo* among echoes — never as couplet structure.  
- Do not score structural rhyme twice; do not leave it in a gap.

### Pandemonium mapping (framing — ablate before rhetoric)

| Layer | Demons (examples) |
|---|---|
| **Data** | Cleaned tokens, phonemes, line boundaries, sentence (= period) boundaries |
| **Computational** | Sound-line features, Sound-sentence features, Sense embeddings, verse-vs-prose form detector — each emits its **own** score/rank |
| **Cognitive** | Per-passage aggregations (sound strength \| form; sense match \| form) |
| **Decision** | Rank fusion later (RRF is a simple default). Combine **ranks**, not raw scores — avoids loudest-wins |
| **Critic** | Diagnoses failure types (“top-10 are 90% verse,” “sound and sense disagree,” “flood of notes”) → reweight or rerun (Minsky move; Dulness / fool-line blocker) |

**Shouts are candidates, not truths.** Sentence-demon proposes; authority ratifies.

### Priority / veto (verse vs prose)

| Situation | Who leads | Other |
|---|---|---|
| Verse scansion / couplet Explore | **Line-demon** | Sentence-demon may propose kin |
| Verse ↔ prose Sound hop | **Sentence-demon only** | Line-demon **silent on prose** (no fake feet) |
| Prose ↔ prose | Sentence-demon | **Critic** is the vetoer (no line-demon here) |
| Glossary / `lemma: gloss` note shape | **Phrase / exact Sense matcher** | Not a Sound demon |

**Veto policy for science:** prefer **soft veto** (down-weight + log) over hard authority so ablation can test “was the noise right?” Hard line-veto can hide true sentence-sound wins.

**Fool-line rule:** do not let sentence-sound multiply weak prose/note hits into “many more” equals of a line-tape lock. Critic + form detector + phrase-matcher lane for notes.

### Ablation (ELI5 + plan)

**ELI5:** bake ranking with all parts; bake again leaving one part out each time. If nothing changes, that part was decoration. If it collapses, that part earned keep. Standard IR/ML term is **ablation** (informal “peel” is avoided in project docs).

**Sense Motif IR ablations (summary draft for edit pass):** RAG pipeline cuts (synonym invent · period pull · conceptual poles · window gen), subphase awareness, leave-one-out IR protocol — [`SENSE_IR_ABLATIONS.md`](SENSE_IR_ABLATIONS.md). Markers only while Contraries are marked; full-desk Asks ~4–5 min with Ollama. **C7:** Motif-surface polysemy (fair foil, wrong line use — e.g. `sedate`→`excited` / `excite attention`) — label asides for CE; Sense pad never ranks them — [`SENSE_IR_CHALLENGES.md`](SENSE_IR_CHALLENGES.md) C7.

**Configs to run (when gold + Sound channels exist):**

1. Sense-only (cosine / claim baseline)  
2. + Sound-line only  
3. + Sound-sentence only  
4. + both Sound channels  
5. Soft veto on vs off (line vs sentence disagreement)  
6. Critic on vs off  

Metric: Sense@k / MRR / form-mix diagnostics on **hand-labeled** pad (scholar-relevant passages). Ablate before claiming pandemonium in a paper.

---

## 3. Create Data: exact-text reuse (later — attach, don’t redo)

**Contract:** Sense pad JSONL is durable. The future one-poem desk **must not** force re-marking Sense. It loads a Club work, shows lines, and lets Sound marks land beside existing Sense gold for the same passage (match on normalized text + optional `source` / row id). Merge/export dual gold; bags can stay separate files.

**Now:** paste Club text; set **Club source** from the list (stable key). Skip free-text work aliases. Outside-Club examples are a general tool only — not Club Sense@k join keys.

---

## 4. Footnotes, notes, poem+apparatus — how it works *today*

### What the corpus already does

Dunciad (incl. Book 4) and Essay on Man are **already in Postgres** after dump/scrape — not a special Sense-pad ingest.

| Source key | Verse | Notes / apparatus |
|---|---|---|
| `dunciad` / `dunciad_book4` | `fourbk_dunciad.dunciad_poem` → `PoemNode` lines (book 4) | `dunciad_ftns`, `dunciad_ftns_remarks` → also stored as `PoemNode`-shaped rows (book + **cue line_number** + note body as `line`); summaries / appendices / 1743 paratext under `fourbk_dunciad.*` |
| `essay_on_man_1751` | Epistle verse lines | Warburton notes / appendix categories (`warburton_essay_on_man_notes`, …) — often `PoemAnnotationNode` path in scrapers |

Research scope lump **Dunciad** / **Essay on Man** (`literary_works.py`) includes poem **and** note categories under those works. So **footnotes are already Sense-retrievable rows** — MiniLM neighbors can be note bodies, not only verse.

Book 4 scraper (`scrapers.scraper_dunciad_book4`): Wikisource poem lines + `ol.references` footnotes parsed to ftns/remarks with line cues. Cache: `html_sources/dunciad_book4.html` (via `run_scrapers.py`).

### What Sense pad does *today* with footnotes

**Nothing automatic.** The pad does not pull poem/note structure from Postgres. You:

1. Find the passage (Research Match, or query DB, or edition that matches the dump),  
2. Paste into **Gold passage**,  
3. Label axis / unit / space / split,  
4. In **Note** or fan-out, say `form: verse` or `form: note` (and cue line if known).

Existing Sense **ranking** plan: glossary shapes (`some phrase: blah blah`) belong to **exact / phrase / motif claim**, not Sound — so note hits should be tagged as Sense apparatus, not sentence-sound gold, unless you deliberately want a Sound-prose test (rare for Variorum scholia).

### How to pull Dunciad 4 or EoM 2 for marking (practical)

**A. Research (preferred for exact Club text)**

1. Scope → Dunciad (or Essay on Man).  
2. Ask a motif; open Matches.  
3. Copy the **exact** line/sentence from the card into Sense pad.  
4. If the hit is a footnote body, mark `form: note` in the pad note field; prefer verse for Sound-transfer experiments.

**B. Confirm Book 4 / Epistle 2 are in your dump**

```bash
# from repo root, venv on — adjust if your SQL habits differ
psql -h localhost -U postgres -d postgres -c "
  SELECT category, book_number, COUNT(*)
  FROM poem_nodes
  WHERE source = 'dunciad' AND book_number = 4
  GROUP BY 1, 2
  ORDER BY 1;
"
```

EoM: filter `source = 'essay_on_man_1751'` (and epistle/book fields as stored). If Book 4 counts are empty, restore `backups/scriblerus-*.dump` or run `python run_scrapers.py dunciad_book4` then `python backfill_embeddings.py`.

**C. HTML cache (human reading, then match to Club string)**

- Dunciad 4: Wikisource / `html_sources/dunciad_book4.html`  
- EoM: `essay_on_man_1751` scrape cache  

Always reconcile to **DB/Match text** before gold — Wikisource cleanup may differ slightly from stored `line`.

### Footnote policy for this Sense pass

| Do | Don’t |
|---|---|
| Mark **verse** as primary Similar/Contrary/Orthogonal gold | Treat Variorum note floods as Sound gold |
| Tag note rows `form: note`; use for Sense/apparatus / Dulness-as-scholarship cases | Let note cosine redefine “poem Match” without a form label |
| Use phrase-shaped notes as **exact/phrase** exemplars in fan-out | Build a separate footnote Sound tool |
| Keep long note paragraphs as `unit: sentence` or `paragraph` | Pretend note bodies have scansion |

**Critic (planned):** “top-10 are 90% notes” is exactly the Dunciad failure mode the critic node should diagnose.

---

## 5. Sense pad clarity (UI polish — when greenlit)

Make the marker unmistakable before pandemonium build:

- Axis copy: Similar / Contrary / Orthogonal with one-line hints  
- Unit: line vs sentence (= period; enjambment OK)  
- Optional **form** field: `verse` \| `prose` \| `note` (today: use Note/fan-out until wired)  
- Shared vs local strip + quality gates (already live)  
- Work title: e.g. `Dunciad 4` / `EoM Epistle 2`

No sentence-sound / fusion code until pad gold + ablates earn it.

---

## 6. Phase order (product)

1. **Done (pad):** Mark Sense on Dunciad 4 + EoM 2; promote `sense_pad.jsonl`; paper gate cleared.  
2. **Soon (small):** Sense pad clarity + optional `form` field; document footnote tagging in UI.  
3. **Now:** Hermetic Sense@k — CLI + **Check Sense** UI (`POST /scriblerus/sense/pad-eval`); then Club-retrieve ablate on same Asks.  
4. **Then:** Sentence-sound feature recipe + soft veto + critic; ablate line / sentence / both.  
5. **Later:** Richer Figures once Sound Save-mix + Sense check both look trustworthy; one-text Create Data reuse; RRF only when separate ranks exist.  
6. **Not:** MiniLM fine-tune from a thin pad; MegaIndex; fake feet on prose; notes as Sound demons.

**Working checklist (hygiene + FT/calibrate + path labels + verse→prose lane):** [`SOUND_TODO.md`](SOUND_TODO.md).  
**Publishable IR legitimacy (baselines, agreement, fusion foil, standard terminology):** [`SANITY_LEGITIMACY_TODOS.md`](SANITY_LEGITIMACY_TODOS.md).

---

## 7. One-line motto

Verse and prose both have Sound; **scansion is line-primary; sentence-sound is the shared bridge; notes are Sense/phrase unless deliberately tagged otherwise; critics catch Dulness; ablates turn pandemonium into product evidence.**
