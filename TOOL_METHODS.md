# TOOL_METHODS

Running capture of how ScriblerBot actually works. Not Research UI copy. Not a wishlist.

Last updated: 2026-10-12 — Sense display: abbrev periods (`cent.`) are not verse stops; Sense pad + product plan.

When a method changes, rewrite the relevant section. Do not treat this file as gold for scores.

---

## Under the hood

You have two flashlights, not one super-flashlight.

**Sense** is “what is this about?” It is MiniLM looking at meaning. Ask a motif, pick similar / contrary / neither (the Greimas square on the Research desk). That list is the fan of senses.

**Sound** is “how does this line *go*?” Beat, rhyme, mid-line cut, run-on, a crest on a word. The dictionary (CMU) knows how *words* are stressed. You, on the desk, know how the *verse* is stressed. When those disagree, you usually keep the verse. That is the spine.

We do not mash the two flashlights into one brightness. If cadence locks while the idea sits aside, that is interesting — we **label** it. We do not average it into a better meaning score.

### Why separate retrieval works *together* better (the paradox)

Keeping Sense and Sound apart is what makes them valuable **as a pair**.

Pope: the Sound must *seem* an Echo to the Sense. That sentence only has force if “echo” can fail. If you fuse MiniLM with CMU into one brightness, every hop looks like mild similarity and you lose the literary cases the product is built to mark:

| Join | Needs two independent scores |
|---|---|
| **Echo** | Sense near Ask *and* Sound locks — couplet that fits the motif |
| **Irony / failed hop** | Strong Sound, weak Sense — Sound-only chiming without kinship |
| **Bridge** | Sense A → Sound-neighbor Z → Sense B — parallel meanings associated with same sound |
| **Sense-only / muted** | Meaning hit with no lock — still a Match |

**Compose at the path layer, not the score layer.** Ask retrieves by Sense; cards may show Sound boxes; Explore sound fans phonetic neighbors of a held line; Echo lens tags fit / irony / bridge. We never average ranks and never treat Sound@k as Sense gold. Policy and hop types live in `training/dual_space.py`.

That path layer is not one instinct that always fires (one similarity number). It notices *what kind of stuck or fit you are in* — echo, irony, bridge, muted — and selects a way to hop. A single fused “understanding” score would hide those cases.

The Club corpus is necessary (both hops land in the same archive) but not sufficient. Without separate engines, we only have a searchable dump. Without the desk gold, Sound collapses to “dictionary/parser says these lines are alike” — the failure mode when a Save-mix ranker floods Explore.

Training by Line Tape
While we are training by line, each line does not produce an “atmosphere number.” Think of a **tape** running left to right. Down the tape sit parallel tracks:

1. the iambs you expected  
2. the breaks you allowed (trochee, spondee etc.)  
3. places the dictionary stomped and user kept the iamb (where the in-line rising or falling scansion overrides CMU word-based scansion) 
4. intensity (level / rise / fall, or an **arch** peaking on one word)  
5. in-line chime (assonance, consonance, internal rhyme — equal)  
6. syntax joins (caesura, enjambment)

**Poetic similarity** is: do two tapes share those tracks? Two regular couplet lines that only share “both iambic” score **zero** on unusual rhythm. Sharing a first-foot trochee, or sharing the places you refused a dictionary stomp, or sharing a run-on, *does* count.

Meter lets a line sit slightly off ordinary speech, so several spoken orders hover nearby; the beat then **narrows** which ones you hear. We do not score “how ambiguous.” We keep **boxes**: shared variation, shared spine, shared crest, shared join, carried chime, cadence-while-the-idea-pulls-aside. A box is a register you can find. Two boxes lighting together is tension.

The app never quotes that argument. Cards say things like “Shared variation” or “Couplet.”

### Sound Pass A / Pass B (frame, then in-line evidence)

Assonance / consonance / internal marks are **not demoted as evidence** — they are demoted as *first admission*.

| Pass | Role | What counts |
|---|---|---|
| **A — frame** | Admit neighbors | End-rhyme, distinctive phone bags / bigrams, meter tape (breaks, demotions, joins). `defer_inline=True` so mid-line chime cannot open the door. |
| **B — in-line evidence** | Re-rank survivors only | Whole-line in-line chime on Explore (`training/sound_passes.py`). Desk **span** positions on Calibrate’s in-line quiz column. |

Explore-from-line: Pass A → phonetic floor → Pass B blend (~82% frame / ~18% in-line). Calibrate Save-mix weights still describe the four families; the *order of use* (frame first, mid-line among survivors) is the method.

### Design rhetoric (Pope-led — machinery you can already click)

**Essay on Man — why two engines and a desk**

Pope’s comet couplet (“Could he, whose rules the rapid comet bind, / Describe or fix one movement of his mind?”) is the brief against mind-as-magic: we map stars and still shrug at ordinary thought. This site takes the opposite of physics envy for “simple” mental acts — more structure, not one compact law. “You look and see what it is” and “I understood” hide the work; so does a single similarity rank. Sense, Sound, tape tracks, and hop labels refuse a fused Self-score: nothing inside the system both Means and Chimes for you in one brightness.

**Dissection is allowed.** Opening a couplet into feet and spans does not kill the verse; it is how the Club learns which mid-line and variation cues to wake later.

**How Sound is taught and ordered (product rules, not a borrowed agent ontology)**

1. **Desk as teacher** — marks install a *way of hearing*, not a full generative memory of the poem. Gold is recognition / expectation for quizzes and Save-mix, not “reproduce Pope.”
2. **Several representations** — Sense and Sound stay two flashlights; compose at the path (echo / irony / bridge), never one fused brightness.
3. **Default meter fades; marked differences remain** — “both iambic” ≈ 0 on unique rhythm; substitutions, refused CMU stomps, and in-line chimes are what higher ranks should speak of.
4. **Frame then in-line** — template meter and couplet end-chime first; assonance/consonance as Pass B among that neighborhood (see above).
5. **No compact universal scansion law** — CMU / Prosodic propose; desk gold teaches *this* archive’s hearing. Automatic parsers do not overwrite the lesson.
6. **Calibrate as credit-assignment** — Save-mix tells which Sound cues earned weight on your marks; it does not claim to have measured Beauty.

**Scholarly asides (not design drivers)**

- *Music, Mind, and Meaning* (Minsky, 1981) discusses listening as frame-and-difference in a musical register; cite if useful for adjacent reading. The site’s Pass A/B and tape rules are Club/desk machinery, not an implementation of that essay.
- Early cybernetics / AI also sat with Pope — e.g. Warren McCulloch (*Embodiments of Mind*), Oliver Selfridge (“The Gardens of Learning,” opening with “Know then thyself…”), Gregory Bateson in the wider conversation around mind and pattern. Lineage color only; **not** a Sound scoring recipe.

**Hugh Kenner & Travesty (thematic overlap — not incorporated)**

Kenner & O’Rourke, “A Travesty Generator for Micros” (*BYTE*, Nov 1984): order-*n* character generation so every local pattern in the output occurred in a source text. It **emits** style-like nonsense without understanding meaning. Thematic cousin to Sound locking while Sense sits aside — but the **verb is generation**, not retrieval. This site finds and labels existing Club rows (Ask → Sound fan → hop types); it does not travesty-generate neighbors into Explore or Save-mix. Kenner’s wider criticism may matter for essays about Augustan style and machines as reading aids; **nothing in Methods rose from Travesty into site design.** Keep any Travesty experiment hermetic if you ever build one.

**Held — poetry ↔ prose Sound:** Explore-from-line stays verse-only for now. A future prose *lane* (not a fused list) might reuse portable mid-line cues — assonance / consonance / punctuation-as-join — with scale maps (line↔sentence, couplet/stanza↔paragraph) instead of iambic frame admission. No implementation until that lane cannot break verse Pass A/B or Save-mix.

### Design validation (claims → this implementation)

We do **not** attribute ARPABET mixes, MiniLM, or Save-mix percents to any theorist. We do claim the following product rules are *operational* here, and we keep tests so those claims hold when the code moves:

| Claim | Behavior under test | Where |
|---|---|---|
| Several representations / path-layer hops | Named hops (echo_fit, bridge_out, sense_only); strong Sound + weak Sense ≠ echo_similar | `training/test_design_invariants.py` |
| Default meter fades; differences remain | Two unmarked regular iambs → inversion 0; shared trochee beats regular peer | same + `test_sound_tape.py` |
| Frame then in-line | `defer_inline` Pass A; Pass B reorders survivors only | same + `test_sound_passes.py` |
| Desk spans as in-line gold | Span-aware partner ranking on Calibrate exam | `test_scansion.py` |

**Eval suite (report-only — does not change live Ask / Explore / Save-mix)** — `training/eval_design.py`:

| Question | Method | Headline |
|---|---|---|
| **Merge** | Late fusion (`fuse_ranks` after separate Sense/Sound ranks) vs early foil (one Sense+Sound score per candidate) | Path composition / late merge is the product claim |
| **Layers** | Leave-one-track-out on tape poetic blend (inversion, demotion, contour, syntax, inline) | Which tracks carry score on a pair (control) |
| **Order / weight** | Pass B β sensitivity (0 → live 0.18 → 0.5 → 1) among Pass A survivors | Frame-then-inline order as a result |
| **Variation control** | Essay on Criticism micro-set (ten low words / Ajax labour vs smooth control) | Author-labeled rhythm cases; layer quality control, not merge proof |

Run: `python -m pytest training/test_design_invariants.py training/test_sound_passes.py training/test_eval_design.py -q`

If a change breaks an invariant, either fix the code or rewrite the rhetoric — do not brand weights after a theorist. Live features are not removed by these ablations.

---

## Stance

Pope: the Sound must *seem* an Echo to the Sense. Over this archive an Ask opens a **fan of senses**. Sound may echo one of them, fail, or bridge to another. The product marks those cases. We map those joins as mechanics (two scores, named hops) rather than as one fused score that “just understands.”

- Sense retrieves (MiniLM). Sound annotates and fans phonetically (CMU + desk).
- Do not fuse MiniLM with CMU. Do not average ranks. Do not treat Sound exams as Sense gold.
- The **desk is the Sound model.** Dictionary stress is a word-level proposal. Prosodic (if wired) is another proposal — see **Vs Prosodic** and **Prosodic (optional double-check)**.
- **Club Sense stays one corpus.** Diachronic HF material may change *which probe* we try next; it must not collapse EEBO/ECCO/poetry dumps into the same nearest-neighbor index as Club lines.

---

## Two engines

| Channel | Representation | Teacher | Live use |
|---|---|---|---|
| Sense | `all-MiniLM-L6-v2` in Postgres | optional Ask↔line; stock MiniLM by default | `POST /scriblerus/ask` |
| Sound | CMU ARPABET + tape + desk prior | ScansionDesk links and feet | labels on Sense hits; Explore sound from a held line |

Torch is MiniLM **runtime**. It is not a second literary model.

---

## Datasets
### Live — Sense corpus (Matches)

| Dataset | Where | Role |
|---|---|---|
| **Scriblerus Club corpus** | Local Postgres (`poem_nodes`, `play_nodes`, `short_general_nodes`, `chapter_prose_nodes`, …); restore from `backups/*.dump` or scrape | **The Sense retrieve space**. MiniLM `embedding FLOAT[]` per row. Whose text: Pope, Club, and notes printed in the work — not later editors as final text. |
| **all-MiniLM-L6-v2** | HF `sentence-transformers/all-MiniLM-L6-v2` (local cache) | Query + row vectors; also MiniLM WordPiece neighbor bank for widen cousins. Not fine-tuned on desk JSONL. |

Club scrape sources (all → Postgres; see `literary_works.py` / `run_scrapers.py`): Volume One, Moral Essays, Elwin edition of Pope's early poems, Essay on Man, Dunciad (+ Book 4 / 1743), Iliad, letters, Miscellanies, Memoirs of Scriblerus, Peri Bathous, Tale of a Tub, Battle of the Books, Mechanical Operation, Gulliver, Beggar’s Opera, Three Hours, Parnell Hermit, Gay Trivia / Shepherd’s Week. Upstream HTML: Gutenberg, Wikisource, and TCP-ECCO Michigan snapshots under `html_sources/` (Michigan re-fetch is unreliable; keep the committed snapshots).

### Live — Sound

| Dataset | Where | Role |
|---|---|---|
| **CMU Pronouncing Dictionary** | `pronouncing` (API); `cmu-pronouncing-dictionary` (ScansionDesk) | Phones, rhyme parts, dictionary stress. |
| **Pyphen `en_US`** | pkg | Syllable fallback when CMU misses a word. |
| **Active Sound round** | `training/out/active_round.json` (+ round dirs) | Ranker weights / meter-and-words prior after Calibrate → **Save mix**. Try quiz does not persist. |
| **Chicago rhyme prior** | Built from `.pgold` → `training/out/chicago_rhyme_prior.json` | End-chime *rarity* class for Sound — not couplet mix gold. Default builders: pope + dryden + swift under `data/chicago_rhyme/`. |

### Live — Ask widen (probes only; not Matches)

Club retrieve stays one Postgres MiniLM call. These change **which Sense query** we try next and how the decision trail labels the edge.

| Dataset | Where | Role |
|---|---|---|
| **Hand motif map** | `_MOTIF_SYNONYMS` in `research_graph.py` | `curated_motif` — small period near-synonym lists for short Asks. Not WordNet. |
| **vintage-words (ECCO)** | HF `croqaz/vintage-words` → `words-v2/words-ECCO.json`; cache `data/period_vocab/` | `period_vocab` — frequency census (~18c print attestation). Primary gate: MiniLM neighbors ∩ high ECCO count. **Not** a passage index. |
| **vintage-words (EEBO)** | Same HF set → `words-v2/words-EEBO.json` | Secondary boost only (earlier trajectory). Not a separate live search. |
| **Aside mine + glue blocklist** | Hit / Not-followed lines; `_WIDEN_BLOCKLIST` | `aside_motif` — short motifs from weak neighbors; never faith dumps as probes. |
| **Ollama (optional)** | Local HTTP | Long-Ask motif compress; `period_fork` last resort; HUD chips. Never writes gold. |

Fetch period freqs once (gitignored JSON): `python -m training.period_vocab`. Ask-time code does **not** download (`ensure_cached(download=False)`). Without the cache, widen skips `period_vocab` and falls through to semantic cousins / asides / forks.

Gutenberg word freqs ship inside the vintage-words HF release; we **do not** load them. Passages from ECCO/EEBO/PULPO must not be dumped into the Club MiniLM index.

### Offline — build / train / eval

| Dataset | Where | Role |
|---|---|---|
| **HTML scrape cache** | `html_sources/` | Ingest only. |
| **NLTK punkt** | Auto via scrapers | Sentence split at scrape time. |
| **Chicago Rhyming Poetry Corpus** | `data/chicago_rhyme/*.pgold` | Build AA end-word pairs + rarity prior. pope / addison / shakespeare / milton / byron may sit on disk; not default live prior authors. |
| **ScansionDesk bag → JSONL** | Browser `localStorage` → export `corpus.jsonl` → `training/data/<round>/` | Desk gold for Sound calibrate / quizzes. |
| **Sense pad (shared + local)** | `sense_pad.jsonl` (repo root) + `scribler-bot/public/sense_pad.jsonl` (UI default); browser overlay for local growth | Hermetic Sense@k Ask↔passage gold (Similar / Contrary / Orthogonal). Not Save-mix. |
| **Sound / Sense pair JSONL** | `training/out/` (`sound_pairs`, `sense_pairs`, axes) | Sound@k, Sense@k, cross-eval. Sense pairs stay sparse until Sense pad / Keep-gold fills them. |
| **Sense feedback log** | `training/out/sense_feedback.jsonl` | Optional Ask↔line marks from Research — persist only; do not treat as pad gold without review. |
| **cmudict + g2p_en** | Fine-tune annotate path | Phone fill on desk JSONL (training), distinct from live `pronouncing`. |
| **prosody_seed JSONL** | repo sample | Pipeline demo only. |

### Present but not Ask

| Thing | Status |
|---|---|
| `chroma_db` / `ingest_chroma.py` | Unused alternate vectorstore. Do not treat as live Sense. |
| HF chat `/generate` router | Placeholder; not the Ask loop. |
| RiTa.js / WordNet / NLTK POS on context | Explicitly not ranking or Provide-context. |
| MacBERTh / historical BERT re-embed | Rejected: MLMs, not sentence retrievers; Ask is modern English against Augustan lines. |
| Audio / ASR soft layer | Axis sketched; off. |
| vintage-v2 / Formal_Poetry_Periodized / PULPO / PoeTree / `pre1600` / book-metadata | Candles for a *second* index later — see **Worth next**. Not live. |

---

## Sense display units (verse cards)

Ask Matches expand a verse hit to a **rhyme-period cell** (`expand_verse_rhyme_unit` in `scriblerus_search.py`): usually a couplet, then same-sound echo only while the cell is still open. A **strong stop** (`.?!` or closed-couplet `;:`) ends the span — that is what keeps Sir Plume from riding in after `perish all!`.

**Product rule — abbreviation periods are not stops.** Trailing `Mr.` / `Dr.` / `viz.` / `etc.` / `&c.` / **`cent.`** (as in Moral Essays Sir Balaam: *shower of cent. per cent.*) must not amputate the Echo card. Shared helper: `text_clean.ends_with_abbrev_period`. Used by:

| Path | Behavior |
|---|---|
| `_strong_verse_stop` | Abbrev `.` → keep growing / coalesce |
| `coalesce_verse_crumbs` | Join `…cent.` + `per cent.,` into one reading line |
| `clip_to_sentence_end` / `ensure_sentence_unit` | Skip abbrev dots when cutting prose |

Do **not** disable period-stops globally. Narrow abbrev list + crumb join is the product shape; add tokens when new false cuts appear in testing.

---

## Greimas UI (Sense axes)

Research Ask: **similar** / **contrary** / **orthogonal**. The square figure is on the Ask desk. Sound sits **on** those hits; it does not pick the axis.

Create Data → **Sense pad** marks the same three axes as hermetic gold (UI stores contrary as `opposite`, matching Research). Quality gates light when Similar / Contrary / Orthogonal counts and holdouts meet Method thresholds — see **Sense@k pad**.

`training/pipeline.py` `SEMIOTIC_AXES`. Dual policy: `training/dual_space.py`.

---

## Dual hops

- `echo_fit` — cadence locks with the Ask axis  
- `echo_contrary` — opposite idea, yet sounds alike  
- `bridge_out` — idea sits aside, yet cadence locks  
- `sense_only` — meaning without any cadence locks  
- `aside_unfollowed` — Sense opened the line; the graph dropped it  

Ollama is a HUD only. It never writes gold.

---

## Create Data

Two tabs in the Create Data workspace (`UIContainer`): **Sound desk** and **Sense pad**. Separate bags, separate files — never fuse.

### Sound desk (ScansionDesk)

**Line facts:** expected meter, feet (rhythmic and metric inversions), enjambment (run-on), caesura, feminine ending, **Intensity** (level / rising / falling; split at a caesura; **arch** = click a word so the line rises to it then falls). Intensity is not intended as a second stress mark.

**Sound links:** end-rhyme family; in-line family (internal / assonance / consonance, equal). Figures optional.

Run-on and caesura do **not** enter the couplet-partner quiz. They **do** sit on the tape (syntax track).

Export: `corpus.jsonl` → Calibrate Sound → Try quiz → Save mix.

### Sense pad (SensePad)

**What it is:** you judge **Ask + pasted passage** pairs (Similar / Contrary / Neither). Not a poem importer.

**Durable gold — no redo:** the scientific unit is **Ask + axis + passage + optional Club `source`**. Enough for Sense@k later and for a one-poem desk to attach Sound. No per-row train/test, bridge-word, or private-note UI — those were ML/scratch jargon. If eval needs a holdout, the **system** chooses Asks after the fact.

**Club vs general:** pick Club work from the list (`peri_bathous`, …) for stable keys. Outside-Club text is a general judgment tool only.

**Misread corrected:** “ironic / earnest × work / play” was an illustration of **different Asks**, **not** a metadata grid.

| Layer | Where | Role |
|---|---|---|
| Examples bag | browser + download | Personal gold until you promote a file |
| Shared file | `sense_pad.jsonl` / `public/` | Optional team baseline when someone commits one |

Does **not** write Sound `corpus.jsonl` or Save-mix. One-poem Sound+Sense desk = later (see `PRODUCT_PLAN_SENSE_SOUND.md`).

---

## Sound scoring

`phonetic_similarity` still has end-rhyme, in-line equal-mean, shared phones, unique rhythm (shared *unusual* foot only).

**Spondee rule:** a spondee you marked is a spondee; a CMU spondee you balanced to the meter stays the meter. Live predictor = template, then a CMU disagreement only where this form marks that type at that place.

**Tape** (`training/sound_tape.py`): `line_tape` / `tape_overlap` / `poetic_similarity`. Explore-from-a-line blends **70% phonetic + 30% tape** when tape is non-zero. Ask Sense **order does not change**; boxes may appear on the card.

**Explore Sound UI (product):** one ranked neighbor list — hop chip + label on each card. Do **not** also print a citation strip of the same lines (that was doubled Iliad/Venus rows). Axis checkboxes filter that list. Tape boxes that fire on ≥ half the current neighbors are **suppressed** (e.g. “Beat vs dictionary” / shared spine) — a label on every card describes the set, not the hit.

**Linear ranker** — numpy, couplet gold vs same-poem non-partners. Unique-rhythm weight stays tiny on a couplet quiz because most partners are two regular lines. That quiz is not the variation quiz.

**Chicago** — rarity of an end-chime, not mix gold.

---

## Assessment (Try quiz)

Each exam is one question.

1. **Couplet Sound** — chime vs mute in the whole poem; then this pair among other last-word chimes. Hidden gold is skipped, not a miss. 
<!-- Milton is a blank-verse check, not a couplet score. << MILTON REMOVED FOR NOW >> -->
2. **Dictionary vs desk (word)** — CMU rhyming-part vs marked end-rhyme.
3. **Line scansion** — always-iamb vs CMU-as-scanner vs live predictor. Desk spondee remains gold. (Prosodic fits here as a fourth automatic column — see below.)
4. **Stressed chime** — in-line marks vs stress vs sitting with a substitution.
5. **Prosody features** — can end-rhyme / in-line / desk meter *rank* a marked partner? UI copy: frame cues first; in-line among survivors. In-line uses **desk syllable spans** (1-based `position` + optional `sound` hint); whole-line phone bags only if spans are missing. Explore Sound uses Pass A (`defer_inline`) then Pass B whole-line in-line re-rank among survivors.
6. **Shared variation (new)** — which other line shares this unusual foot? Gold = desk. Guessed maps on unmarked lines are in the pool, not gold.
7. **Work kinship** — same work vs other couplet works vs blank.

**Save mix** writes the ranker and the meter-and-words prior. Research uses the **last saved** round until you Save again. Try quiz does not persist.

---

## Prosodic (optional double-check — not live yet)

Wire Prosodic only as a **second automatic opinion on scansion-shaped numbers**. Desk marks stay gold. Sense cosines, claim bars, period `ecco_n`, Soft fill / Not followed, and Explore Sound@k are **out of Prosodic’s domain** — do not “check every number.”

### Do wire (proposal / quiz opponent / OOV)

| File | What to add |
|---|---|
| `prosody_analyzer.py` | Optional Prosodic `best_parse` (or equivalent) beside CMU stress / syllable / rhyme helpers. Return it as a **named proposal**, never overwrite desk feet. |
| `training/scansion.py` | Line-scansion exam: add Prosodic as a column next to always-iamb / CMU-as-scanner / live predictor. Gold remains desk. |
| `training/eval_sound.py` | Dictionary-vs-desk and rhyme-class sanity: Prosodic rhyme/meter as alternate automatic guess for reporting, not mix gold. |
| `annotate_prosody.py` + `training/round.py` | OOV phone fill: Prosodic/espeak as a fallback peer to `g2p_en` when CMU misses — still training annotate, not Research gold. |
| `scribler-bot/app/components/ScansionDesk.tsx` | Optional “Prosodic baseline” chrome next to CMU word stress (same role as dictionary proposal). Human mark wins on conflict. |

### Do not wire

| File / path | Why not |
|---|---|
| `research_graph.py` Sense scores / claim bar / typed widen | Different channel (MiniLM, ECCO attestation). |
| `scriblerus_sound.py` Explore-from-line ranker / Save-mix apply | Prosodic is not a Club neighbor index; auto-applying it as ranker is how Explore got flooded. |
| `training/sound_ranker.py` / `training/out/active_round.json` | Ranker is taught by desk links; Prosodic must not become Save-mix weights. |
| `training/sound_tape.py` box labels | Tape tracks are desk-taught; Prosodic has no intensity arch / shared-variation gold. |
| Sense feedback / MiniLM re-embed | Out of scope. |

**Pattern:** one Prosodic baseline next to CMU in Calibrate / Try quiz / desk proposal UI. Leave Ask Sense order and Sound@k alone.

---

## Torch / what is not trained

MiniLM is not fine-tuned on desk JSONL. Sound ranker is not a joint Sense+Sound net. Audio soft layer stays off. Prosodic is not trained on desk JSONL and is not a live Research dependency until explicitly wired as above.

---

## Research Ask (graph)

`research_graph.py`: MiniLM search → cards. Sound revises the list (couplet/triplet bind, cadence lock, tape boxes). It does not become the Sense score.

### Claim bar and sterile Asks

- Matches need an exact lexical claim or Ask-cosine ≥ `RESEARCH_MIN_SIM` (0.56). Range floor is lower so weak neighbors can feed asides / Not followed.
- **Name-echo ≠ Sense.** If Sound `name_echo_score` is high and lexical token score is not, park as `name_echo_not_motif` (live scores — no word lists). MiniLM surface leakage must not paint Matches.
- **Matches require a claim.** No below-claim soft-fill into Matches. Sterile widen must not replace a stronger Ask-cosine neighbor with a weaker probe hold (`sterile_ask_keep`; reject possessive crumbs like `Tow'r's` as probes).
- Contrary Matches need Ask-cosine ≤ `RESEARCH_MAX_SIM_OPPOSITE` (**−0.05**, labeled experiment eased from −0.10). Near-zero noise (e.g. −0.04) stays Not followed / off_target — MiniLM rarely inverts abstract motifs into true antitheses. Revert to −0.10 if Matches flood. No soft-fill Matches on the contrary axis.
- Modern sterile Asks (no Club claim) get a short **probe fan-out** budget (`STERILE_FANOUT_MAX` = 3). A strong *probe* hold can keep Ask-proximity lines (`PROBE_HOLD_ASK_FLOOR` = 0.38) without rewriting Sense % to the probe cosine.
- Do not replace fan-out with a closed modern→android synonym table. **Curated Club poles** (`curated_motif`) and book-derived motif lattices are fan-out *bait* (see **Sense ranking**); neighbor + attestation + blocklist still run.

### Typed widen (Phase 1 live)

Priority for the next Sense query (`_next_sense_query` / sterile refresh):

1. **`curated_motif`** — `_MOTIF_SYNONYMS`
2. **`period_vocab`** — MiniLM neighbors ∩ ECCO attestation (`training/period_vocab.py`), then `_widen_query_ok(..., semantic=True)` + glue blocklist
3. **`semantic_cousin`** — MiniLM vocab neighbors without period gate
4. **`aside_motif`** — short motifs mined from Not followed / range-floor hits
5. **`period_fork`** — Ollama suggestions last

Decision trail / widen notes stamp `relation` and optional `ecco_n`. Spelling is **not** normalized before retrieve (orthography is signal). Live Matches still paint from Club Postgres only.

---

## Sense ranking: what flat IR flattens (and what would be valid)

This section is the honest brief against treating Sense like a search-engine leaderboard. It is **live method talk**, not a shipped re-ranker.

### What the product does today (Sense)

1. Embed the Ask with stock MiniLM (`all-MiniLM-L6-v2`).
2. Cosine against Club row embeddings; sort by Greimas axis (similar = high; contrary = low; orthogonal ≈ |sim|→0).
3. **Claim bar** gates Matches (exact / synonym-exact / Ask-cosine ≥ 0.56; contrary ≤ −0.10; sterile probes with Ask floor).
4. **Widen / bear-down / need-focus** change the *next Sense query* or dig into a held line — path machinery, not a second relevance model.
5. Sound may **label** hits (echo / irony / bridge); it does **not** rewrite Sense %.

Desk feedback today: **Not a match** and ↑↓ append to `training/out/sense_feedback.jsonl` and can chart in Figures. That log **persists**. Nothing **learns** from it into the next Ask (no re-ranker, no MiniLM fine-tune). “Keep as Sense gold” exists in the API more than in the UI. Sound already has real gold + train/test; Sense almost does not (`sense_pairs.jsonl` often empty).

### The cheat-sheet fantasy (why it feels broken)

A natural IR wish: *“Here are the ten best Club lines for `robot`, in order — learn that.”*

That wish **badly flattens** Club Sense for three reasons:

1. **No UI / no contract for ranked teaching.** You cannot hand the system a total order *d₁ ≻ … ≻ d₁₀* for an Ask. You get dismissals and local rank nudges — scraps, not a neighborhood.
2. **No transfer.** Even a perfect top-10 for `robot` does not help the next user Ask `puppies` (or `pride`, or `dulness`). Flat cosine + per-query gold only teaches *that* query (or near paraphrases). The next motif is another point in the space. Ranking gold is a **cheat sheet that expires at the next Ask**, not a way of reading the archive.
3. **Wrong unit of literary Sense.** For a modern sterile Ask such as `robot`, the interesting Club move is often not “highest cosine to the modern token,” but a **fan-out into period argument** — e.g. Pope’s *machinery* as genre apparatus / complex making, *automaton* / *engine* / *mechanic* as Club poles. MiniLM may score those lines ~0.28 to `robot` (whole-line embed vs short modern Ask). That soft score is **encoder shallowness**, not proof the reading is wrong. Collapsing the Ask to the first thin synonym frame (e.g. sci‑fi “android bodies”) and then denying asides that do not fit that frame is **bad reading and bad agent design**.

So: you cannot say “here are the ten ranked answers for robot” in a way that teaches Sense; and if you could, it would not help `puppies`. The instrument’s bet — two engines, Greimas axes, typed widen, late hops — is the alternative to that cheat sheet.

### What Sound got right that Sense has not (yet)

| | Sound | Sense today |
|---|---|---|
| Teacher | ScansionDesk links / feet / spans | Almost no Ask↔line gold; feedback log unused by rank |
| Rank meaning | Pass A frame → Pass B in-line among survivors; Save-mix credit-assignment | One cosine list + claim bar |
| Eval | Sound@k / MRR on desk pairs; poem holdout | `eval_sense` = plumbing smoke (coverage, self-cosine, motif probes) — not human Sense@k |
| Transfer | Tape tracks / Pass A·B are *procedures* that apply to new lines | Per-Ask cosine does not transfer |

Sound ranks **cues that generalize** (shared unusual foot, end-chime family). Sense currently ranks **proximity to one string**.

### Proposed valid Sense “ranking” (path-first — not a fused score)

Do **not** replace MiniLM with “average Sense+Sound.” Do **not** fine-tune MiniLM on ten robot lines. Rank and display Sense as a **small stack of named layers**, analogous to Sound Pass A/B:

| Layer | Role | What earns a place | Desk show |
|---|---|---|---|
| **S0 — Admit** | Candidate pool | Club retrieve under current Ask *or* active widen probe; range floor feeds Not followed | Pool / aside counts |
| **S1 — Claim** | May enter Matches | Exact Ask token; **curated period motif form** on the line; or Ask-cosine ≥ claim bar; contrary: strong Ask-neg *or* antithesis-probe claim | `exact · machine` / `probe · machinery` / `Ask 0.62` — never lie “Meaning matches” on weak cosine alone |
| **S2 — Axis fit** | Greimas order *within* claimed set | Similar / contrary / orthogonal as now — but only among S1 survivors | Axis chip |
| **S3 — Path / fan-out** | How we got here | Typed widen stamp (`curated_motif`, `period_vocab`, `aside_motif`, …); optional **fan-out note** from a Sense pad (“robot → machinery as genre apparatus”) | Quiet trail: `period · machinery` |
| **S4 — Sound on Sense** | Label only | Echo / irony / bridge / muted — **does not reorder Sense %** | Hop chip |

**Order of use (Sense Pass A then B, metaphorically):**

1. **Frame Sense (admit + claim)** — Can this line enter Club Sense for *this* Ask without pretending cosine said so? Lexical / period-motif claim and honest probe holds beat soft near-zero noise.
2. **Axis among survivors** — Greimas sorts the claimed set; it does not promote below-claim junk to look like antithesis or kinship.
3. **Fan-out as method** — Sterile modern Asks *must* try period probes mined from near-floor asides (e.g. *machinery* at 0.28) and curated Club poles — not only HF cousins of the modern word. Bear-down digs a held line; it cannot invent a claim from an empty Matches list.
4. **Compose with Sound at the path** — After Sense claim, Sound labels the join. No fused brightness.

That is a **valid ranking story**: rank *stages of reading*, then order within a stage. It generalizes to `puppies` the same way Sound Pass A/B generalizes to a new couplet — by procedure, not by memorizing another top-10.

### Sense@k pad (eval gold — hermetic)

**Live UI:** Create Data → **Sense pad** (`scribler-bot/app/components/SensePad.tsx`). Covers Greimas **Similar / Contrary / Orthogonal** (same axes as Research). Does **not** write Sound `corpus.jsonl` or Save-mix.

**Shared file (default) + local growth:**

| Layer | Path | Role |
|---|---|---|
| Shared baseline | `sense_pad.jsonl` (repo root) + `scribler-bot/public/sense_pad.jsonl` (UI fetch) | Product pad authors commit back |
| Local overlay | browser `localStorage` | Research marks grow here until download + replace shared |

Pad loads shared first, merges local on top (local wins on id). Deploy/sync later — interface is ready to grow out from research origin without a server write path.

Each gold row: Ask + Greimas axis + passage + unit + `split` (train|dev|test) + stance × register + optional fan-out / figurative.

**Progress tiers (UI raises the bar when you clear one):**

| Tier | Distinct Asks | Similar / Contrary / Neither | Role |
|---|---|---|---|
| **Pilot** | 25 | 15 / 15 / 5 | Smoke the pad + first Sense@k — **not** peer review |
| **Workshop / demo** | 60 | 40 / 40 / 12 | Method sketch / talk |
| **Paper-facing** | 120 | 80 / 80 / 20 | Minimum serious Sense@k + MiniLM ablations; hold out Asks in **eval code** |

25 was never “enough for a paper.” For an SLM / Sense retrieval claim, plan on the **paper** tier (and ideally more golds per Ask, multiple Club works, reported CIs). Neither stays thin on purpose (traps, not a third equal pile).

- **Hermetic:** held-out Asks do not tune floors / synonym maps / probe budgets (system-later split OK).
- **Metrics:** Sense@k / MRR on the frozen pad (ablate from cosine baseline). Report-only.
- **Do not** let Research “Not a match” alone define gold.

**Product plan (locks + footnotes + ablation + phase order):** [`PRODUCT_PLAN_SENSE_SOUND.md`](PRODUCT_PLAN_SENSE_SOUND.md) — sentence-sound, line vs sentence, soft veto + critic, Dunciad 4 / EoM 2 marking, how Club already stores poem vs ftns, exact-text reuse later.

### Book-scale training detail vs MiniLM fine-tune

Author expertise (e.g. a book on Pope and Swift) is high-value **if** it enters as **method and lattices**, not as a small ranked cheat sheet:

| Contribute | Use | Avoid |
|---|---|---|
| Motif lattices / reading bridges (modern Ask → Club poles; contrary poles; orthogonal traps) | Curated fan-out bait; Sense pad gold; Methods examples | “Robot = android”; one gloss that vetoes asides |
| Exemplary Ask↔line sets with axis labels | Frozen Sense@k test/dev | Tuning live claim bar on the test set |
| Sterile/modern case studies (`robot` → machinery as genre apparatus) | Pad rows + widen audits | Fine-tuning MiniLM on &lt;100 pairs |
| Contrary / orthogonal exemplars that cosine fails | Antithesis-probe design; pad strata | Pretending negative cosine *is* Greimas S2 |

**Fine-tune MiniLM?** Only if you later have **large, diverse** Ask↔line supervision and a held-out test pad — thousands of varied motifs, not a snap fit to one chapter’s examples (that is overfitting). Until then: stock MiniLM as the admit flashlight; **path-first ranking + Sense@k pad + book-derived lattices** teach Club Sense without pretending the embedder “learned Pope.”

**Credits priority (honest):** Sense@k pad + claim/label honesty + sterile aside→probe mining + book lattices into `curated_motif` / pad notes — **not** feedback→re-ranker vaporware and **not** fine-tune-from-ten-lines.

### Labels and UI honesty (Sense cards)

When a line is held by motif exact or probe, the desk should say so (`exact · machinery`, `probe · automaton`). Echo must not say “Meaning matches” when Ask-cosine is weak unless a motif claim held the line. Otherwise the UI ratifies the flat-IR fantasy the path layer was built to refuse.

---

## Putting this build on the site

The UI and API must both be running **this code**. Old API + new UI will omit boxes; old UI + new API will still rank from-line with the tape but you will not see the labels.

1. **API** (repo root, venv on): restart `uvicorn main:app --reload` (or `./run_api.sh`). `training/sound_tape.py`, `scriblerus_sound.py`, `training/dual_space.py`, and `training/period_vocab.py` load as used.
2. **Period vocab cache** (once per machine): `python -m training.period_vocab` so sterile widen can use ECCO attestation.
3. **Frontend:** `cd scribler-bot && npm run dev` (port 3000). Hard-refresh if Intensity/arch or Calibrate copy looks stale. Build stamp on Calibrate: `0.3.5-sound-tape`.
4. **Desk gold into live Sound:** Create Data → **Sound desk** → export `corpus.jsonl` → Calibrate → **Try quiz** (read the “Shared variation” exam) → **Save mix** if you want this file’s prior and ranker in Research. Until Save, Research still uses the previous round.
5. **Sense@k pad (eval, not live rank):** Create Data → **Sense pad** → mark Similar / Contrary / Orthogonal golds → watch quality gates → **Download `sense_pad.jsonl`** and commit to repo root + `scribler-bot/public/` when promoting shared. Local overlay grows without deploy. Does not change Ask ranking until a separate hermetic eval consumes the file.
6. **See the tape working:** Research Ask as usual (Sense order unchanged). Cards may show a gold line of box labels. **Explore sound** on a verse card ranks neighbors with phonetic + tape; `#n` is still Sound, not Sense. `tape 0.xx` in the small score row is the overlap.
7. **Intensity arch** is already on the desk (Intensity mode, click a word). Mark it if you want crests in the JSONL; the scanner reads contour when present. It does not need a re-scrape.
8. Do not re-embed MiniLM. Do not treat the new quiz as a couplet score. Do not ingest EEBO/ECCO passages into Club Sense. Do not treat Sense pad rows as Save-mix or MiniLM fine-tune fuel.

---

## Worth next (from the diachronic plan — only if they earn keep)

Phase 1 (freqs as probe evidence) is done. Phase 2 candidates are **separate retrieve spaces**, never a dump into Club MiniLM.

| Idea | Worth doing? | Why |
|---|---|---|
| **Prosodic as quiz / OOV / desk proposal** | Yes, when you have bandwidth | Second automatic scansion opinion — see **Prosodic (optional double-check)**. Not a Sense auditor; not Save-mix gold. |
| **Corpus heal: soft hyphens + Dunciad crumbs** | Live helper | `python -m training.heal_corpus --all` then `python backfill_embeddings.py`. ASCII `Foun\|dation` → `Foundation` in `text_clean`; Dunciad HTML-wrap shards merge / index blobs drop. Not a full rescrape. |
| **Deploy hygiene for `period_vocab`** | Yes, soon | Without `data/period_vocab/`, the new edge is silent. Document / script fetch beside API bring-up; optional one-shot fetch on first sterile Ask is fine, but keep Ask free of hard network dependency. |
| **Surface `relation` / `ecco_n` on the desk** | Yes, small | Trail already carries the stamp. A quiet “period vocab → [historical term] (ECCO n)” in Not followed / pass log makes the fan-out auditable without new indexes. |
| **Second intellectual index (`croqaz/vintage-v2` / EEBO+ECCO passages)** | Maybe later | Only as a **named second space** with date / genre filters, feeding typed edges (`intellectual_antecedent`, …) while Club Matches stay primary. Worth it when Club sterile fan-out is healthy *and* you have disk/GPU budget. Merging into Club nearest-neighbor would muddy Scriblerian Sense. |
| **Formal poetry corpora (Formal_Poetry_Periodized, PULPO, PoeTree)** | Later, Sound-adjacent | Useful for literary-form / cadence cousins — closer to Sound/tape kinship than Club motif Sense. Not a substitute Club index. |
| **`pre1600` genealogy space** | Later niche | Typed long-history edge (Latin–Greek / early modern antecedents). Do not auto-widen every Ask into antiquity. |
| **`book-metadata` graph** | Later | Filters and provenance for a second index — not a Sense score. |
| **Spelling normalizer on retrieve** | No | Destroys the orthographic edge vintage-words is meant to respect. |
| **Sense@k hermetic pad + path-first Sense layers** | Pad UI live; eval next | Create Data → Sense pad marks gold; next is Sense@k / MRR on the frozen file + path-first ablates. No live MiniLM fine-tune. See **Sense@k pad** + `PRODUCT_PLAN_SENSE_SOUND.md`. |
| **Sentence-sound + pandemonium (line/sentence/critic)** | Design locked; build after gold | Period = sentence; line silent on prose; soft veto; critic for prose/notes Dulness. Ablate before RRF. See product plan. |
| **Book-derived motif lattices (fan-out bait / pad gold)** | Yes, as lattices | Pope–Swift reading bridges into `curated_motif` + Sense@k rows — not per-Ask top-10 cheat sheets. |
| **Closed modern→toy-synonym Ask maps** | No | Reject android-style collapse; attestation + MiniLM + blocklist + Club poles. |
| **Fine-tune MiniLM on small Sense feedback** | No (for now) | Overfit; no transfer to the next Ask. Revisit only with large diverse gold + frozen test. |

---

## Still not a method (on purpose)

Clustering the whole corpus by tape and then reading Sense neighbors of each cluster — human join, not an auto-topic. No “ambiguity score.” No Empson (or anyone) quoted in the UI. No single MegaIndex of Club + ECCO + poetry. No Prosodic (or CMU) as universal number auditor — only scansion-shaped proposals.

---

## How to extend this file

Dated rewrite when a quiz, desk mark, hop, ranking piece, or dataset wiring changes. Ideas that are not live stay in **Worth next** (honest triage) or **Still not a method** — not mixed into live engine tables.
