# TOOL_METHODS

How ScriblerBot actually works. This is not Research UI copy and not a wishlist. When a method changes, rewrite the relevant section. Do not treat this file as gold for scores.

> **Status (28 Oct 2026)**
> - **Embedder.** The live embedder is `gte-small`, read through a score-level map (see *Live now: raw gte-small with a score map*). Many tables below were produced with MiniLM and are marked as such. Where a rule does not depend on the model, this file says "the embedder".
> - **Thresholds.** Every cosine cutoff was first set by reading MiniLM results. The map matches the overall distribution of scores, not which pairs score high, so none of the cutoffs has been rechecked under gte-small. They are collected in *Thresholds at a glance*.
> - **Proposed, not in code.** Passages marked `[PROPOSED]` describe a decided design change that is not yet implemented.
> - **Results.** All published numbers are exploratory. The reserved text families have never been scored.
> - **History.** 20 Oct 2026: test review (couplet, bar sweep, Sense@k, Sound@k). 15 Oct 2026: contrary retain when a pole contains the Ask (Chromatic → monochromatic).

---

## Under the hood

You have two flashlights, not one super-flashlight.

**Sense** asks what a line is about. The embedder looks at meaning. On the **Research** desk you Ask a motif and choose similar, contrary, or neither (the full Greimas square: retrieve, then fan). Motif **gold** on the Sense pad is Similar or Contrary only. The neither-band is measured in eval and dual-space, and is not marked as Motif identity.

**Sound** asks how a line goes: beat, rhyme, mid-line cut, run-on, a crest on one word. The dictionary (CMU) knows how *words* are stressed. You, on the desk, know how the *verse* is stressed. When the two disagree you usually keep the verse. That is the spine of the method.

We do not blend the two flashlights into one brightness. If cadence locks while the idea sits aside, that is interesting, so we label it. We do not average it into a better meaning score.

### Why separate retrieval works better as a pair

Pope: the Sound must *seem* an Echo to the Sense. That sentence only has force if "echo" can fail. If you fuse the embedder with CMU into one brightness, every hop looks like mild similarity and you lose the literary cases the product exists to mark.

| Join | Needs two independent scores |
|---|---|
| **Echo** | Sense near the Ask *and* Sound locks. A couplet that fits the motif. |
| **Irony / failed hop** | Strong Sound, weak Sense. Sound chimes without kinship. |
| **Bridge** | Sense A → Sound neighbor Z → Sense B. Parallel meanings joined by the same sound. |
| **Sense-only / muted** | A meaning hit with no lock. Still a Match. |

**Compose at the path layer, not the score layer.** The Ask retrieves by Sense. Cards may show Sound boxes. Explore sound fans out phonetic neighbors of a held line. The Echo lens tags fit, irony, or bridge. We never average ranks, and we never treat Sound@k as Sense gold. Policy and hop types live in `training/dual_space.py`.

The path layer is not one instinct that always fires on a single similarity number. It notices what kind of stuck or fit you are in (echo, irony, bridge, muted) and picks a way to hop. A single fused "understanding" score would hide those cases.

The Club corpus is necessary, since both hops land in the same archive, but it is not sufficient. Without separate engines we only have a searchable dump. Without the desk gold, Sound collapses to "the dictionary or parser says these lines are alike". That is what went wrong when a Save-mix ranker flooded Explore.

### Training by line tape

Training by line does not give each line an "atmosphere number". Think of a **tape** running left to right, with parallel tracks:

1. the iambs you expected
2. the breaks you allowed (trochee, spondee, and so on)
3. places where the dictionary stomped and you kept the iamb (the in-line rising or falling scansion overrides CMU's word-based scansion)
4. intensity: level, rise, fall, or an **arch** peaking on one word
5. in-line chime: assonance, consonance, internal rhyme, all counted equally
6. syntax joins: caesura and enjambment

**Poetic similarity** asks whether two tapes share those tracks. Two regular couplet lines that share only "both iambic" score **zero** on unusual rhythm. Sharing a first-foot trochee, sharing the places you refused a dictionary stomp, or sharing a run-on does count.

Meter lets a line sit slightly off ordinary speech, so several spoken orders hover nearby. The beat then narrows which ones you hear. We do not score "how ambiguous". We keep **boxes**: shared variation, shared spine, shared crest, shared join, carried chime, cadence while the idea pulls aside. A box is a register you can find. Two boxes lighting together is tension.

The app never quotes that argument. Cards say things like "Shared variation" or "Couplet".

### Sound Pass A and Pass B (frame first, then in-line evidence)

Assonance, consonance, and internal marks are not demoted as evidence. They are demoted as *first admission*.

| Pass | Role | What counts |
|---|---|---|
| **A: frame** | Admit neighbors | End-rhyme, distinctive phone bags and bigrams, meter tape (breaks, demotions, joins). `defer_inline=True`, so mid-line chime cannot open the door. |
| **B: in-line evidence** | Re-rank survivors only | Whole-line in-line chime on Explore (`training/sound_passes.py`). Desk **span** positions on Calibrate's in-line quiz column. |

Explore-from-line runs Pass A, then a phonetic floor, then a Pass B blend (about 75% frame, 25% in-line). Calibrate's Save-mix weights still describe the four families. What defines the method is the order of use: frame first, mid-line among the survivors.

### Design rhetoric (Pope-led machinery you can already click)

**Essay on Man: why two engines and a desk.** Pope's comet couplet ("Could he, whose rules the rapid comet bind, / Describe or fix one movement of his mind?") is the brief against mind-as-magic. We map the stars and still shrug at ordinary thought. This site takes the opposite of physics envy for "simple" mental acts: more structure, not one compact law. "You look and see what it is" and "I understood" hide the work, and so does a single similarity rank. Sense, Sound, tape tracks, and hop labels refuse a fused Self-score. Nothing inside the system both Means and Chimes for you in one brightness.

**Dissection is allowed.** Opening a couplet into feet and spans does not kill the verse. It is how the Club learns which mid-line and variation cues to wake later.

**How Sound is taught and ordered (product rules, not a borrowed agent ontology):**

1. **Desk as teacher.** Marks install a *way of hearing*, not a full generative memory of the poem. Gold is recognition and expectation for quizzes and Save-mix, not "reproduce Pope".
2. **Several representations.** Sense and Sound stay two flashlights. Compose at the path (echo, irony, bridge), never as one fused brightness.
3. **Default meter fades; marked differences remain.** "Both iambic" is about 0 on unique rhythm. Substitutions, refused CMU stomps, and in-line chimes are what higher ranks should speak of.
4. **Frame, then in-line.** Template meter and couplet end-chime first. Assonance and consonance come as Pass B among that neighborhood.
5. **No compact universal scansion law.** CMU and Prosodic propose. Desk gold teaches *this* archive's hearing. Automatic parsers do not overwrite the lesson.
6. **Calibrate as credit assignment.** Save-mix tells which Sound cues earned weight on your marks. It does not claim to have measured Beauty.

**Scholarly asides (not design drivers):**

- *Music, Mind, and Meaning* (Minsky, 1981) discusses listening as frame-and-difference in a musical register. Cite it if useful for adjacent reading. The site's Pass A/B and tape rules are Club and desk machinery, not an implementation of that essay.
- Early cybernetics and AI also sat with Pope: Warren McCulloch (*Embodiments of Mind*), Oliver Selfridge ("The Gardens of Learning", which opens with "Know then thyself…"), and Gregory Bateson in the wider conversation about mind and pattern. This is lineage color only, not a Sound scoring recipe.

**Hugh Kenner and Travesty (thematic overlap, not incorporated).** Kenner and O'Rourke, "A Travesty Generator for Micros" (*BYTE*, Nov 1984), describes order-*n* character generation in which every local pattern in the output occurred in a source text. It **emits** style-like nonsense without understanding meaning. It is a thematic cousin of Sound locking while Sense sits aside, but its verb is generation, not retrieval. This site finds and labels existing Club rows (Ask → Sound fan → hop types). It does not generate neighbors into Explore or Save-mix. Kenner's wider criticism may matter for essays on Augustan style and machines as reading aids. Nothing in Methods rose from Travesty into site design. If you ever build a Travesty experiment, keep it hermetic.

**Held: poetry ↔ prose Sound.** Explore-from-line stays verse-only for now. A future prose *lane* (not a fused list) might reuse portable mid-line cues (assonance, consonance, punctuation as join) with scale maps (line ↔ sentence, couplet or stanza ↔ paragraph) instead of iambic frame admission. Nothing gets implemented until that lane cannot break verse Pass A/B or Save-mix.

### Design validation (claims → this implementation)

These tests check that the code does what the design says. They are not evidence that the design is right. A passing invariant means the intended behavior is implemented. The merge ablation below compares late fusion with an early-fusion foil that the live product does not run, so its headline restates the design choice and measures no product outcome.

We do not attribute ARPABET mixes, the embedder, or Save-mix percentages to any theorist. We do claim that the following product rules are operational here, and we keep tests so those claims hold when the code moves.

| Claim | Behavior under test | Where |
|---|---|---|
| Several representations, path-layer hops | Named hops (`echo_fit`, `bridge_out`, `sense_only`). Strong Sound with weak Sense is not `echo_similar`. | `training/test_design_invariants.py` |
| Default meter fades; differences remain | Two unmarked regular iambs give inversion 0. A shared trochee beats a regular peer. | same, plus `test_sound_tape.py` |
| Frame, then in-line | `defer_inline` Pass A. Pass B reorders survivors only. | same, plus `test_sound_passes.py` |
| Desk spans as in-line gold | Span-aware partner ranking on the Calibrate exam | `test_scansion.py` |

**Eval suite** (`training/eval_design.py`). Report-only. It does not change live Ask, Explore, or Save-mix.

| Question | Method | Headline |
|---|---|---|
| **Merge** | Late fusion (`fuse_ranks` after separate Sense and Sound ranks) against an early foil (one Sense+Sound score per candidate) | Path composition and late merge are the product claim |
| **Layers** | Leave-one-track-out on the tape poetic blend (inversion, demotion, contour, syntax, inline) | Which tracks carry the score on a pair (control) |
| **Order and weight** | Pass B β sensitivity (0, then live 0.25, 0.5, 1) among Pass A survivors | Frame-then-inline order as a result |
| **Variation control** | Essay on Criticism micro-set (ten low words, Ajax labour, against a smooth control) | Author-labeled rhythm cases. Layer quality control, not merge proof. |

Run: `python -m pytest training/test_design_invariants.py training/test_sound_passes.py training/test_eval_design.py -q`

If a change breaks an invariant, either fix the code or rewrite the rhetoric. Do not brand weights after a theorist. Live features are not removed by these ablations.

---

## Stance

Pope: the Sound must *seem* an Echo to the Sense. Over this archive an Ask opens a **fan of senses**. Sound may echo one of them, fail, or bridge to another. The product marks those cases. We map those joins as mechanics (two scores, named hops) rather than as one fused score that "just understands".

- Sense retrieves (embedder). Sound annotates and fans out phonetically (CMU plus desk).
- Do not fuse the embedder with CMU. Do not average ranks. Do not treat Sound exams as Sense gold.
- The **desk is the Sound model.** Dictionary stress is a word-level proposal. Prosodic, if wired, is another proposal (see *Prosodic*).
- **Club Sense stays one corpus.** Diachronic Hugging Face material may change *which probe* we try next. It must not put EEBO, ECCO, or poetry dumps into the same nearest-neighbor index as Club lines.

---

## Two engines

| Channel | Representation | Teacher | Live use |
|---|---|---|---|
| Sense | `gte-small` in Postgres (see Status) | Optional Ask ↔ line marks. Stock model by default. | `POST /scriblerus/ask` |
| Sound | CMU ARPABET + tape + desk prior | ScansionDesk links and feet | Labels on Sense hits. Explore sound from a held line. |

Torch is the embedder's **runtime**. It is not a second literary model.

---

## Datasets

### Live: Sense corpus (Matches)

| Dataset | Where | Role |
|---|---|---|
| **Scriblerus Club corpus** | Local Postgres (`poem_nodes`, `play_nodes`, `short_general_nodes`, `chapter_prose_nodes`, and others). Restore from `backups/*.dump` or scrape. | **The Sense retrieve space.** One embedding (`FLOAT[]`) per row. The text is Pope, the Club, and notes printed in the work, not later editors as final text. Volume One Gutenberg `*_intro` buckets (Johnson and Elwin life-notes under Temple of Fame, Pastorals, and so on) are **deleted from the DB** and no longer scraped. Discourse on Pastorals and the verse stay. |
| **Embedder** | `thenlper/gte-small` (local cache `.hf_cache/`) | Query and row vectors. Also supplies the word-bank neighbors for widen cousins. Not fine-tuned on desk JSONL. See *Live now*. |

Club scrape sources (all go to Postgres; see `literary_works.py` and `run_scrapers.py`): Volume One, Moral Essays, Elwin's edition of Pope's early poems, Essay on Man, Dunciad (plus Book 4 and the 1743 text), Iliad, letters, Miscellanies, Memoirs of Scriblerus, Peri Bathous, Tale of a Tub, Battle of the Books, Mechanical Operation, Gulliver, Beggar's Opera, Three Hours, Parnell's Hermit, and Gay's Trivia and Shepherd's Week. Upstream HTML comes from Gutenberg, Wikisource, and TCP-ECCO Michigan snapshots under `html_sources/`. Re-fetching from Michigan is unreliable, so keep the committed snapshots.

### Live: Sound

| Dataset | Where | Role |
|---|---|---|
| **CMU Pronouncing Dictionary** | `pronouncing` (API); `cmu-pronouncing-dictionary` (ScansionDesk) | Phones, rhyme parts, dictionary stress |
| **Pyphen `en_US`** | package | Syllable fallback when CMU misses a word |
| **Active Sound round** | `training/out/active_round.json` (plus round dirs) | Ranker weights and meter-and-words prior after Calibrate → **Save mix**. Try quiz does not persist. |
| **Chicago rhyme prior** | Built from `.pgold` into `training/out/chicago_rhyme_prior.json` | End-chime *rarity* class for Sound. Not couplet-mix gold. Default builders: pope, dryden, and swift under `data/chicago_rhyme/`. |

### Live: Ask widen (probes only, not Matches)

Club retrieve stays one Postgres embedder call. These sources change *which Sense query* we try next and how the decision trail labels the edge.

| Dataset | Where | Role |
|---|---|---|
| **Hand Motif lists (hardcode)** | `_MOTIF_SYNONYMS` and `_MOTIF_ANTONYMS` in `research_graph.py` | Live **probe strings** for a few known Motifs. Not pad gold. Not Matches. |
| **vintage-words (ECCO)** | HF `croqaz/vintage-words`, `words-v2/words-ECCO.json`. Cache in `data/period_vocab/`. | `period_vocab`: a frequency census (about 18th-century print attestation). Primary gate: embedder neighbors ∩ high ECCO count. **Not** a passage index. |
| **vintage-words (EEBO)** | Same HF set, `words-v2/words-EEBO.json` | Secondary boost only (earlier trajectory). Not a separate live search. |
| **Aside mine and glue blocklist** | Hit and Not-followed lines; `_WIDEN_BLOCKLIST` | `aside_motif`: short motifs mined from weak neighbors. Faith dumps are never used as probes. |
| **Ollama (desk sidecar)** | Local HTTP. Default model `qwen2.5:3b` (Ollama's ~1.9 GB Q4 GGUF; override with `OLLAMA_MODEL`). | Contrary pole invention **when the hand antonym list misses**. Long-Ask motif compression. `period_fork` last. HUD chips (opt-in, off by default). Never writes gold or Matches. Not an 8B, unquantized, or 70B desk default. |

Fetch period frequencies once (the JSON is gitignored): `python -m training.period_vocab`. Ask-time code never downloads (`ensure_cached(download=False)`). Without the cache, widen skips `period_vocab` and falls through to semantic cousins, asides, and forks.

Gutenberg word frequencies ship inside the vintage-words HF release, but we do not load them. Passages from ECCO, EEBO, or PULPO must never go into the Club index.

### Offline: build, train, eval

| Dataset | Where | Role |
|---|---|---|
| **HTML scrape cache** | `html_sources/` | Ingest only |
| **NLTK punkt** | Auto via scrapers | Sentence split at scrape time |
| **Chicago Rhyming Poetry Corpus** | `data/chicago_rhyme/*.pgold` | Builds AA end-word pairs and the rarity prior. Pope, Addison, Shakespeare, Milton, and Byron may sit on disk, but they are not default live-prior authors. |
| **ScansionDesk bag → JSONL** | Browser `localStorage`, exported as `corpus.jsonl`, placed in `training/data/<round>/` | Desk gold for Sound calibration and quizzes |
| **Sense pad (shared + local)** | `sense_pad.jsonl` (repo root) and `scribler-bot/public/sense_pad.jsonl` (UI default). A browser overlay holds local growth. | Hermetic Sense@k gold: Ask ↔ passage Motif marks (Similar / Contrary). Orthogonal and hard negatives are constructed in eval. Not Save-mix. |
| **Sound / Sense pair JSONL** | `training/out/` (`sound_pairs`, `sense_pairs`, axes) | Sound@k, Sense@k, cross-eval. Sense pairs stay sparse until the Sense pad or Keep-gold fills them. |
| **Sense feedback log** | `training/out/sense_feedback.jsonl` | Optional Ask ↔ line marks from Research. Persist only. Do not treat as pad gold without review. |
| **cmudict + g2p_en** | Fine-tune annotate path | Phone fill on desk JSONL (training). Distinct from live `pronouncing`. |
| **prosody_seed JSONL** | repo sample | Pipeline demo only |

### Present but not Ask

| Thing | Status |
|---|---|
| `chroma_db` / `ingest_chroma.py` | Unused alternate vectorstore. Not live Sense. It still holds MiniLM vectors. |
| HF chat `/generate` router | Placeholder. Not the Ask loop. |
| RiTa.js, WordNet, NLTK POS on context | Explicitly not used for ranking or Provide-context |
| MacBERTh and other historical BERT re-embeds | Rejected. They are masked-language models, not sentence retrievers, and Ask is modern English against Augustan lines. |
| Audio / ASR soft layer | Axis sketched. Off. |
| vintage-v2, Formal_Poetry_Periodized, PULPO, PoeTree, `pre1600`, book-metadata | Possible candidates for a *second* index later. See *Worth next*. Not live. |

---

## Sense display units (verse cards)

Ask Matches expand a verse hit to a **rhyme-period cell** (`expand_verse_rhyme_unit` in `scriblerus_search.py`). That is usually a couplet, then same-sound echo only while the cell is still open. A **strong stop** (`.?!`, or `;:` in a closed couplet) ends the span. That is what keeps Sir Plume from riding in after "perish all!".

**Abbreviation periods are not stops.** A trailing `Mr.`, `Dr.`, `viz.`, `etc.`, `&c.`, or `cent.` (as in Moral Essays, Sir Balaam: "shower of cent. per cent.") must not cut off the Echo card. The shared helper is `text_clean.ends_with_abbrev_period`. It is used in these places:

| Path | Behavior |
|---|---|
| `_strong_verse_stop` | An abbreviation period keeps the span growing and coalescing |
| `coalesce_verse_crumbs` | Joins `…cent.` and `per cent.,` into one reading line |
| `clip_to_sentence_end` / `ensure_sentence_unit` | Skip abbreviation dots when cutting prose |

Do not disable period-stops globally. The product shape is a narrow abbreviation list plus crumb joining. Add tokens when new false cuts show up in testing.

---

## Greimas UI (Sense axes)

The square stays in the conceptual apparatus. Where it appears differs:

| Surface | Axes | Role |
|---|---|---|
| **Research Ask** | similar / contrary / **orthogonal** | Live retrieve and Greimas sort. Sound sits **on** those hits. |
| **Sense pad (Motif gold)** | similar / contrary only (`opposite` in the JSON) | Hermetic Ask ↔ passage judgments. Not a third Motif checkbox. |
| **Eval / dual_space / pipeline** | ~S1 / orthogonal / hard negatives | Sense@k support tests. Sound-locked non-echo, irony, bridge. |

Quality gates on the pad light up for Distinct Asks, Similar, and Contrary (see *Sense@k pad*). `training/pipeline.py` has `SEMIOTIC_AXES`. Dual policy is in `training/dual_space.py`.

### Dual hops

- `echo_fit`: cadence locks with the Ask axis
- `echo_contrary`: opposite idea, yet sounds alike
- `bridge_out`: the idea sits aside, yet cadence locks
- `sense_only`: meaning without any cadence lock
- `aside_unfollowed`: Sense opened the line and the graph dropped it

---

## Two Sense pipes (do not confuse them)

The product has two separate Sense paths. Mixing them up makes the hand Motif lists look like cheating on the pad.

### Pipe A: Sense pad and Sense@k (measuring Motif gold)

| | |
|---|---|
| **What** | You mark Ask ↔ passage as Similar or Contrary on the Sense pad (`sense_pad.jsonl`). |
| **How scored** | The stock embedder embeds the Ask and ranks **pad passages** (plus distractors). Gold is your marks. |
| **Does not use** | `_MOTIF_ANTONYMS`, `_MOTIF_SYNONYMS`, Ollama, or live claim floors. |
| **Why it can score poorly** | The embedder may not place your Contrary passage near the Ask. That is a real retrieval failure, not a missing hardcode. |
| **CLI** | `python -m training.eval_sense_pad`, or Check Sense in the UI (measure only) |

Pad eval never reads the hand lists. A high Sense@k score means the embedder ranked your gold well. It does not mean the desk hardcodes answers.

### Pipe B: live Research Ask (retrieving Club Matches)

| | |
|---|---|
| **What** | Ask → embedder cosine over Club Postgres → Matches / Not followed → widen and bear-down. |
| **Matches** | Always archive lines scored to the Ask, or to a Motif **probe** that is then re-anchored to the Ask. |
| **Contrary probes** | Need a *query string that stands against the Ask*. The embedder does not invent literary antonyms. |
| **Probe invention order** | (1) The hand list `_MOTIF_ANTONYMS`, if the Ask Motif is mapped. Deterministic. (2) Otherwise Ollama invents antithesis poles, minus embedder cousins (butterfly → moth is blocked). (3) Each pole is then probed with a Similar search (`inject_lexical=True`). If the pole string contains the Ask, the pole's cues that do not contain the Ask are searched instead. Claim verse, or one prose or play sentence that holds the evidence, by the retain rules below. A paragraph is not a hold. Poles are taken round-robin so that land and thrift cannot drown substance couplets. |
| **Smallness** | Matches stay embedder + Postgres. Ollama runs a **quantized local 3B** (`qwen2.5:3b`) only as a **narrow probe inventor** when step (1) has no answer. It is not a generative search engine, not gold, not chat, and not an unquantized weight dump. |

Hand lists are a **bootstrap for known Club Motifs** on the live desk. They are not Sense pad answers. Unexpected Asks rely on Ollama, or stay empty, or fall back to the geometric hold, rather than an ever-growing hardcode table.

**Ollama workflow.** `./run_api.sh` starts `ollama serve` if needed (one resident model, one request at a time), pulls `qwen2.5:3b` once, and unloads any other resident model. It never loads weights itself. Override with `OLLAMA_MODEL` on a machine with more memory. Day-to-day Ask does not require `eval_contrary_poles`. That CLI is optional lab sampling. Gates: `training/test_contrary_poles.py`.

**Ask wait cue.** When invent, long-Ask compression, or period-fork actually calls Ollama (not a curated entry or the session cache), the Ask spinner preview says so, for example "Ollama inventing Motif poles, expect a short wait…". Mapped Motifs stay silent on this path.

**Invent (unmapped Contrary).** The hand map comes first. Otherwise Ollama invents poles, the cousin filter runs, and the embedder retrieves. No Motif hardcode is required for unexpected Asks. An empty invent is not cached. The desk copy names the real failure: low memory, timeout, down, **Metal**, server, or cousins-only.

**Memory preflight.** On Apple Silicon, Metal model buffers are wired memory. A load that pushes wired memory near physical RAM freezes or reboots the Mac. An 8B Q4 model needs about 4.9 GB, which an 8 GB machine with about 2.6 GB already wired cannot hold. Before every chat, `_ollama_preflight` reads the pulled model's size (`/api/tags`), whether it is already resident (`/api/ps`), and wired memory (`vm_stat`). A cold load is refused with status `low_memory` unless `total − wired − model ≥ OLLAMA_MIN_HEADROOM_GB` (default 2.0). Already-resident models skip the check. The preflight never loads weights, and the wait cue only shows when invent will actually run.

**Metal runner death.** `/api/tags` can look fine while `/api/chat` fails fast with "failed to create library". The desk copy then reports `metal`. Recover with `./run_api.sh --restart-ollama`, which quits the menu-bar app, runs `killall ollama`, and restarts `serve`. Startup does not probe chat, because a chat probe loads weights.

**Budget.** Contrary concept invent and its verify call each use `num_ctx` 1024, `num_predict` 320, and a 40 s timeout (`OLLAMA_CONCEPT_*`). Period forks use `num_ctx` 512, `num_predict` 64, and 25 s. Only one chat runs at a time (`_ollama_chat_lock`), and `keep_alive` is 5 m so a retry does not cold-load twice. The live sample test is opt-in (`SCRIBLER_LIVE_OLLAMA=1`), so plain `pytest` never loads weights.

### Contrary concepts (the pipeline)

**Opposing concepts.** When the Ask has no hand-written antonym, the model proposes poles from the target alone. Up to five Similar lines may be attached as a weak check. They do not choose the poles, and words from them are not offered as follow paths.

Qwen answers a JSON schema (Ollama `format`). For each concept it gives:

- `sense`: the quality of the target that the concept opposes
- `concept`: the opposing word or phrase
- `relation`: antonym, contrary, complementary, or thematic
- `rationale`: a short reason
- `cues`: two to five words that would show the concept in a line

`_parse_contrary_concepts` validates the reply and removes duplicates by stem. It drops any concept that only restates the target, and any string that is not a word. Malformed output gets the status `malformed`. There is one retry, then the desk says plainly what happened.

Three filters run before any line is searched.

1. **Cousin filter.** Embedder cousins of the Ask (butterfly → moth) are never search poles and never follow paths. That holds even when another pole survives, and even if the kind check would have called moth an antonym. If every named pole is a cousin, the status is `cousins_only` and none of them is searched. The reason: the embedder cannot tell cousins from true antonyms in the same cosine band (dragonfly ↔ butterfly 0.61, war ↔ peace 0.61, both MiniLM). The cousin word bank is the first gate, but invented names like `dragonfly` are often missing from it.
2. **Kind check.** One batched Qwen call (`_verify_contrary_concepts`) drops candidates of the same kind as the target when another pole survives, and prunes cues. It converts a later sense of the target to its period word (`later_sense` / `period_term`), or drops it if there is no period word. The later word itself is never searched, not even as a neighbor pole. In a coin/paper opposition the credit goes to the period word. Plastic-as-material does not count.
3. **Cosine prune.** After the kind check, any pole whose cosine to the Ask is at least `_CONTRARY_UNVERIFIED_POLE_MAX` (0.44) is dropped, even if the kind check called it an antonym. This catches the moth / dragonfly / spider / bird band that the word bank misses. Hand-list pairs such as war/peace skip this prune. A pole below 0.44 (permanence, or some far trait antonym) stays.

If the kind check itself fails, only poles that pass the other two gates are kept, and they are marked `verified: false`.

**Evidence tiers.** Each concept is retrieved through the usual embedder + lexical path. A passage appears once, with every concept that retrieved it listed on `contrary_concepts`. `_evaluate_contrary_hit` quotes words from the passage and gives it the highest tier it can support:

| Tier | What the passage shows |
|---|---|
| **strong** | The concept's own word, or a close inflection, used in the contrary sense. Adverbial "still" is not "stillness". |
| **semantic** | The neighborhood reading kept the line (`contrary_read`), even if the opposing word is absent. |
| **geometric** | Ask cosine at or below −0.14, with no evidence for any concept. Still claimable, and labelled unvalidated. |
| **association** | Everything weaker: near the concept by cosine, or containing only cue words, or containing only the target's own word ("time flies"). |

Rank: strong, then semantic, then geometric, then association.

The desk's `Ask` score (cosine to the Ask) is adjustable in the UI. The cosine to the concept is shown separately as `concept`.

There used to be a fifth tier, "plausible" (two or more model-suggested cue words, with no concept word and no kept reading). It was dropped. Counting cue words rewards long passages, treats near-synonymous cues as independent evidence, and weighs a precise cue the same as a vague one.

**[PROPOSED, not yet in code] Cue-only lines go through the reading.** Lines that contain cue words but not the concept's own word are now sent to `contrary_read`. A line the reading keeps becomes semantic. A line it does not keep stays association. Without this, removing "plausible" would drop good cue-only lines into association, below geometric holds that have no concept evidence at all.

**When the pole contains the Ask.** Stemming misses this case (`chromatic` → `chromat`, `monochromatic` → `monochr`), so `_pole_repeats_ask` is a plain substring check on any Ask word of five or more letters. Three rules apply, and they share one retain path.

1. `_contrary_queries_for_pole`: a pole that repeats the Ask is not searched as a string. Instead the search uses up to four of its cues that do not themselves contain the Ask. Ordinary poles still search the pole, not the cues.
2. `_poles_in_ask_sense`: a far pole (cosine below 0.32) is dropped only when another pole both repeats the Ask and has cosine of at least 0.55. With no such anchor every pole stays. Permanence against butterfly is 0.29 and must stay.
3. `_read_contrary_lines`: up to two Ollama readings of eight lines each. Lines containing a pole word go first, taken round-robin across poles so that no single pole fills the window. The model returns JSON `{"keep":[ints]}`. A kept line gets `contrary_read`, and `_hit_contrary_claim_worthy` then returns true. That is the retain bar. A failed invent or a failed read stamps nothing.

**Chromatic desk, 15 Oct 2026 (regression case).** Before these rules the desk had no matches. Mean Ask cosine was 0.29, against a bar of −0.14. MiniLM's vector for "chromatic" means color. "Monochromatic" scores about 0.77 only because it contains the word. "Diatonic" at about 0.25 is a different sense of the word, not a measured contrary. After the rules there were 3 matches, 43 not followed, and a mean Ask cosine of 0.27.

The line this path exists to hold is the black-and-white couplet:

> If white and black blend, soften, or unite / A thousand ways, is there no black or white?

It is from Essay on Man, Epistle II, with Ask 0.32. The desk shows: interpretive contrary, opposes via "monochromatic", cue words "white" and "black", concept 1.00. Both cues are in the line, which makes it the ideal Contrary for this Ask. It is a test case, not a design requirement.

The same cue search also kept two lines that contain only "black": Rape of the Lock ("black omens", Ask 0.27) and Trivia ("black youth", Ask 0.21). Both were kept as semantic, "other value". These are overfits to a single cue. A one-color line (speckled, and the white) was outside the reading window and was not kept. Do not hardcode it, and do not add a second path to force it.

**Reinvent until the desk has three holds.** The desk does not close while another Ollama round is still possible for this search. If an Ollama invent (not a hand list, and not poles the session forced) yields fewer than three lines with evidence, those pole names are marked exhausted and the cache entry is dropped. Invent then runs again with those names forbidden. The limit is six reinvents. A round that only repeats forbidden names still counts as one of the six, and it does not end the rest. A low Ask cosine on its own does not close the desk. One kept line (the Iliad clay couplet) does not either. Another round is not possible after an Ollama abort, a hand list, or session-forced poles. Empty after the budget is the answer.

**Verb and noun are both searched.** When the target can be either part of speech ("collapse" the act, and "a collapse"), invent returns one antonym for each, and both are retrieved. Neither is dropped to make room for a side trait. Ask cosine and evidence tier then sort the lines. A word for the target's own condition is still the same kind.

Sense antonyms come from `senses` / `direct_antonym` (`via: direct`). Compared `poles` stay characteristics even if the model stamps `pos: noun`. That stamp must not promote an incidental word (bustle, dull, idle) to a one-word antonym of the Ask. An `opposite_of` that only echoes the Ask is the model pasting the target back, so that pole is dropped. A contrast has to name the trait it reverses (`quality` / `sense`). A single word counts only when the kind check marks `one_word_ok` on a real verb or noun sense whose opposite is not the Ask pasted back.

**Characteristic inversion is a combination.** With no direct antonym, the target is inverted by several reversed characteristics together, not by one incidental word. A characteristic hold needs two quoted evidence words, or two tagged poles that both fire in the line.

**The claim bar for a contrary line.** `_hit_contrary_claim_worthy` currently requires two quoted evidence words in the −0.14 band. One pole word above −0.14 is not a hold. The failure case is the coins desk. Its evidence words were "abundant", "plastic", and "common", each matching only itself, with concept 1.00. Each word was in another sense. "Common" from "common currency" does not clear. "White" and "black" in the same line do.

**[PROPOSED, not yet in code] Sense-checked single words.** The two-word count is a proxy for "the word is used in the contrary sense". Replace it with the check itself. A line claims when any one of these holds:

1. Ask cosine is at or below −0.14.
2. The reading kept it (`contrary_read`).
3. It contains the concept's own word, and that word passes the sense check (a **strong** hit). One such word is enough.
4. It quotes two or more cue words that did not pass a sense check. This is the old rule, kept as the fallback for unchecked words.

Under this rule the coins words still fail, because they are in the wrong sense. A real single hit such as "monochromatic" in its own sense clears alone.

A kept line from the reading can still hold a line that contains the opposing word: "Blest paper-credit!", or the Curll sentence that barters faith for lucre. A kept line with none of that word does not hold. The Iliad reprisal couplet, the Dunciad tongue couplet, and the Criticism stanza are not contraries of coins.

The reading window holds only lines retrieved for a pole, best verse of each pole first. It does not pad itself with Similar neighbors of the Ask. A keep does not rescue:

- a different word on the same stem ("bulls" is not "bullion")
- a line that only quotes same-kind neighbors of the Ask (penny against pound is still coins)
- one word of a phrase pole ("moderns" is not "modern currency")

Same-kind stems are checked at retrieval and again when a keep is applied. They do not count unless the pole itself contains the Ask. The Pathetic/mechanical sentence has one evidence word ("mechanical") at Ask 0.24, so it does not hold unless the reading keeps it and the word is in the line.

**Undoing the Chromatic fix.** Delete the `contrary_read` early return in `_hit_contrary_claim_worthy`, stop substituting cues in `_contrary_queries_for_pole`, and stop the far-pole drop in `_poles_in_ask_sense`. The empty Chromatic desk comes back, along with the loss of the Essay on Man couplet. Do not do this to chase the speckled line. Gates: `training/test_contrary_concepts.py`.

---

## Create Data

The Create Data workspace (`UIContainer`) has two tabs: **Sound desk** and **Sense pad**. They use separate bags and separate files. Never fuse them.

### Sound desk (ScansionDesk)

**Line facts:** expected meter; feet (rhythmic and metric inversions); enjambment (run-on); caesura; feminine ending; **Intensity** (level, rising, falling; split at a caesura; **arch** means you click a word and the line rises to it, then falls). Intensity is not meant as a second stress mark.

**Sound links:** the end-rhyme family, and the in-line family (internal, assonance, consonance, all equal). Figures are optional.

Run-on and caesura do **not** enter the couplet-partner quiz. They **do** sit on the tape (syntax track).

Export `corpus.jsonl`, then Calibrate Sound, then Try quiz, then Save mix.

### Sense pad (SensePad)

**What it is.** You judge **Ask + pasted passage** pairs, **Similar or Contrary** only. It is not a poem importer. Hard negatives for Sense@k are constructed in eval, not marked on the pad. The UI's **Build Motif pairs** queues Asks that still need the other pole (the same Ask gets a Similar and a Contrary), so axis checks have something to score.

**Durable gold, no redo.** The scientific unit is **Ask + axis + passage + optional Club `source`**. That is enough for Sense@k later, and for a one-poem desk to attach Sound. There is no per-row train/test, bridge-word, or private-note UI, because those were ML and scratch jargon. If eval needs a holdout, the **system** chooses Asks after the fact.

**Club versus general.** Pick a Club work from the list (`peri_bathous`, and so on) to get stable keys. Outside-Club text is a general judgment tool only.

**Misreading corrected.** "Ironic / earnest × work / play" was an illustration of *different Asks*, not a metadata grid.

| Layer | Where | Role |
|---|---|---|
| Examples bag | Browser plus download | Personal gold until you promote a file |
| Shared file | `sense_pad.jsonl` / `public/` | Optional team baseline when someone commits one |

The pad does **not** write Sound `corpus.jsonl` or Save-mix. A one-poem Sound+Sense desk comes later (see `PRODUCT_PLAN_SENSE_SOUND.md`).

---

## Sound scoring

`phonetic_similarity` has end-rhyme, in-line equal-mean, shared phones, and unique rhythm (a shared *unusual* foot only).

**Spondee rule.** A spondee you marked is a spondee. A CMU spondee that you balanced to the meter stays the meter. The live predictor uses the template, then a CMU disagreement only where this form marks that type at that place.

**Tape** (`training/sound_tape.py`): `line_tape`, `tape_overlap`, `poetic_similarity`. Explore-from-a-line blends **70% phonetic and 30% tape** when tape is non-zero. Ask Sense **order does not change**. Boxes may appear on the card.

**Explore Sound UI (product).** There is one ranked neighbor list, with a hop chip and label on each card. Do not also print a citation strip of the same lines (that was the doubled Iliad/Venus rows). Axis checkboxes filter that list. Tape boxes that fire on at least half the current neighbors are **suppressed** (for example "Beat vs dictionary" or shared spine), because a label on every card describes the set, not the hit.

**Linear ranker.** Numpy, couplet gold against same-poem non-partners. The unique-rhythm weight stays tiny on a couplet quiz because most partners are two regular lines. That quiz is not the variation quiz.

**Chicago.** The rarity of an end-chime. Not mix gold.

---

## Assessment (Try quiz)

Each exam is one question.

1. **Couplet Sound.** Chime against mute in the whole poem, then this pair among other last-word chimes. Hidden gold is skipped, not counted as a miss. (Milton is a blank-verse check, not a couplet score, and has been removed for now.)
2. **Dictionary vs desk (word).** CMU rhyming part against marked end-rhyme.
3. **Line scansion.** Always-iamb against CMU-as-scanner against the live predictor. Desk spondee remains gold. Prosodic would fit here as a fourth automatic column (see *Prosodic*).
4. **Stressed chime.** In-line marks against stress against sitting with a substitution.
5. **Prosody features.** Can end-rhyme, in-line, and desk meter *rank* a marked partner? UI copy: frame cues first, in-line among survivors. In-line uses **desk syllable spans** (1-based `position` plus an optional `sound` hint), and whole-line phone bags only if spans are missing. Explore Sound uses Pass A (`defer_inline`), then a Pass B whole-line in-line re-rank among survivors.
6. **Shared variation.** Which other line shares this unusual foot? Gold is the desk. Guessed maps on unmarked lines are in the pool, not gold.
7. **Work kinship.** Same work against other couplet works against blank.

**Save mix** writes the ranker and the meter-and-words prior. Research uses the **last saved** round until you Save again. Try quiz does not persist.

---

## Prosodic (optional double-check, not live yet)

Wire Prosodic only as a **second automatic opinion on scansion-shaped numbers**. Desk marks stay gold. Sense cosines, claim bars, period `ecco_n`, Soft fill and Not followed, and Explore Sound@k are **outside Prosodic's domain**. Do not "check every number".

### Do wire (proposal, quiz opponent, OOV)

| File | What to add |
|---|---|
| `prosody_analyzer.py` | An optional Prosodic `best_parse` (or equivalent) beside the CMU stress, syllable, and rhyme helpers. Return it as a **named proposal**, never overwriting desk feet. |
| `training/scansion.py` | Line-scansion exam: add Prosodic as a column next to always-iamb, CMU-as-scanner, and the live predictor. Gold remains the desk. |
| `training/eval_sound.py` | Dictionary-vs-desk and rhyme-class sanity: Prosodic rhyme and meter as an alternate automatic guess for reporting, not mix gold. |
| `annotate_prosody.py` + `training/round.py` | OOV phone fill: Prosodic or espeak as a fallback peer to `g2p_en` when CMU misses. Still training annotation, not Research gold. |
| `scribler-bot/app/components/ScansionDesk.tsx` | An optional "Prosodic baseline" next to CMU word stress (same role as the dictionary proposal). A human mark wins on conflict. |

### Do not wire

| File / path | Why not |
|---|---|
| `research_graph.py` Sense scores, claim bar, typed widen | Different channel (embedder, ECCO attestation) |
| `scriblerus_sound.py` Explore-from-line ranker and Save-mix apply | Prosodic is not a Club neighbor index. Applying it automatically as a ranker is how Explore got flooded. |
| `training/sound_ranker.py`, `training/out/active_round.json` | The ranker is taught by desk links. Prosodic must not become Save-mix weights. |
| `training/sound_tape.py` box labels | Tape tracks are desk-taught. Prosodic has no intensity arch or shared-variation gold. |
| Sense feedback, embedder re-embed | Out of scope |

**Pattern:** one Prosodic baseline next to CMU in Calibrate, Try quiz, and desk proposal UI. Leave Ask Sense order and Sound@k alone.

### Torch, and what is not trained

The embedder is not fine-tuned on desk JSONL. The Sound ranker is not a joint Sense+Sound net. The audio soft layer stays off. Prosodic is not trained on desk JSONL and is not a live Research dependency until explicitly wired as above.

---

## Research Ask (graph)

`research_graph.py`: embedder search, then cards. Sound revises the list (couplet and triplet bind, cadence lock, tape boxes). It does not become the Sense score.

### Claim bar and sterile Asks

- **Similar claim.** A Match needs an exact lexical claim or an Ask cosine of at least `RESEARCH_MIN_SIM` (0.56). The range floor is lower, so weak neighbors can feed asides and Not followed.
- **Tune popout** (in the search row, closed until opened).
  - Similar bar: 0.25 to 0.70, default 0.56. The bar is a floor. A line at 0.99 still clears 0.56 or 0.70. The slider's upper end (0.70) is the highest floor a reader can require. It does not hide lines above that cosine. Exact wording still counts below the floor.
  - Contrary bar: 0.00 to 0.40, shown as how far below zero a line must sit. Default 0.14 (sent as cosine −0.14). It moves only the geometric holds. A contrary line kept by the reading, or by a sense-checked word or cue words, stays kept.
  - Max results: 4 to 80, default **no max**. No max shows every claim-worthy line in the ranked neighborhood (`UNCAPPED_FETCH` = 80). A set max cuts the list after the claim.
  - Orthogonal ignores both bars. The popout does not retune the embedder and does not rewrite stored vectors. Gates: `training/test_ask_bars.py`.
- **Name-echo is not Sense.** If Sound's `name_echo_score` is high and the lexical token score is not, park the line as `name_echo_not_motif`. These are live scores, with no word lists. Surface leakage in the embedder must not paint Matches.
- **Matches require a claim.** There is no below-claim soft-fill into Matches. Sterile widen must not replace a stronger Ask-cosine neighbor with a weaker probe hold (`sterile_ask_keep`). Reject possessive crumbs like `Tow'r's` as probes.
- **Contrary Motif poles.** The curated `_MOTIF_ANTONYMS` list comes first and is deterministic. Ollama runs **only when the map misses** (`_discover_contrary_poles` minus embedder cousins). The smallness claim: the embedder spine produces the Matches, and quantized `qwen2.5:3b` invents probes only for unexpected Asks, behind a memory preflight. It also reads the neighborhood once when a pole contains the Ask (`contrary_read`).
  - Poles are probed as Similar searches with a lexical Motif lock, or by the pole's cues when the pole string contains the Ask.
  - A claim is **sentence-shaped**: verse, or one prose or play sentence. A paragraph is clipped to the sentence that holds the evidence.
  - A line claims by the rules in *The claim bar for a contrary line* above (Ask cosine at or below −0.14 under `RESEARCH_MAX_SIM_OPPOSITE`, the reading, or word evidence).
  - Holds are capped (`RESEARCH_ANTITHESIS_HOLD_MAX`). Results are session-cached.
  - Gates: `training/test_contrary_poles.py`, `training/test_contrary_concepts.py`. Pad Motif pairs remain eval gold. There are no soft-fill Matches on the contrary axis. The Volume One editor length gate is **ingest-only**.
- **Modern sterile Asks** (no Club claim) get a short **probe fan-out** budget (`STERILE_FANOUT_MAX` = 3). A strong *probe* hold can keep Ask-proximity lines (`PROBE_HOLD_ASK_FLOOR` = 0.38) without rewriting Sense % to the probe cosine. A period fork is searched only when the **word** is at least `PERIOD_FORK_WORD_MIN` (0.32) from the Ask. A period-fork candidate is not held on fork evidence alone when its Ask score is below `PERIOD_FORK_MIN_ASK` (0.30) and its displayed sentence score is below `PERIOD_FORK_MIN_SENTENCE` (0.30); exact Ask matches remain eligible. Similar's ordinary shortlist keeps the strongest Ask scores rather than replacing them with weaker hits from other sources; exact matches may overflow the shortlist. Final Similar results are ordered by Ask score, not period or sentence score. Sentence and period evidence can still support admission. A far probe word (scourge for Fascism) does not qualify.
- Do not replace fan-out with a closed modern → android synonym table. **Curated Club poles** (`curated_motif`) and book-derived motif lattices are fan-out *bait* (see *Sense ranking*). Neighbors, attestation, and the blocklist still run.

### Typed widen (Phase 1, live)

Priority for the next Sense query (`_next_sense_query` and sterile refresh):

1. **`curated_motif`**: hand `_MOTIF_SYNONYMS` (live probe bait, not pad gold).
2. **`period_vocab`**: neighbors in the word bank ∩ ECCO attestation (`training/period_vocab.py`), then `_widen_query_ok(..., semantic=True)` and the glue blocklist. The bank is the model's whole vocabulary (about 20,000 words) plus every ECCO word the model has no token for, embedded once on the first Ask that needs it. It used to be the first 3,500 tokens, which are the most common words, so a rare or period word could never be proposed and a line naming it stayed in Not followed. The model's vocabulary is modern, so the ECCO words are what let a period word be a neighbor of a modern Ask.
3. **`period_spelling`**: ECCO words within edit distance 3 of a one-word Ask, kept only when the word cosine is at least `PERIOD_FORK_WORD_MIN` (0.32). This comes before `period_vocab` and modern cousins. A high-cosine neighbor that merely occurs in ECCO (`limit` for `convergence`) is not the historical spelling and is not a Match. "No laws can limit" is not another sense of convergence, and it is not its contrary.
4. **`period_fork`**: Ollama period words, with the same word-cosine gate. An empty reply is not cached.
5. **`semantic_cousin`**: embedder vocabulary neighbors without the period gate.
6. **`aside_motif`**: short motifs mined from Not followed and range-floor hits.

The decision trail and widen notes stamp `relation` and optional `ecco_n`. Spelling is **not** normalized before retrieval (orthography is signal). Live Matches still come from Club Postgres only.

### Thresholds at a glance

All were set by reading MiniLM results and none has been rechecked under gte-small. The score map matches the overall distribution, not which pairs score high.

| Constant / rule | Value | Where it applies |
|---|---|---|
| `RESEARCH_MIN_SIM` | 0.56 | Similar claim bar (UI floor 0.25 to 0.70) |
| `RESEARCH_MAX_SIM_OPPOSITE` | −0.14 | Contrary geometric hold (UI 0.00 to 0.40 below zero) |
| `_CONTRARY_UNVERIFIED_POLE_MAX` | 0.44 | Drop a pole too near the Ask after the kind check |
| Far-pole drop / anchor | < 0.32 / ≥ 0.55 | `_poles_in_ask_sense` |
| `PERIOD_FORK_WORD_MIN` | 0.32 | Period fork and period spelling word gate |
| `PROBE_HOLD_ASK_FLOOR` | 0.38 | Ask-proximity floor for a probe hold |
| `STERILE_FANOUT_MAX` | 3 | Probe fan-out budget for sterile Asks |
| `UNCAPPED_FETCH` | 80 | "No max" result count |
| `OLLAMA_MIN_HEADROOM_GB` | 2.0 | Cold-load memory preflight |

---

## Sense ranking: what flat IR flattens (and what would be valid)

This section is the honest case against treating Sense like a search-engine leaderboard. It is live method talk, not a shipped re-ranker.

### What the product does today

1. Embed the Ask with the stock embedder.
2. Take cosine against the Club row embeddings and sort by Greimas axis (similar is high, contrary is low, orthogonal is |sim| near 0).
3. The **claim bar** gates Matches: exact or synonym-exact wording, or an Ask cosine of at least 0.56. For contrary, a Motif pole or an Ask cosine of at most −0.14. For sterile Asks, probes with an Ask floor.
4. **Widen, bear-down, and need-focus** change the *next Sense query* or dig into a held line. This is path machinery, not a second relevance model.
5. Sound may **label** hits (echo, irony, bridge). It does **not** rewrite Sense %.

Desk feedback today: **Not a match** and the up/down marks append to `training/out/sense_feedback.jsonl` and can be charted in Figures. That log persists, but nothing learns from it into the next Ask (no re-ranker, no fine-tune). "Keep as Sense gold" exists in the API more than in the UI. Sound already has real gold and train/test. Sense almost does not (`sense_pairs.jsonl` is often empty).

### The cheat-sheet fantasy (why it feels broken)

A natural IR wish: "Here are the ten best Club lines for `robot`, in order. Learn that." That wish badly flattens Club Sense, for three reasons.

1. **No UI and no contract for ranked teaching.** You cannot hand the system a total order *d₁ ≻ … ≻ d₁₀* for an Ask. You get dismissals and local rank nudges, which are scraps and not a neighborhood.
2. **No transfer.** Even a perfect top ten for `robot` does not help the next user Ask (`puppies`, `pride`, `dulness`). Flat cosine plus per-query gold only teaches *that* query, or near paraphrases. Ranking gold is a cheat sheet that expires at the next Ask. It is not a way of reading the archive.
3. **Wrong unit of literary Sense.** For a modern sterile Ask such as `robot`, the interesting Club move is often not "highest cosine to the modern token". It is a **fan-out into period argument**: Pope's *machinery* as genre apparatus and complex making, with *automaton*, *engine*, and *mechanic* as Club poles. The embedder may score those lines about 0.28 against `robot` (a whole-line embed against a short modern Ask). That soft score reflects the shallowness of the encoder and does not show the reading is wrong. Collapsing the Ask to the first thin synonym frame (for example sci-fi "android bodies") and then rejecting asides that do not fit that frame is bad reading and bad agent design.

So you cannot say "here are the ten ranked answers for robot" in a way that teaches Sense, and if you could, it would not help `puppies`. The instrument's bet is the alternative to that cheat sheet: two engines, Greimas axes, typed widen, late hops.

### What Sound got right that Sense has not yet

| | Sound | Sense today |
|---|---|---|
| Teacher | ScansionDesk links, feet, spans | Almost no Ask ↔ line gold. The feedback log is not used by ranking. |
| Rank meaning | Pass A frame, then Pass B in-line among survivors. Save-mix credit assignment. | One cosine list plus a claim bar |
| Eval | Sound@k and MRR on desk pairs, poem holdout | `eval_sense` is a plumbing smoke test (coverage, self-cosine, motif probes), not human Sense@k |
| Transfer | Tape tracks and Pass A/B are *procedures* that apply to new lines | Per-Ask cosine does not transfer |

Sound ranks **cues that generalize** (a shared unusual foot, an end-chime family). Sense currently ranks **proximity to one string**.

### A valid Sense "ranking" (path-first, not a fused score)

Do not replace the embedder with an average of Sense and Sound. Do not fine-tune it on ten robot lines. Rank and display Sense as a **small stack of named layers**, analogous to Sound Pass A/B.

| Layer | Role | What earns a place | Desk shows |
|---|---|---|---|
| **S0: Admit** | Candidate pool | Club retrieve under the current Ask or an active widen probe. The range floor feeds Not followed. | Pool and aside counts |
| **S1: Claim** | May enter Matches | An exact Ask token; a **curated period motif form** on the line; or an Ask cosine at or above the claim bar. Contrary: a strong negative Ask cosine, or an antithesis-probe claim. | `exact · machine` / `probe · machinery` / `Ask 0.62`. Never claim "Meaning matches" on weak cosine alone. |
| **S2: Axis fit** | Greimas order *within* the claimed set | Similar / contrary / orthogonal as now, but only among S1 survivors | Axis chip |
| **S3: Path / fan-out** | How we got here | A typed widen stamp (`curated_motif`, `period_vocab`, `aside_motif`, …). Optionally a **fan-out note** from a Sense pad ("robot → machinery as genre apparatus"). | A quiet trail: `period · machinery` |
| **S4: Sound on Sense** | Label only | Echo / irony / bridge / muted. **Does not reorder Sense %.** | Hop chip |

Order of use (Sense Pass A then B, as a metaphor):

1. **Frame Sense (admit and claim).** Can this line enter Club Sense for *this* Ask without pretending cosine said so? A lexical or period-motif claim and an honest probe hold beat soft near-zero noise.
2. **Axis among survivors.** Greimas sorts the claimed set. It does not promote below-claim junk to look like antithesis or kinship.
3. **Fan-out as method.** Sterile modern Asks *must* try period probes mined from near-floor asides (for example *machinery* at 0.28) and curated Club poles, not only HF cousins of the modern word. Bear-down digs into a held line. It cannot invent a claim from an empty Matches list.
4. **Compose with Sound at the path.** After the Sense claim, Sound labels the join. No fused brightness.

That is a valid ranking story: rank *stages of reading*, then order within a stage. It generalizes to `puppies` the way Sound Pass A/B generalizes to a new couplet, by procedure and not by memorizing another top ten.

### Sense@k pad (eval gold, hermetic)

**Live UI:** Create Data → **Sense pad** (`scribler-bot/app/components/SensePad.tsx`). Motif gold is Greimas **Similar / Contrary** only. **Orthogonal / Neither** stays on Research retrieve plus eval hard negatives and dual-space ~S1, and is not a pad mark. The pad does **not** write Sound `corpus.jsonl` or Save-mix.

**Shared file (default) plus local growth:**

| Layer | Path | Role |
|---|---|---|
| Shared baseline | `sense_pad.jsonl` (repo root) and `scribler-bot/public/sense_pad.jsonl` (UI fetch) | Product pad that authors commit back |
| Local overlay | Browser `localStorage` | Research marks grow here until you download and replace the shared file |

The pad loads the shared file first and merges local marks on top (local wins on id). Deploy and sync come later, and the interface is ready to grow out from the research origin without a server write path.

Each gold row is: Ask, Similar/Contrary, passage, unit, `split` (train, dev, or test), and an optional note or Club source. Orthogonal is not pad gold.

**Progress tiers** (the UI raises the bar when you clear one):

| Tier | Distinct Asks | Similar / Contrary | Role |
|---|---|---|---|
| **Pilot** | 25 | 15 / 15 | Smoke-test the pad and a first Sense@k. Not peer review. |
| **Workshop / demo** | 60 | 40 / 40 | Method sketch or talk |
| **Paper-facing** | 120 | 80 / 80 | Minimum serious Sense@k plus embedder ablations. Hold out Asks in **eval code**. |

Twenty-five was never "enough for a paper". For a small-model or Sense-retrieval claim, plan on the **paper** tier, and ideally more gold per Ask, multiple Club works, and reported confidence intervals.

- **Hermetic.** Held-out Asks do not tune floors, synonym maps, or probe budgets (a system-chosen later split is fine).
- **Metrics.** Sense@k and MRR on frozen Similar/Contrary pad gold, ablated from a cosine baseline. Report ~S1 and hard-negative strata from **constructed** negatives (mid-cosine, Sound gold across buckets, pipeline `not_s1_orthogonal`), not from pad Neither marks. Report-only.
- **Live runner.** `python -m training.eval_sense_pad`, or Research nav → **Check Sense** (upload a pad or team baseline). API: `POST /scriblerus/sense/pad-eval`.
  - Ask holdout.
  - Similar is MRR among pad passages.
  - Contrary is **axis separation** (the Similar gold sits closer than the Contrary gold on Asks with both marks), not "farthest text".
  - Mid-cosine beat-rate.
  - **Measure only.** The next ablation is Club-wide retrieve on the same held-out Asks. Smoke coverage stays in `training/eval_sense.py`.
- **Figures unlock.** Denser Visualization waits until Calibrate Sound has a Save mix **and** Check Sense has been run on the pad. Live Ask charts stay available meanwhile.
- **Do not** let a Research "Not a match" alone define gold.

**Product plan** (locks, footnotes, ablation, phase order): [`PRODUCT_PLAN_SENSE_SOUND.md`](PRODUCT_PLAN_SENSE_SOUND.md). It covers sentence-sound, line versus sentence, soft veto plus critic, Dunciad 4 and Essay on Man 2 marking, how the Club already stores poem versus footnotes, and exact-text reuse later.

### Book-scale detail versus fine-tuning

Author expertise (for example a book on Pope and Swift) is high-value **if** it enters as method and lattices, not as a small ranked cheat sheet.

| Contribute | Use | Avoid |
|---|---|---|
| Motif lattices and reading bridges (modern Ask → Club poles; contrary poles) | Sense pad gold, Methods examples, Research fan-out | "Robot = android". One gloss that vetoes asides. |
| Exemplary Ask ↔ line sets (Similar / Contrary) | Frozen Sense@k test and dev | Tuning the live claim bar on the test set |
| Sterile and modern case studies (`robot` → machinery as genre apparatus) | Pad rows and widen audits | Fine-tuning the embedder on fewer than 100 pairs |
| Contrary exemplars that cosine fails; hard negatives | Antithesis-probe design; constructed Sense@k negatives | Pretending mid or near-zero cosine *is* Motif gold |

**Fine-tune the embedder?** Only if you later have large, diverse Ask ↔ line supervision and a held-out test pad: thousands of varied motifs, not a snap fit to one chapter's examples (that is overfitting). Until then, keep the stock embedder as the admit flashlight. Path-first ranking, the Sense@k pad, and book-derived lattices teach Club Sense without pretending the embedder "learned Pope".

**Credit priority (honest):** the Sense@k pad, claim and label honesty, sterile aside → probe mining, and book lattices into `curated_motif` and pad notes. Not a feedback → re-ranker, and not fine-tuning from ten lines.

### Labels and UI honesty (Sense cards)

When a line is held by an exact motif or a probe, the desk should say so (`exact · machinery`, `probe · automaton`). Echo must not say "Meaning matches" when the Ask cosine is weak, unless a motif claim held the line. Otherwise the UI ratifies the flat-IR fantasy the path layer was built to refuse.

---

## Putting this build on the site

The UI and API must both run **this code**. An old API with a new UI will omit boxes. An old UI with a new API will still rank from-line with the tape, but you will not see the labels.

1. **API** (repo root, venv on): restart `uvicorn main:app --reload` (or `./run_api.sh`). `training/sound_tape.py`, `scriblerus_sound.py`, `training/dual_space.py`, and `training/period_vocab.py` load as used.
2. **Period vocab cache** (once per machine): `python -m training.period_vocab`, so sterile widen can use ECCO attestation.
3. **Frontend:** `cd scribler-bot && npm run dev` (port 3000). Hard-refresh if the Intensity/arch or Calibrate copy looks stale. Build stamp on Calibrate: `0.3.5-sound-tape`.
4. **Desk gold into live Sound:** Create Data → **Sound desk** → export `corpus.jsonl` → Calibrate → **Try quiz** (read the "Shared variation" exam) → **Save mix** if you want this file's prior and ranker in Research. Until you Save, Research uses the previous round.
5. **Sense@k pad (eval, not live rank):** Create Data → **Sense pad** → mark Similar / Contrary Motif gold → watch the quality gates → **Download `sense_pad.jsonl`** and commit it to the repo root and `scribler-bot/public/` when promoting it to shared. The local overlay grows without a deploy. Orthogonal / Neither is Research and eval, not a pad mark. The pad does not change Ask ranking until a separate hermetic eval consumes the file.
6. **See the tape working:** Research Ask as usual (Sense order unchanged). Cards may show a gold line of box labels. **Explore sound** on a verse card ranks neighbors with phonetic plus tape. `#n` is still Sound, not Sense. `tape 0.xx` in the small score row is the overlap.
7. **Intensity arch** is already on the desk (Intensity mode, click a word). Mark it if you want crests in the JSONL. The scanner reads contour when present. It does not need a re-scrape.
8. Do not re-embed by hand outside `reembed.py`. Do not treat the new quiz as a couplet score. Do not ingest EEBO or ECCO passages into Club Sense. Do not treat Sense pad rows as Save-mix or fine-tune fuel.

---

## Worth next (only if they earn their keep)

Phase 1 (frequencies as probe evidence) is done. Phase 2 candidates are **separate retrieve spaces**, never a dump into the Club index.

| Idea | Worth doing? | Why |
|---|---|---|
| **Prosodic as quiz, OOV, and desk proposal** | Yes, when you have bandwidth | A second automatic scansion opinion (see *Prosodic*). Not a Sense auditor. Not Save-mix gold. |
| **Corpus heal: soft hyphens and Dunciad crumbs** | Live helper | `python -m training.heal_corpus --all`, then `python backfill_embeddings.py`. ASCII `Foun\|dation` becomes `Foundation` in `text_clean`. Dunciad HTML-wrap shards merge and index blobs drop. Not a full rescrape. |
| **Deploy hygiene for `period_vocab`** | Yes, soon | Without `data/period_vocab/` the new edge is silent. Document or script the fetch beside API bring-up. A one-shot fetch on the first sterile Ask is fine, but keep Ask free of a hard network dependency. |
| **Surface `relation` and `ecco_n` on the desk** | Yes, small | The trail already carries the stamp. A quiet "period vocab → [historical term] (ECCO n)" in Not followed and the pass log makes the fan-out auditable without new indexes. |
| **Second intellectual index (`croqaz/vintage-v2`, EEBO+ECCO passages)** | Maybe later | Only as a **named second space** with date and genre filters, feeding typed edges (`intellectual_antecedent`, …) while Club Matches stay primary. Worth it when Club sterile fan-out is healthy *and* you have disk or GPU budget. Merging it into Club nearest-neighbor would muddy Scriblerian Sense. |
| **Formal poetry corpora (Formal_Poetry_Periodized, PULPO, PoeTree)** | Later, Sound-adjacent | Useful for literary-form and cadence cousins, which is closer to Sound and tape kinship than to Club motif Sense. Not a substitute Club index. |
| **`pre1600` genealogy space** | Later, niche | A typed long-history edge (Latin–Greek and early modern antecedents). Do not auto-widen every Ask into antiquity. |
| **`book-metadata` graph** | Later | Filters and provenance for a second index. Not a Sense score. |
| **Spelling normalizer on retrieve** | No | Destroys the orthographic edge that vintage-words is meant to respect. |
| **Sense@k hermetic pad and path-first Sense layers** | Pad gold live; Sense@k scaffold | `python -m training.eval_sense_pad` on the frozen `sense_pad.jsonl` (Ask holdout, pad-pool cosine). Next: a full embedder run, a Club-retrieve ablation, and the path-first layers. No live fine-tuning. See *Sense@k pad* and `PRODUCT_PLAN_SENSE_SOUND.md`. |
| **Sentence-sound and pandemonium (line, sentence, critic)** | Design locked; build after gold | Period means sentence. The line is silent on prose. Soft veto. A critic for prose and notes Dulness. Ablate before RRF. See the product plan. |
| **Book-derived motif lattices (fan-out bait, pad gold)** | Yes, as lattices | Pope–Swift reading bridges into `curated_motif` and Sense@k rows. Not per-Ask top-ten cheat sheets. |
| **Closed modern → toy-synonym Ask maps** | No | Reject android-style collapse. Use attestation, the embedder, the blocklist, and Club poles. |
| **Fine-tune the embedder on small Sense feedback** | No, for now | Overfits and does not transfer to the next Ask. Revisit only with large, diverse gold and a frozen test. |

---

## Still not a method (on purpose)

- Clustering the whole corpus by tape and then reading the Sense neighbors of each cluster. That is a human join, not an automatic topic model.
- An "ambiguity score".
- Quoting Empson (or anyone) in the UI.
- A single MegaIndex of Club, ECCO, and poetry.
- Prosodic (or CMU) as a universal number auditor. They give scansion-shaped proposals only.

---

# Results and test review

Everything below is evidence, not specification. Every number is exploratory. Unless marked otherwise, the tables were produced with MiniLM vectors.

## Couplet sense and the Similar bar (20 Oct 2026, re-run after the test review)

**The question.** Does a repeated end-word pair (breath/death) carry a parallel sense in the rest of the line? The score is the cosine of the two lines. The end word is deleted before the cosine, because sharing that word was the rule that grouped the lines. A word inside the line stays. Either line may match either line: each line takes the max cosine against the other couplet's two lines, those two maxes are averaged, and the two directions are averaged. The lines were re-embedded after the end word was removed, and stored embeddings were not changed.

**Status.** Exploratory. The scoring was revised several times after earlier numbers were read, so the intervals do not correct for those choices. The reserved families are not scored. Scored on the text-family holdout (one work in one edition in five; `CONFIRM_SEED` 18102027, `CONFIRM_MOD` 5): 32,592 exploratory rows out of 34,662, 30,466 indexed verse lines, and 11,694 two-line couplets. One engine produces the table, the page, and the CLI: `training.couplet_overlap` holds the pairs, the controls, and the interval, and `training.couplet_pair_sense` holds the couplet unit and the stream.

**What counts as a pair and a control:**

- A pair is two instances of the same unordered end-word pair. The gap is the pair mean minus the mean of couplets that share only one of the two end words. That gives one value per end-word pair, which is then averaged over pairs.
- A line printed twice is one utterance. Pairs whose lines have the same words (case and punctuation ignored) are set aside. So are pairs whose lines share at least 70% of their words on average, which is a line printed again with a word or two changed. A one-end-word control whose shared line is such a reprint is set aside the same way.
- The control comes from the same place as the pair. Same book is compared with one-end-word couplets in that book, drawn at the same line distance (bins of at most 10, 50, 200, and more than 200 lines, weighted by where the pairs sit). Another book of the same work is compared with one-end-word couplets from that work's other books. A different work is compared with one-end-word couplets from other works.
- The interval resamples poem groups (edition, text, and book). Pairs from one poem are one draw.
- Left off: the 1712 and 1715 *Rape of the Lock* editions, the four-book *Dunciad* where it rewrites the three-book ending, and the saber/shield pair.

Set aside in this run: 126 exact reprints, 71 near reprints, and 271 pairs under the rules above.

| Where the other couplet sits | Both end words | One end word | Gap | Pair-weighted gap | Interval | Types | Pairs | Poem groups |
|---|---|---|---|---|---|---|---|---|
| Same work and same book | 0.2691 | 0.2336 | 0.0355 | 0.0248 | 0.0259–0.0393 | 503 | 2,125 | 59 |
| Another book or epistle of the same work | 0.2571 | 0.2267 | 0.0304 | 0.0215 | 0.0233–0.0326 | 1,213 | 30,724 | 143 |
| A different work | 0.2117 | 0.1991 | 0.0127 | 0.0104 | 0.0085–0.0150 | 985 | 16,936 | 174 |

The gap column gives each end-word pair one vote. The pair-weighted column weights each end-word pair by how many couplet pairs it contributed. One vote per pair asks whether repeated couplets in general sit closer, and a pair that occurs twice counts as much as one that occurs forty times. Pair weighting lets common rhymes decide. Both columns are positive and both are small.

Two more cuts come out of the same run. The page shows both under the main table.

| Cut | Same book | Another book of the work | A different work |
|---|---|---|---|
| The *Iliad* left out (pairs and controls) | 0.0067 (−0.0049 to 0.0227), 112 types | 0.0118 (0.0028–0.0198), 261 types | 0.0112 (0.0052–0.0145), 493 types |
| Near reprints kept (diagnostic) | 0.0522 (0.0347–0.0574) | 0.0321 (0.0250–0.0349) | 0.0131 (0.0092–0.0154) |
| End words still in the line (reference) | 0.0751 | 0.0744 | 0.0602 |

**Reading it.** The gaps are 0.01 to 0.04 in cosine, where the lines of one couplet sit near 0.27. The *Iliad* carries most of the same-book and another-book gap. Without it, the same-book interval crosses zero and another book falls to about 0.012. Across works, about 0.011 remains with a narrow interval. A line printed again with a word changed adds about 0.017 to the same-book gap, which is why those pairs are set aside. Matching the same-book controls to the line distance of the pairs moved the same-book gap from 0.0356 to 0.0355, so distance was not driving it. The end-word reference column replays the grouping rule, so it is larger and it is not the result.

The test does not call Research Ask, so a recall tweak (lexical lock, verse seats, poles, the line reading) does not move it. There is no separate meaning inside the vector. The desk's sense is that angle plus the claim rules. A line at 0.30 does not clear 0.56.

**CLI:** `PYTHONSAFEPATH=1 PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ./venv/bin/python -m training.couplet_pair_sense` (about two minutes). `... -m training.couplet_pair_sense topic` lists the fed/led couplets. `... -m training.couplet_overlap` prints the highest-cosine pairs.

**High-cosine couplet list.** This one uses stored vectors, with the rhyme words still in the line, on the poem-group exploratory set. The Figures list keeps couplets the same printing says again: the *Iliad* formulas and catalogues, and Gay's Thursday refrain as one row. The 1712 and 1715 *Rape of the Lock* are left off, and so is the four-book *Dunciad* where it rewrites the three-book ending. See Figures → Sound neighbors and sense. The list is `scribler-bot/public/high_couplet_pairs.json`. CLI: `PYTHONSAFEPATH=1 PYTHONPATH=. ./venv/bin/python -m training.export_high_pairs`.

### The bar sweep

The bar sweep asks what the Similar bar would surface. One line from a Pope poem is the query. The curve is the share of queries whose other couplet instance clears each bar from 0.20 to 0.80. The comparison is matched: a repeated couplet takes the best of its partners in one place, and the control takes the best of the same number of one-end-word couplets from that same place (four replicate draws). Bins: same book, another book of that work, another of Pope's poems, Pope's Iliad, another Club writer.

It reads stored vectors with the end words still in the line, because that is what Ask reads. So it measures retrieval, and it is not the couplet-sense test above. Reprints of one line are set aside as in the couplet test. Search is not called, and the sweep does not hear the Tune sliders. See Figures → Sound neighbors and sense → **Run the bar sweep**. CLI: `PYTHONSAFEPATH=1 PYTHONPATH=. ./venv/bin/python -m training.couplet_bar_sweep`. HTTP test name: `bar`.

Re-run 20 Oct 2026, family holdout, 925 queries from Pope's poems out of 11,694 couplets. Each cell is the share of queries whose other instance clears the bar, then the share for the matched one-end-word control. The last row is the mean number of other lines that clear.

| Where the other couplet sits | Types | 0.30 | 0.40 | 0.56 | 0.70 |
|---|---|---|---|---|---|
| Same book | 60 | 0.55 / 0.27 | 0.20 / 0.08 | 0.02 / 0.00 | 0.00 / 0.00 |
| Another book of the same work | 145 | 0.52 / 0.28 | 0.22 / 0.09 | 0.03 / 0.01 | 0.01 / 0.00 |
| Another of Pope's poems | 366 | 0.57 / 0.39 | 0.24 / 0.11 | 0.03 / 0.00 | 0.00 / 0.00 |
| Pope's Iliad | 671 | 0.70 / 0.51 | 0.36 / 0.21 | 0.03 / 0.01 | 0.00 / 0.00 |
| Another Club writer | 272 | 0.45 / 0.30 | 0.16 / 0.09 | 0.01 / 0.00 | 0.00 / 0.00 |
| Other lines that also clear | 925 | 1,509 | 152 | 3.2 | 0.1 |

At the default 0.56, the other instance of a repeated couplet clears for about one query in thirty, and the matched control clears for about one in a hundred. At 0.30 the other instance clears for about half, against a quarter to a half for the control, and about 1,500 other lines clear with it. The earlier table (19 Oct, one in five clearing at 0.56 for another book) is withdrawn. Its repeated couplets included lines printed twice with a word changed, and its control took a mean of four draws while the couplet took the best of its partners.

## Cross-couplet rhyme (19 Oct 2026)

**The question.** Among line pairs whose end words are different words, are rhyming ones more similar in sense than matched non-rhyming ones?

**Design.** Exploratory verse only, reprints collapsed, reserved fifth not scored. Sound is the end word only. Sense is the cosine with the end word deleted from both lines, re-embedded and not written back. R1 is a direct couplet pairing somewhere in the archive. R2 is the same CMUdict rhyme from the last stressed vowel. Controls differ under both definitions, sit in the same distance bin and the same same-poem or different-poem stratum, and match end-word frequency and line length within two tokens. The effect is the matched gap in standard deviations of line-pair cosine. The interval resamples poem groups.

**Pre-declared bar.** An effect of at least 0.05 with the interval above zero, under both R1 and R2, surviving the end-word covariate, the unrelated-end-word tercile, the Iliad cut, the no-shared-word cut, and a word-type permutation.

**Verdict: not supported.**

| Check | R1 | R2 |
|---|---|---|
| Pooled | 0.055 SD, interval −0.001 to 0.104, 241,831 pairs | 0.046 SD, interval −0.008 to 0.089, 309,864 pairs |
| Same poem, distance at least 3 | 0.076 SD, interval 0.029 to 0.113, 58,174 pairs | 0.061 SD, interval 0.011 to 0.099, 77,240 pairs |
| Different poems | 0.048 SD, interval crosses zero, 183,657 pairs | 0.041 SD, interval crosses zero, 232,624 pairs |
| With end-word similarity | 0.047 SD, interval crosses zero | 0.038 SD, interval crosses zero |
| Unrelated end words | 0.058 SD, interval crosses zero | 0.034 SD, interval crosses zero |
| Iliad excluded | 0.043 SD, interval crosses zero | 0.029 SD, interval crosses zero |
| No shared content word | 0.050 SD, interval crosses zero | 0.042 SD, interval crosses zero |
| Word-type permutation | above 99.4% of nulls | above every null |

Inside one poem both definitions clear 0.05 with the interval above zero. The pooled test does not, and neither do the cuts that take out end-word meaning, the Iliad, or shared diction. The permutation says the pooled gap is not a shuffle of rhyme labels, but it does not meet the 0.05 bar on its own. Unweighted family averages: R1 0.081 over 176 families, R2 0.049 over 216. The five largest families are about 16 to 18% of the pairs.

What this design cannot answer: a cross-couplet rhyme is a coincidence, not the poet's choice of that pairing. CMUdict mismatches period pronunciation. No sound feature beyond the end word is computed. The no-shared-content-word row is a cut from this 19 Oct run. The couplet score above keeps a shared word inside the line.

## Holdout leakage (20 Oct 2026)

A reserved line leaks when an exploratory line has the same tokens, a token Jaccard of at least 0.9, or a stored cosine of at least 0.95. No sense gap is computed. Verse filter only.

**Poem-group split** (edition, text, and book), the split the 19 Oct cross-couplet table used: 6,158 reserved lines and 26,288 exploratory. 125 reserved lines have a near-duplicate on the exploratory side. 118 are the same tokens. 92 are another book of the same Elwin text, 27 are an Iliad formula in another book, 5 are the Dunciad, and 1 is a moral essay. None are a different edition of the same poem.

**Text-family split (current).** The holdout is now one text family in five. A family is one work in one edition, every book of that printing together (`text_family_key`). A second edition stays its own family. Seed and modulus are unchanged. Re-audit of that boundary: 1,977 reserved lines and 30,469 exploratory, in 29 families, of which 5 are reserved: Temple of Fame (523), Pastorals (478), Epistle to Bathurst (417), Eloisa (366), and Epistle to Bolingbroke (193). Near-duplicates across that boundary: 2. Both are a line shared by different works, so they stay in different families. "Sweet to the world, and grateful to the skies" is in Temple of Fame and Epilogue to the Satires II. "Dumque thymo pascentur apes, dum rore cicadæ" is in Winter and in Gay's Friday. The new reserved rows are not scored.

CLI: `PYTHONSAFEPATH=1 PYTHONPATH=. ./venv/bin/python -m training.holdout_leak`.

## Test review (20 Oct 2026)

What the test battery can and cannot say, after a read of the doc, the statistical modules, and the saved results.

### Fixed in code, with the numbers re-run

| Flaw | Effect | Fix |
|---|---|---|
| Reprints counted as agreement. The old copy rule compared lowercased text with punctuation kept, so a comma or a changed word made a repeated line count as a new couplet agreeing. | The same-book gap read 0.061. With reprints set aside it reads 0.036. The bar sweep said one in five at 0.56. It is one in thirty. | `reprint_kind` compares words, and a 70% word overlap counts as a reprint, for pairs and for controls. |
| The "another book of the work" row used a control drawn from any work, the same draw as the "different work" row. | The different-work gap read 0.004 because its control included same-work couplets, which score higher. It reads 0.014 with a control from other works. | Controls are drawn from the same place as the pair. |
| The interval in the UI and CLI resampled couplet types. Couplets from one poem are not independent. | Intervals were too narrow. The doc said poems. | One engine. The interval resamples poem groups. |
| The bar sweep compared the best of several partners with the mean of four control draws. | The couplet side wins by having more draws. | Best of the same number of draws, from the same place. |
| Same-book controls were not matched on line distance, which the cross-couplet test does. | None. Matching moved the same-book gap from 0.0356 to 0.0355. | Controls are drawn inside distance bins and weighted by where the pairs sit. |
| The Sense@k pad reported means with no interval, over a 20% Ask holdout, even though nothing is tuned on the pad. The pair and axis checks used all Asks and the MRR used the holdout. | A headline from about 28 Asks with no uncertainty. | Every Ask is scored and Asks are resampled for the interval. The holdout block stays. |
| The Sound@k paired bootstrap resampled queries. Both ends of a couplet are queries, and one poem supplies many. | Intervals too tight with six poems in the saved mix. | Poems are resampled. The result says which unit it resampled. |
| The Sound@k quiz took the first 80 seeds in file order. | Only the opening lines of one poem were scored (80 seeds of a poem with 368 marked pairs). | A fixed-seed random draw of seeds, up to the cap. Leave-one-poem-out uses up to 200 per poem. |
| The fitted Sound ranker was fit on all six mix poems, then scored on one of them. | The "calibrated" row of the saved Sound@k round had seen its own test poem. | Leave-one-poem-out refits the ranker on the other five poems for each held-out poem. |
| The module text said the couplet question was written before the cosines were read. | False. The scoring changed several times after numbers were read. | Replaced with an exploratory status. |

### Sense pad results (20 Oct 2026, all 200 rows, stock MiniLM)

158 Asks, 104 Similar marks, and 96 Contrary marks. 23 Asks have both poles.

- **Similar ranking** over all 94 Asks with a Similar mark: MRR 0.367 (0.284–0.450, resampling Asks), Recall@1 0.237, Recall@5 0.447. The 20% holdout alone (32 Asks) reads 0.355 with an interval of 0.158–0.575.
- **Contrary:** Similar marks sit at cosine 0.285 and Contrary marks at 0.175, a gap of 0.110 (0.082–0.139). Where an Ask has both poles, the Similar passage is closer on 16 of 23.

**Baselines for that MRR** (200-row pad, 94 Asks, pool of 200 passages): random order 0.029, keyword overlap with the Ask 0.254, MiniLM cosine 0.362. 67 of the 94 Asks have Similar passages that share no content word with the Ask. Removing the Ask's own Contrary passages from the pool does not change the MRR. The pad is the hard case on purpose, and MiniLM is about 12 times random and about 1.4 times a keyword search on it.

**Re-run on the 209-row file** (`sense_pad (15).jsonl`, via Check Sense upload, 20 Oct 2026): Similar MRR over all 99 Asks 0.364 (0.287–0.445). Similar cosine 0.282 against Contrary 0.175. Mismatch-only gap 0.076 (0.048–0.105). The Similar passage is closer on 78% of the 32 Asks with both poles. The nine added rows moved nothing outside the interval. The project baseline file still holds the 200 rows until "Save as project baseline" is pressed in the pad.

**The pad holds mismatch cases.** 94 of the 96 Contrary marks and 69 of the 104 Similar marks quote none of the Ask's words (Coins against "Blest paper-credit!", Clockwork against "A mechanical help to the Pathetic"). That is the work of marking the passages a keyword search cannot find, and it is what makes the Contrary side a real test of cosine. The pooled gap above is partly lexical: 35 Similar marks use an Ask word, and only 2 Contrary marks do. The like-for-like comparison is mismatch against mismatch: Similar 0.250 against Contrary 0.172, a gap of 0.078 (0.048–0.107). Check Sense shows this line. Cosine separates the poles on the mismatch cases by about 0.08, and it does so unevenly (about 70% of same-Ask comparisons).

### Embedder comparison (20 Oct 2026, 200-row pad, 94 Asks, `training/compare_embedders.py`)

| Model | Parameters | Similar MRR |
|---|---|---|
| MiniLM | 23M | 0.371 |
| all-mpnet-base-v2 | 109M | 0.455 (+0.085, interval 0.010 to 0.164 against MiniLM) |
| gte-small | 33M | 0.451 (+0.080, interval 0.026 to 0.139) |
| bge-small | | 0.330 |
| bge-base | | 0.355 |
| bge-large | 335M | 0.357 |

Size does not predict the score. The best of six was picked on this pad, so the gain is probably a little overstated. gte-small's cosines are compressed: the raw Similar–Contrary gap is 0.031 against 0.110 for MiniLM, and 0.57 against 0.62 standard deviations on mismatch cases. Every cosine threshold tuned on MiniLM therefore needs rechecking. gte-small's checkpoint is float16. Loaded as is, CPU training turned every weight to NaN after one step and ran about 15 times slower. `ml.py`, the comparison, and the training now load it as float32.

**Adapting gte-small to ECCO-TCP text failed.** 300 steps of unsupervised SimCSE on 60,000 passages (CC0 `Vintage-LLM/ECCO`, with Club authors and pad-overlapping passages left out) took 4.5 minutes. The loss fell to 0.0001, which means the task became trivial. The pad MRR fell from 0.451 to 0.103 (−0.348, interval −0.436 to −0.261). The adapted model is worse and is not used. A gentler recipe (lower rate, fewer steps, or a different objective) is untested.

### Moving the site from MiniLM to gte-small (20 Oct 2026)

gte-small's cosines sit high and bunched. Random line pairs have a mean of 0.77 and an sd of 0.024, against MiniLM's 0.16 and 0.09. None of the cutoffs written against MiniLM (0.35, 0.42, 0.56, and the negative Contrary bars) would mean the same thing. Centring on the archive mean gives an sd of 0.084, close to MiniLM's. Adding one constant dimension gives cos' = 0.9 × cos(centred) + 0.10, exactly, so the shift lives in the vectors and no cutoff in the code changes. The 0.10 was chosen on the Sense pad so that the share of pairs above each MiniLM cutoff matches:

| Cutoff | 0.25 / 0.35 / 0.42 / 0.56 |
|---|---|
| Similar-marked, MiniLM | 0.62 / 0.31 / 0.15 / 0.04 |
| Similar-marked, gte-small | 0.62 / 0.30 / 0.19 / 0.02 |
| Contrary-marked, MiniLM | 0.17 / 0.03 / 0.01 / 0 |
| Contrary-marked, gte-small | 0.19 / 0.03 / 0.01 / 0 |
| Random Ask–passage, MiniLM | 0.06 / 0.01 / 0 / 0 |
| Random Ask–passage, gte-small | 0.04 / 0.01 / 0 / 0 |

Pad mean cosine: Similar 0.297 (MiniLM 0.285), Contrary 0.180 (0.175), random 0.124 (0.122). This matches how many pairs pass each bar. It does not make the two models agree on which pairs: the correlation of their cosines on random line pairs is 0.54 to 0.61. Cutoffs that were set by reading MiniLM results are therefore a starting point, not a verified setting, and should be rechecked on your own Asks after the switch.

*Superseded the same day by the score-level map below.* This centred version was live briefly. The settings were in `embed_calibration.json`, applied in `ml.embed`, and stored vectors had been rewritten the same way (385 wide). Those calibrated vectors are kept in `embedding_old`, and the previous settings in `embed_calibration.prev.json`.

### Cost of the calibration (20 Oct 2026, 94 Asks)

Centring keeps the cutoffs meaningful, but it changes the ranking, which a straight-line map of the scores would not. Pad Similar MRR:

| Variant | MRR |
|---|---|
| MiniLM | 0.370 |
| raw gte-small | 0.451 (+0.080, interval 0.022 to 0.142) |
| centred, offset gte-small (briefly live) | 0.413 (+0.043, interval −0.023 to 0.117, within noise) |

A score-level straight-line map would keep 0.451 and match the cutoffs equally well (sd 0.082, Similar 0.300, Contrary 0.179, against MiniLM's 0.285 and 0.175). But a vector cannot carry a slope above 1, so the map has to be applied at about ten cosine call sites, and the archive re-embedded raw. Partial centring does not fix it within what vectors can carry: 0.25 gives 0.458 but needs a negative offset, which vectors cannot hold either. You chose the score-level map, and it is what is live now.

### Live now: raw gte-small with a score-level map (20 Oct 2026)

**Why gte-small, not mpnet.** Pad MRR was 0.451 against 0.455 (the difference is noise), at 33M parameters against 109M, so the cheaper model was chosen. It is a small, open, locally run model, with no API and no data leaving the machine. No bigger model was needed.

**Why not fine-tune on 18th-century text.** The one attempt (ECCO-TCP, SimCSE) collapsed the model (above). The stock model stays.

**Where the map lives.** Vectors are stored raw (384 wide, `embedding` column). `ml.score_map` applies cos' = 3.5095 × cos − 2.5677 wherever a cosine meets a cutoff. `ml.cosine_similarity` and `ml.cosine_matrix` replaced the direct cosine calls in `scriblerus_search.py` and `research_graph.py` (about ten sites, including `_cos_rows` and the motif cosine). A straight line keeps every ranking, so the pad MRR is the raw model's 0.451, not the centred model's 0.413. Any code that takes a cosine of two stored vectors without those two functions sees raw gte cosines (about 0.76) and must not compare them with a cutoff.

**How the line was fitted.** `python reembed.py fit` encodes the 158 Asks in the pad against 8,000 sampled archive lines with both models, and gives gte-small MiniLM's mean and spread. Result (Ask × archive line):

| | mean | sd | median | 99th | 99.9th |
|---|---|---|---|---|---|
| MiniLM | 0.115 | 0.074 | 0.111 | 0.308 | 0.404 |
| gte-small mapped | 0.115 | 0.074 | 0.113 | 0.298 | 0.384 |
| gte-small raw | 0.764 | 0.021 | 0.764 | 0.816 | 0.841 |

**Check after the swap.** The live `embedding` column has 34,662 poem lines, all 384 wide, none missing. Random line against line, mapped: mean 0.140, sd 0.084, 99th percentile 0.350 (MiniLM random line pairs: 0.158, 0.090). Close, not identical, because the line was fitted on Ask against line and this is line against line.

**What the map does not do.** It matches the overall distribution of scores and not which pairs score high (the two models' cosines correlate at 0.54 to 0.61 on random line pairs). The mapped upper tail is slightly thinner (0.298 against 0.308 at the 99th percentile), so cutoffs near the top fire a little less often. Not yet done: a live Ask run by hand after the swap, and the pad evaluation through the live code path.

**Not covered by the re-embed.** `ingest_chroma.py` keeps its own MiniLM Chroma store. The word-bank lookup in `research_graph.py` is not touched by `reembed.py` and has not been checked.

**Operation.** `./run_api.sh` uses gte-small unless `SCRIBLER_EMBED_MODEL` is set. `backfill_embeddings.py` (called after scraping) embeds through `ml.embed`, so new rows are raw gte-small. `reembed.py` commands: `keep-minilm`, `fill`, `fit`, `swap`, `status`, `rollback`. MiniLM vectors are kept as `embedding_minilm`, and the centred vectors as `embedding_old`. Rollback: `python reembed.py rollback`, then `SCRIBLER_EMBED_MODEL=all-MiniLM-L6-v2`. The weights are in the project's `.hf_cache/` (git-ignored).

**Tests.** `training/test_embed_calibration.py` has 6 tests, all passing: the old centred-vector map (affine in cosine, unit length), the score map is a straight line and keeps ranking, no calibration leaves a cosine alone, `cosine_matrix` applies the map, and `fit_score_map` reproduces the target mean and spread. `training/test_compare_embedders.py` and `training/test_adapt_embedder.py` cover the comparison and the (failed) adaptation scripts. One unrelated test, `test_contrary_concepts.py::test_two_word_later_prompt_is_still_searched`, still fails.

**Tables above that used MiniLM.** The couplet, cross-couplet, bar-sweep, and holdout sections were produced with stored MiniLM vectors. Only the gte-small couplet re-run (next) has been repeated. Re-running the others on the live vectors has not been done.

### Couplet test re-run with gte-small (20 Oct 2026)

Same families split, same masked lines, same controls. Only the embedder changed (`SCRIBLER_EMBED_MODEL=thenlper/gte-small`). Gap per end-word pair, end word deleted, other words kept, with the MiniLM figure in brackets:

| Place | gte-small [MiniLM] |
|---|---|
| Same book | 0.0094 [0.0355] |
| Another book of the work | 0.0081 [0.0304] |
| A different work | 0.0032 [0.0127] |

gte-small cosines are compressed, so compare the ratio. The gte-small gap is 0.25 to 0.27 of the MiniLM gap in all three rows, and the pad's Similar–Contrary gap on mismatch cases is 0.23 of MiniLM's. Against the instrument's own pole gap, the couplet gap is 0.46 (MiniLM) and 0.52 (gte-small).

*Iliad* left out, gte-small [MiniLM]: same book 0.0027 (0.0003 to 0.0058) [0.0067, interval crossing 0]; another book 0.0024 (−0.0003 to 0.0049) [0.0118, 0.0028 to 0.0198]; a different work 0.0029 (0.0017 to 0.0042) [0.0112]. Near reprints kept: 0.0141 / 0.0084 / 0.0034.

Reading: the gap is not a MiniLM artifact. A different, better-scoring model gives the same ordering and the same size relative to its own scale. Nothing else changes: the gap is small, much of it comes from the *Iliad*, and the numbers are still exploratory. The "end words still in" reference row in that run used stored MiniLM vectors, so it is not comparable.

### Sound@k, each poem held out in turn (20 Oct 2026)

No new marking: the same gold, six test sets instead of one. For each of the six mix poems, the calibrated weights and the fitted ranker are refit on the other five, then all four mixes are scored on the held-out poem. 678 quiz lines (up to 200 per poem, drawn at random). `python -m training.eval_sound <round_id> --write`, and every Calibrate run now does it.

| Held-out poem | Lines | Built-in | Equal | Couplet guess | Fitted |
|---|---|---|---|---|---|
| Addison, *Campaign* | 200 | 0.334 | 0.323 | 0.329 | 0.333 |
| Gay, *Shepherd's Week* Monday | 124 | 0.540 | 0.560 | 0.569 | 0.560 |
| Gay, *Shepherd's Week* Prologue | 96 | 0.529 | 0.540 | 0.542 | 0.538 |
| Pope, *Essay on Criticism* | 47 | 0.663 | 0.651 | 0.670 | 0.697 |
| Pope, *Rape of the Lock* | 148 | 0.573 | 0.575 | 0.574 | 0.580 |
| Swift, *Description of a Shower* | 63 | 0.814 | 0.815 | 0.824 | 0.832 |
| Average of poems | | 0.576 | 0.577 | 0.585 | 0.590 |

Paired differences in MRR, resampling poems: fitted against equal +0.008 (0.002 to 0.018); fitted against built-in +0.010 (0.003 to 0.020); equal against built-in +0.002 (−0.008 to 0.013); couplet guess against built-in +0.007 (−0.001 to 0.019).

Reading: with each poem held out, the fitted ranker is ahead of the built-in mix by about one point of MRR, and the interval clears zero. It is the best mix in three poems (*Essay on Criticism*, *Rape of the Lock*, *Shower*), the couplet guess is best in the two Gay poems, and the built-in mix is best on *Campaign*. The one-poem round that said no mix differed was a single poem in which the fitted mix did not help. The gain is small, the gaps between poems are far larger than the gaps between mixes (0.33 to 0.83), and six poems is few. Do not read it as "the ranker is good". Read it as "the ranker is not worse, and slightly better on Pope".

### Open, not fixed

- Every published number is exploratory. The reserved five families have never been scored, so there is no confirmatory result for any claim.
- The *Iliad* carries the couplet gap. Outside it the same-book interval crosses zero. A claim about Pope's couplets needs the other poems to show it on their own, and the poem groups outside the *Iliad* are few (34 for same book).
- Cosine measures topical closeness. A gap of 0.01 to 0.04 on lines near 0.27 does not say the sound carries a shared meaning. It says repeated couplets sit slightly closer than couplets that share one end word.
- The Sense pad has one rater and no agreement figure. Its pool is the pad's own passages, so the Similar ranking is easier than ranking Club lines, and Check Sense says nothing about Club retrieval. The Contrary side is the hard side, and it is what the pad was built to hold.
- Sound@k with six held-out poems rests on six poems. The interval resamples poems, and six blocks give a percentile interval that is probably still a little narrow. The one-point gain for the fitted ranker is small, and it is not the same size in every poem.
- The contrary and widen tests (`test_contrary_*`) use canned model replies. They check code paths when Ollama answers a certain way and say nothing about whether the model answers that way. One test in that file currently fails (`test_two_word_later_prompt_is_still_searched`) and predates this review.
- The seed-word test (`sound_sense_hypothesis`) and the cross-couplet test were not rebuilt in this review. The seed-word result is withdrawn. The cross-couplet table is the 19 Oct run on the poem-group split.

---

## How to extend this file

Rewrite the dated section when a quiz, desk mark, hop, ranking piece, or dataset wiring changes. Ideas that are not live stay in *Worth next* (honest triage) or *Still not a method*, and are not mixed into the live engine tables.