# ScriblerBot (frontend)

Next.js UI for Sound / Sense over the Scriblerus corpus. API on `:8000` is proxied at `/api-backend`.

Sense embeddings are **`thenlper/gte-small` (Sense SLM)** in Postgres — not MiniLM (legacy rollback only), not MLMs (masked LMs). Sense pad gold + IR figures are documented in the repo-root [`README.md`](../README.md) and [`TOOL_METHODS.md`](../TOOL_METHODS.md). Sound Calibrate / Sound@k stay on the Sound desk path and do not share Sense IR figure files.

**Fine-tuning (planned, not live).** Pad marks do not change retrieve today. After freeze → baselines → ablations: contrastive gte-small on Similar positives / Contrary hard negatives, splits **by Ask**, held-out MRR/MAP/nDCG vs stock. Desk stages (invent, period pull, poles, windows) stay ablations — not replaced by FT. Plan: root [`README.md`](../README.md) (Sense IR · Fine-tuning) · [`SENSE_IR_TODO.md`](../SENSE_IR_TODO.md) · [`SENSE_IR_ABLATIONS.md`](../SENSE_IR_ABLATIONS.md) §7.

**Sound desk seed.** `public/sound_corpus.jsonl` seeds the Corpus bag on a browser's first visit (`ScansionDesk.tsx`, `loadSharedCorpus`). Local poems always win, and an emptied bag is never re-seeded.

**Contrary foil steering (phases 1–2 of 4 built).** `app/utils/hitlContrary.ts` holds the per-Ask ban list (`localStorage`, whole-phrase key, 24 h expiry) and posts steering events to `/api-backend/scriblerus/feedback/contrary`. `UIContainer.tsx` sends `contrary_banned` and logs a `final_retrieve` event, only when `relation === "opposite"`. With no bans a search is unchanged, and Similar never calls any of this. Foil cards (Keep / Drop, `FoilDesk.tsx`) render above the results; bans go out as `contrary_banned` and are matched as whole phrases on the backend. Diagram and rules: root [`README.md`](../README.md) → *Contrary foil steering*.

```bash
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).
