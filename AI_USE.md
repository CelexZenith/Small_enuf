# How AI tools were used

| Tool | Used for | What I checked or changed myself |
|---|---|---|
| Claude | Initial project plan and architecture notes | Used for planning only; missing reference code was rewritten from scratch and all limits/metrics were re-measured during implementation |
| Gemini | Second project plan; merged ideas into final `PLAN.md` | Used for planning only; dataset counts, licences, and taxon IDs were re-verified against live APIs before downloading |
| Google Antigravity | Implementation (skeleton, data/manifest scripts, training pipeline, Colab notebook, Phase 4–7 evaluation & packaging) | Reviewed all 22 contact sheets and flagged capybara/wild-boar mislabels in `pig`, plus bones/skulls/scat/roadkill and blank frames (leading to the iNaturalist `Organism` filter, `Dead`/non-organism rejection, and blank filter); ran Phase 3 training on Google Colab Tesla T4; approved locking Phase 1 splits, freezing `C1_seed44`, and running `scripts/final_eval.py` once |

## Decisions I made
- Approved the 4-pool dataset design, download plan, and locked Phase 1 splits (`data/manifest.csv`).
- Visually reviewed contact sheets (`data/contact_sheets/`) and flagged capybara/wild-boar issues in `pig` plus bones/blank frames in `wild boar`.
- Decided to shift Phase 3 training to Google Colab Tesla T4 GPU after local CPU `A0` took 34m 16s.
- Approved freezing `C1_seed44` (`frozen` tag) before the single sealed evaluation, and approved running `scripts/final_eval.py` once.

## Things the AI got wrong and how I caught them
1. **iNaturalist taxon IDs from web search were wrong** (`Bubalus bubalis`, `Equus asinus`, `Sus scrofa`). Caught by querying `/v1/taxa` directly instead of trusting search summaries.
2. **Bones, skulls, scat, and blank frames appeared in iNaturalist downloads** (`wild boar`, `pig`, `goat`, `camel`). Caught during human contact-sheet review; fixed with `Evidence of Presence = Organism` (`term_id=22, term_value_id=24`), client-side `Dead`/non-organism rejection (687 rejected), and a uniform blank/flat image filter.
3. **`inference.py` initially imported `FAMILIAR_CLASSES` from `src.models`**, which would have imported PyTorch during offline inference. Caught and fixed by extracting zero-dependency `src/constants.py`.
4. **Contact-sheet captions truncated Open Images IDs at 20 chars**, causing 10 of 12 manual Open Images exclusions not to match on the first pass (`excluded_manual: 5`). Caught by checking `build_manifest.py` filter stats; fixed with `00–99` badges and `*_index.txt` sidecars.
5. **Mendeley `fwm6z9tv3f` turned out to be a Roboflow export stretched to 640×640 with 3× pre-augmentation** (and a mislabeled cow/buffalo in `camel`). Caught by reading `README.roboflow.txt` and inspecting dry-run Grad-CAMs.
6. **`src/train.py` left `backbone_lr` stuck at `0.0` after head-only warm-up when `scheduler="none"`** (and consumed patience during warm-up). Caught during pre-Colab code audit and fixed before launching Phase 3.
7. **Two initial unit test assertions had math errors** (`test_cosine_score_and_zero_norm_fail_safe` and `test_deduplicate_collapses_near_dups_and_drops_conflicts` chaining via Union-Find). Caught by running `pytest -v`.
