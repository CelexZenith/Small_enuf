# Project rules
Spec: PLAN.md (read the relevant section before each task). Progress log: PROGRESS.md.

Hard limits, final model: input <= 128x128, one image, offline CPU; <= 1,000,000 parameters
(frozen ones included); weights file <= 5 MiB (5,242,880 bytes) without zip compression;
<= 100,000,000 MACs per image. Run `python -m src.limits` after any model change.

Never break these:
1. Sealed classes (deer, monkey, donkey, wild boar) are never used for training, augmentation,
   threshold selection, score selection, model selection or debugging. Data scripts may download,
   hash and de-duplicate them, and the human may view them to remove bad labels, but only
   scripts/final_eval.py may run a model on them.
2. The familiar test split is not used to choose anything.
3. Split BEFORE augmentation. Near-duplicates never cross splits.
4. Change one thing per experiment. Every run has a config file and a row in results/runs.csv.
5. Never invent a number, dataset, licence or link. Every number in README.md must come from a
   file in results/. If something failed or was not run, say so.
6. Keep preprocessing in src/preprocess.py only; notebook and inference.py both import it.
7. Do not commit datasets, tokens or .env files. Commit manifests, configs, results and final weights.
8. Stop and ask before: changing classes, changing splits after Phase 1, or re-running final evaluation.

Code hygiene:
- On Windows use DataLoader num_workers=0. Read and write all text files with encoding="utf-8".
- Use pathlib; store relative POSIX paths in manifests and results. No absolute paths.
- train.py has --fast-dev-run (2 epochs, 32 images per class). It writes only to a git-ignored
  scratch/ folder, never to results/ or models/, and never reads test or sealed images.

After each task: append what was done, what was verified, and open issues to PROGRESS.md.
