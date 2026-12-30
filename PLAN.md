# PLAN: "Small enough" (CodeChef-VIT AI/ML Recruitment 2027, Task 2)

This file is the single source of truth. Agent: read all of it before doing anything.

---

## 0. How to use this file (for the human)

1. Create an empty public GitHub repo, clone it, put this file at its root as `PLAN.md`, and open the folder in Antigravity.
2. In **Settings > General**, set **Plan Review Policy** to request review.
3. Run the phases in section 11 **one at a time**, one fresh conversation per phase. Each prompt starts with `/plan`, so the agent stops for your approval before building.
4. Do not start a phase until the previous phase's **gate** passes. Check it yourself; don't take the agent's word.
5. Section 12 lists what only you can do.

Do not paste this whole file into a rules file. Antigravity truncates rule files above 24,000 bytes. Phase 0 creates a short `AGENTS.md` from section 1, which points back here.

---

## 1. Standing rules (copy verbatim into `AGENTS.md`)

```markdown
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
```

---

## 2. The task, as a checklist

The farmer's camera already captures one frame when it sees an animal. The model decides:
**familiar animal -> skip; unfamiliar or unsure -> record and alert.**

| ID | Requirement |
|----|-------------|
| R1 | 8-10 familiar classes, >= 200 distinct images each before augmentation |
| R2 | Separate train / validation / test images |
| R3 | >= 2 extra animal classes reserved for the final unfamiliar test; never used to train or tune |
| R4 | A small CNN designed and trained from scratch (PyTorch here) |
| R5 | An improved version, compared with R4 on the same split; pretrained fine-tuning allowed |
| R6 | Effect of changing one thing at a time |
| R7 | Explain architecture, training choices and the record decision |
| R8 | Meet all camera limits (section 1) |
| R9 | Report parameters, file size, MACs, average CPU time per image |
| R10 | Familiar test accuracy and macro F1; unnecessary-record rate; missed-unfamiliar rate |
| R11 | Explain one mistake of each kind, if any |
| R12 | Public repo with `notebook.ipynb` (reproducible training, validation curves, comparison) |
| R13 | Final weights and `inference.py`: class or "unfamiliar", confidence, record/skip |
| R14 | `README.md`: dataset links, class names, setup, results, inference steps |
| R15 | `AI_USE.md` (required here, since AI tools are used) |
| B  | Bonus: confused images, dim lighting, size reduction |

---

## 3. Design thinking (why the plan looks like this)

- **This is open-set recognition, not 9-class classification.** A softmax classifier always picks a familiar class, even for a deer. The decision rule matters as much as the network.
- **The two errors cost different amounts.** A missed intruder is the real failure; a spare recording costs memory. Set an explicit budget (at most about 10% of familiar frames recorded), then miss as few unfamiliar animals as possible inside it.
- **2 am frames are not daytime photos.** Expect grey infrared, darkness, noise, and animals partly in frame. Train and test for that.
- **Source can fake the unfamiliar result too.** If familiar animals are small web photos and intruders are large iNaturalist photos, a model can separate them by image style and look better than it is.
- **Fail safe.** Low score, NaN, unreadable file, any error -> record.
- **Dataset source is a hidden label.** If buffalo comes only from one dataset and cow only from another, the network can learn image style instead of animal. Mix sources within classes and measure it.

### Measured budget (Phase 0 implementation, 9 classes, 128x128)

| Model | Parameters | state_dict (FP32)* | MACs (`src.limits` / `thop` / `ptflops`) | 1-thread CPU** |
|---|---|---|---|---|
| `baseline_cnn` | 394,921 | 1.51 MiB | 63.1 M / 63.1 M / 64.5 M | 11.65 ms (med 11.68, p95 13.95) |
| `baseline_cnn_bn` | 395,913 | 1.52 MiB | 63.1 M / 63.7 M / 65.1 M | 12.16 ms (med 12.06, p95 14.37) |
| `edgenet` | 609,437 | 2.41 MiB | 41.7 M / 43.8 M / 44.7 M | 17.76 ms (med 17.63, p95 21.36) |
| `mobilenet_v3_small_slim` | 932,201 | 3.67 MiB | 18.2 M / 19.3 M / 19.7 M | 15.03 ms (med 14.97, p95 20.04) |

*Worst-case uncompressed serialization (`max` of legacy pickle and `ZIP_STORED`). FP16 measurement on `mobilenet_v3_small_slim`: 3,848,923 -> 1,959,003 bytes (`ZIP_STORED`); 3,813,983 -> 1,925,356 bytes (legacy uncompressed).
**Network only, 1 thread, batch 1, 20 warm-up + 200 timed runs on `13th Gen Intel(R) Core(TM) i7-13620H` (PyTorch 2.16.0+cpu, Python 3.12.13).
MACs count Conv2d and Linear layers; `thop` and `ptflops` include additional norm/activation/pooling ops (+2–7%). All three are well under 100 M.

**Traps already checked:**
- Stock MobileNetV3-Small has 2,542,856 parameters: **over the limit**.
- Swapping only its last layer still gives 1,527,081: **over**. Replace the whole classifier with one `Linear(576, 9)`.
- A plain CNN with a stride-1 first layer at 128x128 blows through the MAC budget quickly. Use stride 2 first.

---

## 4. Data

### 4.1 Four disjoint pools

| Pool | Classes | Used for |
|---|---|---|
| **Familiar (9)** | cow, buffalo, goat, sheep, horse, pig, dog, cat, chicken | train / val / test, 70/15/15 |
| **Exposure** | elephant, squirrel, butterfly, spider, rabbit | outlier-exposure training only (run C1) |
| **Tune** | camel, fox, bear, zebra | choosing the score type and comparing runs |
| **Sealed** | deer, monkey, donkey, wild boar | one final evaluation |

Why these sealed classes: they are plausible farm intruders, and donkey vs horse and wild boar vs pig are hard cases. Deer and donkey are not among the 1,000 ImageNet-1k labels; monkeys and wild boar are, so a pretrained backbone has seen them. ImageNet-1k also has deer look-alikes (gazelle, impala, hartebeest) and water buffalo. **State this in the README.**

### 4.2 Sources (agent: verify counts, licences and availability before downloading)

| Source | Use | Licence as listed | Notes |
|---|---|---|---|
| [Rapidata/Animals-10](https://huggingface.co/datasets/Rapidata/Animals-10) | cow, sheep, horse, dog, cat, chicken; elephant, squirrel, butterfly, spider | GPL-2.0 | Crowd-cleaned Animals-10, 23,554 images, small (60-300 px wide) |
| [Five herbivores, Mendeley](https://data.mendeley.com/datasets/fwm6z9tv3f) | buffalo, goat, cow, sheep; camel | CC BY 4.0 | Image origins and augmentation not stated: inspect and de-duplicate |
| [Open Images V7](https://docs.voxel51.com/dataset_zoo/datasets/open_images_v7.html) via FiftyOne | goat, pig, second source for others; rabbit, fox, bear, zebra, deer, monkey | check per image | Has no "Buffalo" or "Donkey" class |
| [iNaturalist open data](https://registry.opendata.aws/inaturalist-open-data) / API | buffalo (*Bubalus bubalis*), donkey (*Equus asinus*), wild boar (*Sus scrofa*) | per photo; keep CC0, CC BY, CC BY-NC | Captive animals are often not "research grade". Exclude *Sus scrofa domesticus* from wild boar |

Checked on 30 Dec 2026: Rapidata/Animals-10 lists 10 classes, 23,554 images and GPL-2.0, with image widths of 60-300 px. It is a cleaned copy of a Kaggle set, so say in the README that rights to individual photos may not be established. The Mendeley page lists 10,000 box-annotated single-animal images of buffalo, camel, cow, goat and sheep; still inspect it for near-duplicates, because the usable count may be far lower.

**Keep sources balanced across pools:** where licences allow, put some iNaturalist or Open Images photos into familiar classes too, send every source through the same resize path, and report the sealed miss rate by source.

Targets: about 1,000 images per familiar class (minimum 400 to aim for; 200 is the hard floor **after** cleaning); 200-500 per tune and sealed class. Every familiar class should have at least two sources where possible.

Take the second source for dog, cat, chicken, cow, sheep and horse from Open Images (where the class is available), and consider iNaturalist as a second source for pig. Record any familiar class that ends up with one source as a limitation.

### 4.3 Cleaning and splitting

1. Download into `data/raw/<source>/<class>/`.
2. For box-labelled sources: keep images with exactly one animal class and a box covering at least about 10% of the frame. Keep the whole frame, not a crop.
3. Drop unreadable files and images under 64 px on the short side.
4. Compute SHA-1 and a 64-bit perceptual hash (`imagehash.phash`; convert with `int(str(h), 16)`).
5. `src/splits.py`: group near-duplicates (pHash Hamming distance <= 4, the same value everywhere), keep one per group, drop groups with conflicting labels, split with seed 42. Run it on familiar images only, then drop any tune or sealed image within Hamming distance 4 of a familiar one.
6. Write `data/manifest.csv`: `path,label,pool,split,source,source_id,url,licence,attribution,sha1,phash`. **Commit this file.**
7. Make a contact sheet (random 100 per class) for human audit. Remove toys, drawings, meat, carcasses and mislabels, list the removed IDs in `data/excluded.txt`, then re-split. Finish this **before the first training run**, so no image changes split after a model has seen it.
8. A test must fail if any sha1 or near-duplicate group appears in two splits or pools.

---

## 5. Preprocessing and augmentation

- **Evaluation and inference:** fix EXIF rotation, RGB, letterbox to 128x128 (keep the whole frame), ImageNet mean/std.
- **Standard augmentation:** random resized crop (0.5-1.0), horizontal flip, mild colour jitter.
- **Night augmentation** (40% of images): greyscale with probability 0.6, gamma 1.0-2.2, brightness 0.25-1.0, Gaussian noise up to 0.05.
- Cache resized copies on disk so training is not bottlenecked by JPEG decoding.

---

## 6. Models and experiments

### 6.1 Training recipe

- Cross-entropy; AdamW, lr 1e-3, weight decay 0.01, batch 128; up to 60 epochs, early stop on validation macro F1 (patience 10). Class weights only if the largest class is more than 2x the smallest.
- Pretrained run: train the head only for 3 epochs (backbone in eval mode), then all layers for up to 20 epochs with backbone lr 1e-4 and head lr 1e-3.
- Seed Python, NumPy and PyTorch. Log per-epoch train/val loss, accuracy and macro F1.
- **First sanity check:** the model must overfit 64 images to about 100%. If it can't, fix the pipeline before anything else.

### 6.2 One-change ladder

Each run changes one thing from its parent. Judge each run by the metric it is meant to improve, fixed **before** running it:

| Runs | Keep the change if |
|---|---|
| A1, A2, A4, A5, B1, B2 | clean validation macro F1 improves |
| A3 (night augmentation) | **night-validation** macro F1 improves and clean validation macro F1 drops by no more than 2 points |
| C1 (outlier exposure) | tune miss rate at the 10% budget falls and clean validation macro F1 drops by no more than 2 points |

**Night-validation** is a fixed, seeded copy of the familiar validation images with section 5's night transform applied to every image. Never regenerate it between runs.

**Noise floor:** run A0 with 3 seeds first. A gain smaller than twice A0's standard deviation is "no clear effect": report it as such and keep the simpler option.

B2 changes the initial weights and also the training recipe that pretrained weights need. Say so in the README instead of calling it a pure one-change comparison.

If a change is not kept, report it anyway and use the last kept run as parent.

| Run | Parent | The one change | Question answered |
|---|---|---|---|
| A0 | none | BaselineCNN, no augmentation | **the from-scratch baseline** |
| A1 | A0 | add BatchNorm | does normalisation help? |
| A2 | A1 | standard augmentation | less overfitting? |
| A3 | A2 | night augmentation | robustness vs day accuracy |
| A4 | A3 | cosine schedule with warm-up | training schedule |
| A5 | A4 | architecture -> EdgeNet | depthwise-separable + residual |
| B1 | A4 | architecture -> slim MobileNetV3-Small, random init | better architecture? |
| B2 | B1 | ImageNet weights (with the fine-tuning recipe) | value of transfer learning |
| C1 | best of A5/B1/B2 | outlier exposure | better unfamiliar detection? |

Outlier exposure loss: `CE(familiar) + 0.5 * mean(-mean(log_softmax(logits_exposure), dim=1))`. It pushes exposure images towards a uniform, unsure output.

Run the final model with 3 seeds too, and report mean and standard deviation for it and A0. Choose which seed's weights to ship by validation only.

---

### 6.3 Optional stretch runs (only when A0 to C1 are finished; all before the freeze)

One change each, parent = best kept run. Keep only if the tune miss rate at the 10% budget falls and clean validation macro F1 drops by no more than 2 points.

| Run | The one change | Cost at inference |
|---|---|---|
| D1 | distillation: a larger pretrained teacher, fine-tuned on the familiar train split, supplies soft targets to the small model | none |
| D2 | LogitNorm loss in place of plain cross-entropy | none |
| D3 | exponential moving average of weights | none |
| D4 | average the logits of the image and its mirror | MACs and CPU time about double (slim MobileNet: about 36.4 M MACs) |

Do them in this order and stop when time runs out. None is guaranteed to help. D1 gives the small model a teacher that has seen ImageNet; say so in the README.

**Faster training:** use mixed precision on the GPU, cache resized images, and save a checkpoint every epoch.

---

## 7. The record/skip decision

1. `score = familiarity(logits)`. Higher means more familiar. Candidates: max softmax probability, max logit, energy (`T * logsumexp(logits / T)`), and cosine similarity to the nearest class mean of the penultimate features (means computed from the train split, stored in the weights file and counted as parameters: 9 x 576 = 5,184 for slim MobileNet). Also try temperature-scaled max softmax. Fit `T` by minimising NLL on familiar validation, report NLL and ECE before and after, and keep energy at `T = 1` unless a config says otherwise. All reuse one forward pass, so no retraining is needed.
2. **Choose the score type** by AUROC of familiar-validation vs tune pool.
3. **Choose the threshold** from familiar validation only: `tau = quantile(val_scores, 0.10)`.
4. `score >= tau` -> skip. Otherwise (including NaN) -> record.
   Also try one `tau` per predicted class (the same quantile within each class), so no single class takes most of the false alarms. Keep it only if the tune miss rate falls.
5. Also plot the trade-off at record budgets of 1%, 5%, 10% and 20% so the farmer's choice is visible.

**Final model selection:** among runs inside all limits whose clean validation macro F1 is within 2 points of the best such run, lowest missed-unfamiliar rate on the tune pool at the 10% budget; break ties by validation macro F1. Freeze weights, score type, `T` and `tau` in `models/decision.json` and tag the commit `frozen` **before** Phase 5.

---

## 8. Evaluation and reporting

**Definitions (put these in the README):**
- Unnecessary-record rate = familiar test frames marked record / all familiar test frames.
- Missed-unfamiliar rate = unfamiliar frames marked skip / all unfamiliar frames.
- Accuracy and macro F1 = 9-class argmax on the familiar test split, independent of the threshold.

**Required outputs in `results/`:**
- `runs.csv`: run, parent, change, seed, params, MiB, MACs, CPU ms, val accuracy, val macro F1, tune AUROC, tune miss rate.
- Training and validation curves for A0 and the final model.
- Comparison table A0 vs final on the same test split.
- 9x9 confusion matrix; miss rate per sealed class with bootstrap 95% confidence intervals.
- Unnecessary-record rate **per familiar class**: a 10% average can hide one class that is recorded far more often.
- AUROC of familiar test vs sealed pool (threshold-independent).
- FPR@95TPR on the same two pools (unfamiliar is the positive class): the share of familiar frames recorded when 95% of unfamiliar frames are caught. It is a report only and never changes `tau`.
- Histogram of familiarity scores, familiar test vs sealed, with `tau` marked.
- Per-class precision and recall.
- Grad-CAM (last convolution layer, PyTorch `final.pt`) on the mistake examples. Pick them by a fixed rule: the highest-scoring missed intruders and the lowest-scoring unnecessary records. Grad-CAM shows where the network looked, not proof of why it failed.
- One unnecessary recording and one missed intruder: image, score, `tau`, nearest class, explanation. If a type of mistake never happened, say so.
- Cross-source check: retrain the final config with one source of a two-source class held out, and report recall on that source (a diagnostic, not used for selection).

CPU time: one thread, batch size 1, 20 warm-up runs then 200 timed; report mean, median and p95, preprocessing and forward-pass time separately, the CPU model, and end-to-end time including image loading.

`scripts/final_eval.py` must refuse to run if `results/sealed_eval.json` already exists. Because only this script may run a model on sealed images, it also produces the Grad-CAM images and the degradation sweep (section 9) in that one run.

Give it a `--dry-run` mode that uses familiar validation and tune images, writes only to `scratch/`, and never opens sealed or familiar test images. Run the whole evaluation this way before the single real run, so a crash does not spoil it.

**If sealed results are poor, report them as they are.** Do not go back and tune.

---

## 9. Bonus work

1. **Confused images:** grid of the most confident mistakes with a short cause for each (pose, occlusion, look-alike, lighting, label noise).
2. **Night stress test:** on the familiar test and sealed sets, apply (with fixed seeds, code in `src/degrade.py`):
   - brightness 1.0, 0.5, 0.25, 0.1, 0.05 with Poisson-Gaussian sensor noise;
   - infrared-style greyscale with a radial vignette;
   - motion blur with kernel sizes 3, 7 and 11.

   Plot accuracy and both error rates. Check that the camera **fails safe**: as frames get worse it should record more, not skip intruders. Report it if it does not. `final_eval.py` computes all of this during its single run (Phase 6 only plots the saved numbers). State that these are synthetic effects, not real infrared footage.
3. **Size reduction:** save weights as FP16 (measured on the slim MobileNet: 3,847,923 -> 1,952,107 bytes) and report the metric change. Optional: INT8 via ONNX Runtime static quantisation. Neither changes the parameter count.
4. **Optional story demo:** `scripts/night_replay.py` plays 100 frames (mostly one kind of cow, a few intruders) and compares recordings with "record everything". Only after `final_eval.py` has run, and use tune-pool intruders, not sealed ones.

---

## 10. Repository layout and deliverables

**Framework:** train in PyTorch; run the camera side with ONNX Runtime.
- Export the frozen model to `models/final.onnx`; `inference.py` needs only `onnxruntime`, NumPy and Pillow.
- Write `src/preprocess.py`'s evaluation path with NumPy and Pillow only, so inference never imports PyTorch.
- A test must show ONNX and PyTorch logits agree within 1e-4 on fixed inputs.
- Check the 5 MiB limit on the `.onnx` file too, and report CPU time for both runtimes. Do not claim a speed-up you did not measure.

```
.
├── AGENTS.md  PLAN.md  PROGRESS.md  README.md  AI_USE.md
├── notebook.ipynb          # runs top to bottom; calls src/; outputs saved
├── inference.py
├── requirements.txt        # pinned to versions actually used
├── src/                    # models, limits, preprocess, decision, splits, data, train, evaluate, degrade, gradcam
├── configs/                # one file per run
├── scripts/                # download_data, build_manifest, final_eval, night_replay, update_readme
├── tests/                  # limits, leakage, decision, inference
├── data/manifest.csv       # images themselves are git-ignored
├── models/final.pt  final.onnx  decision.json
├── samples/                # 3-4 images you own or that are CC-licensed, with credit
└── results/
```

`inference.py` prints one JSON line per image:
`{"image", "prediction", "nearest_class", "confidence", "score", "decision"}` where `prediction` is a class or `"unfamiliar"` and `decision` is `skip` or `record`. `confidence` is the temperature-scaled softmax probability of the nearest familiar class (`T` from `models/decision.json`); say so in the README. `score` is the value compared with `tau`. Expose `predict_image()` for use from Python.

`tests/test_inference.py` runs inference in a separate process with network sockets blocked and `TORCH_HOME` set to an empty folder, on RGB, greyscale and RGBA samples. It checks the JSON keys, that confidence is in [0, 1], and that PyTorch was not imported.

`scripts/update_readme.py` fills the README results tables from the files in `results/`, so no number is typed by hand.

`README.md` order: problem in two lines; results table; how the decision works; datasets with links and licences; class pools; setup; inference; reproduce training; limitations.

Limitations to state honestly: a familiar and an unfamiliar animal in one frame may be skipped; web photos differ from fixed-camera night footage; pretraining exposure to some "unfamiliar" classes; possible source bias.

`AI_USE.md` must reflect what really happened:

```markdown
# How AI tools were used
| Tool | Used for | What I checked or changed myself |
|---|---|---|
| Claude | project plan and reference code | |
| Gemini | second project plan; some ideas merged into the final plan | |
| Google Antigravity | implementation | |
## Decisions I made
## Things the AI got wrong and how I caught them
## What I can explain without help
```

---

## 11. Build phases (paste one prompt per conversation)

**If a usage limit cuts a session off:** commit after every working step, then open a new conversation with:
```
/plan Read PLAN.md, AGENTS.md and PROGRESS.md, then check git status. List what is finished and verified
in the current phase and what is not. Continue only the unfinished part. Do not redo finished runs.
```
Ask the agent to update `PROGRESS.md` after each step, not only at the end of a phase, and to checkpoint training every epoch.

### Phase 0: skeleton
```
/plan Read PLAN.md fully. Do Phase 0 only: create AGENTS.md from section 1, PROGRESS.md, the layout in
section 10, .gitignore, requirements.txt, and the reference code from the appendix (if the appendix has
no code, follow the note there). Add tests for limits,
the decision functions and split leakage, and the MAC cross-check. Do not download data.
```
**Gate:** `python -m src.limits` shows PASS for all four models; tests pass.

### Phase 1: data
```
/plan Phase 1 (PLAN.md section 4). First check each source and report real class counts and licences,
and wait for my approval. Then write the download and manifest scripts, de-duplicate, split, and make
contact sheets per class. Flag anything that looks wrong. Do not train.
```
**Gate:** every familiar class has >= 200 distinct images after cleaning; leakage test passes; you have looked at every contact sheet; counts table (class x source x split) saved.

### Phase 2: baseline
```
/plan Phase 2: write the training and evaluation code and the notebook skeleton. Pass the 64-image overfit
test and a --fast-dev-run, then train run A0 and report curves and validation metrics. Make it runnable on Colab or Kaggle GPU.
Also write a working inference.py (provisional threshold) and a short README now, so the repo is
submittable early and improves from there.
```
**Gate:** overfit test passes; A0 row in `runs.csv`; notebook runs top to bottom.

### Phase 3: experiments
```
/plan Phase 3 (section 6.2). Run A1 to C1 one change at a time, one config per run. After each run, tell me
the change in validation macro F1 and tune AUROC and whether to keep it, with your reason. Do not start section 6.3 unless I ask.
```
**Gate:** each row differs from its parent in one stated thing; all rows filled from real runs.

### Phase 4: decision and freeze
```
/plan Phase 4 (section 7). Compare score types on the chosen models, pick the final model by the stated rule,
save models/final.pt and models/decision.json, export models/final.onnx with the parity test (section 10),
re-check limits on the saved files. Show me before tagging.
```
**Gate:** limits pass on the saved file; you agree; commit tagged `frozen`.

### Phase 5: final evaluation (once)
```
/plan Phase 5: first run scripts/final_eval.py --dry-run and show me the outputs. After I approve, run it once on the frozen model and produce everything in section 8.
The single run must also save per-image scores, the section 9 night stress test, Grad-CAM images, per-class error rates
and sealed AUROC. Change no model, threshold or preprocessing, whatever the results are.
```
**Gate:** `results/sealed_eval.json` exists; weights unchanged since the `frozen` tag.

### Phase 6: bonus
```
/plan Phase 6 (section 9), items 1 to 3. Item 4 only if I ask.
```

### Phase 7: package
```
/plan Phase 7: write README.md and a draft AI_USE.md. Then clone the repo into a clean folder, make a new
virtual environment, follow the README exactly, and fix whatever breaks. Finally, audit requirements R1 to
R15 one by one and give file and line evidence for each.
```
**Gate:** fresh clone works offline after install; every R-item has evidence.

### If time runs short, cut in this order
Section 6.3 stretch runs -> night replay demo -> INT8 -> cross-source check -> extra seeds -> A4/A5.
**Never cut:** leakage checks, sealed discipline, A0 vs final comparison, limits report, README, AI_USE.

---

## 12. Only you can do these

- [ ] Check the task number and requirements against the official task statement (the two source plans say "Task 2" and "Task H2").
- [ ] Create the accounts and tokens you need (GitHub, Kaggle or Colab). Keep tokens out of the repo.
- [ ] Look through the contact sheets.
- [ ] Run or monitor the GPU training and check that the numbers match the logs.
- [ ] Write the two mistake explanations in your own words after looking at the images.
- [ ] Fill in `AI_USE.md` truthfully.
- [ ] Open the repo link in a private window before submitting.

- [ ] Study `private_study_notes.md` (kept outside the repo) until you can explain each answer.

---

## Appendix: reference code

> **The code is missing from this copy.** Paste it under this heading before Phase 0. If you no longer have it, the Phase 0 agent must write `src/models.py`, `src/limits.py`, `src/decision.py`, `src/splits.py` and `inference.py` itself, and replace the section 3 table with numbers it measures. Until then, treat that table and the FP16 sizes as unverified.

These files were run on PyTorch 2.16 / torchvision 0.29 (NumPy 2 is needed for `np.bitwise_count`): limits check, one optimiser step per model, decision and split checks, and `inference.py` on a random-weight checkpoint. **No model has been trained on real data.** `pretrained=True` downloads ImageNet weights once, at training time only.
