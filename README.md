# Gaao Training Factory

A local, repeatable LoRA training pipeline ("factory") run from a MacBook Air **M4**.
The Mac is the **control tower**; training itself runs on **Kaggle's free GPU**
(Apple Silicon has no CUDA and cannot train ACE-Step locally).

It operationalizes the repeating loop:

```
acquire → process → package → [train on Kaggle overnight] → evaluate → registry → repeat with better data
```

Built for [GAA-94](https://linear.app/gaao/issue/GAA-94). Env fixes + eval protocol come from the
[GAA-71](https://linear.app/gaao/issue/GAA-71) pilot.

## Hard constraints

- **No training runs locally.** Stage 3 only packages the dataset and emits a
  Kaggle-ready notebook (Save & Run All / background commit, runs overnight).
- **Vocals are kept.** The dataset is not instrumental-only. Stage 2 tags each
  chunk (instrumental vs. vocal) but keeps everything — nothing is rejected for
  containing vocals.
- **Acquisition is tracked.** Every file gets a manifest row (source, URL, sha256).
  No manifest row = quarantined, not used. No streaming / unlicensed-catalog
  adapters — ever.
- macOS / Apple Silicon, Python 3.11+, ffmpeg via Homebrew.

## Setup

```bash
brew install ffmpeg
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
```

## Layout

```
gaao-factory/
  music_downloader.py   # Stage 1: Interactive music search & download (yt-dlp)
  scripts/
    factory.py          # shared: manifest + helpers
    process.py          # Stage 2: transcode/chunk/normalize/VAD/label
    package.py          # Stage 3: freeze dataset + emit Kaggle notebook
    evaluate.py         # Stage 4: blind A/B scoring vs locked prompt set
    registry.py         # Stage 5: append-only run registry
    eval_prompts_v1.json# the 15 locked eval prompts/seeds + success bar
  data/ raw/ dataset/ manifests/
  notebooks/            # generated Kaggle training notebooks
  dist/                 # frozen dataset zips + dataset-vN.json (gitignored)
  registry.json         # append-only model registry
```

## The loop, stage by stage

### Stage 1 — Acquire

Acquisition is powered by the interactive [music_downloader.py](file:///Users/ninjap/gaao-model-training-pipeline/music_downloader.py) script. Run:

```bash
python music_downloader.py
```

1. Enter a search query/category (e.g. `sitar raga` or `carnatic instrumental`).
2. Input the target download quota (e.g. `10`).
3. The script will search and download matching tracks using `yt-dlp`, extract audio to `.mp3`, place them inside `data/raw/`, and automatically compute their hashes and register them to `data/manifests/manifest.csv`. Files already downloaded are skipped via `download_archive`.

### Stage 2 — Process (native on M4)

```bash
python scripts/process.py
```

Per raw file: transcode → WAV 44.1 kHz stereo → 60 s chunks (drop trailing
< 30 s) → loudnorm `I=-14:TP=-1.5:LRA=11` → VAD/vocal check → write
`trackNNN_MMM.lyrics.txt` beside each chunk → emit `chunks_report.csv`.
**Vocals are kept**: the VAD only *tags* each chunk — instrumental chunks are
labeled `[instrumental]`, vocal chunks get a `[vocals]` placeholder (swap in
real transcriptions later to condition on lyrics). `vocal_flag` in
`chunks_report.csv` records the classification. Nothing is rejected.
Idempotent — safe to re-run as new raw files arrive.

VAD is a speech-band-energy heuristic (no torch dependency); swap in Silero if
you want stricter detection.

### Stage 3 — Package (one-click to Kaggle)

```bash
python scripts/package.py --version datasetV1
```

1. Freezes `data/dataset/` into `dist/gaao-lora-datasetV1.zip` +
   `dist/dataset-datasetV1.json` (hash-stamped, with the source-manifest subset
   that actually fed the chunks — the frozen dataset carries its own licensing
   paper trail).
2. Generates `notebooks/train_datasetV1.ipynb` with the **known-good ACE-Step
   setup** baked in (from GAA-71):
   - clone ACE-Step 1.5
   - **strip nano-vllm** (GitHub-only, breaks pip)
   - **fp32 source patch (T4 NaN fix)** — `torch.float16 → float32` in
     `init_service_orchestrator.py` / `init_service_loader.py` (the `ACESTEP_DTYPE`
     env is ignored upstream)
   - `pkill` stale `api_server` before restart
   - preprocess → tensors, LoRA train (base, rank 8 / alpha 16 / dropout 0.1,
     checkpoints), export `adapter_model.safetensors`
   - built for **Save & Run All** (background/overnight)
3. Prints the one human handoff (upload zip as a private Kaggle Dataset, attach,
   commit — Kaggle free tier can't be fully API-automated).

### Stage 4 — Evaluate (blind A/B)

```bash
python scripts/evaluate.py prompts          # print the 15 locked prompts/seeds
# generate baseline/ and lora_v0/ WAVs on Kaggle (PNN_seedS.wav), then:
python scripts/evaluate.py blind ./generated --out eval_run --spectral
# two scorers fill eval_run/scores.csv (0.5–5, half-points), then:
python scripts/evaluate.py unblind --key eval_run/key.json --scores eval_run/scores.csv
```

Uses the 15 fixed prompts/seeds (`eval_prompts_v1.json`, from the GAA-71
"Evaluation Prompt Set v1 & QA Scorecard" doc). `blind` randomizes filenames and
hides the model→file key; `unblind` joins back and prints per-group (A/B/C)
averages, Δ vs baseline, and the verdict against the **locked bar**:
**Group A combined ≥ 1.7** and **Group C within ±0.5 of 1.50**. `--spectral`
adds objective sanity flags (peak/RMS/centroid + the T4 NaN signature).

### Stage 5 — Registry

```bash
python scripts/registry.py add --version v0.1-pilot --dataset-version datasetV1 \
    --final-loss 0.42 --s3-path s3://gaao/lora/v0.1 --eval-a 1.8 --eval-c 1.5 --notes "pilot"
python scripts/registry.py list
python scripts/registry.py show --version v0.1-pilot
```

Append-only `registry.json`, one row per run. Local mirror of the
[GAA-68](https://linear.app/gaao/issue/GAA-68) model registry.

## Guardrails kept in code

- No streaming / unlicensed sources — only hand-collected files.
- Every download traceable via `data/manifests/manifest.csv`; no manifest row = not used.
