# AI-UGC Human Realism Enhancement System

Scores how realistic the person in an AI-generated UGC (user-generated-content style) video looks, explains what looks fake and where, and suggests prompt fixes for the next generation.

Industry project sponsored by **Website Vikreta** (mentor: Shubham Gujarathi), built at **Vishwakarma Institute of Technology (VIT), Pune** under the guidance of **Prof. Jyoti Madake**.

**Team:** Amey Wani, Anurag Gupta

## What it does

For one video (2 s or longer, a person visible) it returns:

- **Overall Realism Score** (0 to 100, calibrated; 100 = typical of real clips) and a verdict: real / AI / uncertain
- **Five sub-scores:** Face, Eye, Gesture, Body, Camera/background (weak ones are hidden)
- **Defect explanation:** *what* is wrong (TreeSHAP on XGBoost) and *where* (occlusion over ST-GCN joint groups)
- **Timeline:** score for sliding 5-second windows
- **Prompt advice:** rule-based fixes for the generation prompt, plus an optional Gemini/Ollama rewrite

## How it works

```
video -> 5 fps frames -> MediaPipe Face (478 pts) + Pose (33 joints)
      -> 26 landmark / motion / brightness features -> XGBoost
      -> 95-joint face+body graph -> ST-GCN (only if face visible in every frame)
      -> fusion p = 0.2*p_STGCN + 0.8*p_XGB -> isotonic calibration -> 0-100 score
```

First 25 frames (5 s) of each clip are used. Full details: [`docs/AI-UGC_IEEE_Paper.docx`](docs/AI-UGC_IEEE_Paper.docx).

## Screenshots

![Upload page](docs/screenshots/upload_page.png)
![Analysis result](docs/screenshots/analysis_result.png)
![Features analysed](docs/screenshots/features_analyzed_video.png)
![Realism detection analysis](docs/screenshots/realism_detection_analysis.png)

## Results

**Dataset:** 2,351 clips with complete features (1,213 real, 1,138 AI). 90 clips (49 real, 41 AI) are locked as a test set; 25 training clips from the same source videos as a locked clip were removed. Training pool: 2,236 clips (1,139 real, 1,097 AI). 350 clips were added late (150 calm AI, 200 real with motion) to weaken the "motion = AI" shortcut.

**Grouped 5-fold cross-validation (main estimate):**

| Model | Clips | AUC | Balanced acc. |
|---|---|---|---|
| XGBoost | all 2,236 | 0.888 | 0.805 |
| XGBoost | 705 face-visible | 0.900 | n/a |
| ST-GCN | 705 face-visible | 0.824 | n/a |
| Fusion | 705 face-visible | 0.907 | 0.830 |

**Locked test set (90 clips), reported as it came out:**

| Model | AUC | Accuracy | Balanced acc. |
|---|---|---|---|
| Main model (`xgb_main`, threshold 0.50) | 0.956 | 0.644 | 0.672 |
| Variant B, no detection-rate features (`xgb_final_v2`, threshold 0.90) | 0.959 | 0.833 | 0.839 |

- The main model ranks clips well (AUC 0.956) but at threshold 0.50 it calls most real vertical clips AI (31 of 49 real clips wrong; only 1 AI clip missed).
- Variant B was chosen by cross-validation, but it was evaluated on a locked set that had **already been used once**. Treat its numbers as a second look, not a clean test. It is kept as experimental.
- Full logs: `docs/results/report_v1.txt`, `docs/results/report_v2.txt`.

**Sub-score CV AUCs:** Face 0.751, Eye 0.634 (hidden in the app), Gesture 0.683, Body 0.788, Camera and background 0.809.

### Limitations you should know about

- **Motion bias:** real clips with a lot of motion are flagged as AI more often (XGBoost: 7% in the calmest motion quartile vs 55% in the busiest; fusion: 9% vs 31%).
- **Shortcut risk:** file metadata alone (width, height, fps, length) reaches AUC 0.96, and orientation correlates with class. The model does not use those columns, but the dataset itself carries this bias.
- **Weak sources:** lowest per-source CV accuracy is on real vertical YouTube clips (0.40) and on two of the AI sources (0.70 and 0.75).
- **Fusion gain is not conclusive** (bootstrap interval -0.0038 to +0.0169 AUC).
- **Untested:** AI generators outside the training data; anything past the first 5 seconds of a clip.
- **Experimental:** the timeline and the prompt advice have not been validated (no before/after prompt test).

## Repository layout

| Path | Contents |
|---|---|
| `pipeline/` | `frame_extraction.py`, `feature_extraction.py`, `feature_extraction_w25.py` (MediaPipe + features), `extra_features_w25.py`, `ugc_extract_hook.py` (new-video hook used by the app) |
| `notebooks/` | `stage2_features`, `stage3_train_model` (XGBoost, leak guards, locked test), `stage4_stgcn`, `stage5_final_system` (fusion, calibration, explanations, app) |
| `app/` | FastAPI backend (`app_server.py`) and single-page UI (`index.html`) |
| `models/xgboost/` | Main XGBoost model and metadata; `experimental/` holds variant B |
| `models/stgcn/` | ST-GCN weights (3 seeds), gesture ST-GCN, metadata |
| `models/subscores/` | Sub-score models (`sub_*.json`, `sub_xgb_*.json`) and isotonic calibrators |
| `models/` | `system_meta.json` (features, thresholds, fusion weight), `calibrators.joblib`, `reference_real_stats.csv` |
| `data/features/` | Extracted feature tables (numbers only, no videos) |
| `data/short_videos_to_remove.csv` | IDs of 30 clips shorter than 5 s |
| `data_preparation/` | Renaming, normalising, frame-extraction and video-collection notebooks |
| `pilot/` | The 100-video pilot: notebooks, labels, features, EDA plots, pilot models |
| `docs/` | IEEE paper, `reports/` (project reports), `results/` (CV and test logs), `screenshots/` |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download the two MediaPipe model files into `models/mediapipe/` (from the official MediaPipe model pages by Google):

- Face Landmarker: `face_landmarker.task`
- Pose Landmarker (lite): `pose_landmarker_lite.task`

Paths default to `D:\UGC_Project`. Override with environment variables:

```bash
export UGC_BASE=/path/to/UGC_Project       # project root used by the pipeline scripts
export UGC_SCRIPTS=/path/to/pipeline       # optional, where the feature scripts live
export UGC_APP_DATA=/path/to/app_data      # web app uploads and history
```

Built with torch 2.11 and xgboost 1.6.2 (see `requirements.txt`). The notebooks were run on Windows with an RTX 3050 laptop GPU.

## Run

1. `python pipeline/frame_extraction.py`
2. `python pipeline/feature_extraction_w25.py`, then `python pipeline/extra_features_w25.py`
3. Notebooks in order: `stage2_features`, `stage3_train_model`, `stage4_stgcn`, `stage5_final_system` (Restart & Run All; GPU about 10 to 20 minutes for stage 5)
4. Web app: run the app section of `stage5_final_system`, then open http://127.0.0.1:8001

Keep `ugc_extract_hook.py` on the Python path (the app imports it); `UGC_SCRIPTS` points to the folder.

### Optional prompt rewrite

```bash
export GEMINI_API_KEY="your-key"      # Windows: setx GEMINI_API_KEY "your-key"
```

Never put a key in a notebook. Copy `.env.example` to `.env` (git-ignored) if you prefer. The collection notebook `data_preparation/videos_import.ipynb` reads `PIXABAY_API_KEY` from the environment the same way.

## Data

Videos are **not** included; only extracted numeric features are shared. Real clips came from public sources (YouTube Shorts via `yt-dlp`, Pixabay, and existing real-video sets) and AI clips were generated by the team with several tools. Anyone re-collecting data must follow each source's terms of use and licence. Do not redistribute source videos.

The `source` column in `data/features/features_all.csv` keeps the original folder names.

## Known gaps

- The saved models were not re-loaded and re-scored when this repo was assembled; results come from the original training logs in `docs/results/`.
- Paths in the data-preparation notebooks are hard-coded to the original machine (`D:\UGC_Project`).

## Limitations

Research prototype. Scores are estimates on one dataset, not guarantees on other generators. Prompt advice is experimental. Do not use the verdict as the sole basis for any decision about a person.

## Acknowledgements

Website Vikreta for the industry project and mentorship, and Prof. Jyoti Madake, VIT Pune.

## License

MIT (see `LICENSE`).
