# Brick Store Museum: Portrait Matcher

Face recognition that suggests names for unidentified 19th-century portraits by matching them against the museum's identified photos.

## Setup

Python 3.11. Install the packages:

```
pip install -r requirements.txt
```

The pretrained `buffalo_l` models (face detector and ArcFace) download on first run, about 280 MB.

## Data

Put the museum's three Google Drive folders here:

```
data/identified/      Identified People
data/unidentified/    Unidentified people
data/family_albums/   Named Family Albums
```

## Run

From `src/`:

```
python run_all.py            # evaluate, match, analyze, restoration test (extracts faces first if needed)
python run_all.py --extract  # force face extraction again (about 1-2 hours on CPU)
streamlit run app.py         # demo app
```

| Script | What it does |
|---|---|
| `extract_faces.py` | Detects every face, saves aligned crops, 512-d ArcFace embeddings, age and gender estimates. Resumes from a checkpoint if stopped. |
| `evaluate.py` | Tests matching on identified people with 2+ photos: ROC, AUC, thresholds, top-k accuracy vs random. |
| `match.py` | Top-5 named candidates for every unidentified and album face, and clusters of same-person faces. |
| `analysis.py` | Error analysis: group photos, face size, age gap, gender filter, family album surname check. |
| `restore.py` | Restoration experiment: histogram equalization, CLAHE and denoising on faces before ArcFace, top-1 and AUC compared. |
| `app.py` | Streamlit app: review queue with confirm/reject, compare two photos (same person?), browse or upload a photo with every face labelled, discoveries and results pages. |

## Outputs (`src/output/`)

- `results.json`, `analysis.json`: all metrics
- `candidates.csv`: ranked matches for the curator
- `clusters.csv`: groups of unidentified faces that look like the same person
- `already_identified.csv`: unidentified photos that are already named, strong new matches, and known surnames in file names
- `reviews.csv`: curator decisions from the app (confirmed faces join the gallery)
- `restoration.json`: accuracy with each restoration filter
- `figures/`: evaluation, analysis, restoration, top matches and failure figures
