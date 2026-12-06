# Name: Sri Krishna Koushik Komanduru
# Date: December 6, 2026
# Final Project: Photo Restoration Experiment
import os
import json
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from common import OUTPUT_DIR, CROP_DIR, load_model

# settings
DUPLICATE = 0.95
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")


# methods
def clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def equalize(img):
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    ycc[:, :, 0] = cv2.equalizeHist(ycc[:, :, 0])
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


def denoise(img):
    return cv2.fastNlMeansDenoisingColored(img, None, 5, 5, 7, 21)


METHODS = {"Original": lambda x: x, "Histogram eq.": equalize, "CLAHE": clahe,
           "Denoise": denoise, "Denoise + CLAHE": lambda x: clahe(denoise(x))}

# faces
faces = pd.read_csv(os.path.join(OUTPUT_DIR, "faces.csv"), keep_default_na=False)
named = faces[(faces["set"] == "identified") & (faces["person"] != "") & faces["largest"]].reset_index(drop=True)
crops = [cv2.imread(os.path.join(CROP_DIR, f"{i}.jpg")) for i in named["face_id"]]
labels = named["person"].values
contrast = np.array([cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).std() for c in crops])
faded = contrast <= np.percentile(contrast, 33)
model = load_model(640).models["recognition"]


# metrics
def score(emb):
    sim = emb @ emb.T
    iu = np.triu_indices(len(emb), k=1)
    keep = sim[iu] <= DUPLICATE
    auc = roc_auc_score((labels[iu[0]] == labels[iu[1]])[keep], sim[iu][keep])
    counts = pd.Series(labels).value_counts()
    ranks, is_faded = [], []
    for i in range(len(emb)):
        if counts[labels[i]] < 2:
            continue
        others = np.array([j for j in range(len(emb)) if j != i and sim[i, j] <= DUPLICATE])
        best = pd.Series(sim[i, others]).groupby(labels[others]).max().sort_values(ascending=False)
        if labels[i] in best.index:
            ranks.append(list(best.index).index(labels[i]) + 1)
            is_faded.append(faded[i])
    ranks, is_faded = np.array(ranks), np.array(is_faded)
    return {"auc": round(float(auc), 4), "top_1": round(float((ranks == 1).mean()), 4),
            "top_5": round(float((ranks <= 5).mean()), 4),
            "top_1_faded": round(float((ranks[is_faded] == 1).mean()), 4),
            "faded_probes": int(is_faded.sum()), "probes": int(len(ranks))}


# run
results = {}
for name, fn in METHODS.items():
    cache = os.path.join(OUTPUT_DIR, f"restore_{name.replace(' ', '').replace('.', '').replace('+', '_')}.npy")
    if os.path.exists(cache):
        feats = np.load(cache)
    else:
        feats = np.vstack([model.get_feat([fn(c)]) for c in crops])
        feats = feats / np.linalg.norm(feats, axis=1, keepdims=True)
        np.save(cache, feats)
    results[name] = score(feats)
    print(f"{name:16s} {results[name]}", flush=True)
best = max(results, key=lambda k: (results[k]["top_1"], results[k]["auc"]))
results["best"] = best
json.dump(results, open(os.path.join(OUTPUT_DIR, "restoration.json"), "w"), indent=2)
print("best:", best)

# figure
fig = plt.figure(figsize=(14, 7))
examples = np.argsort(contrast)[[2, 12, 25]]
for r, idx in enumerate(examples):
    for c, (name, fn) in enumerate(METHODS.items()):
        ax = fig.add_subplot(4, len(METHODS) + 3, r * (len(METHODS) + 3) + c + 1)
        ax.imshow(cv2.cvtColor(fn(crops[idx]), cv2.COLOR_BGR2RGB))
        ax.axis("off")
        if r == 0:
            ax.set_title(name, fontsize=8)
ax = fig.add_axes([0.08, 0.06, 0.55, 0.22])
names = list(METHODS)
x = np.arange(len(names))
ax.bar(x - 0.2, [results[n]["top_1"] for n in names], 0.4, label="All faces")
ax.bar(x + 0.2, [results[n]["top_1_faded"] for n in names], 0.4, label="Faded third")
ax.set_xticks(x, names, fontsize=8)
ax.set_ylim(0, 1)
ax.set_ylabel("Top-1 accuracy")
ax.legend(fontsize=8)
ax = fig.add_axes([0.70, 0.06, 0.27, 0.22])
ax.bar(x, [results[n]["auc"] for n in names], color="gray")
ax.set_xticks(x, names, fontsize=7, rotation=30)
ax.set_ylim(0.8, 1)
ax.set_ylabel("AUC")
fig.suptitle("Restoring old photos before matching (top: three most faded faces)")
plt.savefig(os.path.join(FIG_DIR, "restoration.png"), dpi=130)
