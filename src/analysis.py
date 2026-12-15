# Name: Sri Krishna Koushik Komanduru
# Date: November 30, 2026
# Final Project: Error Analysis
import os
import re
import json
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import OUTPUT_DIR, CROP_DIR, DATA_DIR

# settings
DUPLICATE = 0.95
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)
report = {}

# load
faces = pd.read_csv(os.path.join(OUTPUT_DIR, "faces.csv"), keep_default_na=False)
emb = np.load(os.path.join(OUTPUT_DIR, "embeddings.npy"))
results = json.load(open(os.path.join(OUTPUT_DIR, "results.json")))
threshold = results["threshold_far_0.01"]
known = faces[(faces["set"] == "identified") & (faces["person"] != "") & faces["largest"]].reset_index(drop=True)
X = emb[known["face_id"].values]
sim = X @ X.T
labels = known["person"].values


# crop
def crop(face_id):
    return cv2.cvtColor(cv2.imread(os.path.join(CROP_DIR, f"{face_id}.jpg")), cv2.COLOR_BGR2RGB)


# pairs
rows = []
for a in range(len(known)):
    for b in range(a + 1, len(known)):
        if labels[a] == labels[b] and sim[a, b] <= DUPLICATE:
            ka, kb = known.loc[a], known.loc[b]
            rows.append(dict(person=labels[a], score=sim[a, b], face_a=ka.face_id, face_b=kb.face_id,
                             multi=max(ka.n_faces, kb.n_faces) > 1,
                             min_size=min(ka["size"], kb["size"]),
                             age_gap=abs(ka.age - kb.age),
                             gender_match=ka.gender == kb.gender))
pairs = pd.DataFrame(rows)
pairs["missed"] = pairs["score"] < threshold
pairs.sort_values("score").to_csv(os.path.join(OUTPUT_DIR, "same_person_pairs.csv"), index=False)

# causes
report["same_pairs"] = len(pairs)
report["missed_pairs"] = int(pairs["missed"].sum())
for col, name in [("multi", "group_photo"), ("gender_match", "same_predicted_gender")]:
    report[f"miss_rate_{name}"] = round(float(pairs.loc[pairs[col], "missed"].mean()), 3)
    report[f"miss_rate_not_{name}"] = round(float(pairs.loc[~pairs[col], "missed"].mean()), 3)
small = pairs["min_size"] < pairs["min_size"].median()
report["miss_rate_small_face"] = round(float(pairs.loc[small, "missed"].mean()), 3)
report["miss_rate_large_face"] = round(float(pairs.loc[~small, "missed"].mean()), 3)

# aging
bins = [0, 5, 10, 20, 100]
pairs["gap_bin"] = pd.cut(pairs["age_gap"], bins, right=False, labels=["0-4", "5-9", "10-19", "20+"])
aging = pairs.groupby("gap_bin", observed=False)["score"].agg(["mean", "count"]).round(3)
report["aging"] = aging.reset_index().to_dict("records")

# gender
counts = pd.Series(labels).value_counts()
hits = {"all": [], "same_gender": []}
for i in range(len(known)):
    if counts[labels[i]] < 2:
        continue
    others = np.array([j for j in range(len(known)) if j != i and sim[i, j] <= DUPLICATE])
    for mode in hits:
        pool = others if mode == "all" else others[known.loc[others, "gender"].values == known.loc[i, "gender"]]
        if len(pool) == 0:
            continue
        best = pd.Series(sim[i, pool]).groupby(labels[pool]).max().idxmax()
        hits[mode].append(best == labels[i])
report["top1_no_filter"] = round(float(np.mean(hits["all"])), 4)
report["top1_gender_filter"] = round(float(np.mean(hits["same_gender"])), 4)

# albums
cand_path = os.path.join(OUTPUT_DIR, "candidates.csv")
if os.path.exists(cand_path):
    cands = pd.read_csv(cand_path, keep_default_na=False)
    album = cands[(cands["set"] == "family_albums") & (cands["rank"] == 1)].copy()
    stop = {"family", "collection", "album", "jpg", "jpeg"}
    album["family"] = album["path"].map(lambda p: {w.lower() for w in re.findall(r"[A-Za-z]+", p.split(os.sep)[1])} - stop)
    album["surname"] = album["candidate"].map(lambda c: c.replace(" (surname only)", "").split()[-1].lower())
    album["hit"] = [s in f for s, f in zip(album["surname"], album["family"])]
    gallery = pd.Series(known["person"].str.split().str[-1].unique())
    chance = np.mean([gallery.isin(f).mean() for f in album["family"]])
    for level in ["strong", "possible", "weak"]:
        part = album[album["level"] == level]
        report[f"album_surname_hit_{level}"] = round(float(part["hit"].mean()), 3) if len(part) else None
        report[f"album_count_{level}"] = int(len(part))
    report["album_surname_chance"] = round(float(chance), 3)

json.dump(report, open(os.path.join(OUTPUT_DIR, "analysis.json"), "w"), indent=2, default=str)
print(json.dumps(report, indent=2, default=str))

# failures
worst = pairs.sort_values("score").head(12)
fig, axes = plt.subplots(3, 8, figsize=(16, 6.5))
for ax in axes.ravel():
    ax.axis("off")
for i, (_, r) in enumerate(worst.iterrows()):
    a, b = axes.ravel()[2 * i], axes.ravel()[2 * i + 1]
    a.imshow(crop(r.face_a))
    b.imshow(crop(r.face_b))
    a.set_title(r.person.title()[:20], fontsize=8)
    b.set_title(f"score {r.score:.2f}", fontsize=8)
plt.suptitle("Hardest same-person pairs (lowest similarity)")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "failures.png"), dpi=130)

# plots
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].bar(aging.index.astype(str), aging["mean"])
for i, (m, c) in enumerate(zip(aging["mean"], aging["count"])):
    axes[0].text(i, m + 0.01, f"n={c}", ha="center", fontsize=9)
axes[0].set(xlabel="Predicted age gap (years)", ylabel="Mean similarity", title="Same person vs age gap")
axes[1].scatter(pairs["min_size"], pairs["score"], s=12, c=pairs["missed"].map({True: "tab:red", False: "tab:blue"}))
axes[1].axhline(threshold, color="k", ls="--", label="Threshold")
axes[1].set(xscale="log", xlabel="Smaller face size (px)", ylabel="Similarity", title="Same person vs face size")
axes[1].set_xticks([25, 50, 100, 200, 400])
axes[1].set_xticklabels(["25", "50", "100", "200", "400"])
axes[1].minorticks_off()
axes[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "analysis.png"), dpi=150)
