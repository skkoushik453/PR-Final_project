# Name: Sri Krishna Koushik Komanduru
# Date: November 24, 2026
# Final Project: Matching Evaluation
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from common import OUTPUT_DIR

# settings
DUPLICATE = 0.95
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# load
faces = pd.read_csv(os.path.join(OUTPUT_DIR, "faces.csv"), keep_default_na=False)
emb = np.load(os.path.join(OUTPUT_DIR, "embeddings.npy"))

# evaluate
def evaluate(known, save_dupes=False):
    known = known.reset_index(drop=True)
    X = emb[known["face_id"].values]
    labels = known["person"].values
    sim = X @ X.T
    # pairs
    iu = np.triu_indices(len(known), k=1)
    same = labels[iu[0]] == labels[iu[1]]
    scores = sim[iu]
    dupes = scores > DUPLICATE
    if save_dupes:
        dupe_list = [(known.loc[a, "path"], known.loc[b, "path"], round(float(sim[a, b]), 3))
                     for a, b in zip(iu[0][dupes], iu[1][dupes])]
        pd.DataFrame(dupe_list, columns=["file_a", "file_b", "similarity"]).to_csv(
            os.path.join(OUTPUT_DIR, "duplicates.csv"), index=False)
    y, s = same[~dupes], scores[~dupes]
    # roc
    fpr, tpr, thr = roc_curve(y, s)
    auc = roc_auc_score(y, s)
    eer_i = np.argmin(np.abs(fpr - (1 - tpr)))
    res = {"faces": int(len(known)), "people": int(len(set(labels))),
           "same_pairs": int(y.sum()), "different_pairs": int((~y).sum()),
           "duplicates_removed": int(dupes.sum()),
           "auc": round(float(auc), 4), "eer": round(float(fpr[eer_i]), 4),
           "eer_threshold": round(float(thr[eer_i]), 4)}
    for far in [0.01, 0.05]:
        i = np.searchsorted(fpr, far, side="right") - 1
        res[f"threshold_far_{far}"] = round(float(thr[i]), 4)
        res[f"tpr_at_far_{far}"] = round(float(tpr[i]), 4)
    # ranking
    counts = pd.Series(labels).value_counts()
    ranks = []
    for i in range(len(known)):
        if counts[labels[i]] < 2:
            continue
        others = np.array([j for j in range(len(known)) if j != i and sim[i, j] <= DUPLICATE])
        best = pd.Series(sim[i, others]).groupby(labels[others]).max().sort_values(ascending=False)
        if labels[i] in best.index:
            ranks.append(list(best.index).index(labels[i]) + 1)
    ranks = np.array(ranks)
    n_people = len(set(labels))
    for k in [1, 5, 10]:
        res[f"top_{k}"] = round(float((ranks <= k).mean()), 4)
        res[f"top_{k}_random"] = round(k / (n_people - 1), 4)
    res["probes"] = int(len(ranks))
    # search
    impostor = []
    for i in range(len(known)):
        wrong = (labels != labels[i]) & (sim[i] <= DUPLICATE)
        impostor.append(sim[i, wrong].max())
    res["search_strong"] = round(float(np.percentile(impostor, 99)), 4)
    res["search_possible"] = round(float(np.percentile(impostor, 95)), 4)
    return res, dict(fpr=fpr, tpr=tpr, y=y, s=s, ranks=ranks, n=n_people, auc=auc)


# run
named = faces[(faces["set"] == "identified") & (faces["person"] != "") & faces["largest"]]
results, curves = evaluate(named, save_dupes=True)
single, curves1 = evaluate(named[named["n_faces"] == 1])
results["single_face"] = single
json.dump(results, open(os.path.join(OUTPUT_DIR, "results.json"), "w"), indent=2)
print(json.dumps(results, indent=2))
fpr, tpr, y, s, ranks, n_people, auc = (curves[k] for k in ["fpr", "tpr", "y", "s", "ranks", "n", "auc"])

# figures
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
axes[0].plot(fpr, tpr, label=f"All photos (AUC = {auc:.3f})")
axes[0].plot(curves1["fpr"], curves1["tpr"], label=f"Single portraits (AUC = {curves1['auc']:.3f})")
axes[0].plot([0, 1], [0, 1], "--", color="gray", label="Random")
axes[0].set(xlabel="False match rate", ylabel="True match rate", title="ROC curve")
axes[0].legend()
axes[1].hist(s[~y], bins=60, density=True, alpha=0.6, label="Different people")
axes[1].hist(s[y], bins=30, density=True, alpha=0.6, label="Same person")
axes[1].axvline(results["threshold_far_0.01"], color="k", ls="--", label="Threshold (1% FMR)")
axes[1].set(xlabel="Cosine similarity", ylabel="Density", title="Similarity scores")
axes[1].legend()
ks = np.arange(1, 21)
axes[2].plot(ks, [(ranks <= k).mean() for k in ks], marker="o", label="All photos")
axes[2].plot(ks, [(curves1["ranks"] <= k).mean() for k in ks], marker="s", label="Single portraits")
axes[2].plot(ks, ks / (n_people - 1), "--", color="gray", label="Random")
axes[2].set(xlabel="Rank k", ylabel="Correct person in top k", title="Retrieval (CMC)", ylim=(0, 1.02))
axes[2].legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "evaluation.png"), dpi=150)
