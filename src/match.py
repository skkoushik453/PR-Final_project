# Name: Sri Krishna Koushik Komanduru
# Date: November 24, 2026
# Final Project: Candidate Matching
import os
import json
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
from common import OUTPUT_DIR, CROP_DIR, DATA_DIR, clean_name, name_key, person_key

# settings
TOP_K = 5
MIN_SIZE = 40
SHOW = 24
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# load
faces = pd.read_csv(os.path.join(OUTPUT_DIR, "faces.csv"), keep_default_na=False)
emb = np.load(os.path.join(OUTPUT_DIR, "embeddings.npy"))
results = json.load(open(os.path.join(OUTPUT_DIR, "results.json")))
strong, possible = results["search_strong"], results["search_possible"]

# gallery
gallery = faces[(faces["set"] == "identified") & faces["largest"] &
                faces["name_type"].isin(["person", "surname"])].copy()
gallery["label"] = np.where(gallery["person"] != "", gallery["person"].str.title(),
                            gallery["name"] + " (surname only)")
G = emb[gallery["face_id"].values]

# queries
queries = faces[faces["set"].isin(["unidentified", "family_albums"]) & (faces["size"] >= MIN_SIZE)]
Q = emb[queries["face_id"].values]
sim = Q @ G.T

# rank
rows = []
for qi, (_, q) in enumerate(queries.iterrows()):
    per_person = pd.DataFrame({"label": gallery["label"].values, "score": sim[qi],
                               "match_id": gallery["face_id"].values,
                               "match_path": gallery["path"].values})
    best = per_person.sort_values("score", ascending=False).drop_duplicates("label").head(TOP_K)
    for rank, (_, b) in enumerate(best.iterrows(), start=1):
        level = "strong" if b.score >= strong else "possible" if b.score >= possible else "weak"
        rows.append(dict(face_id=q.face_id, set=q.set, path=os.path.relpath(q.path, DATA_DIR),
                         rank=rank, candidate=b.label, score=round(float(b.score), 4), level=level,
                         match_face_id=b.match_id, match_path=os.path.relpath(b.match_path, DATA_DIR)))
cands = pd.DataFrame(rows)
cands.to_csv(os.path.join(OUTPUT_DIR, "candidates.csv"), index=False)
top1 = cands[cands["rank"] == 1]
print(f"{len(queries)} query faces, strong: {(top1.level == 'strong').sum()}, "
      f"possible: {(top1.level == 'possible').sum()}")

# known
SAME = 0.95
COMMON = {"photo", "west", "east", "north", "south", "uniform", "school", "class", "group", "family", "house"}
surnames = {p.split()[-1] for p in gallery["person"] if p}
surnames = {s for s in surnames if len(s) > 3 and s not in COMMON}
known = top1[top1["level"] == "strong"].copy()
known["reason"] = np.where(known["score"] >= SAME, "same photo already identified", "new strong match")
for p in faces.loc[faces["set"] == "unidentified", "path"].unique():
    hits = set(name_key(clean_name(p)).split()) & surnames
    rel = os.path.relpath(p, DATA_DIR)
    if hits and rel not in set(known["path"]):
        known = pd.concat([known, pd.DataFrame([dict(path=rel, set="unidentified", candidate=", ".join(hits).title(),
                                                     reason="name in file name")])])
known = known.drop_duplicates("path").astype({"face_id": "Int64", "rank": "Int64", "match_face_id": "Int64"})
known.to_csv(os.path.join(OUTPUT_DIR, "already_identified.csv"), index=False)
print(known["reason"].value_counts().to_dict())

# clusters
pool = faces[(faces["set"] != "identified") & (faces["size"] >= MIN_SIZE)].copy()
P = emb[pool["face_id"].values]
dist = np.clip(1 - P @ P.T, 0, 2).astype(np.float64)
pool["cluster"] = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="average",
                                          distance_threshold=1 - strong).fit_predict(dist)
pool = pool[pool.groupby("cluster")["cluster"].transform("size") >= 2]
pool[["face_id", "set", "path", "cluster"]].to_csv(os.path.join(OUTPUT_DIR, "clusters.csv"), index=False)
sizes = pool["cluster"].value_counts()
print(f"{len(sizes)} clusters, {len(pool)} faces, sizes: {sizes.value_counts().sort_index().to_dict()}")


# crop
def crop(face_id):
    return cv2.cvtColor(cv2.imread(os.path.join(CROP_DIR, f"{face_id}.jpg")), cv2.COLOR_BGR2RGB)


# sheet
best = top1.sort_values("score", ascending=False).head(SHOW)
cols = 4
fig, axes = plt.subplots(int(np.ceil(len(best) / cols)), cols * 2, figsize=(cols * 4, len(best) / cols * 2.3))
for ax in axes.ravel():
    ax.axis("off")
for i, (_, r) in enumerate(best.iterrows()):
    a, b = axes.ravel()[2 * i], axes.ravel()[2 * i + 1]
    a.imshow(crop(r.face_id))
    a.set_title(f"{r.set[:5]} #{r.face_id}", fontsize=8)
    b.imshow(crop(r.match_face_id))
    b.set_title(f"{r.candidate[:22]}\n{r.score:.2f}", fontsize=8)
plt.suptitle("Top candidate matches (query | identified person, cosine similarity)")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "top_matches.png"), dpi=130)
