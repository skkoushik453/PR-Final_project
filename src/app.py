# Name: Sri Krishna Koushik Komanduru
# Date: December 6, 2026
# Final Project: Portrait Matcher App
import os
import json
from datetime import datetime
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from insightface.utils import face_align
from common import OUTPUT_DIR, CROP_DIR, DATA_DIR, read_image, load_model

st.set_page_config(page_title="Portrait Matcher", layout="wide")
TOP_K = 5
REVIEW_PATH = os.path.join(OUTPUT_DIR, "reviews.csv")
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")


# data
@st.cache_data
def load_data():
    faces = pd.read_csv(os.path.join(OUTPUT_DIR, "faces.csv"), keep_default_na=False)
    emb = np.load(os.path.join(OUTPUT_DIR, "embeddings.npy"))
    results = json.load(open(os.path.join(OUTPUT_DIR, "results.json")))
    analysis = json.load(open(os.path.join(OUTPUT_DIR, "analysis.json")))
    cands = pd.read_csv(os.path.join(OUTPUT_DIR, "candidates.csv"))
    clusters = pd.read_csv(os.path.join(OUTPUT_DIR, "clusters.csv"))
    known_path = os.path.join(OUTPUT_DIR, "already_identified.csv")
    known = pd.read_csv(known_path) if os.path.exists(known_path) else pd.DataFrame()
    return faces, emb, results, analysis, cands, clusters, known


@st.cache_resource
def get_model():
    return load_model(640)


# reviews
def load_reviews():
    if os.path.exists(REVIEW_PATH):
        return pd.read_csv(REVIEW_PATH)
    return pd.DataFrame(columns=["face_id", "candidate", "match_face_id", "score", "decision", "time"])


def save_review(face_id, candidate, match_id, score, decision):
    r = load_reviews()
    r = r[~((r["face_id"] == face_id) & (r["candidate"] == candidate))]
    row = dict(face_id=int(face_id), candidate=candidate, match_face_id=int(match_id), score=round(float(score), 4),
               decision=decision, time=datetime.now().strftime("%Y-%m-%d %H:%M"))
    pd.concat([r, pd.DataFrame([row])]).to_csv(REVIEW_PATH, index=False)


faces, emb, results, analysis, cands, clusters, known = load_data()
reviews = load_reviews()
confirmed = reviews[reviews["decision"] == "confirmed"]
STRONG, POSSIBLE = results["search_strong"], results["search_possible"]

# gallery
gallery = faces[(faces["set"] == "identified") & faces["largest"] &
                faces["name_type"].isin(["person", "surname"])].copy()
gallery["label"] = np.where(gallery["person"] != "", gallery["person"].str.title(),
                            gallery["name"] + " (surname only)")
gallery["source"] = "museum"
added = faces.set_index("face_id").loc[confirmed["face_id"]].reset_index()
added["label"], added["source"] = confirmed["candidate"].values, "curator"
gallery = pd.concat([gallery, added], ignore_index=True)
G = emb[gallery["face_id"].values]


# helpers
def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def crop(face_id):
    return rgb(cv2.imread(os.path.join(CROP_DIR, f"{int(face_id)}.jpg")))


def level(score):
    if score >= STRONG:
        return "🟢 Strong"
    if score >= POSSIBLE:
        return "🟡 Possible"
    return "⚪ Weak"


def rank(vector, face_id=None, exclude_path=None):
    table = gallery.assign(score=G @ vector)
    if exclude_path:
        table = table[table["path"] != exclude_path]
    if face_id is not None:
        rejected = reviews[(reviews["face_id"] == face_id) & (reviews["decision"] == "rejected")]["candidate"]
        table = table[~table["label"].isin(rejected)]
    return table.sort_values("score", ascending=False).drop_duplicates("label").head(TOP_K)


def short(name):
    return name.replace(" (surname only)", "")


def draw(img, boxes, names=None):
    img = img.copy()
    t = max(1, round(img.shape[1] / 400))
    scale = max(0.3, img.shape[1] / 1000)
    placed = []
    order = sorted(range(len(boxes)), key=lambda i: -(names[i][1] if names else 0))
    for i in order:
        x1, y1, x2, y2 = [int(v) for v in boxes[i]]
        color, texts = (0, 0, 255), [str(i + 1)]
        if names:
            name, score = names[i]
            color = (60, 180, 60) if score >= STRONG else (0, 190, 240) if score >= POSSIBLE else (160, 160, 160)
            if score >= POSSIBLE:
                texts = [f"{i + 1} {short(name)}", str(i + 1)]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, t)
        # label
        for text in texts:
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, t)
            spots = [max(y1 - 6, h + 6), min(y2 + h + 8, img.shape[0] - 4)]
            for y in spots:
                x = max(0, min(x1, img.shape[1] - w - 8))
                r = (x, y - h - 6, x + w + 6, y + 4)
                if all(r[2] < p[0] or r[0] > p[2] or r[3] < p[1] or r[1] > p[3] for p in placed):
                    break
            else:
                continue
            break
        placed.append(r)
        cv2.rectangle(img, r[:2], r[2:], color, -1)
        cv2.putText(img, text, (x + 3, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), t)
    return rgb(img)


def rel(path):
    return os.path.relpath(path, DATA_DIR) if os.path.isabs(path) else path


# sidebar
st.sidebar.title("Portrait Matcher")
st.sidebar.caption("Brick Store Museum, Albion Moody collection")
page = st.sidebar.radio("Page", ["Review queue", "Browse collection", "Upload a photo", "Compare two photos", "Discoveries", "Results"])
st.sidebar.markdown(f"**Thresholds**  \n🟢 Strong ≥ {STRONG:.2f} (1% of searches by chance)  \n"
                    f"🟡 Possible ≥ {POSSIBLE:.2f} (5%)")
st.sidebar.markdown(f"**Curator reviews**  \n✅ {len(confirmed)} confirmed · "
                    f"❌ {(reviews['decision'] == 'rejected').sum()} rejected  \n"
                    f"Gallery: {gallery['label'].nunique()} people")

# queue
if page == "Review queue":
    st.title("Review queue")
    st.caption("Best suggestions first. Confirmed matches join the identified gallery and are used for future searches.")
    top1 = cands[(cands["rank"] == 1) & cands["level"].isin(["strong", "possible"])]
    top1 = top1[top1["score"] < 0.95].sort_values("score", ascending=False)
    skipped = st.session_state.setdefault("skipped", set())
    todo = top1[~top1["face_id"].isin(reviews["face_id"]) & ~top1["face_id"].isin(skipped)]
    done = len(top1) - len(todo)
    st.progress(done / max(len(top1), 1), text=f"{done} of {len(top1)} suggestions reviewed")
    if todo.empty:
        st.success("Queue finished. Nothing left to review.")
        if skipped and st.button("Show skipped again"):
            skipped.clear()
            st.rerun()
        st.stop()
    r = todo.iloc[0]
    c1, c2, c3 = st.columns([2, 2, 3])
    c1.image(crop(r.face_id), width=220, caption=f"Unidentified face #{r.face_id}")
    c2.image(crop(r.match_face_id), width=220, caption=f"Identified: {r.candidate}")
    with c3:
        st.subheader(f"Is this {r.candidate}?")
        st.markdown(f"similarity **{r.score:.2f}** · {level(r.score)}")
        st.caption(f"Unidentified: `{r.path}`  \nIdentified: `{r.match_path}`")
        b1, b2, b3 = st.columns(3)
        if b1.button("✅ Confirm", type="primary", width="stretch"):
            save_review(r.face_id, r.candidate, r.match_face_id, r.score, "confirmed")
            st.rerun()
        if b2.button("❌ Reject", width="stretch"):
            save_review(r.face_id, r.candidate, r.match_face_id, r.score, "rejected")
            st.rerun()
        if b3.button("Skip", width="stretch"):
            skipped.add(r.face_id)
            st.rerun()
    p1, p2 = st.columns(2)
    p1.image(rgb(read_image(os.path.join(DATA_DIR, r.path))), caption="Unidentified photo", width="stretch")
    p2.image(rgb(read_image(os.path.join(DATA_DIR, r.match_path))), caption="Identified photo", width="stretch")
    others = cands[(cands["face_id"] == r.face_id) & (cands["rank"] > 1)]
    with st.expander("Other candidates for this face"):
        st.dataframe(others[["rank", "candidate", "score", "level"]], hide_index=True)
    st.stop()

# discoveries
if page == "Discoveries":
    st.title("Discoveries")
    st.subheader("Already identified or strong new matches")
    st.caption("Photos in the unidentified folders that match the identified collection, or have a known surname in the file name.")
    for r in known.itertuples():
        c1, c2, c3 = st.columns([1, 1, 4])
        if pd.notna(r.face_id):
            c1.image(crop(r.face_id), width=110)
            c2.image(crop(r.match_face_id), width=110)
            c3.markdown(f"**{r.candidate}** · {r.reason}  \nsimilarity **{r.score:.2f}**  \n`{r.path}`")
        else:
            c1.image(rgb(read_image(os.path.join(DATA_DIR, r.path))), width=110)
            c3.markdown(f"**{r.candidate}** · {r.reason}  \n`{r.path}`")
    st.subheader("Same person across unidentified photos")
    st.caption(f"{clusters['cluster'].nunique()} groups covering {len(clusters)} faces. Largest groups shown.")
    sizes = clusters["cluster"].value_counts()
    for cid in sizes.index[:6]:
        members = clusters[clusters["cluster"] == cid]["face_id"]
        cols = st.columns(8)
        for col, fid in zip(cols, members.head(8)):
            col.image(crop(fid), width=90, caption=f"#{fid}")
    if len(confirmed):
        st.subheader("Confirmed by the curator")
        st.dataframe(confirmed, hide_index=True)
        st.download_button("Download reviews (CSV)", confirmed.to_csv(index=False), "reviews.csv")
    st.stop()

# results
if page == "Results":
    st.title("How well does it work?")
    st.caption(f"Tested with {results['probes']} searches on identified people who have two or more photos: "
               "hide one photo, search for it, check if the right person comes back.")
    m = st.columns(4)
    m[0].metric("Right person ranked 1st", f"{results['top_1']:.0%}", f"random {results['top_1_random']:.1%}", delta_color="off")
    m[1].metric("Right person in top 5", f"{results['top_5']:.0%}")
    m[2].metric("AUC", f"{results['auc']:.2f}")
    m[3].metric("Faces searched", f"{len(faces):,}")
    for name, caption in [("evaluation.png", "ROC, score distributions and top-k accuracy"),
                          ("analysis.png", "Where it struggles: group photos, small faces, age gaps"),
                          ("restoration.png", "Restoring faded photos (histogram equalization, CLAHE, denoising) before matching"),
                          ("top_matches.png", "Best candidate matches"), ("failures.png", "Failure cases")]:
        path = os.path.join(FIG_DIR, name)
        if os.path.exists(path):
            st.image(path, caption=caption, width="stretch")
    st.stop()


# compare
def pick_face(key, default_set, default_hint):
    source = st.radio("Source", ["Collection", "Upload"], key=f"src{key}", horizontal=True)
    if source == "Collection":
        sets = ["identified", "unidentified", "family_albums"]
        chosen = st.selectbox("Set", sets, index=sets.index(default_set), key=f"set{key}")
        paths = sorted(faces.loc[faces["set"] == chosen, "path"].unique())
        hits = [i for i, p in enumerate(paths) if default_hint in p]
        p = st.selectbox("Photo", paths, index=hits[0] if hits and chosen == default_set else 0,
                         format_func=rel, key=f"photo{key}")
        img = read_image(p)
        rows = faces[faces["path"] == p].sort_values("face_index")
        items = [(r.face_id, (r.x1, r.y1, r.x2, r.y2), emb[r.face_id], crop(r.face_id)) for r in rows.itertuples()]
    else:
        up = st.file_uploader("Photo", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"], key=f"up{key}")
        if up is None:
            return None
        img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
        items = [(None, f.bbox, f.normed_embedding, rgb(face_align.norm_crop(img, f.kps))) for f in get_model().get(img)]
    if not items:
        st.warning("No face found in this photo.")
        return None
    st.image(draw(img, [i[1] for i in items]), width=340)
    k = st.radio("Face", list(range(1, len(items) + 1)), horizontal=True, key=f"face{key}") - 1 if len(items) > 1 else 0
    return items[k]


if page == "Compare two photos":
    st.title("Is this the same person?")
    st.caption("Pick a face from any two photos. The score is the cosine similarity of their ArcFace fingerprints.")
    PAIR_STRONG, PAIR_POSSIBLE = results["threshold_far_0.01"], results["threshold_far_0.05"]
    verdict = st.container(border=True)
    a_col, b_col = st.columns(2)
    with a_col:
        st.subheader("Photo A")
        a = pick_face("a", "identified", "i.587 (29) Lillian Moody")
    with b_col:
        st.subheader("Photo B")
        b = pick_face("b", "unidentified", "i.168 (208)")
    if a is None or b is None:
        st.info("Choose a face on both sides.")
        st.stop()
    score = round(float(a[2] @ b[2]), 2) + 0.0
    c1, c2, c3 = verdict.columns([1, 1, 3])
    c1.image(a[3], width=150, caption="A")
    c2.image(b[3], width=150, caption="B")
    with c3:
        if a[0] is not None and a[0] == b[0]:
            st.warning("That is the same face twice.")
        elif score >= PAIR_STRONG:
            st.success(f"### 🟢 Likely the same person\nsimilarity **{score:.2f}**")
        elif score >= PAIR_POSSIBLE:
            st.warning(f"### 🟡 Possibly the same person\nsimilarity **{score:.2f}**")
        else:
            st.error(f"### ⚪ Probably different people\nsimilarity **{score:.2f}**")
        st.caption(f"🟢 ≥ {PAIR_STRONG:.2f}: only 1% of different-person pairs score this high. "
                   f"🟡 ≥ {PAIR_POSSIBLE:.2f}: 5%. These are lower than the search thresholds because searching "
                   f"{gallery['label'].nunique()} people gives many more chances for a wrong person to score high by luck.")
    st.stop()

# query
query_faces, image, path = [], None, None
if page == "Browse collection":
    sets = st.sidebar.selectbox("Set", ["unidentified", "family_albums", "identified"])
    pool = faces[faces["set"] == sets]
    only_strong = st.sidebar.checkbox("Only photos with a strong match", value=False)
    if only_strong:
        ids = [fid for fid in pool["face_id"] if (G @ emb[fid]).max() >= STRONG]
        pool = pool[pool["face_id"].isin(ids)]
    paths = sorted(pool["path"].unique())
    if not paths:
        st.info("No photos match this filter.")
        st.stop()
    path = st.sidebar.selectbox(f"Photo ({len(paths)})", paths, format_func=rel)
    image = read_image(path)
    rows = faces[faces["path"] == path].sort_values("face_index")
    query_faces = [(r.face_id, (r.x1, r.y1, r.x2, r.y2), emb[r.face_id], crop(r.face_id)) for r in rows.itertuples()]
else:
    upload = st.sidebar.file_uploader("Photo (portrait or group)", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"])
    if upload is None:
        st.info("Upload a portrait or group photo. Every face is found and matched against the identified collection.")
        st.stop()
    image = cv2.imdecode(np.frombuffer(upload.read(), np.uint8), cv2.IMREAD_COLOR)
    found = get_model().get(image)
    query_faces = [(None, f.bbox, f.normed_embedding, rgb(face_align.norm_crop(image, f.kps))) for f in found]

# identify
names = []
for fid, _, vec, _ in query_faces:
    sure = confirmed[confirmed["face_id"] == fid]
    if fid is not None and len(sure):
        names.append((sure["candidate"].iloc[0], 1.0))
    else:
        b = rank(vec, fid, exclude_path=path).iloc[0]
        names.append((b["label"], float(b["score"])))

# display
left, right = st.columns([2, 3])
with left:
    st.image(draw(image, [q[1] for q in query_faces], names), width="stretch")
    if path:
        st.caption(rel(path))
    if query_faces:
        found_n = sum(s >= POSSIBLE for _, s in names)
        st.markdown(f"**All faces in this photo:** {len(query_faces)} found, {found_n} with a likely name")
        table = pd.DataFrame({"Face": range(1, len(names) + 1),
                              "Best match": [short(n) if s >= POSSIBLE else "No match" for n, s in names],
                              "Similarity": [round(s, 2) for _, s in names],
                              "Level": [level(s) if s < 1 else "✅ Confirmed" for _, s in names]})
        st.dataframe(table, hide_index=True, width="stretch")
if not query_faces:
    right.warning("No face found in this photo.")
    st.stop()

with right:
    top = int(np.argmax([s for _, s in names]))
    choice = st.radio("Face", list(range(1, len(query_faces) + 1)), index=top, horizontal=True) - 1
    face_id, _, vector, query_crop = query_faces[choice]
    mine = confirmed[confirmed["face_id"] == face_id]
    if len(mine):
        st.success(f"✅ Confirmed by the curator as **{mine['candidate'].iloc[0]}**")
    best = rank(vector, face_id, exclude_path=path)
    likely = best[best["score"] >= POSSIBLE]
    rest = best[best["score"] < POSSIBLE]

    # results
    def show(rows, tag):
        for r in rows.itertuples():
            c1, c2, c3, c4 = st.columns([1, 1, 3, 1])
            c1.image(query_crop, width=90, caption="query")
            c2.image(crop(r.face_id), width=90, caption="match")
            src = " · added by curator" if r.source == "curator" else ""
            c3.markdown(f"**{r.label}**  \nsimilarity **{r.score:.2f}** · {level(r.score)}{src}  \n`{rel(r.path)}`")
            if face_id is not None and page == "Browse collection" and not len(mine):
                if c4.button("✅", key=f"y{tag}{face_id}{r.face_id}", help="Confirm this match"):
                    save_review(face_id, r.label, r.face_id, r.score, "confirmed")
                    st.rerun()
                if c4.button("❌", key=f"n{tag}{face_id}{r.face_id}", help="Reject this match"):
                    save_review(face_id, r.label, r.face_id, r.score, "rejected")
                    st.rerun()

    if len(likely):
        st.subheader("Most likely identified people")
        show(likely, "a")
        if len(rest):
            with st.expander("Other closest people (weak, probably not a match)"):
                show(rest, "b")
    else:
        st.subheader("No match found")
        st.info(f"Best similarity is {best['score'].max():.2f}, below the {POSSIBLE:.2f} needed for a possible "
                "match. This person is probably not in the identified collection.")
        with st.expander("Closest people anyway (weak, probably not a match)"):
            show(best, "c")

    # cluster
    if face_id is not None and face_id in set(clusters["face_id"]):
        cid = clusters.loc[clusters["face_id"] == face_id, "cluster"].iloc[0]
        mates = clusters[(clusters["cluster"] == cid) & (clusters["face_id"] != face_id)]
        st.subheader(f"Probably the same person in other unidentified photos ({len(mates)})")
        cols = st.columns(min(len(mates), 6) or 1)
        for col, fid in zip(cols, mates["face_id"].head(6)):
            col.image(crop(fid), width=90, caption=f"#{fid}")

st.caption("Matches are suggestions for a curator to confirm, not identifications.")
