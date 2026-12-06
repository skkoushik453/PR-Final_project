# Name: Sri Krishna Koushik Komanduru
# Date: November 24, 2026
# Final Project: Face Extraction
import os
import time
import ctypes
import pickle
import cv2
import numpy as np
import pandas as pd
from insightface.utils import face_align
from common import (OUTPUT_DIR, CROP_DIR, SETS, list_images, read_image, load_model,
                    clean_name, name_type, person_key, merge_keys)

# settings
MIN_FACE = 20
RETRY_THRESH = 0.35

# models
small = load_model(640)
large = load_model(1280)


# detect
def detect(img):
    model = large if max(img.shape[:2]) > 1400 else small
    faces = model.get(img)
    if not faces:
        large.det_model.det_thresh = RETRY_THRESH
        faces = large.get(img)
        large.det_model.det_thresh = 0.5
    return [f for f in faces if min(f.bbox[2] - f.bbox[0], f.bbox[3] - f.bbox[1]) >= MIN_FACE]


# run
face_rows, image_rows, embeddings = [], [], []
start = time.time()
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
CHECKPOINT = os.path.join(OUTPUT_DIR, "checkpoint.pkl")
done = set()
if os.path.exists(CHECKPOINT):
    face_rows, image_rows, embeddings = pickle.load(open(CHECKPOINT, "rb"))
    done = {r["path"] for r in image_rows}
    print(f"resuming: {len(done)} images, {len(face_rows)} faces", flush=True)
for set_name in SETS:
    files = list_images(set_name)
    for i, path in enumerate(files):
        if path in done:
            continue
        # checkpoint
        if len(image_rows) % 25 == 0:
            pickle.dump((face_rows, image_rows, embeddings), open(CHECKPOINT, "wb"))
        img = read_image(path)
        name = clean_name(path) if set_name == "identified" else ""
        if img is None:
            image_rows.append(dict(set=set_name, path=path, name=name, n_faces=-1))
            continue
        faces = detect(img)
        image_rows.append(dict(set=set_name, path=path, name=name, n_faces=len(faces),
                               height=img.shape[0], width=img.shape[1]))
        areas = [(f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]) for f in faces]
        for j, face in enumerate(faces):
            face_id = len(face_rows)
            crop = face_align.norm_crop(img, face.kps, image_size=112)
            cv2.imwrite(os.path.join(CROP_DIR, f"{face_id}.jpg"), crop)
            x1, y1, x2, y2 = face.bbox.astype(int)
            face_rows.append(dict(face_id=face_id, set=set_name, path=path, name=name,
                                  face_index=j, n_faces=len(faces), largest=areas[j] == max(areas),
                                  x1=x1, y1=y1, x2=x2, y2=y2, size=min(x2 - x1, y2 - y1),
                                  det_score=float(face.det_score), age=int(face.age),
                                  gender="M" if face.gender == 1 else "F"))
            embeddings.append(face.normed_embedding.astype(np.float32))
        if i % 100 == 0:
            print(f"{set_name} {i}/{len(files)} faces={len(face_rows)} {time.time() - start:.0f}s", flush=True)

# labels
faces = pd.DataFrame(face_rows)
faces["name_type"] = faces["name"].map(name_type)
faces["person"] = faces["name"].map(person_key)
people = faces["name_type"] == "person"
canon = merge_keys(faces.loc[people, "person"].tolist())
faces.loc[people, "person"] = faces.loc[people, "person"].map(canon)
faces.loc[~people, "person"] = ""

# save
faces.to_csv(os.path.join(OUTPUT_DIR, "faces.csv"), index=False)
pd.DataFrame(image_rows).to_csv(os.path.join(OUTPUT_DIR, "images.csv"), index=False)
np.save(os.path.join(OUTPUT_DIR, "embeddings.npy"), np.stack(embeddings))
print(f"done: {len(image_rows)} images, {len(faces)} faces, {time.time() - start:.0f}s")
