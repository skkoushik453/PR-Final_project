# Name: Sri Krishna Koushik Komanduru
# Date: November 24, 2026
# Final Project: Shared Helpers
import os
import re
import warnings
import cv2
import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning)

# paths
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SRC_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, "data")
OUTPUT_DIR = os.path.join(SRC_DIR, "output")
CROP_DIR = os.path.join(OUTPUT_DIR, "crops")
SETS = ["identified", "unidentified", "family_albums"]
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
os.makedirs(CROP_DIR, exist_ok=True)


# images
def list_images(set_name):
    root = os.path.join(DATA_DIR, set_name)
    files = []
    for folder, _, names in os.walk(root):
        for name in names:
            if name.lower().endswith(IMAGE_EXT):
                files.append(os.path.join(folder, name))
    return sorted(files)


def read_image(path):
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return img


# model
def load_model(det_size=640):
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"],
                       allowed_modules=["detection", "recognition", "genderage"])
    app.prepare(ctx_id=-1, det_size=(det_size, det_size), det_thresh=0.5)
    return app


# names
GROUP_WORDS = re.compile(r",|&|\band\b|\bgrp\b|\bgroup\b|\bfamily\b|\bbrothers\b|\bsisters\b|"
                         r"\bwife\b|\bson\b|\bdaughter\b|\bmother\b|\bbaby\b|^the \w+s$", re.I)
TITLES = {"mrs", "mr", "miss", "ms", "capt", "captain", "dr", "rev", "jr", "sr", "nd", "wm"}
DROP = re.compile(r"\b(possibly|kfl|left|right|center|front|back row|on the|row|early)\b|"
                  r"\bc\.?\s?\d{4}\b", re.I)


def clean_name(filename):
    name = os.path.splitext(os.path.basename(filename))[0]
    name = name.replace("People_File_", "").replace("_", " ")
    name = re.sub(r"\(\s*\d+\s*x\s*\d+\s*\)", " ", name)
    name = re.sub(r"\(\s*\d+\s*\)", " ", name)
    words = [w for w in name.split() if not re.search(r"\d", w)]
    if words and len(words[0]) == 1 and words[0].islower():
        words = words[1:]
    name = DROP.sub(" ", " ".join(words))
    name = " ".join(name.strip(" ,(").split())
    # surname first
    parts = [p.strip() for p in name.split(",")]
    if len(parts) > 1 and len(parts[0].split()) == 1 and " and " not in name:
        name = " ".join(parts[1:] + parts[:1])
    return name


def name_key(name):
    key = re.sub(r"[^a-z ]", " ", name.lower())
    return " ".join(key.split())


def person_key(name):
    name = re.sub(r"\(.*?\)", " ", name)
    words = name_key(name).replace("wm", "william").split()
    words = [w for w in words if w not in TITLES and len(w) > 1]
    return " ".join(words)


# spelling
def merge_keys(keys, cutoff=0.9):
    import difflib
    canon = {}
    for key in sorted(set(keys), key=lambda k: (-list(keys).count(k), k)):
        match = difflib.get_close_matches(key, list(set(canon.values())), n=1, cutoff=cutoff)
        canon[key] = match[0] if match else key
    return canon


def name_type(name):
    if not name:
        return "unnamed"
    if GROUP_WORDS.search(name):
        return "group"
    if len(person_key(name).split()) < 2:
        return "surname"
    return "person"
