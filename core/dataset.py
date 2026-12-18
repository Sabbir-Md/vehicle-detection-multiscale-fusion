"""Fetch the approved 400-image validation set by ID."""

import hashlib
import json
import shutil
from http.client import HTTPException
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile, is_zipfile

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data"
SUBSET = DATA / "coco_subset"
ARCHIVE = DATA / "annotations_trainval2017.zip"
MANIFEST = PROJECT / "image_ids.txt"
ANNOTATION_MEMBER = "annotations/instances_val2017.json"
VALIDATION_JSON = DATA / "instances_val2017.json"
ANNOTATIONS_URL = (
    "https://huggingface.co/datasets/pcuenq/coco2017-instances/"
    "resolve/main/instances_val2017.json"
)
ANNOTATIONS_SHA256 = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"
IMAGES_URL = "https://huggingface.co/datasets/merve/coco/resolve/main/val2017"
VEHICLES = {3, 4, 6, 8}



def is_jpeg(path):
    if not path.is_file() or path.stat().st_size < 4:
        return False
    with path.open("rb") as image:
        if image.read(2) != b"\xff\xd8":
            return False
        image.seek(-2, 2)
        return image.read(2) == b"\xff\xd9"


def download(url, destination, is_valid):
    if is_valid(destination):
        return
    partial = destination.with_name(destination.name + ".part")
    for attempt in range(1, 4):
        try:
            with urlopen(url, timeout=30) as response, partial.open("wb") as output:
                expected_size = response.headers.get("Content-Length")
                shutil.copyfileobj(response, output)
            if expected_size and partial.stat().st_size != int(expected_size):
                raise ValueError("Incomplete download")
            if not is_valid(partial):
                raise ValueError("Downloaded file is not in the expected format")
            partial.replace(destination)
            return
        except (OSError, HTTPException, ValueError) as exc:
            partial.unlink(missing_ok=True)
            if attempt == 3:
                raise RuntimeError(f"Could not download {destination.name}: {exc}") from exc
            print(f"Retrying {destination.name} after attempt {attempt}: {exc}", flush=True)


def is_validation_json(path):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == ANNOTATIONS_SHA256


def load_annotations():
    if is_zipfile(ARCHIVE):
        with ZipFile(ARCHIVE) as archive, archive.open(ANNOTATION_MEMBER) as stream:
            return json.load(stream)

    if not is_validation_json(VALIDATION_JSON):
        print("Downloading the COCO validation annotations (20 MB)...", flush=True)
        download(ANNOTATIONS_URL, VALIDATION_JSON, is_validation_json)
    with VALIDATION_JSON.open(encoding="utf-8") as stream:
        return json.load(stream)



def prepare(ids):
    images = SUBSET / "images"
    images.mkdir(parents=True, exist_ok=True)
    meta = load_annotations()
    selected = [i for i in meta["images"] if i["id"] in ids]
    if len(selected) != 400:
        raise ValueError("Incomplete COCO validation metadata")
    for n, item in enumerate(sorted(selected, key=lambda i: i["id"]), 1):
        name = item["file_name"]
        for url in (IMAGES_URL, "https://images.cocodataset.org/val2017",
                    "https://s3.amazonaws.com/images.cocodataset.org/val2017"):
            try:
                download(f"{url}/{name}", images/name, is_jpeg)
                break
            except RuntimeError:
                continue
        else:
            raise RuntimeError(f"Could not retrieve {name}")
        if n % 25 == 0:
            print(f"Verified {n}/400 images", flush=True)
    meta["images"] = selected
    meta["annotations"] = [i for i in meta["annotations"] if i["image_id"] in ids]
    (SUBSET/"instances_val2017_subset.json").write_text(json.dumps(meta), encoding="utf-8")
