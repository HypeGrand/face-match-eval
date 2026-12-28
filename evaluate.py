"""Check whether a generated photo still shows the same person as the input photo.

Usage: python evaluate.py pairs.csv --models models
pairs.csv columns: input,output,human   (human is MATCH, NO MATCH or empty)
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

THRESHOLD = 0.363  # OpenCV's published cosine threshold for SFace


def embeddings(path, detector, recognizer):
    """One embedding for every face found in the image."""
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    scale = min(1.0, 1280 / max(img.shape[:2]))
    img = cv2.resize(img, None, fx=scale, fy=scale)
    detector.setInputSize((img.shape[1], img.shape[0]))
    _, faces = detector.detect(img)
    if faces is None:
        return []
    feats = [recognizer.feature(recognizer.alignCrop(img, f))[0] for f in faces]
    return [f / np.linalg.norm(f) for f in feats]


def summarize(rows, threshold=THRESHOLD):
    """rows: (score, human label). Reports agreement and both error types."""
    labelled = [(s >= threshold, h == "MATCH") for s, h in rows if h in ("MATCH", "NO MATCH")]
    if not labelled:
        return {}
    accepted_same = sum(a and h for a, h in labelled)
    rejected_diff = sum(not a and not h for a, h in labelled)
    same = sum(h for _, h in labelled)
    diff = len(labelled) - same
    return {
        "labelled pairs": len(labelled),
        "agreement": (accepted_same + rejected_diff) / len(labelled),
        "false rejects": f"{same - accepted_same} of {same}",
        "false accepts": f"{diff - rejected_diff} of {diff}",
        "always-MATCH baseline": same / len(labelled),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pairs")
    ap.add_argument("--models", default="models")
    args = ap.parse_args()

    models = Path(args.models)
    detector = cv2.FaceDetectorYN.create(str(models / "face_detection_yunet_2023mar.onnx"), "", (320, 320))
    recognizer = cv2.FaceRecognizerSF.create(str(models / "face_recognition_sface_2021dec.onnx"), "")

    base, rows = Path(args.pairs).parent, []
    with open(args.pairs, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            a = embeddings(base / r["input"], detector, recognizer)
            b = embeddings(base / r["output"], detector, recognizer)
            if not a or not b:
                print(f"{r['output']}: no face found")
                continue
            score = max(float(np.dot(x, y)) for x in a for y in b)
            label = "MATCH" if score >= THRESHOLD else "NO MATCH"
            print(f"{r['output']}: {score:.3f} {label}")
            rows.append((score, (r.get("human") or "").strip().upper()))

    for key, value in summarize(rows).items():
        print(f"{key}: {value:.3f}" if isinstance(value, float) else f"{key}: {value}")


if __name__ == "__main__":
    main()
