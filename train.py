"""Treina regressão logística multiclasse, usando exclusivamente Training."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from classify import DEFAULT_MODEL
from dataset import CLASSES, REVISION
from vision import FEATURE_VERSION, describe


def load_split(root, split):
    with (root / "manifest.json").open(encoding="utf-8") as file:
        manifest = json.load(file)
    if manifest["revision"] != REVISION:
        raise ValueError("A revisão dos dados não corresponde ao código.")
    rows = [row for row in manifest["images"] if row["path"].startswith(f"{split}/")]
    labels = [row["label"] for row in rows]
    if set(labels) != set(CLASSES):
        raise ValueError(f"O split {split} não tem as 12 classes esperadas.")
    return np.stack([describe(root / row["path"]) for row in rows]), np.array(labels)


def train(data, model_path):
    images, labels = load_split(data, "Training")
    scaler = StandardScaler().fit(images)
    model = LogisticRegression(C=1.0, max_iter=1500, random_state=42)
    model.fit(scaler.transform(images), labels)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        model_path,
        feature_version=np.array(FEATURE_VERSION),
        labels=model.classes_,
        mean=scaler.mean_.astype(np.float32),
        scale=scaler.scale_.astype(np.float32),
        weights=model.coef_.astype(np.float32),
        bias=model.intercept_.astype(np.float32),
    )
    print(f"Treinado em {len(labels)} imagens de {len(model.classes_)} frutas.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    train(args.data, args.model)
