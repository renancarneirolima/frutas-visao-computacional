"""Avalia o modelo no split Test e salva métricas reproduzíveis em JSON."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from classify import Classifier, DEFAULT_MODEL
from dataset import REVISION
from train import load_split


def evaluate(data, model):
    images, expected = load_split(data, "Test")
    classifier = Classifier(model)
    labels = classifier.labels
    predicted = labels[classifier.scores(images).argmax(axis=1)]
    report = classification_report(
        expected, predicted, labels=labels, output_dict=True, zero_division=0,
    )
    return {
        "dataset_revision": REVISION,
        "split": "Test",
        "images": len(expected),
        "correct": int(np.sum(expected == predicted)),
        "accuracy": accuracy_score(expected, predicted),
        "macro_f1": f1_score(expected, predicted, average="macro"),
        "labels": labels.tolist(),
        "per_class": {label: report[label] for label in labels},
        "confusion_matrix": confusion_matrix(expected, predicted, labels=labels).tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=Path("metrics.json"))
    args = parser.parse_args()
    metrics = evaluate(args.data, args.model)
    args.output.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{metrics['correct']}/{metrics['images']} acertos; acurácia {metrics['accuracy']:.2%}.")
