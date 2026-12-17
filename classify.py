"""Classifica uma foto ou todas as imagens de uma pasta local."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from vision import EXTENSIONS, FEATURE_VERSION, describe

DEFAULT_MODEL = Path(__file__).resolve().parent / "model" / "frutas.npz"


class Classifier:
    def __init__(self, path: Path):
        # We store only numeric and Unicode arrays, never executable pickles.
        with np.load(path, allow_pickle=False) as model:
            if model["feature_version"].item() != FEATURE_VERSION:
                raise ValueError("Versão de descritores incompatível com este modelo.")
            self.labels = model["labels"]
            self.mean = model["mean"]
            self.scale = model["scale"]
            self.weights = model["weights"]
            self.bias = model["bias"]

    def scores(self, features):
        logits = ((features - self.mean) / self.scale) @ self.weights.T + self.bias
        exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return exp / exp.sum(axis=-1, keepdims=True)

    def predict(self, path, top=3):
        scores = self.scores(describe(path))
        indices = np.argsort(scores)[::-1][:top]
        return [
            {"fruta": str(self.labels[i]), "pontuacao": float(scores[i])}
            for i in indices
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--top", type=int, choices=range(1, 13), default=3)
    parser.add_argument("--json", action="store_true", help="Saída para uso em outros programas.")
    args = parser.parse_args()
    try:
        model = Classifier(args.model)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Não foi possível abrir o modelo: {error}\n")

    images = []
    for path in args.images:
        if path.is_dir():
            images.extend(sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS))
        else:
            images.append(path)
    if not images:
        parser.exit(2, "Nenhuma imagem encontrada.\n")

    results = []
    failed = False
    for path in images:
        try:
            predictions = model.predict(path, args.top)
            results.append({"imagem": str(path), "predicoes": predictions})
            if not args.json:
                ranking = ", ".join(f"{item['fruta']} ({item['pontuacao']:.0%})" for item in predictions)
                print(f"{path.name}: {ranking}")
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            failed = True
            results.append({"imagem": str(path), "erro": str(error)})
            if not args.json:
                print(f"{path.name}: não consegui classificar ({error})", file=sys.stderr)
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
