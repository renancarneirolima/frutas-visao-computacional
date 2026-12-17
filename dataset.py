"""Baixa um recorte determinístico do Fruits-360 e mantém os splits oficiais."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

REPOSITORY = "fruits-360/fruits-360-100x100"
REVISION = "4a3e02797b3c954df5e694d521017fb6d0191152"
CLASSES = {
    "abacate": ("Avocado 1", "Avocado Black 1", "Avocado Green 1"),
    "abacaxi": ("Pineapple 1", "Pineapple Mini 1"),
    "banana": ("Banana 1", "Banana 2", "Banana Lady Finger 1"),
    "kiwi": ("Kiwi 1", "Kiwi 2", "Kiwi 3"),
    "laranja": ("Orange 1", "Orange 2", "Orange 3"),
    "limão": ("Lemon 1", "Lemon Meyer 1"),
    "maçã": ("Apple Red 1", "Apple Red Delicious 1", "Apple Red Yellow 1"),
    "manga": ("Mango 1", "Mango Red 1"),
    "melancia": ("Watermelon 1",),
    "morango": ("Strawberry 1", "Strawberry 2", "Strawberry 3"),
    "pera": ("Pear 1", "Pear Abate 1", "Pear Williams 1"),
    "uva": ("Grape Blue 1", "Grape Pink 1", "Grape White 1"),
}


def read_url(url):
    """Retry bounded transient network failures."""
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": "frutas-visao-computacional"})
            with urlopen(request, timeout=25) as response:
                return response.read()
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def list_group(task):
    split, label, variety, count = task
    folder = quote(f"{split}/{variety}", safe="/")
    url = f"https://api.github.com/repos/{REPOSITORY}/contents/{folder}?ref={REVISION}"
    files = json.loads(read_url(url))
    names = sorted(file["name"] for file in files if file["name"].lower().endswith(".jpg"))
    if len(names) < count:
        raise ValueError(f"{split}/{variety}: apenas {len(names)} imagens")
    # Picks span the sorted list rather than the first adjacent frames.
    selected = [names[i * len(names) // count] for i in range(count)]
    return [(split, label, variety, name) for name in selected]


def download_one(root, task):
    split, label, variety, name = task
    out = root / split / label / variety / name
    if not out.is_file():
        encoded = quote(f"{split}/{variety}/{name}", safe="/")
        body = read_url(f"https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/{encoded}")
        if not body.startswith(b"\xff\xd8"):
            raise ValueError(f"O servidor não retornou um JPEG: {name}")
        out.parent.mkdir(parents=True, exist_ok=True)
        temporary = out.with_suffix(".part")
        temporary.write_bytes(body)
        temporary.replace(out)
    data = out.read_bytes()
    return {"path": out.relative_to(root).as_posix(), "label": label, "sha256": sha256(data).hexdigest()}


def fetch(root):
    index_path = Path(__file__).resolve().parent / "dataset-index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        if index["revision"] != REVISION:
            raise ValueError("O índice das imagens não corresponde à revisão da base.")
        tasks = []
        for label, splits in index["by_class"].items():
            for split, varieties in splits.items():
                if split not in {"Training", "Test"}:
                    raise ValueError(f"Split inválido: {split}")
                for variety, names in varieties.items():
                    if variety not in CLASSES[label]:
                        raise ValueError(f"Variedade inválida: {variety}")
                    for name in names:
                        if "/" in name or "\\" in name or not name.lower().endswith(".jpg"):
                            raise ValueError(f"Nome inválido no índice: {name}")
                        tasks.append((split, label, variety, name))
    else:
        # Same total per class; distributes examples among chosen varieties.
        groups = [
            (split, label, variety, count // len(varieties) + (i < count % len(varieties)))
            for split, count in (("Training", 72), ("Test", 30))
            for label, varieties in CLASSES.items()
            for i, variety in enumerate(varieties)
        ]
        with ThreadPoolExecutor(max_workers=10) as pool:
            tasks = [row for group in pool.map(list_group, groups) for row in group]
    print(f"{len(tasks)} imagens selecionadas; baixando.", flush=True)
    with ThreadPoolExecutor(max_workers=20) as pool:
        rows = list(pool.map(lambda row: download_one(root, row), tasks))
    train = {row["sha256"] for row in rows if row["path"].startswith("Training/")}
    test = {row["sha256"] for row in rows if row["path"].startswith("Test/")}
    if train & test:
        raise ValueError("O recorte contém imagens idênticas entre treino e teste.")
    (root / "manifest.json").write_text(
        json.dumps({"revision": REVISION, "images": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data"))
    fetch(parser.parse_args().output)
