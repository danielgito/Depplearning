"""Similitud semántica con USE y comparación léxica sobre el CSV original."""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT.parent / "FollowUp_6-20261129T202914Z-1-001/FollowUp_6"
OUT = ROOT / "resultados/peliculas"
MODEL = "https://tfhub.dev/google/universal-sentence-encoder/4"

def run(path, field, queries):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or field not in reader.fieldnames:
            raise ValueError(f"Campo {field!r} ausente en {path.name}.")
        items = list(dict.fromkeys(row[field].strip() for row in reader if row.get(field) and row[field].strip()))
    if len(queries) < 5 or len(set(queries)) != len(queries) or any(q not in items for q in queries):
        raise ValueError("Indica al menos cinco consultas distintas presentes en el campo seleccionado.")
    if len(items) <= len(queries):
        raise ValueError("El corpus debe contener más títulos que consultas.")
    import tensorflow_hub as hub

    model = hub.load(MODEL)
    vectors = np.concatenate([model(items[i:i + 128]).numpy() for i in range(0, len(items), 128)])
    lexical = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(items)
    indexes = [items.index(query) for query in queries]
    rows = []
    for method, matrix in [("USE/4", vectors), ("TF-IDF", lexical)]:
        scores = cosine_similarity(matrix[indexes], matrix)
        for query, index, score in zip(queries, indexes, scores):
            score[index] = -np.inf
            for rank, j in enumerate(np.argsort(-score, kind="stable")[:min(5, len(items)-1)], 1):
                rows.append(dict(method=method, query=query, rank=rank, text=items[j], cosine=float(score[j])))
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "ranking.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n", quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(OUT / "embeddings_use.npz", text=items, vectors=vectors)
    print(f"{len(items)} textos evaluados, {len(queries)} consultas.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=ORIGINAL / "movies_metadata.csv")
    parser.add_argument("--field", choices=("title", "original_name", "tagline"), default="title")
    parser.add_argument("--query", action="append", required=True)
    args = parser.parse_args()
    run(args.csv, args.field, args.query)
