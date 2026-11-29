"""Evalúa CLIP sobre las 100 imágenes originales con etiquetas verificables."""
import argparse
import csv
import hashlib
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "resultados/clip"
MODELS = ("ViT-B/32", "RN50", "ViT-B/16", "ViT-L/14")
PROMPTS = (
    ("a person without glasses", "a person wearing glasses"),
    ("a photo of a person without glasses", "a photo of a person wearing glasses"),
    ("a portrait of a person not wearing eyeglasses", "a portrait of a person wearing eyeglasses"),
)
THRESHOLDS = (.3, .4, .5, .6, .7, .8)

def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n", quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(rows)

def data(images, labels):
    with labels.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    paths = [(images / r["file"]).resolve() for r in rows]
    y = np.array([int(r["label"]) for r in rows])
    if len(rows) != 100 or any(not p.is_relative_to(images.resolve()) or not p.is_file() for p in paths):
        raise ValueError("Se requieren 100 rutas válidas dentro de la carpeta original.")
    if set(y) != {0, 1} or min(np.bincount(y)) < 2:
        raise ValueError("Se requieren las dos clases con al menos dos ejemplos por clase.")
    hashes = []
    for path in paths:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            hashes.append(hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest())
    if len(set(hashes)) != 100:
        raise ValueError("Hay imágenes duplicadas. Verifica el corpus y sus etiquetas antes de partirlo.")
    return [r["file"] for r in rows], paths, y

def metrics(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), accuracy=accuracy_score(y, pred),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0),
                f1=f1_score(y, pred, zero_division=0), specificity=tn / (tn + fp))

def run(images, labels):
    import clip
    import torch

    filenames, paths, y = data(images, labels)
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    grids, probabilities, individual, times = {}, {}, [], []
    for name in MODELS:
        model, preprocess = clip.load(name, device=device)
        model.eval()
        start = perf_counter()
        with torch.inference_mode():
            tokens = clip.tokenize([text for pair in PROMPTS for text in pair]).to(device)
            texts = torch.nn.functional.normalize(model.encode_text(tokens).float())
            embeddings = []
            for i in range(0, len(paths), 16):
                batch = []
                for path in paths[i:i + 16]:
                    with Image.open(path) as image:
                        batch.append(preprocess(image.convert("RGB")))
                embeddings.append(model.encode_image(torch.stack(batch).to(device)).float())
            image_vectors = torch.nn.functional.normalize(torch.cat(embeddings))
            logits = (model.logit_scale.exp() * image_vectors @ texts.T).reshape(len(y), len(PROMPTS), 2)
            p = logits.softmax(-1).cpu().numpy()[:, :, 1]
        times.append(dict(model=name, device=device, seconds=perf_counter() - start))
        del model, tokens, texts, embeddings, image_vectors, logits
        if device == "cuda":
            torch.cuda.empty_cache()
        for prompt, pair in enumerate(PROMPTS):
            probabilities[name, prompt] = p[:, prompt]
            individual.extend(dict(file=file, label=int(label), model=name, prompt=prompt,
                                   negative=pair[0], positive=pair[1], probability=float(prob))
                              for file, label, prob in zip(filenames, y, p[:, prompt]))
            for threshold in THRESHOLDS:
                grids[name, prompt, threshold] = p[:, prompt] > threshold
    choices = list(product(MODELS, range(len(PROMPTS)), THRESHOLDS))
    folds = StratifiedKFold(n_splits=min(5, int(min(np.bincount(y)))), shuffle=True, random_state=42)
    held_out = np.zeros(len(y), dtype=bool)
    decisions = []
    for fold, (selection, evaluation) in enumerate(folds.split(y, y), 1):
        best = max(choices, key=lambda c: f1_score(y[selection], grids[c][selection], zero_division=0))
        held_out[evaluation] = grids[best][evaluation]
        name, prompt, threshold = best
        decisions.extend(dict(file=filenames[i], label=int(y[i]), fold=fold, model=name,
                              prompt=prompt, threshold=threshold, prediction=int(held_out[i]),
                              probability=float(probabilities[name, prompt][i])) for i in evaluation)
    save(OUT / "probabilidades.csv", individual)
    save(OUT / "seleccion_fuera_de_pliegue.csv", decisions)
    save(OUT / "comparacion_configuraciones.csv", [
        dict(model=name, prompt=prompt, threshold=threshold, **metrics(y, grids[name, prompt, threshold]))
        for name, prompt, threshold in choices])
    final = metrics(y, held_out)
    save(OUT / "metricas.csv", [final])
    save(OUT / "tiempos.csv", times)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    matrix = np.array([[final["tn"], final["fp"]], [final["fn"], final["tp"]]])
    ax.imshow(matrix, cmap="Blues")
    for row, col in product(range(2), repeat=2):
        ax.text(col, row, str(matrix[row, col]), ha="center", va="center")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Sin gafas", "Con gafas"],
           yticklabels=["Sin gafas", "Con gafas"], xlabel="Predicción", ylabel="Etiqueta real",
           title="CLIP · predicciones fuera de pliegue")
    fig.savefig(OUT / "confusion.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(final)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("images", type=Path)
    parser.add_argument("labels", type=Path, help="CSV file,label: 0 sin gafas, 1 con gafas.")
    args = parser.parse_args()
    run(args.images, args.labels)
