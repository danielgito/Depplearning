"""Grafica los resultados guardados de las corridas de traducción y OWL-ViT."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent / "resultados"
for name in ("traduccion", "panorama"):
    directory = ROOT / name
    if name == "traduccion":
        rows = json.loads((directory / "metricas.json").read_text())["metrics"]
        fig, axes = plt.subplots(1, 2, figsize=(8, 3), layout="constrained")
        for ax, key, label in zip(axes, ("bleu", "chrf"), ("BLEU", "chrF")):
            ax.plot([str(row["train_size"]) for row in rows], [row[key] for row in rows], "o-")
            ax.set(xlabel="Pares de ajuste (0 = preentrenado)", ylabel=label)
            ax.grid(axis="y", alpha=.25)
        fig.suptitle("T5-small · 48 pares de prueba")
    else:
        with (directory / "detecciones.csv").open() as f:
            rows = list(csv.DictReader(f))
        fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
        for lang, shift in (("en", -.18), ("es", .18)):
            selected = [row for row in rows if row["language"] == lang]
            ax.bar([i + shift for i in range(len(selected))],
                   [float(row["max_score"]) for row in selected], .36, label=lang.upper())
        ax.axhline(.1, color="black", linestyle=":", label="Umbral")
        ax.set(xticks=range(len(selected)), xticklabels=[row["concept"] for row in selected],
               ylabel="Puntaje máximo", title="OWL-ViT · panorama.jpg")
        ax.legend()
    fig.savefig(directory / "comparacion.png", dpi=150)
    plt.close(fig)
