"""Comparación bilingüe con OWL-ViT sobre la imagen suministrada."""
import csv
import os
from pathlib import Path

from PIL import Image, ImageDraw
import torch
from transformers import OwlViTForObjectDetection, OwlViTProcessor

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT.parent / "FollowUp_6-20261129T202914Z-1-001/FollowUp_6"
OUT = ROOT / "resultados/panorama"
MODEL = os.environ.get("FOLLOWUP6_OWL_PATH", "google/owlvit-base-patch32")
PROMPTS = (("window", "ventana"), ("car", "automóvil"), ("building", "edificio"),
           ("tree", "árbol"), ("road", "carretera"))

def run():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True, parents=True)
    processor = OwlViTProcessor.from_pretrained(MODEL)
    model = OwlViTForObjectDetection.from_pretrained(MODEL).eval()
    with Image.open(ORIGINAL / "panorama.jpg") as source:
        image = source.convert("RGB")
    rows = []
    threshold = 0.1
    for index, lang in enumerate(("en", "es")):
        rendered = image.copy()
        draw = ImageDraw.Draw(rendered)
        for pair, color in zip(PROMPTS, ("red", "blue", "green", "orange", "violet")):
            prompt = pair[index]
            inputs = processor(text=[[prompt]], images=image, return_tensors="pt")
            with torch.inference_mode():
                output = model(**inputs)
            result = processor.post_process_grounded_object_detection(
                output, threshold=0.0, target_sizes=torch.tensor([[image.height, image.width]]))[0]
            scores = result["scores"]
            top = scores.argmax().item()
            hits = (scores >= threshold).nonzero().flatten()
            for i in hits[scores[hits].argsort(descending=True)[:4]].tolist():
                box = result["boxes"][i].tolist()
                draw.rectangle(box, outline=color, width=6)
                draw.text(box[:2], f"{prompt} {float(scores[i]):.2f}", fill=color,
                          stroke_width=2, stroke_fill="white")
            xmin, ymin, xmax, ymax = result["boxes"][top].tolist()
            rows.append(dict(image="panorama.jpg", concept=pair[0], language=lang, prompt=prompt,
                             max_score=float(scores[top]), threshold=threshold, detections=len(hits),
                             xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax))
        rendered.thumbnail((1500, 1500))
        rendered.save(OUT / f"panorama_{lang}.jpg", quality=87)
    with (OUT / "detecciones.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n", quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row["prompt"], round(row["max_score"], 4), row["detections"])

if __name__ == "__main__":
    run()
