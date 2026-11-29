"""Consulta hospedada de las preguntas del notebook de Medicare."""
import ast
import csv
import json
import os
from pathlib import Path

from huggingface_hub import InferenceClient
import numpy as np

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT.parent / "FollowUp_6-20261129T202914Z-1-001/FollowUp_6/Embedding_as_a_Service.ipynb"
OUT = ROOT / "resultados/medicare"
QUERY = "I lost my card, how can I get a replacement Medicare card"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def run():
    notebook = json.loads(ORIGINAL.read_bytes())
    source = "".join(notebook["cells"][8]["source"])
    assignment = next(node for node in ast.parse(source).body
                      if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "texts" for t in node.targets))
    candidates = ast.literal_eval(assignment.value)
    OUT.mkdir(exist_ok=True, parents=True)
    status = dict(candidates=len(candidates), item_type="pregunta", model=MODEL, provider="hf-inference",
                  query=QUERY)
    token = os.environ.get("HF_TOKEN")
    if not token:
        status.update(state="bloqueado", reason="HF_TOKEN ausente")
    else:
        client = InferenceClient(model=MODEL, provider="hf-inference", token=token, timeout=60)
        try:
            vectors = np.asarray(client.feature_extraction([QUERY, *candidates]), dtype=float)
            if vectors.ndim != 2 or len(vectors) != len(candidates) + 1:
                raise ValueError("Se esperaba un vector por texto.")
            norms = np.linalg.norm(vectors, axis=1)
            if np.any(norms == 0) or not np.isfinite(norms).all():
                raise ValueError("El proveedor devolvió un vector inválido.")
            unit = vectors / norms[:, None]
            scores = unit[1:] @ unit[0]
            ranking = [dict(rank=rank, question=candidates[i], cosine=float(scores[i]))
                       for rank, i in enumerate(np.argsort(-scores, kind="stable"), 1)]
            with (OUT / "ranking_preguntas.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(ranking[0]), lineterminator="\n", quoting=csv.QUOTE_ALL)
                writer.writeheader()
                writer.writerows(ranking)
            np.save(OUT / "embeddings.npy", vectors)
            status.update(state="completado_para_preguntas", top_3=ranking[:3])
        except Exception as error:
            status.update(state="bloqueado", error_type=type(error).__name__)
            response = getattr(error, "response", None)
            if response is not None:
                status["http_status"] = response.status_code
    (OUT / "estado.json").write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(status, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    run()
