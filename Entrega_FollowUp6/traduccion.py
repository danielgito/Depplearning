"""Ajuste de T5-small con subconjuntos anidados de eng.csv."""
import argparse
import csv
import json
import os
from pathlib import Path
import random
import unicodedata

from sacrebleu.metrics import BLEU, CHRF
import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT.parent / "FollowUp_6-20261129T202914Z-1-001/FollowUp_6"
OUT = ROOT / "resultados/traduccion"
MODEL = os.environ.get("FOLLOWUP6_T5_PATH", "google-t5/t5-small")
SEED = 42
TRANSLATE = "translate English to Spanish: "

def key(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())

def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n", quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(rows)

def run(args):
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(exist_ok=True, parents=True)
    report = dict(model="google-t5/t5-small", torch=torch.__version__, device=str(device),
                  seed=SEED, epochs=args.epochs, test_size=args.holdout, validation_size=args.holdout,
                  batch_size=args.batch, planned_sizes=args.sizes, metrics=[], history=[])
    grouped = {}
    with (ORIGINAL / "eng.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["engl"].strip() and row["spa"].strip():
                grouped.setdefault(key(row["engl"]), (row["engl"], row["spa"]))
    rows = list(grouped.values())
    random.Random(SEED).shuffle(rows)
    n = args.holdout
    test, val, train = rows[:n], rows[n:2*n], rows[2*n:]
    if max(args.sizes) > len(train):
        raise ValueError("Datos insuficientes para los tamaños solicitados.")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    bleu, chrf = BLEU(), CHRF()
    predictions, summaries = [], []
    examples = sorted(test, key=lambda pair: -len(pair[0]))[:3]

    def features(batch, prefix):
        return tokenizer([prefix + source for source, _ in batch], padding=True, truncation=True,
                         max_length=64, return_tensors="pt").to(device)

    def loss_for(batch, model):
        labels = tokenizer(text_target=[ref for _, ref in batch], padding=True,
                           truncation=True, max_length=48, return_tensors="pt").input_ids.to(device)
        labels[labels == tokenizer.pad_token_id] = -100
        return model(**features(batch, TRANSLATE), labels=labels).loss

    @torch.inference_mode()
    def generate(examples, model, prefix):
        predictions = []
        for i in range(0, len(examples), args.batch):
            inputs = features(examples[i:i + args.batch], prefix)
            outputs = model.generate(**inputs, max_new_tokens=48, do_sample=False)
            predictions.extend(tokenizer.batch_decode(outputs, skip_special_tokens=True))
        return predictions

    for size in [0, *args.sizes]:
        torch.manual_seed(SEED)
        model = T5ForConditionalGeneration.from_pretrained(MODEL).to(device)
        if size:
            optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
            order = list(range(size))
            generator = random.Random(SEED)
            for epoch in range(args.epochs):
                model.train()
                generator.shuffle(order)
                total = 0.0
                for i in range(0, size, args.batch):
                    batch = [train[j] for j in order[i:i + args.batch]]
                    optimizer.zero_grad(set_to_none=True)
                    loss = loss_for(batch, model)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    total += float(loss.detach()) * len(batch)
                model.eval()
                with torch.inference_mode():
                    total_val = sum(float(loss_for(val[i:i + args.batch], model)) * len(val[i:i + args.batch])
                                    for i in range(0, n, args.batch))
                report["history"].append(dict(train_size=size, epoch=epoch + 1, loss=total / size,
                                              validation_loss=total_val / n))
            if args.checkpoints:
                checkpoint = args.checkpoints / f"t5_{size}"
                model.save_pretrained(checkpoint)
                tokenizer.save_pretrained(checkpoint)
            del optimizer
        model.eval()
        hypotheses = generate(test, model, TRANSLATE)
        refs = [target for _, target in test]
        metrics = dict(train_size=size, bleu=bleu.corpus_score(hypotheses, [refs]).score,
                       chrf=chrf.corpus_score(hypotheses, [refs]).score,
                       exact_match=sum(key(h) == key(r) for h, r in zip(hypotheses, refs)) / n)
        if size:
            baseline = [r["prediction"] for r in predictions if r["train_size"] == 0]
            rng = random.Random(SEED)
            deltas = []
            for _ in range(200):
                sample = rng.choices(range(n), k=n)
                targets = [[refs[i] for i in sample]]
                deltas.append(chrf.corpus_score([hypotheses[i] for i in sample], targets).score
                              - chrf.corpus_score([baseline[i] for i in sample], targets).score)
            deltas.sort()
            metrics["delta_chrf_vs_base_ic95"] = [deltas[4], deltas[194]]
        report["metrics"].append(metrics)
        predictions.extend(dict(train_size=size, source=source, reference=ref, prediction=prediction)
                           for (source, ref), prediction in zip(test, hypotheses))
        summaries.extend(dict(train_size=size, source=source, output=summary)
                         for (source, _), summary in zip(examples, generate(examples, model, "summarize: ")))
        save_csv(OUT / "predicciones.csv", predictions)
        save_csv(OUT / "summarize_cualitativo.csv", summaries)
        (OUT / "metricas.json").write_text(json.dumps(report, indent=2) + "\n")
        print(metrics, flush=True)
        del model

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[10000, 20000, 30000])
    parser.add_argument("--holdout", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--checkpoints", type=Path)
    args = parser.parse_args()
    if min(*args.sizes, args.holdout, args.epochs, args.batch) < 1 or args.sizes != sorted(set(args.sizes)):
        parser.error("Usa tamaños positivos, únicos y ascendentes.")
    run(args)
