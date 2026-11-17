"""Línea base: fine-tuning de un modelo preentrenado en CoNLL-2002 (es).

Uso (desde la carpeta del proyecto, con data_conll.py al lado):
    python baseline_ner.py --model beto
    python baseline_ner.py --model roberta-bne --n 500 --seed 1

Guarda un JSON por corrida en --out con métricas (precisión, recall, F1 a nivel
de entidad con seqeval) y costo (tiempos, memoria pico de GPU, GPU usada).
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from seqeval.metrics import (classification_report, f1_score,
                             precision_score, recall_score)
from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                          DataCollatorForTokenClassification, Trainer,
                          TrainingArguments, set_seed)

from data_conll import LABELS, load_conll_es

# Verifica estos nombres en Hugging Face antes de la primera corrida.
MODELS = {
    "beto": "dccuchile/bert-base-spanish-wwm-cased",
    "roberta-bne": "PlanTL-GOB-ES/roberta-base-bne",
}


def subsample(ds, n, seed):
    """Muestreo aleatorio simple (no estratificado) de n oraciones."""
    if n is None or n >= len(ds):
        return ds
    idx = random.Random(seed).sample(range(len(ds)), n)
    return ds.select(idx)


def build_tokenize_fn(tokenizer, max_len):
    """Tokeniza y alinea etiquetas: solo el primer subtoken de cada palabra
    lleva etiqueta; el resto recibe -100 y se ignora en pérdida y métricas."""
    def fn(batch):
        enc = tokenizer(batch["tokens"], is_split_into_words=True,
                        truncation=True, max_length=max_len)
        all_labels = []
        for i, tags in enumerate(batch["ner_tags"]):
            prev, labels = None, []
            for w in enc.word_ids(batch_index=i):
                if w is None:
                    labels.append(-100)
                elif w != prev:
                    labels.append(tags[w])
                else:
                    labels.append(-100)
                prev = w
            all_labels.append(labels)
        enc["labels"] = all_labels
        return enc
    return fn


def to_seqeval(predictions, label_ids):
    preds = np.argmax(predictions, axis=2)
    y_true, y_pred = [], []
    for pr, lb in zip(preds, label_ids):
        t, q = [], []
        for a, b in zip(pr, lb):
            if b != -100:
                t.append(LABELS[b])
                q.append(LABELS[a])
        y_true.append(t)
        y_pred.append(q)
    return y_true, y_pred


def metrics_from(y_true, y_pred):
    return {
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "per_class": classification_report(y_true, y_pred, output_dict=True),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), default="beto")
    ap.add_argument("--n", type=int, default=None,
                    help="número de oraciones de entrenamiento (None = todo)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    set_seed(a.seed)
    name = MODELS[a.model]
    ds = load_conll_es()
    train_raw = subsample(ds["train"], a.n, a.seed)

    tok_kwargs = {"add_prefix_space": True} if "roberta" in name else {}
    tokenizer = AutoTokenizer.from_pretrained(name, **tok_kwargs)
    fn = build_tokenize_fn(tokenizer, a.max_len)
    cols = ds["train"].column_names
    train = train_raw.map(fn, batched=True, remove_columns=cols)
    dev = ds["validation"].map(fn, batched=True, remove_columns=cols)
    test = ds["test"].map(fn, batched=True, remove_columns=cols)

    model = AutoModelForTokenClassification.from_pretrained(
        name, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={l: i for i, l in enumerate(LABELS)})

    args = TrainingArguments(
        output_dir="tmp_out",
        num_train_epochs=a.epochs,
        learning_rate=a.lr,
        per_device_train_batch_size=a.batch,
        per_device_eval_batch_size=64,
        weight_decay=0.01,
        eval_strategy="no",
        save_strategy="no",
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=a.seed,
    )
    trainer = Trainer(
        model=model, args=args, train_dataset=train,
        data_collator=DataCollatorForTokenClassification(tokenizer),
        processing_class=tokenizer,
    )

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    trainer.train()
    train_time = time.time() - t0
    peak_gb = (torch.cuda.max_memory_allocated() / 1e9
               if torch.cuda.is_available() else None)

    t0 = time.time()
    out_test = trainer.predict(test)
    infer_time = time.time() - t0
    out_dev = trainer.predict(dev)

    res = {
        "config": {**vars(a), "hf_model": name, "n_train": len(train_raw)},
        "env": {"gpu": gpu, "torch": torch.__version__,
                "transformers": transformers.__version__},
        "cost": {"train_seconds": train_time,
                 "test_inference_seconds": infer_time,
                 "peak_gpu_gb": peak_gb},
        "dev": metrics_from(*to_seqeval(out_dev.predictions, out_dev.label_ids)),
        "test": metrics_from(*to_seqeval(out_test.predictions, out_test.label_ids)),
    }

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{a.model}_n{a.n if a.n else 'full'}_seed{a.seed}"
    (out_dir / f"{tag}.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n== {tag} ==")
    print(f"GPU: {gpu} | entrenamiento: {train_time:.0f} s | "
          f"pico GPU: {peak_gb}")
    print(f"DEV  F1={res['dev']['f1']:.4f}")
    print(f"TEST P={res['test']['precision']:.4f} "
          f"R={res['test']['recall']:.4f} F1={res['test']['f1']:.4f}")


if __name__ == "__main__":
    main()
