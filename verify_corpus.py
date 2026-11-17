"""Verifica el corpus CoNLL-2002 (es) descargado contra los datos de la
tarjeta de PlanTL-GOB-ES/CoNLL-NERC-es:
  - líneas: 273037 (train), 54837 (testa), 53049 (testb)
  - entidades: 19400 (train), 4568 (validación), 3644 (prueba)
Uso: python verify_corpus.py
"""
from pathlib import Path

from seqeval.metrics.sequence_labeling import get_entities

from data_conll import FILES, LABELS, load_conll_es

EXPECTED_LINES = {"train": 273037, "validation": 54837, "test": 53049}
EXPECTED_ENT = {"train": 19400, "validation": 4568, "test": 3644}

ds = load_conll_es(check_counts=False)

for split, name in FILES.items():
    raw = Path("data/conll2002", name).read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")

    lines = text.split("\n")
    n_newlines = text.count("\n")
    n_blank = sum(1 for l in lines if not l.strip())
    n_docstart = sum(1 for l in lines if l.startswith("-DOCSTART-"))
    n_token_lines = len(lines) - n_blank - n_docstart

    n_sents = len(ds[split])
    n_tokens = sum(len(t) for t in ds[split]["tokens"])
    n_ent = sum(
        len(get_entities([LABELS[i] for i in tags]))
        for tags in ds[split]["ner_tags"]
    )

    print(f"\n== {split} ({name}) ==")
    print(f"saltos de línea en el archivo : {n_newlines} "
          f"(tarjeta: {EXPECTED_LINES[split]})")
    print(f"líneas en blanco              : {n_blank}")
    print(f"líneas -DOCSTART-             : {n_docstart}")
    print(f"líneas de token en el archivo : {n_token_lines}")
    print(f"tokens leídos                 : {n_tokens}")
    print(f"termina en línea en blanco    : {text.endswith(chr(10) * 2)}")
    print(f"oraciones leídas              : {n_sents}")
    print(f"entidades leídas              : {n_ent} "
          f"(tarjeta: {EXPECTED_ENT[split]})")
