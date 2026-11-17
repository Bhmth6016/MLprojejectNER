"""Carga CoNLL-2002 (español) descargando los archivos planos esp.train,
esp.testa (validación) y esp.testb (prueba).

El repositorio PlanTL-GOB-ES/CoNLL-NERC-es en Hugging Face solo contiene un
script de carga (ya no soportado por `datasets`), así que se descargan los
mismos archivos desde la copia que usa el cargador estándar de conll2002.
Verifica siempre los conteos: 8324 / 1916 / 1518 oraciones.
"""
import urllib.request
from pathlib import Path

from datasets import Dataset, DatasetDict

BASE_URL = ("https://raw.githubusercontent.com/teropa/nlp/master/"
            "resources/corpora/conll2002/")
FILES = {"train": "esp.train", "validation": "esp.testa", "test": "esp.testb"}
EXPECTED = {"train": 8324, "validation": 1916, "test": 1518}
LABELS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG",
          "B-LOC", "I-LOC", "B-MISC", "I-MISC"]


def _download(name, cache_dir):
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / name
    if not path.exists() or path.stat().st_size == 0:
        urllib.request.urlretrieve(BASE_URL + name, path)
    return path


def _read(path):
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")      # el CoNLL-2002 original usa latin-1
    sents, toks, tags = [], [], []

    def flush():
        nonlocal toks, tags
        if toks:
            sents.append((toks, tags))
        toks, tags = [], []

    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("-DOCSTART-"):
            flush()                        # línea vacía o fin de documento
            continue
        parts = line.split()
        toks.append(parts[0])              # palabra = primera columna
        tags.append(parts[-1])             # etiqueta BIO = última columna
    flush()
    return sents


def load_conll_es(cache_dir="data/conll2002", check_counts=True):
    cache = Path(cache_dir)
    out = {}
    for split, name in FILES.items():
        sents = _read(_download(name, cache))
        if check_counts and len(sents) != EXPECTED[split]:
            print(f"AVISO: {split} tiene {len(sents)} oraciones "
                  f"(esperadas {EXPECTED[split]})")
        out[split] = Dataset.from_dict({
            "tokens": [s[0] for s in sents],
            "ner_tags": [[LABELS.index(t) for t in s[1]] for s in sents],
        })
    return DatasetDict(out)


if __name__ == "__main__":
    ds = load_conll_es()
    print(ds)
    print(ds["train"][0])
