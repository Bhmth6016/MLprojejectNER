"""Carga CoNLL-2002 (español) descargando los archivos planos esp.train,
esp.testa (validación) y esp.testb (prueba).

El repositorio PlanTL-GOB-ES/CoNLL-NERC-es en Hugging Face solo contiene un
script de carga (ya no soportado por `datasets`), así que se descargan los
mismos archivos desde la copia que usa el cargador estándar de conll2002.

Conteos oficiales del corpus (Tjong Kim Sang, 2002), que se verifican al
cargar:  train 8323 oraciones / 264715 tokens,  testa 1915 / 52923,
testb 1517 / 51533.  (El cargador de `conll2002` de Hugging Face reporta una
oración más por partición, 8324 / 1916 / 1518, porque cuenta el bloque final
vacío; los tokens y las entidades coinciden con los oficiales.)
"""
import os
import urllib.request
from pathlib import Path

from datasets import Dataset, DatasetDict

BASE_URL = ("https://raw.githubusercontent.com/teropa/nlp/master/"
            "resources/corpora/conll2002/")
FILES = {"train": "esp.train", "validation": "esp.testa", "test": "esp.testb"}
EXPECTED = {"train": 8323, "validation": 1915, "test": 1517}
EXPECTED_TOKENS = {"train": 264715, "validation": 52923, "test": 51533}
LABELS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG",
          "B-LOC", "I-LOC", "B-MISC", "I-MISC"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}


def _download(name, cache_dir):
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / name
    if not path.exists() or path.stat().st_size == 0:
        tmp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(BASE_URL + name, tmp)
        os.replace(tmp, path)             # evita dejar un archivo a medias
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
        if check_counts:
            n_tok = sum(len(s[0]) for s in sents)
            if len(sents) != EXPECTED[split] or n_tok != EXPECTED_TOKENS[split]:
                print(f"AVISO: {split} tiene {len(sents)} oraciones / {n_tok} tokens "
                      f"(esperados {EXPECTED[split]} / {EXPECTED_TOKENS[split]})")
        out[split] = Dataset.from_dict({
            "tokens": [s[0] for s in sents],
            "ner_tags": [[LABEL2ID[t] for t in s[1]] for s in sents],
        })
    return DatasetDict(out)


if __name__ == "__main__":
    ds = load_conll_es()
    print(ds)
    print(ds["train"][0])
