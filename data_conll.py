from pathlib import Path
from huggingface_hub import list_repo_files, hf_hub_download
from datasets import Dataset, DatasetDict

REPO = "PlanTL-GOB-ES/CoNLL-NERC-es"
LABELS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG",
          "B-LOC", "I-LOC", "B-MISC", "I-MISC"]
FILES = {"train": "esp.train", "validation": "esp.testa", "test": "esp.testb"}


def _read(path):
    text = None
    for enc in ("utf-8", "latin-1"):      # CoNLL-2002 original viene en latin-1
        try:
            text = Path(path).read_text(encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    sents, toks, tags = [], [], []
    for line in text.splitlines():
        line = line.strip()
        if not line:                       # línea vacía = fin de oración
            if toks:
                sents.append((toks, tags))
                toks, tags = [], []
            continue
        if line.startswith("-DOCSTART-"):
            continue
        parts = line.split()
        toks.append(parts[0])              # palabra = primera columna
        tags.append(parts[-1])             # etiqueta BIO = última columna
    if toks:
        sents.append((toks, tags))
    return sents


def load_conll_es():
    repo_files = list_repo_files(REPO, repo_type="dataset")
    out = {}
    for split, name in FILES.items():
        match = [f for f in repo_files if f.endswith(name)]
        if not match:
            raise FileNotFoundError(
                f"No encontré {name} en el repositorio. Archivos: {repo_files}")
        path = hf_hub_download(REPO, match[0], repo_type="dataset")
        sents = _read(path)
        out[split] = Dataset.from_dict({
            "tokens": [s[0] for s in sents],
            "ner_tags": [[LABELS.index(t) for t in s[1]] for s in sents],
        })
    return DatasetDict(out)