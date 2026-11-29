"""Carga de CoNLL-2002 (español) con trazabilidad de la fuente y control de fuga.

Corpus
------
Tjong Kim Sang, E. F. (2002). *Introduction to the CoNLL-2002 Shared Task:
Language-Independent Named Entity Recognition*. Proc. CoNLL-2002, pp. 155-158.
Distribución original: https://www.clips.uantwerpen.be/conll2002/ner/
(esp.train, esp.testa = validación, esp.testb = prueba).

Fuente que usa este módulo
--------------------------
El repositorio PlanTL-GOB-ES/CoNLL-NERC-es de Hugging Face solo contiene un
script de carga (ya no soportado por ``datasets``). Por eso se descargan los
mismos archivos planos desde la copia que usa el cargador estándar de
``conll2002``, **fijada a un commit concreto** (no a ``master``) y verificada
con SHA-256. Si el hash no coincide, la carga falla: así un cambio silencioso
de la fuente no puede alterar los resultados.

Hay tres formas de obtener los datos, en este orden de prioridad:

1. Carpeta local indicada con el argumento ``local_dir`` o con la variable de
   entorno ``CONLL_DIR`` (p. ej. los archivos de la distribución original).
2. Caché ``cache_dir`` (descarga previa).
3. Descarga desde ``MIRRORS`` (espejo fijado por commit).

El hash se calcula sobre el texto **normalizado** (decodificado y recodificado
como UTF-8 con saltos de línea ``\\n``), de modo que la copia original en
latin-1 y la copia en UTF-8 del espejo dan el mismo valor si el contenido es
idéntico. Además se comprueban los conteos oficiales de oraciones y tokens.

Conteos oficiales (Tjong Kim Sang, 2002): train 8323 oraciones / 264715
tokens, testa 1915 / 52923, testb 1517 / 51533. (El cargador ``conll2002`` de
Hugging Face reporta una oración más por partición, 8324 / 1916 / 1518,
porque cuenta el bloque final vacío; tokens y entidades coinciden con los
oficiales. En un artículo debe citarse el conteo oficial.)

Fuga entre train y test
-----------------------
143 oraciones de prueba con 4 o más tokens (10,6 % de las 1350 que cumplen
ese mínimo; 335 de las 3558 entidades ``B-*`` del test) aparecen también,
idénticas, en train. ``load_conll_es(clean_test=True)`` añade la partición
``test_clean`` sin ellas (con la columna ``idx_original`` para poder alinear
predicciones con el test completo) y ``leakage_mask`` devuelve la máscara.

Oraciones triviales
-------------------
El 14,2 % de las oraciones del corpus tiene menos de 4 tokens (la mayoría son
el separador «-»). ``DEFAULT_MIN_TOKENS_POOL = 4`` es el umbral que el análisis
descriptivo justifica para el *pool* del que se muestrean los *N* ejemplos de
entrenamiento / demostraciones; ``pool_indices`` lo aplica.
"""
from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from datasets import Dataset, DatasetDict

# --------------------------------------------------------------------------
# Fuente y verificación
# --------------------------------------------------------------------------
MIRROR_COMMIT = "f89bc5a15b516208de1cfe2abe9692b7ed9a43e2"   # teropa/nlp, fijado
MIRRORS: List[str] = [
    f"https://raw.githubusercontent.com/teropa/nlp/{MIRROR_COMMIT}/"
    "resources/corpora/conll2002/",
]
FILES: Dict[str, str] = {"train": "esp.train", "validation": "esp.testa",
                         "test": "esp.testb"}

# SHA-256 del texto normalizado (UTF-8, saltos de línea \n)
SHA256: Dict[str, str] = {
    "esp.train": "a20d95cab7d88a19a86f8c1ad6329325c99fbd9529ed978cbd7e31d4b01b4008",
    "esp.testa": "85c17793b77881c53d19017d9d0f1e6fb98b7ddcab54a5f24b05ed1793103c87",
    "esp.testb": "1f8f7a392c6d4979a5592a5794eed43d7869b46da6851bbcde99714149f1d016",
}
EXPECTED: Dict[str, int] = {"train": 8323, "validation": 1915, "test": 1517}
EXPECTED_TOKENS: Dict[str, int] = {"train": 264715, "validation": 52923,
                                   "test": 51533}
EXPECTED_LEAK = 143            # oraciones de test (>= 4 tokens) también en train

LABELS: List[str] = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG",
                     "B-LOC", "I-LOC", "B-MISC", "I-MISC"]
LABEL2ID: Dict[str, int] = {l: i for i, l in enumerate(LABELS)}
TIPOS: List[str] = ["PER", "LOC", "ORG", "MISC"]

DEFAULT_MIN_TOKENS_POOL = 4
DEFAULT_MIN_TOKENS_LEAK = 4

Sentence = Tuple[List[str], List[str]]


def normalized_sha256(raw: bytes) -> str:
    """SHA-256 del texto normalizado (independiente de latin-1 / UTF-8 y CRLF)."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")      # el CoNLL-2002 original usa latin-1
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _decode(raw: bytes) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _download(name: str, cache_dir: Path, mirrors: Sequence[str]) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / name
    if path.exists() and path.stat().st_size > 0:
        return path
    errores = []
    for base in mirrors:
        tmp = path.with_suffix(path.suffix + ".part")
        try:
            urllib.request.urlretrieve(base + name, tmp)
            os.replace(tmp, path)          # evita dejar un archivo a medias
            return path
        except Exception as e:             # noqa: BLE001 - se prueba el siguiente espejo
            errores.append(f"{base}{name}: {type(e).__name__}: {e}")
            tmp.unlink(missing_ok=True)
    raise RuntimeError("No se pudo descargar " + name + ":\n  " + "\n  ".join(errores))


def _locate(name: str, local_dir: Optional[str], cache: Path,
            mirrors: Sequence[str]) -> Path:
    for d in (local_dir, os.environ.get("CONLL_DIR")):
        if d and (Path(d) / name).exists():
            return Path(d) / name
    return _download(name, cache, mirrors)


# --------------------------------------------------------------------------
# Lectura
# --------------------------------------------------------------------------
def _read(path: Path | str) -> List[Sentence]:
    """Lee un archivo CoNLL: palabra = primera columna, etiqueta = última."""
    text = _decode(Path(path).read_bytes())
    sents: List[Sentence] = []
    toks: List[str] = []
    tags: List[str] = []

    def flush() -> None:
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
        toks.append(parts[0])
        tags.append(parts[-1])
    flush()
    return sents


# --------------------------------------------------------------------------
# Utilidades de análisis (compartidas por los cuadernos y las pruebas)
# --------------------------------------------------------------------------
def _texto(tokens: Iterable[str]) -> str:
    return " ".join(tokens)


def leakage_mask(train: Dataset, test: Dataset,
                 min_tokens: int = DEFAULT_MIN_TOKENS_LEAK) -> List[bool]:
    """``True`` para cada oración de ``test`` (con >= ``min_tokens`` tokens) cuyo
    texto exacto aparece también en ``train`` (con >= ``min_tokens`` tokens)."""
    vistas = {_texto(t) for t in train["tokens"] if len(t) >= min_tokens}
    return [len(t) >= min_tokens and _texto(t) in vistas for t in test["tokens"]]


def pool_indices(train: Dataset,
                 min_tokens: int = DEFAULT_MIN_TOKENS_POOL) -> List[int]:
    """Índices de train con al menos ``min_tokens`` tokens (pool de muestreo)."""
    return [i for i, t in enumerate(train["tokens"]) if len(t) >= min_tokens]


def bio_violations(tags: Sequence[str]) -> int:
    """Número de etiquetas ``I-X`` que no siguen a ``B-X`` / ``I-X`` del mismo tipo."""
    malas, prev = 0, "O"
    for t in tags:
        if t.startswith("I-") and prev[2:] != t[2:]:
            malas += 1
        prev = t
    return malas


# --------------------------------------------------------------------------
# Carga
# --------------------------------------------------------------------------
def load_conll_es(cache_dir: str = "data/conll2002",
                  check_counts: bool = True,
                  verify_sha: bool = True,
                  clean_test: bool = True,
                  local_dir: Optional[str] = None,
                  mirrors: Optional[Sequence[str]] = None) -> DatasetDict:
    """Carga CoNLL-2002 (español).

    Parameters
    ----------
    cache_dir : carpeta de caché de la descarga.
    check_counts : avisa si los conteos no coinciden con los oficiales.
    verify_sha : lanza ``ValueError`` si el SHA-256 del archivo no coincide.
    clean_test : añade la partición ``test_clean`` (test sin las oraciones que
        también están en train; ver ``leakage_mask``). Incluye la columna
        ``idx_original`` con el índice dentro de ``test``.
    local_dir : carpeta con ``esp.train`` / ``esp.testa`` / ``esp.testb`` propios.
    mirrors : espejos alternativos (por defecto ``MIRRORS``).
    """
    cache = Path(cache_dir)
    mirrors = list(mirrors) if mirrors else MIRRORS
    out: Dict[str, Dataset] = {}
    for split, name in FILES.items():
        path = _locate(name, local_dir, cache, mirrors)
        if verify_sha:
            got = normalized_sha256(path.read_bytes())
            if got != SHA256[name]:
                raise ValueError(
                    f"SHA-256 de {name} no coincide.\n  esperado: {SHA256[name]}\n"
                    f"  obtenido: {got}\n  archivo : {path}\n"
                    "Si usas una copia propia del corpus, pasa verify_sha=False y "
                    "revisa los conteos.")
        sents = _read(path)
        if check_counts:
            n_tok = sum(len(s[0]) for s in sents)
            if len(sents) != EXPECTED[split] or n_tok != EXPECTED_TOKENS[split]:
                print(f"AVISO: {split} tiene {len(sents)} oraciones / {n_tok} tokens "
                      f"(esperados {EXPECTED[split]} / {EXPECTED_TOKENS[split]})")
        out[split] = Dataset.from_dict({
            "tokens": [s[0] for s in sents],
            "ner_tags": [[LABEL2ID[t] for t in s[1]] for s in sents],
        })

    if clean_test:
        mask = leakage_mask(out["train"], out["test"])
        if check_counts and sum(mask) != EXPECTED_LEAK:
            print(f"AVISO: {sum(mask)} oraciones de test con fuga (esperadas {EXPECTED_LEAK})")
        keep = [i for i, m in enumerate(mask) if not m]
        clean = out["test"].select(keep)
        out["test_clean"] = clean.add_column("idx_original", keep)
    return DatasetDict(out)


if __name__ == "__main__":
    ds = load_conll_es()
    print(ds)
    print(ds["train"][0])
    mask = leakage_mask(ds["train"], ds["test"])
    print(f"Fuga train/test: {sum(mask)} oraciones ({len(ds['test_clean'])} en test_clean)")
