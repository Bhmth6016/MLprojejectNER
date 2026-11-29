"""Pruebas de data_conll.py.  Ejecutar:  pytest -q tests/

Necesitan los tres archivos (descarga o caché en data/conll2002)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data_conll as dc  # noqa: E402


@pytest.fixture(scope="module")
def ds():
    return dc.load_conll_es(check_counts=False)


def test_load_counts(ds):
    for split in ("train", "validation", "test"):
        assert len(ds[split]) == dc.EXPECTED[split]
        assert sum(len(t) for t in ds[split]["tokens"]) == dc.EXPECTED_TOKENS[split]


def test_tokens_and_tags_aligned(ds):
    for split in ("train", "validation", "test"):
        for toks, tags in zip(ds[split]["tokens"], ds[split]["ner_tags"]):
            assert len(toks) == len(tags) > 0
            assert all(0 <= t < len(dc.LABELS) for t in tags)


def test_bio_consistency(ds):
    """El corpus original contiene un número muy pequeño de I-X sin B-X previo
    (seqeval los trata como inicio de entidad); no deben ser más que unos pocos."""
    malas = {s: sum(dc.bio_violations([dc.LABELS[i] for i in tags])
                    for tags in ds[s]["ner_tags"])
             for s in ("train", "validation", "test")}
    assert sum(malas.values()) <= 10, malas
    assert dc.bio_violations(["O", "I-PER"]) == 1
    assert dc.bio_violations(["B-PER", "I-PER", "O", "B-LOC", "I-LOC"]) == 0
    assert dc.bio_violations(["B-PER", "I-LOC"]) == 1


def test_leakage_count(ds):
    mask = dc.leakage_mask(ds["train"], ds["test"])
    assert sum(mask) == dc.EXPECTED_LEAK == 143
    assert len(ds["test_clean"]) == len(ds["test"]) - 143
    # test_clean no comparte ninguna oración (>= 4 tokens) con train
    assert not any(dc.leakage_mask(ds["train"], ds["test_clean"]))
    # idx_original apunta a la oración correcta del test completo
    for j in (0, 10, 500):
        i = ds["test_clean"][j]["idx_original"]
        assert ds["test"][i]["tokens"] == ds["test_clean"][j]["tokens"]
        assert not mask[i]


def test_pool_indices(ds):
    pool = dc.pool_indices(ds["train"], 4)
    assert all(len(ds["train"][i]["tokens"]) >= 4 for i in pool[:200])
    assert len(pool) < len(ds["train"])
    assert dc.pool_indices(ds["train"], 0) == list(range(len(ds["train"])))


def test_sha_is_encoding_independent():
    txt = "Hola O\nmundo O\n\n"
    assert dc.normalized_sha256(txt.encode("utf-8")) == \
        dc.normalized_sha256(txt.replace("\n", "\r\n").encode("utf-8"))
    assert dc.normalized_sha256("ñ O\n".encode("latin-1")) == \
        dc.normalized_sha256("ñ O\n".encode("utf-8"))


def test_sha_mismatch_raises(tmp_path):
    for name in dc.FILES.values():
        (tmp_path / name).write_text("a O\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        dc.load_conll_es(cache_dir=str(tmp_path / "c"), local_dir=str(tmp_path))
