"""Valida los JSON de results/ contra RESULTS_SCHEMA.md.

Uso:  python validate_results.py [results] [--recompute]

--recompute recalcula el F1 a partir de pred_entities y lo compara con el F1 de seqeval
guardado en la corrida (requiere los datos de CoNLL-2002).
Devuelve código de salida 1 si hay algún error."""
import json
import sys
from pathlib import Path

VERSIONES = {2, 3}
COMUNES = {"version": int, "sistema": str, "config": dict, "cost": dict, "eval_idx": list,
           "pred_entities": list}
COST_NUM = ["train_seconds", "infer_seconds_per_sentence", "infer_seconds_median"]
CONFIG_V3 = ["n_train", "n_solicitado", "seed", "metodo", "min_tokens_pool", "depende_pool"]
FAMILIAS = {"fine-tuning", "prompting", "baseline"}


def validar(r, n_test=1517):
    e = []
    for k, t in COMUNES.items():
        if k not in r:
            e.append(f"falta '{k}'")
        elif not isinstance(r[k], t):
            e.append(f"'{k}' debería ser {t.__name__}")
    if e:
        return e
    if r["version"] not in VERSIONES:
        e.append(f"versión {r['version']} no soportada")
    v3 = r["version"] == 3
    if v3:
        if r.get("familia") not in FAMILIAS:
            e.append(f"familia inválida: {r.get('familia')!r}")
        e += [f"config sin '{k}'" for k in CONFIG_V3 if k not in r["config"]]
        if "_tag" in r:
            e.append("campo interno '_tag' guardado")
    e += [f"cost sin '{k}'" for k in COST_NUM if not isinstance(r["cost"].get(k), (int, float))]
    if len(r["eval_idx"]) != len(r["pred_entities"]):
        e.append("eval_idx y pred_entities tienen distinta longitud")
    if len(set(r["eval_idx"])) != len(r["eval_idx"]):
        e.append("eval_idx con índices repetidos")
    if r["eval_idx"] and not (0 <= min(r["eval_idx"]) and max(r["eval_idx"]) < n_test):
        e.append(f"eval_idx fuera de [0, {n_test})")
    for ents in r["pred_entities"]:
        for x in ents:
            if not (isinstance(x, list) and len(x) == 3 and x[0] in {"PER", "LOC", "ORG", "MISC"} and 0 <= x[1] <= x[2]):
                e.append(f"entidad mal formada: {x}")
                break
        else:
            continue
        break
    if r.get("familia") == "prompting":
        if len(r.get("raw", [])) != len(r["eval_idx"]):
            e.append("raw no tiene una respuesta por oración evaluada")
        e += [f"calidad_salida sin '{k}'" for k in ("json_invalidos", "entidades_predichas", "entidades_no_alineadas", "errores_api")
              if k not in r.get("calidad_salida", {})]
        for k in ("llm", "condicion", "rag", "modelo"):
            if k not in r["config"]:
                e.append(f"config sin '{k}'")
    if r.get("familia") == "fine-tuning" and v3:
        for k in ("hf_model", "hf_revision"):
            if k not in r["config"]:
                e.append(f"config sin '{k}'")
        if r["eval_idx"] != list(range(n_test)):
            e.append("el fine-tuning debe predecir el test completo")
    return e


def main(argv):
    carpeta = Path(next((a for a in argv if not a.startswith("--")), "results"))
    recompute = "--recompute" in argv
    if recompute:
        from seqeval.metrics.sequence_labeling import get_entities
        from data_conll import LABELS, load_conll_es
        ds = load_conll_es()
        gold = [set(get_entities([LABELS[i] for i in t])) for t in ds["test"]["ner_tags"]]
    n_mal = n = 0
    for p in sorted(carpeta.glob("*.json")):
        if p.name.endswith(".partial.json") or p.stem in ("entorno", "revisiones_hf"):
            continue
        n += 1
        r = json.loads(p.read_text(encoding="utf-8"))
        errs = validar(r)
        if recompute and not errs and "full" in r:
            tp = pr = go = 0
            for i, ents in zip(r["eval_idx"], r["pred_entities"]):
                pset = {tuple(x) for x in ents}
                tp += len(pset & gold[i]); pr += len(pset); go += len(gold[i])
            f1 = 2 * tp / max(pr + go, 1)
            if abs(f1 - r["full"]["f1"]) > 1e-9:
                errs.append(f"F1 recalculado {f1:.6f} != guardado {r['full']['f1']:.6f}")
        if errs:
            n_mal += 1
            print(f"✗ {p.name}")
            for x in errs:
                print("    -", x)
    print(f"{n} archivos revisados, {n_mal} con errores")
    return 1 if n_mal else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
