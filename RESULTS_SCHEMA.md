# Esquema de los JSON de `results/` (RESULTS_VERSION = 3)

Una corrida = un archivo. Validación: `python validate_results.py results [--recompute]`.

## Protocolo y versionado
`RESULTS_VERSION` identifica el protocolo de evaluación. Cambia cuando cambia **cómo se evalúa o se muestrea** (no cuando se añaden campos opcionales).
- **v2**: fine-tuning completo, predicciones sobre el test completo, muestreo con pool sin filtrar (umbral 0). LLM sobre 200 oraciones y un solo modelo.
- **v3** (actual): todos los sistemas predicen el test completo (el LLM también); métricas por conjunto (`completo`/`limpio`) calculadas a partir de `pred_entities`; `min_tokens_pool` y `depende_pool` en `config`; tres familias.
- Una corrida guardada se reutiliza solo si `corrida_vigente()` la acepta: versión actual, o v2 de fine-tuning; y, si depende del muestreo (`depende_pool`), con el mismo `min_tokens_pool` que el actual (las v2 cuentan como 0). Las corridas con *N* = corpus completo no dependen del pool. Las v2 del LLM nunca se reutilizan.

## Campos comunes
| campo | tipo | descripción |
|---|---|---|
| `version` | int | 2 ó 3 |
| `sistema` | str | nombre del sistema en tablas y figuras (`BETO`, `BETO-QLoRA`, `BETO+pista`, `Qwen2.5-7B`, `Qwen2.5-7B [RAG k=5]`, `Base: gazetteer`…) |
| `familia` | str | `fine-tuning` \| `prompting` \| `baseline` (v3) |
| `config` | obj | ver abajo |
| `env` | obj | entorno (gpu, versiones) |
| `cost` | obj | `train_seconds`, `infer_seconds_per_sentence` (media), `infer_seconds_median`, `infer_seconds_p90`, `peak_gpu_gb` (null en CPU/LLM), y en LLM `prompt_tokens_evaluados_media`, `prompt_tokens_max`, `output_tokens_media`. En fine-tuning la inferencia es el paso hacia delante por lotes de 32; la mediana es la de los tiempos por lote divididos entre el tamaño de lote. **En las v2 `infer_seconds_median` era igual a la media (error); no se usa.** |
| `eval_idx` | list[int] | `eval_idx[j]` = índice de la oración del test (0–1516) a la que corresponde `pred_entities[j]` (y `raw[j]`) |
| `pred_entities` | list[list[[tipo, ini, fin]]] | entidades predichas por oración; `fin` inclusive; tipo ∈ PER/LOC/ORG/MISC |
| `calidad_salida` | obj | fine-tuning: `oraciones_prueba_truncadas`; LLM: `json_invalidos`, `entidades_predichas`, `entidades_no_alineadas`, `errores_api` |

## `config`
- Todos (v3): `n_train` (nº real de oraciones de entrenamiento / demostraciones / pool; 0 en «todo O»), `n_solicitado`, `seed`, `metodo`, `min_tokens_pool`, `depende_pool`.
- Fine-tuning: `metodo` ∈ `full`/`qlora`/`hint`; `epochs`, `warmup_steps`, `lr`, `batch`, `max_len`, `test_max_len`, `hf_model`, `hf_revision` (sha del commit), `cuantizacion_4bit`, `lora`, `params_entrenables`, `params_totales`.
- Prompting: `metodo` ∈ `aleatorio`/`rag`; `llm`, `condicion` (`def`/`sin_def`/`cot`), `rag`, `k_shots`, `modelo` (etiqueta de Ollama), `ollama_digest`, `num_ctx`, `num_predict`, `n_eval`, `demo_idx` (índices de train usados como demostraciones o pool).

## Campos específicos
- Fine-tuning: `full` y `limpio` (métricas de seqeval sobre el test completo y sobre `test_clean`: `precision`, `recall`, `f1`, `per_class`). Son una verificación cruzada: el cuaderno recalcula todo desde `pred_entities`.
- Baselines: `full`.
- Prompting: `metricas_eval` (seqeval sobre las `n_eval` oraciones evaluadas), `raw` (respuesta cruda por oración, alineada con `eval_idx`), `muestra` (3 ejemplos).

## Otros archivos
- `results/entorno.json`: versiones de paquetes, plataforma, GPU. `results/revisiones_hf.json`: sha de cada modelo del Hub.
- `*.partial.json`: punto de reanudación de una corrida de LLM en curso (se borra al terminar; no es una corrida).
