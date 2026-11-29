# Cambios respecto al informe de consultoría

## Estado de verificación (léelo primero)
- **Ejecutado de verdad:** `data_conll.py` (7 pruebas pasan, SHA-256 y conteos oficiales verificados) y `Analisis_descriptivo_NER.ipynb` completo sobre los datos reales.
- **Probado con simulación** (Ollama simulado + corridas de fine-tuning sintéticas con el mismo esquema JSON): todo el cuaderno de experimentos salvo el entrenamiento: baselines, alineador, BM25/RAG, `run_llm` (reintentos, umbral de errores, reanudación), compatibilidad v2/v3, tablas, bootstrap, Holm, potencia, errores, ablaciones y literatura. Las cifras de esa simulación **no son resultados**.
- **NO ejecutado (no hay GPU, torch ni Ollama en mi entorno):** `run_finetune` con modelos reales, la rama QLoRA/LoRA, `cargar_modelo`, `predecir` en GPU, las celdas de truncamiento y PCA/t-SNE con BETO real (probadas con sustitutos), y las llamadas reales a Ollama. Revisa la primera corrida de cada tipo.
- **No hay resultados nuevos.** Los barridos hay que ejecutarlos en tu máquina (estimación en la celda 4.1).

## Correcciones al informe
- Shapiro-Wilk, Box-Cox, VIF y χ²/V de Cramér **ya estaban ejecutados** en el cuaderno descriptivo (con n_tokens y rasgos de token). Lo que faltaba, y ahora está: Shapiro/Box-Cox en 3 variables, VIF iterativo, χ² tipo×OOV, OOV por tipo, PCA/t-SNE activado, líneas de truncamiento, detalle de la fuga.
- El cuaderno principal sí tenía resultados: el barrido completo de fine-tuning (BETO 0,874, RoBERTa-BNE 0,881 con train completo) y el LLM sobre 200 oraciones. Esos resultados se conservan cuando el protocolo coincide (ver abajo).
- El bug de `infer_seconds_median` es real (en fine-tuning era la media). Corregido; las corridas antiguas dejan esa columna vacía.

## Decisión que te cuesta cómputo
`MIN_TOKENS_POOL` pasa de 0 a 4 (lo justifica el descriptivo). Eso cambia qué oraciones se muestrean, así que **las corridas de fine-tuning con N < corpus completo se recalculan**. Se reutilizan las de corpus completo (≈1,9 h de cómputo ahorradas). Si prefieres reutilizarlo todo, pon `MIN_TOKENS_POOL = 0` (y declara la limitación). Todas las corridas del LLM v2 (200 oraciones, un modelo) se descartan por no ser comparables.

## Mapa informe → implementación
| Informe | Dónde |
|---|---|
| 1.1 Ejecutar barridos | Hecho solo el código; `PERFIL="reducido"` para recursos limitados |
| 1.2 ≥3 LLM, control Q8 | `LLM_MODELS`, `USAR_CONTROL_CUANT`. Sin modelos de pago (requieren clave) |
| 1.3 LLM en test completo, potencia | `N_EVAL=None`; 5.5 |
| 1.4 Fuga | `test_clean`; F1 con y sin fuga en todas las tablas (5.0, 5.4) |
| 1.5 Baselines | 3.4 (todo O, token mayoritario, gazetteer) |
| 1.6 Ablación del prompt, información igualada | 4.3 / 5.8; variante FT «pista» (3.3) |
| 1.7 RAG | 4.4 (BM25 sobre un pool de `RAG_POOL_N`) |
| 1.8 QLoRA | 3.3 (cae a LoRA 16 bits sin CUDA/bitsandbytes y lo registra) |
| 1.9 Literatura | 5.9 (rangos **orientativos**, verificar contra los artículos) y referencias |
| 1.10 Errores cualitativos | 5.6 (comentarios automáticos: revisarlos a mano) |
| 1.11 Alineador | pseudocódigo en 4; ablación en 5.7 |
| 1.12 Mismo conjunto de evaluación | todos los sistemas sobre `completo` y `limpio` |
| 2.1 Reproducibilidad | commit y SHA-256 en `data_conll.py`; revisiones HF; `entorno.json`; `requirements*.txt`; `RESULTS_SCHEMA.md`; `validate_results.py` |
| 2.2 Inconsistencias | mediana real; `eval_idx` documentado y encapsulado en `conteos_run`; coste de `snapshot_download` documentado |
| 2.3 Presentación | PDF vectorial + PNG; paleta Okabe-Ito y marcadores; tablas `.tex` |
| 2.4/2.5 Limitaciones, datos, ética, contaminación | sección «Limitaciones» y «Disponibilidad…» |

## No hecho
- No se separó en `analysis_exploratory` / `paper_figures` (pediste modificar los 2 cuadernos existentes).
- No se probó con modelos de pago ni se añadió Docker.
- La sección 6 (conclusiones) lleva estructura, no texto: depende de resultados que aún no existen.
- Fuente canónica: se fijó el espejo por commit + SHA-256 y se admite `CONLL_DIR`/`local_dir` con los archivos originales de Tjong Kim Sang (el hash se calcula sobre texto normalizado). No pude probar la descarga desde clips.uantwerpen.be desde mi entorno.
