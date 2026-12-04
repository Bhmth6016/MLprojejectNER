# NER en español: fine-tuning vs. prompting con pocos ejemplos anotados

Comparación, sobre **CoNLL-2002 (español)**, entre el ajuste fino de modelos Transformer y el *prompting* de modelos de lenguaje de código abierto, variando el número *N* de oraciones anotadas disponibles (de 5 a 8323, el corpus completo).

**Pregunta de investigación.** ¿Cómo cambia el desempeño del reconocimiento de entidades nombradas en español al variar la cantidad de datos anotados, y qué diferencias hay entre ajustar un modelo Transformer y usar un LLM mediante *prompting*?

## Qué se compara

| Familia | Sistemas | Detalle |
|---|---|---|
| Ajuste fino | BETO, RoBERTa-BNE | Ajuste completo (referencia) |
| Ajuste fino eficiente | BETO-LoRA, RoBERTa-BNE-LoRA | LoRA; QLoRA solo si hay GPU CUDA y `bitsandbytes` (ver [Notas](#notas-importantes)) |
| Control de información | BETO+pista, RoBERTa-BNE+pista | Ajuste completo con las definiciones de los tipos antepuestas a cada oración |
| Prompting | Qwen2.5-7B, Llama-3.1-8B, Mistral-7B | Vía Ollama (cuantizados a 4 bits, Q4_K_M); *k* demostraciones aleatorias o recuperadas con BM25 (RAG) |
| Líneas base | Todo `O`, token mayoritario, diccionario de entidades | Mismas muestras y semillas que el resto |

**Protocolo en resumen**

- *N* ∈ {5, 10, 20, 50, 100, 250, 500, 1000, 8323}; 3 semillas (1, 2, 3) salvo con el corpus completo y *k* = 0.
- El ajuste con *N* ejemplos y el *prompting* con *k* = *N* demostraciones usan **las mismas oraciones**.
- Se evalúa sobre el test **completo** (1517 oraciones) y sobre **`test_clean`** (1374 oraciones), que excluye las 143 oraciones de prueba que también están en entrenamiento.
- Métrica: micro-F1 a nivel de entidad (equivalente a `seqeval`), con intervalos de confianza por *bootstrap* (semillas y oraciones), diferencias pareadas con corrección de Holm, análisis de potencia, tipos de error, costo computacional y frontera de Pareto F1-costo.

## Estructura del repositorio

```text
.
├── data_conll.py                              # carga y verificación de CoNLL-2002
├── NER_espanol_finetuning_vs_prompting.ipynb  # experimento principal
├── Analisis_descriptivo_NER.ipynb             # análisis descriptivo del corpus
├── RESULTS_SCHEMA.md, validate_results.py     # esquema y validación de los JSON (si están en el repo)
│
├── data/conll2002/                            # (se genera) archivos esp.train, esp.testa, esp.testb
├── results/                                   # (se genera) una corrida = un JSON; revisiones_hf.json, entorno.json
├── figs/, tablas/                             # (se genera) figuras y tablas del experimento (PDF/PNG, CSV/LaTeX)
├── figs_descriptivo/, tablas_descriptivo/     # (se genera) figuras y tablas del análisis descriptivo
└── descriptive_results.json                   # (se genera) todos los números del análisis descriptivo
```

## Requisitos

**Software**

- Python 3.13 (versión de las corridas reportadas); versiones cercanas deberían funcionar, pero no se han probado.
- [Ollama](https://ollama.com) instalado y en ejecución (solo para el *prompting*).
- Conexión a Internet en la primera ejecución: descarga del corpus, de los modelos de Hugging Face y de los modelos de Ollama.

**Hardware**

- El *fine-tuning* funciona sin GPU, pero es lento: en nuestra ejecución en CPU, BETO con el corpus completo tardó ≈ 75 min y cada corrida de LoRA entre ≈ 14 y 46 min. Con GPU CUDA el entrenamiento usa `fp16` y es mucho más rápido.
- Los modelos de 7–8 B parámetros en Q4_K_M necesitan aproximadamente 5 GB de memoria (VRAM o RAM) cada uno en Ollama.
- Espacio en disco: varios GB (modelos de Hugging Face y de Ollama).

## Instalación

```bash
# 1. Crear y activar un entorno
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
# (o con conda: conda create -n ner python=3.12 && conda activate ner)

# 2. Instalar PyTorch según tu equipo (https://pytorch.org/get-started/locally/)
pip install torch

# 3. Instalar el resto de dependencias
pip install transformers datasets peft accelerate huggingface_hub seqeval \
            ollama pandas numpy scipy scikit-learn matplotlib tqdm jupyterlab
```

Versiones usadas en las corridas reportadas (registradas en `results/entorno.json`): `transformers 5.25.0`, `datasets 5.2.0`, `peft 0.22.0`, `accelerate 1.16.0`, `seqeval 1.2.2`, cliente `ollama 0.6.4`. Si instalas versiones distintas, los resultados pueden variar ligeramente.

Opcional: `pip install bitsandbytes`, solo con GPU CUDA, para ejecutar QLoRA (4 bits). Sin él, el cuaderno aplica LoRA sin cuantizar.

### Modelos de Ollama

Descarga los tres modelos (los que falten se omiten con un aviso al ejecutar el cuaderno):

```bash
ollama pull qwen2.5:7b-instruct-q4_K_M
ollama pull llama3.1:8b-instruct-q4_K_M
ollama pull mistral:7b-instruct-v0.3-q4_K_M
```

## Ejecución

Ejecuta los pasos en este orden:

**1. Descargar y verificar el corpus**

```bash
python data_conll.py
```

Descarga `esp.train`, `esp.testa` y `esp.testb` en `data/conll2002/` desde una copia fijada a un *commit*, verifica su SHA-256 y los conteos oficiales (8323 / 1915 / 1517 oraciones) y construye `test_clean`. Si ya tienes los archivos originales, indica su carpeta con la variable de entorno `CONLL_DIR` o con `load_conll_es(local_dir=...)`.

**2. Análisis descriptivo** — `Analisis_descriptivo_NER.ipynb`

Describe el **corpus** (no depende de los resultados del experimento): estructura, longitudes y *outliers*, balance de clases, fuga train/test, palabras fuera de vocabulario por tipo, truncamiento, correlaciones y proyecciones de *embeddings*. Sus conclusiones justifican decisiones del experimento (umbral de 4 tokens para el muestreo, `MAX_LEN` = 256 y `TEST_MAX_LEN` = 512, uso de `test_clean`). Puede ejecutarse antes o después del paso 3. Para omitir la sección de *embeddings* (PCA/t-SNE con BETO), pon `RUN_EMBEDDINGS = False`.

**3. Experimento principal** — `NER_espanol_finetuning_vs_prompting.ipynb`

Ejecuta las secciones en orden:

| Sección | Contenido |
|---|---|
| 0 | Configuración (todos los parámetros están en una sola celda), versiones y revisiones de los modelos |
| 1–2 | Corpus, `test_clean` y muestreo de *N* ejemplos |
| 3 | Fine-tuning: completo, LoRA/QLoRA y «pista»; líneas base |
| 4 | Prompting con los tres LLM: demostraciones aleatorias, RAG con BM25, ablación del prompt |
| 5 | Comparación: tablas, intervalos, diferencias pareadas, potencia, tipos de error, ablación del alineador, literatura |
| 6 | Conclusiones y limitaciones |

Antes de lanzar los barridos largos, usa las celdas de **prueba rápida** de las secciones 3.1 y 4.1 para comprobar que todo funciona.

**Tiempo.** El cuaderno estima unas 9 h solo para el barrido principal de *prompting* con los tres LLM (RAG y razonamiento son más lentos). Para una prueba reducida, pon `PERFIL = "reducido"` en la celda de configuración (menos valores de *N*, de *k* y de variantes).

**Interrupciones.** Cada corrida se guarda como JSON en `results/`; con `SKIP_IF_EXISTS = True`, al reiniciar el kernel se reutiliza lo ya calculado, y las corridas largas de los LLM retoman desde el último punto guardado (cada 100 oraciones).

## Resultados generados

| Carpeta / archivo | Contenido |
|---|---|
| `results/*.json` | Una corrida por archivo: configuración, semilla, versión de los modelos, tiempos, entidades predichas (y respuesta cruda en los LLM) |
| `results/revisiones_hf.json`, `results/entorno.json` | Revisiones (*commits*) de los modelos y versiones del entorno |
| `tablas/` | Tabla principal, intervalos *bootstrap*, diferencias pareadas, potencia, costo, F1 por tipo, tipos de error, calidad de la salida, ablaciones, frontera de Pareto (CSV y LaTeX) |
| `figs/` | Curvas F1 vs. *N*, variantes, F1 por tipo, costo (PDF y PNG) |
| `tablas_descriptivo/`, `figs_descriptivo/` | Tablas y figuras del análisis descriptivo |

Todas las métricas del cuaderno principal se calculan a partir de las **entidades predichas guardadas** en cada JSON (una sola fuente de verdad), sobre `completo` y `limpio`.

## Reproducibilidad

- Semillas fijas; las mismas muestras para el ajuste y el *prompting*.
- Corpus descargado de un *commit* fijado y verificado con SHA-256 (si el hash no coincide, la carga falla).
- Las revisiones de los modelos de Hugging Face se resuelven una vez y se guardan en `results/revisiones_hf.json`.
- `RESULTS_VERSION` identifica el protocolo: si lo cambias, las corridas guardadas con otra versión se ignoran y se recalculan.
- La caché de Hugging Face se fija antes de importar `transformers` (carpeta `hf_cache` en `%LOCALAPPDATA%` o en tu directorio de usuario); cámbiala con `HF_HOME` y `HF_HUB_CACHE` si lo necesitas.

## Notas importantes

- **QLoRA.** Requiere GPU CUDA y `bitsandbytes`. Sin ellos, el cuaderno aplica LoRA sin cuantizar y llama a los sistemas `…-LoRA`; en ese caso **no se reportan resultados de QLoRA**.
- **Tiempos.** Dependen del hardware: el ajuste puede ejecutarse en CPU o GPU, y Ollama puede usar una GPU distinta. Si comparas costos entre familias, mide todo en el mismo dispositivo. El costo no incluye el trabajo de anotar los *N* ejemplos.
- **Fuga train/test.** 143 oraciones de prueba (335 entidades) aparecen también en entrenamiento. Reporta siempre `test_clean` junto con el test completo.
- **Contaminación.** CoNLL-2002 es público y pudo estar en los datos de preentrenamiento de los LLM; no está cuantificada.
- **Cuantización.** Los LLM se evalúan en 4 bits; el control con Q8 está desactivado por defecto (`USAR_CONTROL_CUANT = False`).
- **RoBERTa-BNE.** Se carga desde `IsGarrido/roberta-base-bne`, una copia pública del modelo original.

## Solución de problemas

| Problema | Causa probable / solución |
|---|---|
| `ValueError: SHA-256 ... no coincide` | Los datos no son la copia esperada. Vuelve a descargar (borra `data/conll2002/`) o, si usas archivos propios, pasa `verify_sha=False` y revisa los conteos |
| `no instalado en Ollama` | Ejecuta el `ollama pull` indicado en el aviso; el LLM se omite hasta entonces |
| El LLM falla o responde muy lento | Comprueba que Ollama está en ejecución (`ollama list`) y que hay memoria libre; la celda de la sección 3.2 descarga los modelos de la VRAM antes del ajuste |
| Prompt cercano a `num_ctx` | Ollama trunca en silencio lo que no cabe; el cuaderno registra el máximo de tokens del prompt. Con RAG y *k* = 20 se usa `num_ctx = 8192` |
| Memoria insuficiente al entrenar | Reduce `BATCH` en la configuración o usa `PERFIL = "reducido"` |
| Rutas demasiado largas en Windows | Define `HF_HOME` en una carpeta corta antes de abrir el cuaderno |

## Datos, ética y licencia

CoNLL-2002 es un corpus público de investigación y **no se redistribuye** en este repositorio: se descarga al ejecutar `data_conll.py`. Si lo usas, cita a Tjong Kim Sang (2002), *Introduction to the CoNLL-2002 Shared Task: Language-Independent Named Entity Recognition* (CoNLL-2002), y respeta sus condiciones. El corpus contiene noticias publicadas; no se añaden datos personales. Los LLM pueden reproducir sesgos o información memorizada; no se realizó una auditoría de sesgos ni de memorización.

**Licencia:** _(por definir)_

## Autoría

_(nombres, institución y contacto)_
