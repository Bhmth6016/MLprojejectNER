import importlib

paquetes = ["numpy", "pandas", "sklearn", "transformers", "datasets",
            "accelerate", "seqeval", "ollama", "psutil", "pynvml"]
for p in paquetes:
    try:
        m = importlib.import_module(p)
        print(f"OK   {p} {getattr(m, '__version__', '')}")
    except Exception as e:
        print(f"FALLA {p}: {e}")

# Corpus
from data_conll import load_conll_es
ds = load_conll_es()
print(ds)
print(ds["train"][0])
print(ds["train"].features)

# LLM local
import ollama
r = ollama.chat(
    model="qwen2.5:7b-instruct-q4_K_M",
    messages=[{"role": "user", "content": "Responde solo: ok"}],
    options={"temperature": 0, "num_ctx": 4096},
)
print(r["message"]["content"])