from datasets import load_dataset

ds = load_dataset("PlanTL-GOB-ES/CoNLL-NERC-es")
print(ds)                      # debe mostrar las particiones
print(ds["train"][0])          # primer ejemplo
print(ds["train"].features)    # cómo vienen codificadas las etiquetas