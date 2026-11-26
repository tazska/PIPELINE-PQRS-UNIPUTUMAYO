PY ?= .venv/bin/python
FUENTE ?= data/crudo/pqrs_anonimizado.csv
N ?= 0
CONCURRENCY ?= 2
SEMILLAS ?= 42 1337 2026

.PHONY: datos bootstrap taxonomias generar convertir train train-clasicos train-transformers \
        eval eval-real eval-corregido cv-real curva api test smoke verificar limpiar

datos:
	$(PY) src/preparar_dataset_v6.py --fuente $(FUENTE) --salida .

bootstrap: datos
	@echo "Bootstrap listo en data/sintetico/v1 (solo andamiaje, no es Simula)."

taxonomias: datos
	@echo "Taxonomías en data/taxonomias_v6.json"

generar:
	PYTHONPATH=vendor/afterimage $(PY) src/generar_sintetico_afterimage.py --n $(N) --concurrency $(CONCURRENCY)

smoke:
	PYTHONPATH=vendor/afterimage $(PY) src/generar_sintetico_afterimage.py --n 2 --smoke --clases C01,C05

convertir:
	$(PY) src/convertir_sintetico_v6.py

train: train-clasicos train-transformers

train-clasicos:
	@for semilla in $(SEMILLAS); do \
	  for celda in RNN LSTM GRU; do \
	    $(PY) pipeline/persona_A_clasicos/modelo_recurrente.py --celda $$celda --semilla $$semilla || exit 1; \
	  done; \
	done

train-transformers:
	@for semilla in $(SEMILLAS); do \
	  for modelo in distilbert distilbeto albeto; do \
	    $(PY) pipeline/persona_B_transformers/modelo_transformer.py --modelo $$modelo --semilla $$semilla || exit 1; \
	  done; \
	done

eval:
	$(PY) src/evaluar_v6_completo.py

eval-real:
	$(PY) src/evaluar_v6_completo.py

# Reevaluación corregida (misma evaluación, 29 clases reales, Holm, t de Student)
eval-corregido:
	$(PY) src/evaluar_v6_corregido.py

# Experimento complementario: DistilBETO con PQRS reales en validación cruzada
cv-real:
	$(PY) src/experimento_cv_real.py

curva:
	$(PY) src/curva_aprendizaje_v6.py

api:
	$(PY) -m uvicorn api.app:app --host 0.0.0.0 --port 8000

test:
	$(PY) tests/test_schema_v6.py
	$(PY) -m pytest -q tests/test_api.py

# Comprobación rápida de que los datos y resultados esperados están presentes
verificar:
	$(PY) scripts/verificar.py

limpiar:
	rm -rf outputs/simula/v1 modelos_v6 resultados_v6
