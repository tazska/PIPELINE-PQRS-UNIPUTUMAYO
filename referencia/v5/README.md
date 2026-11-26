# Referencia — tesis v5 (predecesor)

Copia de trazabilidad del pipeline **v5** (26 clases, sin generación sintética).
**No se ejecuta** en este repositorio: el pipeline vigente es **v6** (35 clases,
corpus Simula + prueba real).

Sirve para comparar decisiones y justificar los cambios del v6:

- v5 usaba 26 dependencias; v6 usa las **35 reales**.
- v5 entrenaba/validaba con datos reales; v6 reserva lo real **solo para prueba**.
- v5 usaba 128 tokens; v6 usa **256** en transformers.
- v5 no tenía aumento de datos; v6 genera con **OpenSimula/afterimage**.

## Contenido

- `base_compartida/` — configuración, preprocesado, encoders, dataloaders y
  utilidades de evaluación del v5 (`config.py`, `construir_dataset_v5.py`,
  `split_dataset.py`, etc.).
- `docs/pipeline_pqrs.md` — descripción del pipeline v5.

Los modelos v5 (`modelos_v5/*.pt`) no se copiaron (peso) y no son necesarios.
