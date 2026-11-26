# Herramientas de extracción (MongoDB → CSV → anonimización)

Pipeline previo con el que se obtuvo el corpus real de Ventanilla Única. **No es
necesario para ejecutar el pipeline v6**: `data/crudo/pqrs_anonimizado.csv` ya
está incluido. Se conserva para trazabilidad y para regenerar el corpus si se
obtiene un backup nuevo.

## Flujo

```bash
# 1) Exportar desde una instancia MongoDB local restaurada con el backup
python export_pqrs_csv.py --help

# 2) Anonimizar (regex + marcadores tipados)
python anonymize_pqrs_csv.py pqrs_export.csv pqrs_anonimizado.csv

# 3) Reconstruir el dataset v6 desde la raíz del repositorio
make datos FUENTE=data/crudo/pqrs_anonimizado.csv
```

## Dependencias opcionales

```bash
pip install pymongo bson spacy
python -m spacy download es_core_news_sm   # si anonymize detecta spacy disponible
```

## Advertencia de privacidad

`pqrs_export.csv` (salida cruda del paso 1) contiene PII (correo del solicitante,
etc.) y **no debe publicarse**. Solo se versiona el archivo anonimizado y con
autorización institucional (Ley 1581 de 2012).
