# API de inferencia v6

Servicio FastAPI que enruta una PQRS a una de las 35 dependencias y marca si
requiere revisión humana (confianza < 0,6).

## Arranque

```bash
cd "PIPELINE PQRS UNIPUTUMAYO"
.venv/bin/python -m uvicorn api.app:app --host 0.0.0.0 --port 8000
```

Documentación interactiva: `http://localhost:8000/docs`.

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| GET | `/health` | Estado y versión del modelo cargado |
| GET | `/models` | Modelos y semillas disponibles en `modelos_v6/` |
| POST | `/predict` | Una PQRS → oficina, confianza, top-3, requiere_revision |
| POST | `/predict/batch` | Lote de hasta 100 PQRS |
| GET | `/metrics/{modelo}` | Métricas reales registradas por modelo |

Claves válidas de `{modelo}`: `rnn`, `lstm`, `gru`, `distilbert`, `distilbeto`,
`albeto`. Por defecto `/predict` usa `distilbeto` semilla 42.

## Ejemplo

```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"titulo":"Cancelación de matrícula","descripcion":"Solicito cancelar la matrícula del semestre 2026-2."}'
```

```json
{
  "oficina": "Registro y Control Académico",
  "confianza": 0.87,
  "top3": [
    {"oficina": "Registro y Control Académico", "probabilidad": 0.87},
    {"oficina": "Admisiones", "probabilidad": 0.06},
    {"oficina": "Ventanilla Única", "probabilidad": 0.03}
  ],
  "requiere_revision": false,
  "version_modelo": "v6-distilbeto-seed42"
}
```

## Privacidad

- No se registra el texto de entrada en logs.
- Límite de 20.000 caracteres por PQRS y 100 ítems por lote.
- El corpus anonimizado no se publica; solo métricas agregadas.

## Pruebas

```bash
make test
```
