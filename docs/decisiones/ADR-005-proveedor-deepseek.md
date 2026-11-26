# ADR-005 · Proveedor del modelo profesor para OpenSimula

## Estado
Aceptado (sustitución temporal del proveedor previsto en el plan).

## Contexto
El plan v6 fija **Gemini 2.5 Flash** como modelo profesor de OpenSimula
(`plan-reentrenamiento-pqrs-v6.pdf`, P3). La credencial de Gemini disponible es
de nivel gratuito: 5 solicitudes por minuto y cuota diaria acotada. Un smoke
test de 2 registros falló con `429 RESOURCE_EXHAUSTED`. Generar las 35 clases
del Anexo A con esa cuota tomaría semanas.

## Decisión
Usar **DeepSeek (`deepseek-chat`)** a través del mismo `LLMFactory` de
`afterimage` para la generación sintética, manteniendo intactos:

- los cuatro ejes de OpenSimula (taxonomía, meta-prompts, complejificación,
  doble crítico);
- el esquema de linaje por registro;
- las semillas y la partición;
- el corpus real como prueba externa.

La elección es configurable y reversible:

```bash
SIMULA_PROVIDER=deepseek SIMULA_MODEL=deepseek-chat ...
SIMULA_PROVIDER=gemini   SIMULA_MODEL=gemini-2.5-flash ...
```

`modelo_generador` en el corpus sintético registra proveedor y modelo, de modo
que la trazabilidad no se pierde.

## Consecuencias
- **Ventaja:** permite completar el corpus sin depender de una cuota gratuita.
- **Riesgo:** el profesor cambia; la calidad y el estilo del sintético pueden
  diferir de los del paper. Debe declararse en metodología y no presentarse como
  una réplica exacta del experimento de Davidson et al.
- **Mitigación:** el informe reporta el corpus como generado con OpenSimula +
  DeepSeek y conserva la comparación contra la prueba real, que es la que mide
  generalización.
- Si más adelante se dispone de Gemini con facturación, se puede regenerar con
  `SIMULA_PROVIDER=gemini` y volver a entrenar; el pipeline es idempotente y
  reanudable.
