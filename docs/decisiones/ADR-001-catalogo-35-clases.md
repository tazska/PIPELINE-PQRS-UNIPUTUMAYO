# ADR-001 · Catálogo de 35 clases

## Contexto
El backup real trae 29 oficinas con PQRS. El plan v6 fija 35 clases canónicas
(Anexo A), incluidas 6 sin datos reales.

## Decisión
Normalizar tildes, mayúsculas y alias (`logisticaeventos`,
`Vicerrectoria Administrativo`, etc.) al nombre canónico. Congelar el catálogo en
`data/catalogo_oficinas_v6.csv` con `hash_catalogo` y jerarquía.

## Consecuencias
- Se pueden generar y evaluar las 35 clases.
- Las 6 clases sin datos reales se marcan `no_validable_con_datos_reales=true`
  y no admiten F1 por clase en la prueba real.
- Cualquier cambio de nombre exige regenerar el corpus y el `label_map_v6.json`.
