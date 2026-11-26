# Análisis del dataset real y ajuste a v6

Fuente: `data/crudo/pqrs_anonimizado.csv`. Documento rector: `docs/plan-reentrenamiento-pqrs-v6.pdf`.

## 1. Qué trae el CSV original

| Elemento | Valor |
|---|---|
| Registros | 531 |
| Columnas | fecha, titulo, descripcion, tipo_pqrs, oficina_responsable, etiqueta |
| Oficinas distintas con dato | 29 |
| Registros sin oficina | 8 |
| Fechas | 2026-07-10T17:26:05.301000Z → 2026-11-09T19:34:13.124000Z |
| Duplicados exactos título+descripción | 37 |
| Descripción máxima (caracteres) | 5306 |
| Mediana de descripción (caracteres) | 530 |
| Tipos de PQRS | {'Petición': 516, 'Queja': 6, 'Reclamo': 6, 'Demanda': 2, 'Sugerencia': 1} |

## 2. Problemas detectados y su corrección

1. **Catálogo incompleto**: el CSV trae 29 oficinas; el plan exige 35 clases. Se
   normalizaron tildes, mayúsculas y alias (`logisticaeventos`, `Vicerrectoria
   Administrativo`, etc.) al nombre canónico del Anexo A. Las 6 clases sin datos
   reales quedan en el catálogo marcadas `no_validable_con_datos_reales=true`.
2. **8 registros sin oficina**: corresponden a pruebas de julio con texto muy
   corto. Se conservan en el corpus real con `split=unlabeled`, pero **no** entran
   a la prueba supervisada (523 registros).
3. **PII**: además de los marcadores tipados, se enmascararon correos,
   teléfonos, URLs y documentos que quedaban sin reemplazar. El detalle está en
   `data/reporte_pii.json`; la auditoría manual de 50 registros con doble
   anotación sigue pendiente (meta recall ≥ 98 %).
4. **Longitud**: la descripción real llega a 5306 caracteres,
   muy por encima del máximo sintético de v5. Por eso el pipeline v6 usa
   `MAX_LONGITUD_TRANSFORMER=256` y deja 128 solo para la ruta clásica.
5. **Ruido de etiqueta**: hay 37 grupos con
   título+descripción exactamente repetidos; el generador de particiones los
   agrupa para que no se repartan entre train/val/test.

## 3. Distribución por clase canónica

| ID | Clase | PQRS reales | N sintético objetivo |
|---|---|---:|---:|
| C01 | Rectoría | 77 | 450 |
| C02 | Talento Humano | 76 | 450 |
| C03 | Vicerrectoría Administrativa | 62 | 450 |
| C04 | Contratación | 46 | 400 |
| C05 | Vicerrectoría Académica | 40 | 373 |
| C06 | Logística de Eventos | 30 | 323 |
| C07 | Facultad de Ingeniería y Ciencias Básicas | 27 | 306 |
| C08 | Registro y Control Académico | 22 | 276 |
| C09 | Consejo Académico | 22 | 276 |
| C10 | Tesorería | 18 | 250 |
| C11 | Ventanilla Única | 15 | 228 |
| C12 | Centro de Investigación | 13 | 213 |
| C13 | Bienestar Universitario | 13 | 213 |
| C14 | Facultad de Administración, Ciencias Económicas y Contables | 12 | 204 |
| C15 | Consejo Directivo | 7 | 156 |
| C16 | Facultad TIC | 7 | 156 |
| C17 | Planeación | 5 | 150 |
| C18 | Jardín Botánico | 5 | 150 |
| C19 | Secretaría Ejecutiva | 4 | 150 |
| C20 | Internacionalización | 4 | 150 |
| C21 | Presupuesto | 3 | 150 |
| C22 | Control Interno | 3 | 150 |
| C23 | Administración de Empresas (Mocoa) | 2 | 150 |
| C24 | Admisiones | 4 | 150 |
| C25 | Atención al Usuario | 2 | 150 |
| C26 | Archivo Central | 1 | 150 |
| C27 | Biblioteca | 1 | 150 |
| C28 | Comunicaciones | 1 | 150 |
| C29 | Recursos Físicos y Mantenimiento | 1 | 150 |
| C30 | Apoyo Psicosocial | 0 | 150 |
| C31 | Articulación | 0 | 150 |
| C32 | Egresados | 0 | 150 |
| C33 | Moodle | 0 | 150 |
| C34 | Posgrados | 0 | 150 |
| C35 | Gratuidad | 0 | 150 |

Clases sin datos reales: Apoyo Psicosocial, Articulación, Egresados, Moodle, Posgrados, Gratuidad. No se reportará F1 por clase para ellas.

## 4. Particiones generadas

| Conjunto | Registros | Clases | Origen |
|---|---:|---:|---|
| train_v6 | 385 | 35 | bootstrap sintético |
| val_v6 | 70 | 35 | bootstrap sintético |
| test_v6 | 105 | 35 | bootstrap sintético |
| test_real_v6 | 523 | 29 | PQRS reales anonimizadas |

El corpus real **nunca** entra a entrenamiento. El bootstrap existe solo para
probar el pipeline; debe reemplazarse por la generación con afterimage/OpenSimula
(`make generar`).

## 5. Verificaciones

- Clases de val/test ausentes en train: []
- Textos exactos compartidos entre train/val/test: 0
- Grupos de casi-duplicados compartidos: no_calculado_en_bootstrap
- Registros reales usados en train: 0
