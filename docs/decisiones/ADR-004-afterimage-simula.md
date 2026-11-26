# ADR-004 · afterimage/OpenSimula como implementación de Simula

## Contexto
El plan cita Simula (Davidson et al., TMLR) y advierte que no es una librería
oficial de Google. El equipo dispone de `git@github.com:altaidevorg/afterimage.git`,
que incluye `afterimage.simula` con taxonomías, estrategias, meta-prompts,
complejidad, críticos y linaje.

## Decisión
Usar `OpenSimula` como implementación de referencia, declarándolo en el
documento y en el repositorio. Una corrida por clase canónica, con
`instruction_y` específico y contexto documental del catálogo y la taxonomía.

## Consecuencias
- Se cumplen los cuatro ejes del plan sin reimplementarlos.
- El linaje queda en cada registro (`taxonomia_id`, `hoja`, `escenario`,
  `complejidad`, `hash_registro`).
- No se usa texto real como semilla; solo documentos institucionales.
- La revisión humana de taxonomías y la validación intrínseca siguen siendo
  obligatorias antes de reportar resultados.
