# Experimento complementario: DistilBETO entrenado también con PQRS reales

> **Estado en este paquete:** ya implementado en `src/experimento_cv_real.py`
> y ejecutado (`resultados_v6_cv_real/`). Para repetirlo basta:
> `python src/experimento_cv_real.py`. Las instrucciones de abajo se conservan
> como registro del diseño original.

Plazo: el informe se entrega el 26 de noviembre. Hay que correrlo **hoy**.

## Qué hace
Responde a la pregunta: ¿cuánto mejora DistilBETO en las PQRS reales si en el entrenamiento ve, además del corpus sintético, una parte de las solicitudes reales?

- Validación cruzada de 5 partes sobre las 523 PQRS reales. Cada PQRS real se predice una sola vez, con un modelo que no la vio.
- Las PQRS duplicadas (mismo título y descripción) quedan siempre en la misma parte, para que no haya fuga.
- Al corpus sintético se le quita el título repetido al inicio de la descripción.
- La confianza se calibra con *temperature scaling* sobre un 15 % de las reales de entrenamiento.
- No toca nada existente. Escribe en `resultados_v6_cv_real/`.

## Cómo correrlo
1. Copiar `experimento_cv_real.py` en la carpeta `src/` del proyecto.
2. Desde la raíz del proyecto, con el mismo entorno y la GPU:
   ```bash
   .venv/bin/python src/experimento_cv_real.py
   ```
3. Tiempo estimado: 5 entrenamientos de DistilBETO de hasta 10 épocas cada uno. En la RTX 3050 deberían ser entre 2 y 4 horas. Cada parte imprime cuántos minutos tardó.
4. Al terminar imprime un RESUMEN. Mandarle a Kevin la carpeta `resultados_v6_cv_real/` comprimida (pesa poco: solo un JSON y un CSV, no guarda modelos).

## Opcional, solo si sobra tiempo (otras 2 a 4 horas)
```bash
.venv/bin/python src/experimento_cv_real.py --solo-limpieza
```
Entrena solo con el sintético limpio (sin reales). Sirve para separar cuánto de la mejora viene de la limpieza y cuánto de las PQRS reales.

## Si algo falla
- Falta de memoria en la GPU: bajar `batch_size` de 16 a 8 en `config.TRANSFORMER` **solo para esta corrida** y avisar.
- Error de `num_workers`: cambiar `num_workers=4` por `0` dentro del script.
- Cualquier otro error: mandarle a Kevin el mensaje completo.

El script ya se probó de punta a punta con un modelo pequeño de prueba.
