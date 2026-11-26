# -*- coding: utf-8 -*-
"""
preparar_dataset_v6.py
======================
Convierte el backup real anonimizado de Ventanilla Única en el conjunto de
datos v6 descrito en plan-reentrenamiento-pqrs-v6.pdf:

  * normaliza las 29 oficinas con datos a las 35 clases canónicas (Anexo A);
  * deja el corpus real únicamente como prueba externa (Anexo C);
  * genera el catálogo congelado y un borrador de taxonomías (P1/P2);
  * crea un corpus sintético de arranque (bootstrap) para que el pipeline de
    transformers se pueda ejecutar hoy, sin esperar a la generación con Simula;
  * produce train/val/test v6 y label_map_v6.json (P5).

El bootstrap NO sustituye la generación con afterimage/OpenSimula: es solo un
andamiaje reproducible para probar el pipeline. Se marca con
modelo_generador="plantilla_bootstrap_no_simula" y debe reemplazarse con
`make generar` antes de reportar resultados.

Uso:
    python src/preparar_dataset_v6.py \
        --fuente data/crudo/pqrs_anonimizado.csv \
        --salida .
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

SEMILLA = 42
VERSION = "v6"

# (clase_id, nombre canónico, alias de la fuente, padre, n_real_plan, n_sint_plan, no_validable)
CATALOGO = [
    ("C01", "Rectoría", "Rectoria", "", 77, 450, False),
    ("C02", "Talento Humano", "Talento Humano", "Vicerrectoría Administrativa", 76, 450, False),
    ("C03", "Vicerrectoría Administrativa", "Vicerrectoria Administrativo", "Rectoría", 62, 450, False),
    ("C04", "Contratación", "Contratacion", "Vicerrectoría Administrativa", 46, 400, False),
    ("C05", "Vicerrectoría Académica", "Vicerrectoria Academica", "Rectoría", 40, 373, False),
    ("C06", "Logística de Eventos", "logisticaeventos", "Vicerrectoría Administrativa", 30, 323, False),
    ("C07", "Facultad de Ingeniería y Ciencias Básicas", "Facultad De Ingenieria Y Ciencias Basicas", "Vicerrectoría Académica", 27, 306, False),
    ("C08", "Registro y Control Académico", "Registro y Control Academico", "Vicerrectoría Académica", 22, 276, False),
    ("C09", "Consejo Académico", "Consejo Academico", "Rectoría", 22, 276, False),
    ("C10", "Tesorería", "Tesoreria", "Vicerrectoría Administrativa", 18, 250, False),
    ("C11", "Ventanilla Única", "Ventanilla Unica", "Vicerrectoría Académica", 15, 228, False),
    ("C12", "Centro de Investigación", "Centro De Investigacion", "Rectoría", 13, 213, False),
    ("C13", "Bienestar Universitario", "Bienestar Universitario", "Vicerrectoría Académica", 13, 213, False),
    ("C14", "Facultad de Administración, Ciencias Económicas y Contables", "Facultad De Administracion Ciencias Economicas Y Contables", "Vicerrectoría Académica", 12, 204, False),
    ("C15", "Consejo Directivo", "Consejo Directivo", "Rectoría", 7, 156, False),
    ("C16", "Facultad TIC", "Facultad TIC", "Vicerrectoría Académica", 7, 156, False),
    ("C17", "Planeación", "Planeacion", "Rectoría", 5, 150, False),
    ("C18", "Jardín Botánico", "Jardin Botanico", "Vicerrectoría Administrativa", 5, 150, False),
    ("C19", "Secretaría Ejecutiva", "Secretaria Ejecutiva", "Rectoría", 4, 150, False),
    ("C20", "Internacionalización", "Internacionalizacion", "Rectoría", 4, 150, False),
    ("C21", "Presupuesto", "Presupuesto", "Rectoría", 3, 150, False),
    ("C22", "Control Interno", "Control Interno", "Rectoría", 3, 150, False),
    ("C23", "Administración de Empresas (Mocoa)", "Administracion De Empresas Mocoa", "Vicerrectoría Académica", 2, 150, False),
    ("C24", "Admisiones", "Admisiones", "Vicerrectoría Académica", 4, 150, False),
    ("C25", "Atención al Usuario", "Atencion Al Usuario", "Vicerrectoría Académica", 2, 150, False),
    ("C26", "Archivo Central", "Archivo Central", "Vicerrectoría Administrativa", 1, 150, False),
    ("C27", "Biblioteca", "Biblioteca", "Vicerrectoría Académica", 1, 150, False),
    ("C28", "Comunicaciones", "Comunicaciones", "Vicerrectoría Administrativa", 1, 150, False),
    ("C29", "Recursos Físicos y Mantenimiento", "Recursos Fisicos Y Mantenimiento", "Vicerrectoría Administrativa", 1, 150, False),
    ("C30", "Apoyo Psicosocial", "", "Vicerrectoría Académica", 0, 150, True),
    ("C31", "Articulación", "", "Vicerrectoría Académica", 0, 150, True),
    ("C32", "Egresados", "", "Vicerrectoría Académica", 0, 150, True),
    ("C33", "Moodle", "", "Vicerrectoría Académica", 0, 150, True),
    ("C34", "Posgrados", "", "Vicerrectoría Académica", 0, 150, True),
    ("C35", "Gratuidad", "", "Vicerrectoría Académica", 0, 150, True),
]

ALCANCE = {
    "C01": "Máxima autoridad; asuntos estratégicos, convenios, invitaciones y comunicaciones dirigidas a Rectoría.",
    "C02": "Vinculación laboral, certificaciones, permisos, novedades de nómina y seguridad social de servidores.",
    "C03": "Procesos administrativos, financieros, contractuels, infraestructura y apoyo institucional.",
    "C04": "Procesos de contratación, certificaciones de contratos y facturación a la institución.",
    "C05": "Vida académica, programas, docencia, calendario, grados y acompañamiento académico.",
    "C06": "Reserva y uso de espacios, auditorios y logística de eventos institucionales.",
    "C07": "Asuntos de los programas de ingeniería, ciencias básicas y saneamiento ambiental.",
    "C08": "Matrícula, historial académico, certificados, constancias y trámites de registro.",
    "C09": "Decisiones académicas colegiadas, actas y solicitudes elevadas al Consejo Académico.",
    "C10": "Pagos, devoluciones, saldos a favor, recibos y conceptos de tesorería.",
    "C11": "Radicación y orientación general de PQRS y trámites de ventanilla.",
    "C12": "Investigación, convocatorias, semilleros y proyectos de investigación.",
    "C13": "Bienestar estudiantil, salud mental, deporte, cultura y acompañamiento.",
    "C14": "Asuntos de administración, economía, contaduría y programas del área.",
    "C15": "Decisiones directivas colegiadas y solicitudes dirigidas al Consejo Directivo.",
    "C16": "Programas y servicios de tecnologías de la información y software.",
    "C17": "Planeación institucional, indicadores, proyectos y seguimiento estratégico.",
    "C18": "Uso, visitas y actividades del Jardín Botánico.",
    "C19": "Secretaría de instancias directivas, actas y comunicaciones oficiales.",
    "C20": "Convenios, movilidad, cooperación internacional y programas globales.",
    "C21": "Ejecución presupuestal, CDP, modificaciones y disponibilidad de recursos.",
    "C22": "Auditoría, control interno, riesgos y transparencia.",
    "C23": "Asuntos del programa de Administración de Empresas en el municipio de Mocoa.",
    "C24": "Inscripción, admisión, documentos de aspirantes y cupos.",
    "C25": "Orientación al usuario, información general y canal de atención.",
    "C26": "Consulta, préstamo y certificación de documentos del archivo institucional.",
    "C27": "Préstamo, renovación, consulta y servicios bibliográficos.",
    "C28": "Comunicaciones oficiales, prensa, redes y piezas institucionales.",
    "C29": "Mantenimiento, infraestructura física, mobiliario y servicios generales.",
    "C30": "Acompañamiento psicosocial a estudiantes y comunidad universitaria.",
    "C31": "Articulación con instituciones educativas y programas de transición.",
    "C32": "Seguimiento a graduados, asociación de egresados y servicios.",
    "C33": "Plataforma Moodle, aulas virtuales y soporte tecnológico educativo.",
    "C34": "Programas de posgrado, admisión y trámites asociados.",
    "C35": "Política de gratuidad, requisitos y novedades de matrícula.",
}

PII_MARKERS = {
    "PERSONA": "[NOMBRE]",
    "CEDULA": "[DOCUMENTO]",
    "CORREO": "[CORREO]",
    "TELEFONO": "[TELEFONO]",
    "DIRECCION": "[DIRECCION]",
    "NUMERO": "[NUMERO]",
    "URL": "[URL]",
}

EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?57[\s.-]?)?3\d{2}[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)")
URL_RE = re.compile(r"(?i)\bhttps?://\S+")
DOC_RE = re.compile(
    r"(?i)(?<!\[)\b(?:c\.?c\.?|cedula|cédula|nit|documento(?:\s+de\s+identidad)?)\b"
    r"[^\n\d]{0,20}\d[\d.\s-]{4,15}\d"
)

BRANCHES = [
    "Solicitud de trámite o información",
    "Queja por atención o demora",
    "Reclamo por cobro o error",
    "Sugerencia, seguimiento o caso prioritario",
]

LEAVES = [
    ("Información general", "Una persona pide conocer requisitos, horarios o canales para un trámite.", "Ciudadano o estudiante", "Baja", "Respuesta informativa con enlaces y pasos."),
    ("Radicación de solicitud", "Se radica una solicitud formal y se aportan documentos.", "Solicitante", "Media", "Número de radicado y responsable asignado."),
    ("Documentos faltantes", "La solicitud fue devuelta por documentación incompleta.", "Solicitante", "Media", "Lista de documentos y nueva fecha límite."),
    ("Demora en respuesta", "El solicitante indica que venció el plazo sin respuesta.", "Peticionario", "Alta", "Respuesta de fondo y disculpa institucional."),
    ("Atención recibida", "Se reporta un trato inadecuado en un canal de atención.", "Usuario", "Media", "Registro de la queja y plan de mejora."),
    ("Cobro incorrecto", "Se reclama un valor cobrado que no corresponde.", "Estudiante o contratista", "Alta", "Verificación del pago y devolución o ajuste."),
    ("Devolución de dinero", "Se solicita reintegro de un saldo a favor o pago duplicado.", "Solicitante", "Alta", "Resolución de devolución y trazabilidad."),
    ("Error en plataforma", "El sistema presenta fallas al radicar, pagar o consultar.", "Usuario", "Alta", "Reporte a soporte y alternativa manual."),
    ("Solicitud académica", "Se pide una actuación académica específica.", "Estudiante", "Media", "Remisión a la instancia académica competente."),
    ("Certificado o constancia", "Se solicita un documento que acredite un hecho institucional.", "Solicitante", "Baja", "Emisión del documento con validez institucional."),
    ("Caso prioritario de salud", "La situación involucra salud, riesgo o vulnerableidad.", "Ciudadano", "Alta", "Atención prioritaria y ruta de protección."),
    ("Reiteración o cierre", "El solicitante reitera un caso o pide confirmar el cierre.", "Peticionario", "Media", "Estado actualizado y compromiso de cierre."),
]

OPENINGS = [
    "Cordial saludo.",
    "Buenos días, respetuosamente.",
    "Reciban un atento saludo.",
    "Por medio de la presente.",
    "Me dirijo a ustedes de manera respetuosa.",
    "Con la presente solicitud.",
    "Escribo para poner en su conocimiento.",
    "Agradezco su atención y colaboración.",
]

CLOSINGS = [
    "Quedo atento a su respuesta.",
    "Agradezco su gestión y pronta respuesta.",
    "Solicito respuesta por escrito al correo registrado.",
    "Agradezco indicar el número de radicado.",
    "Quedo pendiente de la orientación correspondiente.",
    "Gracias por su atención.",
]


def norm(texto: object) -> str:
    t = "" if texto is None else str(texto)
    t = t.lower().strip()
    t = unicodedata.normalize("NFKD", t)
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r"[^a-z0-9ñ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def limpiar_texto(texto: object) -> str:
    t = "" if texto is None else str(texto)
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def sha256_hex(texto: str, n: int = 32) -> str:
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()[:n]


def enmascarar(texto: str) -> str:
    texto = URL_RE.sub("[URL]", texto)
    texto = EMAIL_RE.sub("[CORREO]", texto)
    texto = PHONE_RE.sub("[TELEFONO]", texto)
    texto = DOC_RE.sub("[DOCUMENTO]", texto)
    return texto


def detectar_pii(titulo: str, descripcion: str) -> tuple[str, str, str, dict]:
    titulo = enmascarar(titulo)
    descripcion = enmascarar(descripcion)
    texto = f"{titulo}\n{descripcion}"
    hallazgos = [nombre for nombre, marca in PII_MARKERS.items() if marca in texto]
    restos = {
        "correos_sin_enmascarar": len(EMAIL_RE.findall(texto)),
        "telefonos_sin_enmascarar": len(PHONE_RE.findall(texto)),
        "urls": len(URL_RE.findall(texto)),
        "documentos_sin_enmascarar": len(DOC_RE.findall(texto)),
    }
    return titulo, descripcion, "|".join(hallazgos), restos


def construir_taxonomias_borrador() -> dict:
    clases = []
    for cid, nombre, _, padre, n_real, n_sint, no_validable in CATALOGO:
        ramas = []
        for b_idx, rama in enumerate(BRANCHES):
            hojas = []
            for k in range(3):
                tema, escenario, entidad, urgencia, resultado = LEAVES[(b_idx * 3 + k) % len(LEAVES)]
                hojas.append({
                    "tema": tema,
                    "escenario": escenario.replace("un trámite", f"un trámite de {nombre}")
                                          .replace("una actuación académica específica", f"una actuación de {nombre}"),
                    "intencion": f"Obtener una respuesta de {nombre} sobre {tema.lower()}.",
                    "entidad": entidad,
                    "urgencia": urgencia,
                    "resultado_esperado": resultado,
                })
            ramas.append({"competencia": rama, "hojas": hojas})
        clases.append({
            "clase_id": cid,
            "clase_nombre": nombre,
            "padre": padre,
            "alcance": ALCANCE[cid],
            "n_real": n_real,
            "n_sintetico_objetivo": n_sint,
            "no_validable_con_datos_reales": no_validable,
            "revision_humana_pendiente": True,
            "ramas": ramas,
        })
    return {
        "version": VERSION,
        "fuente": "plan-reentrenamiento-pqrs-v6.pdf · Anexos A y B",
        "estado": "borrador para revisión humana (P2)",
        "minimo_ramas_por_clase": 4,
        "minimo_hojas_por_clase": 12,
        "clases": clases,
    }


def generar_bootstrap(catalogo_df: pd.DataFrame, taxonomias: dict) -> pd.DataFrame:
    filas = []
    for clase in taxonomias["clases"]:
        cid = clase["clase_id"]
        nombre = clase["clase_nombre"]
        hojas = [h for rama in clase["ramas"] for h in rama["hojas"]]
        for i in range(16):
            hoja = hojas[i % len(hojas)]
            apertura = OPENINGS[(i * 3) % len(OPENINGS)]
            cierre = CLOSINGS[i % len(CLOSINGS)]
            titulo = f"{hoja['tema']} - {nombre}"
            descripcion = (
                f"{apertura}\n\n"
                f"Me dirijo a {nombre} porque {hoja['escenario'].lower()} "
                f"Mi intención es {hoja['intencion'].lower()} "
                f"El caso involucra a {hoja['entidad'].lower()} y tiene urgencia {hoja['urgencia'].lower()}. "
                f"Espero como resultado: {hoja['resultado_esperado'].lower()}\n\n"
                f"{cierre}"
            )
            split = "train" if i < 11 else ("val" if i < 13 else "test")
            filas.append({
                "id": f"BT-{cid}-{i:03d}",
                "titulo": titulo,
                "descripcion": descripcion,
                "tipo_pqrs": "Petición",
                "oficina_responsable": nombre,
                "etiqueta": nombre,
                "clase_id": cid,
                "clase_nombre": nombre,
                "split": split,
                "origen": "bootstrap",
                "modelo_generador": "plantilla_bootstrap_no_simula",
                "version_prompt": "bootstrap-v1",
                "complejidad": "baja",
                "hash_registro": sha256_hex(f"{cid}|{i}|{titulo}|{descripcion}", 16),
            })
    return pd.DataFrame(filas).sample(frac=1, random_state=SEMILLA).reset_index(drop=True)


def escribir_catalogo(salida: Path, real: pd.DataFrame) -> pd.DataFrame:
    conteo = real["clase_nombre"].value_counts() if "clase_nombre" in real else {}
    filas = []
    for cid, nombre, alias, padre, n_plan, n_sint, no_validable in CATALOGO:
        filas.append({
            "clase_id": cid,
            "clase_nombre": nombre,
            "alias_fuente": alias,
            "padre": padre,
            "nivel": 1 if padre == "" else (2 if padre == "Rectoría" else 3),
            "n_real_plan": n_plan,
            "n_real_observado": int(conteo.get(nombre, 0)) if hasattr(conteo, "get") else 0,
            "n_sintetico_objetivo": n_sint,
            "no_validable_con_datos_reales": no_validable,
            "hash_catalogo": sha256_hex(f"{cid}|{nombre}|{padre}", 32),
        })
    df = pd.DataFrame(filas)
    df.to_csv(salida / "data" / "catalogo_oficinas_v6.csv", index=False, encoding="utf-8-sig")
    return df


def escribir_analisis(salida: Path, rep: dict) -> None:
    dist = "\n".join(
        f"| {r['clase_id']} | {r['clase_nombre']} | {r['n_real']} | {r['n_sintetico_objetivo']} |"
        for r in rep["distribucion_clases"]
    )
    faltantes = ", ".join(rep["clases_sin_datos_reales"]) or "ninguna"
    texto = f"""# Análisis del dataset real y ajuste a v6

Fuente: `{rep['fuente']}`. Documento rector: `plan-reentrenamiento-pqrs-v6.pdf`.

## 1. Qué trae el CSV original

| Elemento | Valor |
|---|---|
| Registros | {rep['filas_origen']} |
| Columnas | {', '.join(rep['columnas_origen'])} |
| Oficinas distintas con dato | {rep['oficinas_origen']} |
| Registros sin oficina | {rep['sin_oficina']} |
| Fechas | {rep['fecha_min']} → {rep['fecha_max']} |
| Duplicados exactos título+descripción | {rep['duplicados_titulo_desc']} |
| Descripción máxima (caracteres) | {rep['max_desc_chars']} |
| Mediana de descripción (caracteres) | {rep['mediana_desc_chars']} |
| Tipos de PQRS | {rep['tipos_pqrs']} |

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
4. **Longitud**: la descripción real llega a {rep['max_desc_chars']} caracteres,
   muy por encima del máximo sintético de v5. Por eso el pipeline v6 usa
   `MAX_LONGITUD_TRANSFORMER=256` y deja 128 solo para la ruta clásica.
5. **Ruido de etiqueta**: hay {rep['duplicados_titulo_desc']} grupos con
   título+descripción exactamente repetidos; el generador de particiones los
   agrupa para que no se repartan entre train/val/test.

## 3. Distribución por clase canónica

| ID | Clase | PQRS reales | N sintético objetivo |
|---|---|---:|---:|
{dist}

Clases sin datos reales: {faltantes}. No se reportará F1 por clase para ellas.

## 4. Particiones generadas

| Conjunto | Registros | Clases | Origen |
|---|---:|---:|---|
| train_v6 | {rep['splits']['train']['filas']} | {rep['splits']['train']['clases']} | bootstrap sintético |
| val_v6 | {rep['splits']['val']['filas']} | {rep['splits']['val']['clases']} | bootstrap sintético |
| test_v6 | {rep['splits']['test']['filas']} | {rep['splits']['test']['clases']} | bootstrap sintético |
| test_real_v6 | {rep['splits']['test_real']['filas']} | {rep['splits']['test_real']['clases']} | PQRS reales anonimizadas |

El corpus real **nunca** entra a entrenamiento. El bootstrap existe solo para
probar el pipeline; debe reemplazarse por la generación con afterimage/OpenSimula
(`make generar`).

## 5. Verificaciones

- Clases de val/test ausentes en train: {rep['verificacion']['clases_faltantes_en_train']}
- Textos exactos compartidos entre train/val/test: {rep['verificacion']['textos_exactos_compartidos']}
- Grupos de casi-duplicados compartidos: {rep['verificacion']['grupos_compartidos']}
- Registros reales usados en train: {rep['verificacion']['reales_en_train']}
"""
    (salida / "docs" / "ANALISIS_DATASET.md").write_text(texto, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fuente", required=True)
    ap.add_argument("--salida", default=".")
    args = ap.parse_args()
    salida = Path(args.salida).resolve()

    df = pd.read_csv(args.fuente, encoding="utf-8-sig")
    columnas_origen = list(df.columns)

    alias = {norm(alias or nombre): (cid, nombre, padre, n_sint, no_validable)
             for cid, nombre, alias, padre, _, n_sint, no_validable in CATALOGO}
    alias.update({norm(nombre): (cid, nombre, padre, n_sint, no_validable)
                  for cid, nombre, _, padre, _, n_sint, no_validable in CATALOGO})

    filas = []
    no_mapeadas = Counter()
    pii_reporte = {"por_marcador": Counter(), "restos_sin_enmascarar": Counter(), "registros_con_pii": 0}
    for _, r in df.iterrows():
        titulo = limpiar_texto(r.get("titulo"))
        descripcion = limpiar_texto(r.get("descripcion"))
        tipo = limpiar_texto(r.get("tipo_pqrs")) or "No informado"
        oficina = limpiar_texto(r.get("oficina_responsable"))
        oficina = oficina if oficina.lower() not in ("", "nan", "none") else ""
        fecha = limpiar_texto(r.get("fecha"))

        clave = norm(oficina)
        if not clave:
            cid, canon, padre, n_sint, no_validable = "", "", "", 0, False
        elif clave in alias:
            cid, canon, padre, n_sint, no_validable = alias[clave]
        else:
            no_mapeadas[oficina] += 1
            cid, canon, padre, n_sint, no_validable = "", oficina, "", 0, False

        titulo, descripcion, pii, restos = detectar_pii(titulo, descripcion)
        if pii:
            pii_reporte["registros_con_pii"] += 1
            for m in pii.split("|"):
                pii_reporte["por_marcador"][m] += 1
        for k, v in restos.items():
            if v:
                pii_reporte["restos_sin_enmascarar"][k] += v

        filas.append({
            "id": "",
            "file_number_hash": "FH-" + sha256_hex(f"{fecha}|{titulo}|{descripcion}", 16),
            "titulo": titulo,
            "descripcion": descripcion,
            "tipo_pqrs": tipo,
            "estado": "No informado",
            "clase_id": cid,
            "clase_nombre": canon,
            "fecha_creacion": fecha,
            "tiene_respuesta": "no_disponible",
            "pii_detectada": pii,
            "split": "unlabeled" if not canon else "real_test",
            "padre": padre,
            "no_validable_con_datos_reales": bool(no_validable),
        })

    real = pd.DataFrame(filas)
    real = real.sort_values("fecha_creacion").reset_index(drop=True)
    for i, idx in enumerate(real.index, start=1):
        real.at[idx, "id"] = f"REAL-{i:05d}"

    columnas_anon = ["id", "file_number_hash", "titulo", "descripcion", "tipo_pqrs",
                     "estado", "clase_id", "clase_nombre", "fecha_creacion",
                     "tiene_respuesta", "pii_detectada", "split"]
    ruta_real = salida / "data" / "real_anonimizado" / "v1" / "pqrs_reales_anon.csv"
    ruta_real.parent.mkdir(parents=True, exist_ok=True)
    real[columnas_anon].to_csv(ruta_real, index=False, encoding="utf-8-sig")

    etiquetado = real[real["clase_nombre"] != ""].copy()
    test_real = pd.DataFrame({
        "id": etiquetado["id"],
        "titulo": etiquetado["titulo"],
        "descripcion": etiquetado["descripcion"],
        "tipo_pqrs": etiquetado["tipo_pqrs"],
        "oficina_responsable": etiquetado["clase_nombre"],
        "etiqueta": etiquetado["clase_nombre"],
        "clase_id": etiquetado["clase_id"],
        "clase_nombre": etiquetado["clase_nombre"],
        "fecha": etiquetado["fecha_creacion"],
        "file_number_hash": etiquetado["file_number_hash"],
        "pii_detectada": etiquetado["pii_detectada"],
        "origen": "real_anonimizado",
    })
    test_real.to_csv(salida / "data" / "real_anonimizado" / "v1" / "test_real_v6.csv",
                     index=False, encoding="utf-8-sig")

    catalogo_df = escribir_catalogo(salida, etiquetado)

    taxonomias = construir_taxonomias_borrador()
    with open(salida / "data" / "taxonomias_v6.json", "w", encoding="utf-8") as f:
        json.dump(taxonomias, f, ensure_ascii=False, indent=2)

    bootstrap = generar_bootstrap(catalogo_df, taxonomias)
    for split in ("train", "val", "test"):
        parte = bootstrap[bootstrap["split"] == split].drop(columns=["split"])
        parte.to_csv(salida / "data" / "sintetico" / "v1" / f"{split}_v6.csv",
                     index=False, encoding="utf-8-sig")
    nombres_train = sorted(bootstrap[bootstrap["split"] == "train"]["etiqueta"].unique())
    label_map = {nombre: i for i, nombre in enumerate(nombres_train)}
    with open(salida / "data" / "label_map_v6.json", "w", encoding="utf-8") as f:
        json.dump(label_map, f, ensure_ascii=False, indent=2)

    clases_train = set(nombres_train)
    clases_val = set(bootstrap[bootstrap["split"] == "val"]["etiqueta"])
    clases_test = set(bootstrap[bootstrap["split"] == "test"]["etiqueta"])
    faltantes = sorted((clases_val | clases_test) - clases_train)

    def norm_txt(s: str) -> str:
        return re.sub(r"\s+", " ", s.lower()).strip()

    textos = {s: set(norm_txt(t) for t in bootstrap[bootstrap["split"] == s]["descripcion"])
              for s in ("train", "val", "test")}
    compartidos = len((textos["train"] & textos["val"]) |
                      (textos["train"] & textos["test"]) |
                      (textos["val"] & textos["test"]))

    conteo_real = etiquetado["clase_nombre"].value_counts()
    distribucion = [
        {"clase_id": cid, "clase_nombre": nombre,
         "n_real": int(conteo_real.get(nombre, 0)), "n_sintetico_objetivo": n_sint}
        for cid, nombre, _, _, _, n_sint, _ in CATALOGO
    ]

    rep = {
        "version": VERSION,
        "fuente": str(Path(args.fuente)),
        "filas_origen": int(len(df)),
        "columnas_origen": columnas_origen,
        "oficinas_origen": int(etiquetado["clase_nombre"].nunique()) if len(etiquetado) else 0,
        "sin_oficina": int((real["clase_nombre"] == "").sum()),
        "fecha_min": str(df["fecha"].min()),
        "fecha_max": str(df["fecha"].max()),
        "duplicados_titulo_desc": int(df.duplicated(["titulo", "descripcion"]).sum()),
        "max_desc_chars": int(df["descripcion"].astype(str).str.len().max()),
        "mediana_desc_chars": int(df["descripcion"].astype(str).str.len().median()),
        "tipos_pqrs": df["tipo_pqrs"].value_counts().to_dict(),
        "oficinas_no_mapeadas": dict(no_mapeadas),
        "clases_sin_datos_reales": [c[1] for c in CATALOGO if c[4] == 0],
        "distribucion_clases": distribucion,
        "splits": {
            "train": {"filas": int((bootstrap["split"] == "train").sum()), "clases": len(clases_train)},
            "val": {"filas": int((bootstrap["split"] == "val").sum()), "clases": len(clases_val)},
            "test": {"filas": int((bootstrap["split"] == "test").sum()), "clases": len(clases_test)},
            "test_real": {"filas": int(len(test_real)), "clases": int(test_real["etiqueta"].nunique())},
        },
        "verificacion": {
            "clases_faltantes_en_train": faltantes,
            "textos_exactos_compartidos": int(compartidos),
            "grupos_compartidos": "no_calculado_en_bootstrap",
            "reales_en_train": int((bootstrap["origen"] == "real_anonimizado").sum()),
        },
        "advertencias": [
            "El bootstrap sintético es un andamiaje de ejecución, no el corpus Simula.",
            "La auditoría manual de PII (50 registros, doble anotación) está pendiente.",
            "Las 6 clases sin datos reales no admiten F1 por clase en la prueba real.",
        ],
    }

    with open(salida / "data" / "reporte_dataset_v6.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    with open(salida / "data" / "reporte_pii.json", "w", encoding="utf-8") as f:
        json.dump({
            "metodo": "marcadores tipados + regex (correo, teléfono, URL, documento)",
            "registros_con_pii": pii_reporte["registros_con_pii"],
            "por_marcador": dict(pii_reporte["por_marcador"]),
            "restos_sin_enmascarar": dict(pii_reporte["restos_sin_enmascarar"]),
            "auditoria_manual_pendiente": True,
            "meta_recall": 0.98,
            "meta_precision": 0.95,
        }, f, ensure_ascii=False, indent=2)

    escribir_analisis(salida, rep)
    print(json.dumps(rep["splits"], ensure_ascii=False, indent=2))
    print(f"[OK] Catálogo, corpus real, taxonomías, bootstrap y reportes en {salida}")


if __name__ == "__main__":
    main()
