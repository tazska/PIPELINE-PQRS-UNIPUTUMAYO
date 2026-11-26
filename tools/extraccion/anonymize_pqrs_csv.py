#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Anonymize the PQRS CSV export by removing PII from free text and columns."""

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

try:
    import spacy
except ImportError:
    spacy = None

DROP_COLUMNS = {"requester_email", "correo_oficina"}
TEXT_COLUMNS = ("titulo", "descripcion")

EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
HANDLE_RE = re.compile(r"(?<![\w@])@[A-Za-z0-9_]{3,30}\b")
LABELED_PHONE_RE = re.compile(
    r"(?i)\b(tel[eé]fono|tel|celular|cel|whatsapp|contacto)\b"
    r"([^\d\n]{0,15})(\+?\d[\d\s().-]{5,15}\d)"
)
PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?57[\s.-]?)?"
    r"(?:3\d{2}[\s.-]?\d{3}[\s.-]?\d{4}|60[1-8][\s.-]?\d{3}[\s.-]?\d{4})"
    r"(?!\d)"
)
DOC_RE = re.compile(
    r"(?i)\b(c[eé]dula(?:\s+de\s+ciudadan[ií]a)?|cc|"
    r"documento(?:\s+de\s+identidad)?|identificaci[oó]n|"
    r"identificado(?:\s+con)?|pasaporte|nit)\b"
    r"([^\d\n]{0,35})(\d[\d.\s-]{4,15}\d)"
)
BANK_RE = re.compile(
    r"(?i)\b(cuenta(?:\s+de\s+ahorros|\s+corriente)?|tarjeta|iban|swift)\b"
    r"([^\d\n]{0,20})(\d[\d\s-]{6,20}\d)"
)
LONG_NUM_RE = re.compile(r"(?<!\d)\d{6,12}(?!\d)")
ADDRESS_RE = re.compile(
    r"(?i)\b(direcci[oó]n|domicilio|resido|residencia|vivo en|vive en|"
    r"ubicad[oa] en|barrio|vereda|corregimiento)\b([^\n.;]{0,80})"
)
DOB_RE = re.compile(
    r"(?i)\b(fecha de nacimiento|nacido el|nacida el)\b"
    r"([^\n]{0,20}?)(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2})"
)

NAME_TOKEN = r"[A-ZÁÉÍÓÚÜÑ][A-ZÁÉÍÓÚÜÑa-záéíóúüñ]+"
CONNECTOR = r"(?:de|del|la|las|los|y|DE|DEL|LA|LAS|LOS|Y)"
NAME_SEQUENCE = rf"{NAME_TOKEN}(?:\s+(?:{NAME_TOKEN}|{CONNECTOR})){{1,4}}"
NAME_SEQUENCE_RE = re.compile(rf"\b{NAME_SEQUENCE}\b")
NAME_WORD_RE = re.compile(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+")
YO_RE = re.compile(r"(?i)\b(yo|soy)\b[,:\s]+([^\n]{2,120})")
NAME_LABEL_RE = re.compile(
    r"(?i)\b(nombre(?:\s+completo)?|peticionario|peticionaria|solicitante|"
    r"ciudadano|ciudadana|graduado|graduada|firmante)\b[^\n:]{0,25}:\s*"
    r"([^\n]{2,120})"
)
TITLE = (
    r"(?:señor|señora|sr\.?|sra\.?|dr\.?|dra\.?|"
    r"doctor(?:a)?|magister|magíster|licenciad[oa]|ingenier[oa]|"
    r"abogad[oa]|profesor(?:a)?|profe|rector(?:a)?|vicerrector(?:a)?)"
)
TITLE_ALL = rf"(?:{TITLE}|señores|señoras)"
TITLE_NAME_RE = re.compile(
    rf"(?i)\b({TITLE_ALL})\b[ \t]{{0,10}}?[:,\n]\s*([^\n]{{2,120}})"
)
ROLE_NAME_RE = re.compile(
    rf"(?i)\b({TITLE})\b[ \t]+([^\n]{{2,120}})"
)
NAME_BEFORE_DOC_RE = re.compile(
    rf"(?i)\b({NAME_TOKEN}(?:[ \t]+[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+){{1,3}})"
    r"[ \t]+(?:con[ \t]+)?"
    r"(?:c\.?c\.?|c[eé]dula(?:\s+de\s+ciudadan[ií]a)?|"
    r"documento(?:\s+de\s+identidad)?|identificaci[oó]n|pasaporte)\b"
)
SIGNATURE_SAME_LINE_RE = re.compile(
    r"(?i)\b(atentamente|cordialmente|respetuosamente|fraternalmente|"
    r"me suscribo de usted|firma)\b[ \t]*,?[ \t]*([^\n]{2,120})"
)
SIGNATURE_NEXT_LINE_RE = re.compile(
    r"(?i)\b(atentamente|cordialmente|respetuosamente|fraternalmente|"
    r"me suscribo de usted|firma)\b[^\n]{0,40}(?:\n[ \t]*){1,4}([^\n]{2,120})"
)

SPANISH_STOPWORDS = set(
    "a al algo algunas algunos ante antes como con contra cual cuando de del "
    "desde donde durante e el ella ellas ellos en entre era erais eran eras "
    "eres es esa esas ese eso esos esta estaba estado estamos estan están "
    "estar estas este esto estos estoy fue fueron fui ha habia había han has "
    "hasta hay la las le les lo los me mi mis mucho muchos muy mas más nada "
    "ni no nos nosotros o os otra otras otro otros para pero poco por porque "
    "que quien quienes se sea ser si sí sin sobre sois somos son soy su sus "
    "también tambien te teneis tenéis tenemos tener tengo ti tiene tienen todo "
    "todos tu tus un una uno unos vosotros y ya yo".split()
)
CONNECTORS = {"de", "del", "la", "las", "los", "y"}

NON_NAME_WORDS = set(
    "solicitud solicitudes respuesta respuestas derecho peticion petición "
    "reclamacion reclamación queja reclamo demanda sugerencia accion acción "
    "tutela cumplimiento administrativa administrativo constitucional ley "
    "decreto resolucion resolución acuerdo sentencia unificacion unificación "
    "convencion convención convenio reglamento estatuto manual protocolo "
    "procedimiento formato anexo documento documentos oficio radicado "
    "referencia asunto ref fecha hora lugar correo electronico electrónico "
    "email telefono teléfono celular whatsapp direccion dirección domicilio "
    "barrio vereda corregimiento municipio departamento ciudad pais país "
    "colombia putumayo mocoa orito puerto asis asís leguizamo leguízamo valle "
    "sibundoy bogota bogotá nacion nación universidad institucion institución "
    "instituto facultad programa oficina dependencia secretaria secretaría "
    "departamento centro consejo comite comité vicerrectoria vicerrectoría "
    "rectoria rectoría decanatura coordinacion coordinación juzgado tribunal "
    "fiscalia fiscalía procuraduria procuraduría contraloria contraloría "
    "personeria personería gobernacion gobernación alcaldia alcaldía asamblea "
    "camara cámara corte sala despacho unidad area área grupo equipo "
    "laboratorio biblioteca hospital clinica clínica señor señora señores "
    "señoras cordial cordialmente atentamente respetuosamente respetados "
    "agradezco agradecemos adjunto adjuntamos envio envío recibo recibimos "
    "quedo quedamos solicito solicitamos necesito necesitamos espero esperamos "
    "reitero reiteramos gracias buenos buenas dias días tardes noches "
    "miercoles miércoles ensayo pqrs aviso incumplimiento aportes seguridad "
    "social salud mental facturacion facturación electronica electrónica "
    "modalidades grado aprobacion aprobación novedad horario contables "
    "deadline constancia indicios continuacion continuación fraternal paz "
    "rector microfono micrófono carrera aplica atento atenta saludo "
    "participacion participación emergencias planeacion planeación "
    "educacion educación continua tecnico técnico profesionales financiero "
    "marco fiscal competencias admision admisión titulo título nuestra "
    "detalles revision revisión razon razón ingenieria ingeniería forestal "
    "proyeccion proyección analisis análisis apoyos patrimonio independiente "
    "idiomas especialista tecnicas técnicas investigacion investigación "
    "peticionaria proteccion protección escribiente responsable sede "
    "principal lab explora uniputumayo catedra cátedra".split()
)

NON_NAME_WORDS |= set(
    "rectora vicerrector vicerrectora coordinador coordinadora director directora "
    "decano decana jefe jefa secretario secretaria empleado empleada funcionario "
    "funcionaria contratista aprendiz pasante monitor monitora asesor asesora gestor "
    "gestora analista auxiliar ingeniero ingeniera abogado abogada contador contadora "
    "candidato candidata doctor doctora magister magíster licenciado licenciada "
    "estudiante ciudadano ciudadana graduado graduada firmante consejero consejera "
    "estimado estimada empleador empleadora usuario usuarios "
    "constitucion constitución politica política politico político articulo artículo "
    "articulos artículos codigo código norma normas juridica jurídica juridico jurídico "
    "republica república estado gobierno ministerio superintendencia contaduria contaduría "
    "constancia estudio estudios copia copias anexo anexos anexamos anexaremos "
    "video beam pantalla pantallas mesa mesas silla sillas microfono micrófono "
    "auditorio computador computadores proyector sonido internet wifi aire acondicionado "
    "curso aula emprende colectivo juvenil presencial regional geotecnia procesal "
    "asignatura asignaturas lugar hora nro num ili aseo diario extension extensión "
    "gestion gestión academica académica agricola agrícola colegiada escrito "
    "universitaria nombre nombres apellido apellidos civil ambiental gobernador "
    "gobernadora alcalde alcaldesa juez jueza ministro ministra presidente "
    "presidenta dia día talento humano atencion atención ejecutiva ejecutivo control "
    "interno interna administracion administración publica pública politicas "
    "políticas".split()
)

COMMON_FIRST_NAMES = set(
    "ana andres andrés angel ángel angie antonio breyder brayan brian camilo "
    "carlos carolina christian cristian daniel david diana diego edison "
    "esteban felipe fernando guisell isaac jefferson jhan jimena jorge jose "
    "josé juan karen kevin laura luis mabel manuel maria maría mario miguel "
    "monica mónica natalia nicolas nicolás oscar óscar paula rene rené "
    "santiago sebastian sebastián sofia sofía valentina wilson yeison yenifer "
    "yerson nilsa".split()
)

COMMON_LAST_NAMES = set(
    "diaz castillo silva herrera guzman guzmán jimenez jiménez angelines "
    "hernandez hernández".split()
)


def load_nlp():
    if spacy is None:
        print(
            "Advertencia: spaCy no está instalado; se usarán solo reglas.",
            file=sys.stderr,
        )
        return None
    try:
        return spacy.load("es_core_news_sm")
    except OSError:
        print(
            "Advertencia: falta el modelo es_core_news_sm; se usarán solo reglas.",
            file=sys.stderr,
        )
        return None


class Redactor:
    def __init__(self, nlp=None, office_names=None):
        self.nlp = nlp
        self.office_names = {
            name.strip().lower() for name in (office_names or set()) if name.strip()
        }
        self.counts = Counter()

    def _sub(self, pattern, replacement, text, label):
        def wrapped(match):
            result = replacement(match) if callable(replacement) else replacement
            if result != match.group(0):
                self.counts[label] += 1
            return result

        return pattern.sub(wrapped, text)

    def _is_name(self, text):
        text = " ".join(text.split())
        if not text or len(text) > 80:
            return False
        if text.lower() in self.office_names:
            return False

        tokens = NAME_WORD_RE.findall(text)
        if not tokens:
            return False

        lowered = [token.lower() for token in tokens]
        if any(token in NON_NAME_WORDS for token in lowered):
            return False
        if any(
            token in SPANISH_STOPWORDS and token not in CONNECTORS
            for token in lowered
        ):
            return False
        if any(len(token) < 2 for token in tokens):
            return False
        if len(tokens) == 1:
            token = tokens[0]
            if token.lower() in CONNECTORS:
                return False
            if len(token) < 3:
                return False
        return True

    def _name_run(self, fragment, allow_single=True):
        tokens = list(NAME_WORD_RE.finditer(fragment))
        if not tokens:
            return None

        def is_blocked(value):
            lowered = value.lower()
            return (
                lowered in NON_NAME_WORDS
                or lowered in self.office_names
                or (lowered in SPANISH_STOPWORDS and lowered not in CONNECTORS)
            )

        runs = []
        current = []
        for token in tokens:
            if is_blocked(token.group(0)):
                if current:
                    runs.append(current)
                    current = []
            else:
                current.append(token)
        if current:
            runs.append(current)

        for run in runs:
            while run and run[0].group(0).lower() in CONNECTORS:
                run = run[1:]
            while run and run[-1].group(0).lower() in CONNECTORS:
                run = run[:-1]
            if not run:
                continue
            if len(run) < 2 and not allow_single:
                continue
            candidate = fragment[run[0].start() : run[-1].end()]
            if not self._is_name(candidate):
                continue
            lowered = candidate.lower()
            if (
                len(run) >= 2
                or lowered in COMMON_FIRST_NAMES
                or lowered in COMMON_LAST_NAMES
            ):
                return run[0].start(), run[-1].end(), candidate
        return None

    def _redact_fragment(self, fragment, allow_single=True):
        run = self._name_run(fragment, allow_single=allow_single)
        if not run:
            return fragment, False
        start, end, _ = run
        return fragment[:start] + "[NOMBRE]" + fragment[end:], True

    def _address_repl(self, match):
        tail = match.group(2)
        if re.search(r"(?i)correo|electr[oó]nic", tail[:40]):
            return match.group(0)
        if len(tail.strip()) < 4:
            return match.group(0)
        return f"{match.group(1)} [DIRECCION]"

    def _context_name_repl(self, match):
        start = match.start(2) - match.start(0)
        redacted, changed = self._redact_fragment(match.group(2))
        if not changed:
            return match.group(0)
        return match.group(0)[:start] + redacted

    def _group1_name_repl(self, match):
        start = match.start(1) - match.start(0)
        end = match.end(1) - match.start(0)
        redacted, changed = self._redact_fragment(match.group(1))
        if not changed:
            return match.group(0)
        return match.group(0)[:start] + redacted + match.group(0)[end:]

    def _sequence_name_repl(self, match):
        redacted, changed = self._redact_fragment(
            match.group(0), allow_single=False
        )
        return redacted if changed else match.group(0)

    def _redact_ner(self, text):
        doc = self.nlp(text)
        spans = [
            (entity.start_char, entity.end_char)
            for entity in doc.ents
            if entity.label_ == "PER"
        ]
        for start, end in reversed(spans):
            fragment = text[start:end]
            redacted, changed = self._redact_fragment(fragment)
            if changed:
                text = text[:start] + redacted + text[end:]
                self.counts["names"] += 1
        return text

    def redact(self, text):
        if not isinstance(text, str):
            return ""

        text = self._sub(EMAIL_RE, "[CORREO]", text, "emails")
        text = self._sub(HANDLE_RE, "[USUARIO]", text, "handles")
        text = self._sub(
            LABELED_PHONE_RE,
            lambda m: f"{m.group(1)}{m.group(2)}[TELEFONO]",
            text,
            "phones",
        )
        text = self._sub(PHONE_RE, "[TELEFONO]", text, "phones")
        text = self._sub(
            DOC_RE,
            lambda m: f"{m.group(1)}{m.group(2)}[DOCUMENTO]",
            text,
            "documents",
        )
        text = self._sub(
            BANK_RE,
            lambda m: f"{m.group(1)}{m.group(2)}[CUENTA]",
            text,
            "accounts",
        )
        text = self._sub(
            DOB_RE,
            lambda m: f"{m.group(1)}{m.group(2)}[FECHA_NACIMIENTO]",
            text,
            "dates_of_birth",
        )
        text = self._sub(LONG_NUM_RE, "[NUMERO]", text, "numbers")
        text = self._sub(ADDRESS_RE, self._address_repl, text, "addresses")
        for pattern in (
            NAME_LABEL_RE,
            YO_RE,
            TITLE_NAME_RE,
            ROLE_NAME_RE,
            SIGNATURE_SAME_LINE_RE,
            SIGNATURE_NEXT_LINE_RE,
        ):
            text = self._sub(pattern, self._context_name_repl, text, "names")
        text = self._sub(
            NAME_BEFORE_DOC_RE,
            self._group1_name_repl,
            text,
            "names",
        )
        text = self._sub(
            NAME_SEQUENCE_RE,
            self._sequence_name_repl,
            text,
            "names",
        )
        if self.nlp is not None:
            text = self._redact_ner(text)

        text = re.sub(r"(?:\[NOMBRE\]\s*)+", "[NOMBRE] ", text)
        return text.strip()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Anonymize the PQRS CSV export by removing PII."
    )
    parser.add_argument("--input", default="pqrs_export.csv")
    parser.add_argument("--output", default="pqrs_anonimizado.csv")
    parser.add_argument("--no-ner", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    input_path = Path(args.input).expanduser()
    output_path = Path(args.output).expanduser()

    if not input_path.exists():
        print(f"Error: no existe {input_path}", file=sys.stderr)
        return 1

    nlp = None if args.no_ner else load_nlp()

    with input_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            print("Error: el CSV no tiene encabezado.", file=sys.stderr)
            return 1

        fieldnames = [
            column for column in reader.fieldnames if column not in DROP_COLUMNS
        ]
        rows = list(reader)

    office_names = set()
    for row in rows:
        for column in ("oficina_responsable", "etiqueta"):
            value = (row.get(column) or "").strip()
            if value:
                office_names.add(value)

    redactor = Redactor(nlp=nlp, office_names=office_names)

    for row in rows:
        for column in DROP_COLUMNS:
            row.pop(column, None)
        for column in TEXT_COLUMNS:
            if column in row:
                row[column] = redactor.redact(row[column])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Archivo: {output_path}")
    print(f"Filas: {len(rows)}")
    print(f"Columnas: {', '.join(fieldnames)}")
    for label, count in sorted(redactor.counts.items()):
        print(f"{label}: {count}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
