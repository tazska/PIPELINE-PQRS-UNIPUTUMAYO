#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export all PQRS documents from MongoDB to a CSV file."""

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from bson import DBRef, ObjectId
from pymongo import ASCENDING, MongoClient
from pymongo.errors import PyMongoError

TIPO_PQRS = {
    "REQUEST": "Petición",
    "COMPLAINT": "Queja",
    "CLAIM": "Reclamo",
    "DEMAND": "Demanda",
    "SUGGESTION": "Sugerencia",
}

BASE_COLUMNS = [
    "fecha",
    "titulo",
    "descripcion",
    "tipo_pqrs",
    "oficina_responsable",
    "etiqueta",
    "correo_oficina",
    "requester_email",
]

MAPPED_KEYS = {
    "_id",
    "file_number",
    "fecha_creacion",
    "titulo",
    "descripcion",
    "type",
    "estado",
    "oficinaResponder",
    "requester_email",
    "days_to_reply",
    "fecha_limite_respuesta",
    "satisfaction_survey",
    "archivosAdjuntos",
    "_class",
    "access_token",
}


def ref_id(value):
    if isinstance(value, DBRef):
        return value.id
    if isinstance(value, dict) and "$id" in value:
        return value["$id"]
    return value


def utc_iso(value):
    if not isinstance(value, datetime):
        return ""
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def json_default(value):
    if isinstance(value, ObjectId):
        return str(value)
    if isinstance(value, DBRef):
        return str(value.id)
    if isinstance(value, datetime):
        return utc_iso(value)
    return str(value)


def normalize(value):
    if value is None:
        return ""
    if isinstance(value, ObjectId):
        return str(value)
    if isinstance(value, DBRef):
        return str(value.id)
    if isinstance(value, datetime):
        return utc_iso(value)
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, default=json_default)
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", "replace")
    return value


def load_offices(db):
    offices = {}
    for office in db["oficina"].find({}, {"nombre": 1, "responsable": 1}):
        offices[office["_id"]] = {
            "nombre": office.get("nombre") or "",
            "responsable": office.get("responsable"),
        }
    return offices


def load_user_emails(db):
    return {
        user["_id"]: user.get("email") or ""
        for user in db["jhi_user"].find({}, {"email": 1})
    }


def build_row(doc, offices, user_emails, include_access_token):
    office_ref = doc.get("oficinaResponder")
    office_id = ref_id(office_ref)
    office = offices.get(office_id, {}) if office_id is not None else {}
    office_name = office.get("nombre", "")
    office_email = user_emails.get(ref_id(office.get("responsable")), "")

    row = {
        "fecha": utc_iso(doc.get("fecha_creacion")),
        "titulo": doc.get("titulo", ""),
        "descripcion": doc.get("descripcion", ""),
        "tipo_pqrs": TIPO_PQRS.get(doc.get("type"), doc.get("type", "")),
        "oficina_responsable": office_name,
        "etiqueta": office_name,
        "correo_oficina": office_email,
        "requester_email": doc.get("requester_email", ""),
    }

    if include_access_token:
        row["access_token"] = doc.get("access_token", "")

    for key, value in doc.items():
        if key in MAPPED_KEYS:
            continue
        row[key] = normalize(value)

    return row


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export all PQRS documents from MongoDB to CSV."
    )
    parser.add_argument("--uri", default="mongodb://127.0.0.1:27017")
    parser.add_argument("--db", default="VentanillaUnica")
    parser.add_argument("--collection", default="pqrs")
    parser.add_argument("--output", default="pqrs_export.csv")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--include-access-token", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.limit is not None and args.limit <= 0:
        print("Error: --limit debe ser mayor que cero.", file=sys.stderr)
        return 2

    if args.include_access_token:
        print(
            "Advertencia: el CSV incluirá access_token, un dato sensible.",
            file=sys.stderr,
        )

    client = MongoClient(args.uri, serverSelectionTimeoutMS=5000)

    try:
        client.admin.command("ping")
        db = client[args.db]
        collection = db[args.collection]

        offices = load_offices(db)
        user_emails = load_user_emails(db)

        cursor = collection.find({}).sort(
            [("fecha_creacion", ASCENDING), ("_id", ASCENDING)]
        )
        if args.limit is not None:
            cursor = cursor.limit(args.limit)

        rows = [
            build_row(doc, offices, user_emails, args.include_access_token)
            for doc in cursor
        ]
    except PyMongoError as exc:
        print(f"Error de MongoDB: {exc}", file=sys.stderr)
        return 1
    finally:
        client.close()

    fieldnames = list(BASE_COLUMNS)
    if args.include_access_token:
        fieldnames.append("access_token")

    extra_columns = sorted(
        {key for row in rows for key in row if key not in fieldnames}
    )
    fieldnames.extend(extra_columns)

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)

    try:
        with output.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    except OSError as exc:
        print(f"Error al escribir {output}: {exc}", file=sys.stderr)
        return 1

    with_office = sum(1 for row in rows if row["oficina_responsable"])
    without_office = len(rows) - with_office
    distinct_offices = len(
        {row["oficina_responsable"] for row in rows if row["oficina_responsable"]}
    )

    print(f"Archivo: {output}")
    print(f"Exportados: {len(rows)}")
    print(f"Con oficina: {with_office}")
    print(f"Sin oficina: {without_office}")
    print(f"Oficinas distintas: {distinct_offices}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
