# -*- coding: utf-8 -*-
"""Pruebas de endpoints de la API v6 (pytest + httpx)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from api.app import app  # noqa: E402

cliente = TestClient(app)


def test_health():
    r = cliente.get("/health")
    assert r.status_code == 200
    assert "status" in r.json()


def test_models_lista():
    r = cliente.get("/models")
    assert r.status_code == 200
    assert "modelos" in r.json()


def test_predict_sin_modelo_o_prediccion():
    r = cliente.post("/predict", json={"titulo": "Solicitud", "descripcion": "Necesito información sobre matrícula."})
    assert r.status_code in (200, 503)
    if r.status_code == 200:
        d = r.json()
        assert {"oficina", "confianza", "top3", "requiere_revision"} <= set(d)


def test_predict_batch_valida_vacio():
    r = cliente.post("/predict/batch", json={"items": []})
    assert r.status_code == 422


def test_metrics_modelo_invalido():
    r = cliente.get("/metrics/noexiste")
    assert r.status_code == 404
