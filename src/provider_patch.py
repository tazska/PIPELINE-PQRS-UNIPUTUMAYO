# -*- coding: utf-8 -*-
"""
provider_patch.py — robustez de DeepSeek para OpenSimula
========================================================
DeepSeek (vía API compatible con OpenAI) a veces devuelve:

  * JSON seguido de texto extra o de un segundo objeto → `json_invalid`
    ("trailing characters");
  * listas más largas que el máximo del esquema (p. ej. el crítico de
    taxonomía devuelve 18 etiquetas cuando el esquema admite 16) → `too_long`.

Este parche se aplica solo a DeepSeek, no toca el esquema ni el
comportamiento de Gemini. Extrae el primer objeto JSON balanceado y, si la
validación falla por longitud, trunca el campo al máximo declarado y reintenta.
No altera el contenido semántico: los nodos sobrantes se descartan igual porque
`max_children_per_node` ya limita la expansión.
"""
from __future__ import annotations

import json
import re


def _primer_objeto_json(texto: str) -> str:
    t = (texto or "").strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t).strip()
    inicio = t.find("{")
    if inicio < 0:
        return t
    profundidad = 0
    en_cadena = False
    escape = False
    for i, ch in enumerate(t[inicio:], start=inicio):
        if en_cadena:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                en_cadena = False
        else:
            if ch == '"':
                en_cadena = True
            elif ch == "{":
                profundidad += 1
            elif ch == "}":
                profundidad -= 1
                if profundidad == 0:
                    return t[inicio:i + 1]
    return t[inicio:]


def _max_length(schema, campo):
    fi = schema.model_fields.get(campo)
    if fi is None:
        return None
    for meta in fi.metadata:
        valor = getattr(meta, "max_length", None)
        if valor is not None:
            return valor
    return None


def aplicar_parche_deepseek():
    from afterimage.providers.llm_providers import (
        DeepSeekProvider,
        StructuredLLMResponse,
        _extract_reasoning_content,
    )
    from pydantic import ValidationError

    if getattr(DeepSeekProvider, "_pqrs_patch", False):
        return

    def _parse_structured_response(self, response, schema):
        mensaje = response.choices[0].message
        texto = mensaje.content or ""
        limpio = _primer_objeto_json(texto)
        try:
            parsed = schema.model_validate_json(limpio)
        except (ValidationError, ValueError, json.JSONDecodeError) as error:
            try:
                data = json.loads(limpio)
            except Exception:
                data = {}
            if not isinstance(data, dict):
                data = {}
            if isinstance(error, ValidationError):
                for err in error.errors():
                    loc = err.get("loc") or ()
                    if not loc:
                        continue
                    campo = loc[0]
                    if err.get("type") == "too_long" and isinstance(data.get(campo), list):
                        maximo = _max_length(schema, campo)
                        if maximo:
                            data[campo] = data[campo][:maximo]

            # Una respuesta QA incompleta se degrada a un registro vacío: el
            # generador lo descarta y sigue con el resto, en vez de abortar la
            # clase entera por una sola respuesta malformada.
            if schema.__name__ == "SingleQAGenResponse":
                data["question"] = str(data.get("question") or "")
                data["answer"] = str(data.get("answer") or "")
            elif schema.__name__ == "RawGenerationResponse":
                # El refinador a veces devuelve el datapoint directo en lugar de
                # envolverlo en {"content": ...}; se conserva tal cual.
                if not data.get("content"):
                    data["content"] = json.dumps(data, ensure_ascii=False)
            elif schema.__name__ == "ComplexifyResponse":
                data["complexified_scenario"] = str(
                    data.get("complexified_scenario") or "")
            parsed = schema.model_validate(data)

        return StructuredLLMResponse(
            text=limpio,
            parsed=parsed,
            prompt_token_count=response.usage.prompt_tokens,
            completion_token_count=response.usage.completion_tokens,
            total_token_count=response.usage.total_tokens,
            finish_reason=response.choices[0].finish_reason,
            model_name=self.model_name,
            raw_response=response,
            reasoning_content=_extract_reasoning_content(mensaje),
        )

    DeepSeekProvider._parse_structured_response = _parse_structured_response

    # Un JSON malformado es intermitente: repetir la misma llamada suele
    # devolver una respuesta válida. Esto evita abortar una clase completa por
    # una respuesta ocasional del proveedor.
    import asyncio

    async def _agenerate_reintento(self, prompt, schema, temperature=0.7, **kwargs):
        ultimo = None
        for intento in range(4):
            try:
                return await _agenerate_original(
                    self, prompt, schema, temperature=temperature, **kwargs)
            except Exception as error:  # validación o JSON inválido
                ultimo = error
                await asyncio.sleep(0.5 * (intento + 1))
        raise ultimo

    def _generate_reintento(self, prompt, schema, temperature=0.7, **kwargs):
        ultimo = None
        for intento in range(4):
            try:
                return _generate_original(
                    self, prompt, schema, temperature=temperature, **kwargs)
            except Exception as error:
                ultimo = error
                time.sleep(0.5 * (intento + 1))
        raise ultimo

    import time

    _agenerate_original = DeepSeekProvider.agenerate_structured
    _generate_original = DeepSeekProvider.generate_structured
    DeepSeekProvider.agenerate_structured = _agenerate_reintento
    DeepSeekProvider.generate_structured = _generate_reintento
    DeepSeekProvider._pqrs_patch = True
