# -*- coding: utf-8 -*-
"""
generar_sintetico_afterimage.py
===============================
Genera PQRS sintéticas con el mecanismo OpenSimula de
git@github.com:altaidevorg/afterimage.git, una clase canónica a la vez.

Cada clase usa su propio `instruction_y` y su propio contexto documental
(catálogo + borrador de taxonomía). No se usa texto real de PQRS como semilla:
solo descripciones institucionales y las hojas de la taxonomía (privacidad por
diseño, plan P3/P4).

Salida por clase:
    outputs/simula/v1/<clase_id>/opensimula/   (checkpoint reanudable)
    outputs/simula/v1/<clase_id>/data/train.jsonl

Uso:
    export GEMINI_API_KEY=...
    python src/generar_sintetico_afterimage.py --n 150 --concurrency 2
    python src/generar_sintetico_afterimage.py --clases C01,C05 --n 4 --smoke

Después:
    python src/convertir_sintetico_v6.py
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
from pathlib import Path

import pandas as pd

PROVEEDOR = os.environ.get("SIMULA_PROVIDER", "gemini").strip().lower()
MODELO = os.environ.get(
    "SIMULA_MODEL",
    "gemini-2.5-flash" if PROVEEDOR == "gemini" else "deepseek-chat",
).strip()
TEMPERATURA = 0.4
TARGET_DEPTH = 3
PROPOSAL_N = 3
META_K = 6
COMPLEXIFY_C = 0.30
MAX_FACTORS = 4
MAX_CHILDREN = 8
MAX_FRONTIER = 12


def instruccion(clase: dict) -> str:
    hojas = "\n".join(
        f"- {h['tema']}: {h['escenario']}" for rama in clase["ramas"] for h in rama["hojas"]
    )
    return f"""\
Genera PQRS sintéticas y realistas para la Institución Universitaria del Putumayo.
La oficina responsable de TODAS las filas es exactamente: {clase['clase_nombre']}.
Alcance de la oficina: {clase['alcance']}

El campo `question` debe contener el texto completo de UNA PQRS escrita por un
ciudadano, estudiante, docente o contratista: título corto en la primera línea,
una línea en blanco y luego el cuerpo de la solicitud. Usa español colombiano
natural, con nombre de la institución cuando aporte realismo, pero SIN datos
personales reales. Longitud variable: desde 40 hasta 900 palabras.

El campo `answer` debe ser exactamente el nombre canónico de la oficina
("{clase['clase_nombre']}") seguido de una justificación breve de enrutamiento.

Cubre escenarios como:
{hojas}

No inventes dependencias distintas. No uses plantillas idénticas entre filas.
""".strip()


def documentos(clase: dict, taxonomia: dict) -> list[str]:
    return [
        f"Catálogo institucional v6. {clase['clase_id']} · {clase['clase_nombre']}. "
        f"Padre: {clase['padre'] or 'ninguno'}. Alcance: {clase['alcance']}",
        json.dumps(
            [rama for rama in clase["ramas"]],
            ensure_ascii=False,
            indent=2,
        ),
        "Regla de etiquetado: la etiqueta es la oficina que debe atender la PQRS, "
        "no la oficina que la remite ni la queja sobre otra dependencia.",
    ]



def _forzar_api_v1beta() -> None:
    """El modo JSON estructurado de Gemini exige v1beta; afterimage usa v1 por defecto."""
    import google.genai as genai

    original = genai.Client
    if getattr(original, "_pqrs_v1beta", False):
        return

    def cliente(*args, **kwargs):
        kwargs.setdefault("http_options", {"api_version": "v1beta"})
        return original(*args, **kwargs)

    cliente._pqrs_v1beta = True
    genai.Client = cliente


async def generar_clase(clase: dict, taxonomia: dict, n: int, salida: Path,
                        concurrency: int, resume: bool, seed: int) -> int:
    from afterimage.providers import InMemoryDocumentProvider, LLMFactory
    from afterimage.simula import (
        Checkpointer,
        OpenSimula,
        OpenSimulaRunConfig,
        append_datapoints_jsonl,
        load_checkpoint,
    )

    raiz = salida / clase["clase_id"]
    raiz.mkdir(parents=True, exist_ok=True)
    jsonl = raiz / "data" / "train.jsonl"
    ya = sum(1 for _ in jsonl.open(encoding="utf-8")) if jsonl.exists() else 0
    if resume and ya >= n:
        print(f"[{clase['clase_id']}] ya tiene {ya} registros; se omite.")
        return ya

    if PROVEEDOR == "deepseek":
        from provider_patch import aplicar_parche_deepseek
        aplicar_parche_deepseek()
    if PROVEEDOR == "gemini":
        _forzar_api_v1beta()
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise SystemExit("Falta GEMINI_API_KEY (o usa SIMULA_PROVIDER=deepseek).")
    elif PROVEEDOR == "deepseek":
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise SystemExit("Falta DEEPSEEK_API_KEY. Expórtala antes de generar.")
    else:
        api_key = os.environ.get("SIMULA_API_KEY") or os.environ.get(f"{PROVEEDOR.upper()}_API_KEY")
        if not api_key:
            raise SystemExit(f"Falta {PROVEEDOR.upper()}_API_KEY.")
    llm = LLMFactory.create(provider=PROVEEDOR, model_name=MODELO, api_key=api_key)
    sim = OpenSimula(llm, temperature=TEMPERATURA)
    instruction_y = instruccion(clase)
    docs = InMemoryDocumentProvider(documentos(clase, taxonomia))

    if resume and (raiz / "opensimula" / "manifest.json").exists():
        ckpt = load_checkpoint(raiz)
        bundle, spec = ckpt.bundle, ckpt.sampling_strategy
        if spec is None:
            raise SystemExit(f"[{clase['clase_id']}] checkpoint sin estrategias; usa --no-resume")
        print(f"[{clase['clase_id']}] reanudando desde {ya} registros.")
    else:
        bundle = await sim.build_taxonomy(
            instruction_y,
            document_provider=docs,
            target_depth_D=TARGET_DEPTH,
            proposal_N=PROPOSAL_N,
            max_factors=MAX_FACTORS,
            max_children_per_node=MAX_CHILDREN,
            max_frontier_per_depth=MAX_FRONTIER,
        )
        OpenSimula.validate_taxonomy_bundle(bundle)
        spec = await sim.infer_strategies(bundle)
        with Checkpointer(raiz) as cp:
            bundle.save(cp)
            spec.save(cp)
            cp.write_run_config(OpenSimulaRunConfig(
                name=f"pqrs-v6-{clase['clase_id']}",
                description=f"PQRS sintéticas para {clase['clase_nombre']}",
                model=MODELO,
                temperature=TEMPERATURA,
                target_depth_D=TARGET_DEPTH,
                proposal_N=PROPOSAL_N,
                meta_prompt_K=META_K,
                complexify_c=COMPLEXIFY_C,
                max_factors=MAX_FACTORS,
                max_children_per_node=MAX_CHILDREN,
                max_frontier_per_depth=MAX_FRONTIER,
                num_samples=n,
                max_concurrency=concurrency,
            ))

    faltan = max(0, n - ya)
    if faltan == 0:
        return ya
    rng = random.Random(seed)
    escritos = 0
    async for _, rec in sim.aiter_single_qa_samples(
        instruction_y=instruction_y,
        bundle=bundle,
        spec=spec,
        n=faltan,
        K=META_K,
        complexify_c=COMPLEXIFY_C,
        max_concurrency=concurrency,
        rng=rng,
    ):
        if rec is None:
            continue
        if rec.payload.get("question") and rec.payload.get("answer"):
            append_datapoints_jsonl(jsonl, [rec])
            escritos += 1
            if escritos % 10 == 0:
                print(f"[{clase['clase_id']}] {ya + escritos}/{n}")
    print(f"[{clase['clase_id']}] terminado: {ya + escritos} registros.")
    return ya + escritos


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0, help="0 = usar el N del Anexo A por clase")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--clases", default="", help="Lista separada por comas; vacío = todas.")
    ap.add_argument("--salida", default="outputs/simula/v1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="Solo 2 registros por clase.")
    args = ap.parse_args()

    raiz = Path(__file__).resolve().parents[1]
    catalogo = pd.read_csv(raiz / "data" / "catalogo_oficinas_v6.csv", encoding="utf-8-sig")
    taxonomia = json.loads((raiz / "data" / "taxonomias_v6.json").read_text(encoding="utf-8"))
    por_id = {c["clase_id"]: c for c in taxonomia["clases"]}
    seleccion = [c.strip() for c in args.clases.split(",") if c.strip()]
    n_smoke = 2 if args.smoke else None
    salida = (raiz / args.salida).resolve()

    for _, fila in catalogo.iterrows():
        cid = fila["clase_id"]
        if seleccion and cid not in seleccion:
            continue
        clase = dict(por_id[cid])
        clase["alcance"] = clase.get("alcance") or fila["clase_nombre"]
        n = n_smoke if n_smoke is not None else (args.n or int(fila["n_sintetico_objetivo"]))
        print(f"[{cid}] objetivo: {n} registros")
        await generar_clase(clase, taxonomia, n, salida, args.concurrency,
                            not args.no_resume, args.seed)
    print(f"[OK] JSONL en {salida}. Siguiente: python src/convertir_sintetico_v6.py")


if __name__ == "__main__":
    asyncio.run(main())
