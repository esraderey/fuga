"""Regenera las muestras de un checkpoint (mismas semillas que `fuga.sample`) y mide, pieza a pieza, copia de ventanas de
2 y 4 compases frente al train, notas en la escala declarada y repetición de segmentos; añade la base de la música real.

Uso: python scripts/analizar_muestras.py --ckpt runs/x/modelo_mejor.pt --n 12 --out runs/x/analisis_muestras.json
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import sys
import time
from collections.abc import Sequence

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
from fuga.data import cargar, particion  # noqa: E402
from fuga.metrics import copia_ngramas, indice_ngramas, repeticion  # noqa: E402
from fuga.sample import cargar_modelo, generar  # noqa: E402
from fuga.tokenizer import ESCALAS, segmentar  # noqa: E402
from fuga.train import resolver_device  # noqa: E402


def segs_dict(segs) -> dict:
    return {(b, p): tuple(s) for b, sb in enumerate(segs) for p, s in sb.items() if s}


def en_escala(notas, tonica: int, modo: str) -> float:
    esc = ESCALAS[modo]
    return sum(((p - tonica) % 12) in esc for _, _, p, _ in notas) / len(notas) if notas else float("nan")


def _media(xs) -> float:
    xs = [x for x in xs if x == x]
    return sum(xs) / len(xs) if xs else float("nan")


def es_bucle_d7(pieza: dict, min_compases: int = 12) -> bool:
    """Detecta repeticion periodica degenerada tipo D7 (periodo 1, 2 o 4 compases)."""
    from fuga.tokenizer import compases_de

    notas = pieza.get("notas", [])
    if not notas:
        return False
    inis, _ = compases_de(pieza)
    bloques: list[list[tuple[int, int, int]]] = [[] for _ in inis]
    for on, dur, pit, _ in notas:
        b = max(0, bisect.bisect_right(inis, int(on)) - 1)
        if b < len(bloques):
            bloques[b].append((int(on) - inis[b], int(pit), int(dur)))
    canon = [tuple(sorted(seg)) for seg in bloques]
    con_notas = [i for i, seg in enumerate(canon) if seg]
    if len(con_notas) < min_compases:
        return False
    act = canon[: con_notas[-1] + 1]
    for periodo in (1, 2, 4):
        largo_min = max(min_compases, periodo + 2)
        if len(act) < largo_min:
            continue
        for b0 in range(0, len(act) - largo_min + 1):
            sub = act[b0:]
            no_vacios = sum(1 for k in range(periodo) if sub[k])
            if no_vacios < min(periodo, 2):
                continue
            iguales = sum(1 for j in range(periodo, len(sub)) if sub[j] == sub[j % periodo])
            total = len(sub) - periodo
            if total > 0 and (iguales / total) >= 0.75:
                return True
    return False


def evaluar_muestras_rfc3(
    piezas_gen: Sequence[dict],
    tr_piezas: Sequence[dict],
    te_piezas: Sequence[dict],
    compases: int = 16,
    max_err: float = 1.5,
    max_anomalia_mediana: float = 3.0,
    max_ref_ech: int = 480,
) -> dict:
    """Ejecuta la compuerta automatica ECH/D7 + GIM sobre muestras generadas."""
    from fuga.ech import (
        ajustar_referencia_estratificada,
        kad_forma_estratificado,
        puntaje_anomalia_estratificado,
    )
    from fuga.gim import auditar_memorizacion, construir_indice

    con_notas = [p for p in piezas_gen if p.get("notas")]
    if not con_notas:
        return {
            "gim": None,
            "ech": None,
            "por_id": {},
            "compuerta_rfc3": {
                "pasa": False,
                "motivos_fallo": ["sin_muestras_validas"],
                "umbral_lambda_alerta": 16,
                "n_evaluadas": 0,
                "n_bucles_d7": 0,
                "lambda_max_gen": 0,
                "anomalia_mediana": float("nan"),
                "max_err": float(max_err),
                "max_anomalia_mediana": float(max_anomalia_mediana),
            },
        }

    indice_gim = construir_indice(tr_piezas, k_gram=4)
    nulo = te_piezas[:500] if te_piezas else None
    aud = auditar_memorizacion(con_notas, indice_gim, humano_nulo=nulo, umbrales=(6, 8, 10, 12, 16))
    if aud["lambdas_humano"]:
        p99_hum = float(np.percentile(aud["lambdas_humano"], 99))
        umbral_alerta = max(int(aud["h_star"]), int(math.ceil(p99_hum)))
    else:
        umbral_alerta = int(aud["h_star"])

    min_c_ech = min(8, compases)
    tr_ech = [p for p in tr_piezas if len(p.get("compases", [])) >= min_c_ech and len(p.get("notas", [])) >= 8]
    if not tr_ech:
        tr_ech = [p for p in tr_piezas if p.get("notas")]
    if max_ref_ech > 0 and len(tr_ech) > max_ref_ech:
        por_fuente: dict[str, list[dict]] = {}
        for p in tr_ech:
            por_fuente.setdefault(str(p.get("fuente") or "desconocida"), []).append(p)
        colas = [sorted(por_fuente[f], key=lambda x: str(x.get("id", ""))) for f in sorted(por_fuente)]
        selec: list[dict] = []
        pos = 0
        while len(selec) < max_ref_ech:
            avance = False
            for q in colas:
                if pos < len(q):
                    selec.append(q[pos])
                    avance = True
                    if len(selec) >= max_ref_ech:
                        break
            if not avance:
                break
            pos += 1
        tr_ech = selec
    ref_ech = ajustar_referencia_estratificada(tr_ech, min_piezas=12, max_compases=compases)
    anomalias = puntaje_anomalia_estratificado(con_notas, ref_ech, max_compases=compases)
    bucles = [es_bucle_d7(p, min_compases=min(12, max(8, compases))) for p in con_notas]
    kad = (
        kad_forma_estratificado(con_notas, ref_ech, n_perm=100, n_boot=100, semilla=0, max_compases=compases)
        if len(con_notas) >= 2
        else None
    )

    err_h = aud["err"].get(str(aud["h_star"]))
    tasa_h = aud["tasa_gen"].get(str(aud["h_star"]), 0.0)
    anom_med = float(np.median(anomalias))

    motivos: list[str] = []
    if sum(bucles) > 0:
        motivos.append("bucle_d7")
    if any(x >= umbral_alerta for x in aud["lambdas_gen"]) or (
        err_h is not None and math.isfinite(err_h) and err_h > max_err and tasa_h > 0.10
    ):
        motivos.append("memorizacion_gim")
    if anom_med > max_anomalia_mediana:
        motivos.append("anomalia_ech")

    por_id = {}
    for p, det, an, bu in zip(con_notas, aud["detalle_muestras"], anomalias, bucles, strict=True):
        por_id[str(p["id"])] = {
            "gim_lambda": int(det["longitud_max"]),
            "ech_anomalia": round(float(an), 4),
            "bucle_d7": bool(bu),
        }

    return {
        "gim": {
            "h_star": int(aud["h_star"]),
            "umbral_lambda_alerta": int(umbral_alerta),
            "tasa_gen": aud["tasa_gen"],
            "tasa_humano": aud["tasa_humano"],
            "err": aud["err"],
            "lambdas_gen": aud["lambdas_gen"],
        },
        "ech": {
            "anomalia_mediana": round(anom_med, 4),
            "anomalia_max": round(float(np.max(anomalias)), 4),
            "n_bucles_d7": int(sum(bucles)),
            "kad_forma": kad,
        },
        "por_id": por_id,
        "compuerta_rfc3": {
            "pasa": len(motivos) == 0,
            "motivos_fallo": motivos,
            "umbral_lambda_alerta": int(umbral_alerta),
            "n_evaluadas": len(con_notas),
            "n_bucles_d7": int(sum(bucles)),
            "lambda_max_gen": max(aud["lambdas_gen"]),
            "anomalia_mediana": round(anom_med, 4),
            "max_err": float(max_err),
            "max_anomalia_mediana": float(max_anomalia_mediana),
        },
    }


def analizar(ckpt: str, n: int, datos: str, device: str = "auto", compases: int = 16) -> dict:
    t0 = time.time()
    piezas = cargar(datos)
    tr_p = [p for p in piezas if particion(p) == "train"]
    tr = [segs_dict(segmentar(p)[1]) for p in tr_p]
    te_p = [p for p in piezas if particion(p) == "test"]
    te = [segs_dict(segmentar(p)[1]) for p in te_p]
    idx4, idx2 = indice_ngramas(tr, 4), indice_ngramas(tr, 2)
    base = {"test_real_copia4": copia_ngramas(te, idx4), "test_real_copia2": copia_ngramas(te, idx2, 2),
            "test_real_repeticion": _media(repeticion(s) for s in te),
            "test_real_en_escala": _media(en_escala(p["notas"], p["tonica"], p["modo"]) for p in te_p)}
    print(f"índice: {len(idx4)} ventanas de 4 compases; {time.time() - t0:.0f}s", flush=True)
    model, voc, op = cargar_modelo(ckpt, str(resolver_device(device)))
    filas = []
    piezas_gen = []
    estilo_def = piezas[0]["fuente"] if piezas else "desconocida"
    for k in range(n):
        dec = generar(model, voc, op["eco"], None, model.c.ctx, compases, 1.0, 0.95, 0.0, semilla=k,
                      relativo=op["relativo"], fantasma=op["fantasma"])
        notas = dec.notas()
        segs = segs_dict(dec.segs)
        pid = f"muestra_{k:02d}#0"
        if notas:
            piezas_gen.append({
                "id": pid,
                "fuente": getattr(dec, "estilo", "") or estilo_def,
                "tpq": 12,
                "tempo": float(dec.tempo),
                "compases": list(dec.inicios) if dec.inicios else [0],
                "partes": len({q for *_, q in notas}),
                "notas": [list(nt) for nt in notas],
            })
        filas.append({"muestra": k, "id": pid, "estilo": getattr(dec, "estilo", "") or None,
                      "notas": len(notas), "compases": dec.bar + 1, "fin": dec.fin,
                      "partes": len({q for *_, q in notas}), "tonica": dec.tonica_abs, "modo": dec.modo,
                      "tempo": round(dec.tempo), "copia4": copia_ngramas([segs], idx4), "copia2": copia_ngramas([segs], idx2, 2),
                      "en_escala": round(en_escala(notas, dec.tonica_abs, dec.modo), 3) if notas else None,
                      "repeticion": round(repeticion(segs), 3),
                      "ambito": [min(p for *_, p, _ in notas), max(p for *_, p, _ in notas)] if notas else None})
        print(filas[-1], flush=True)
    rfc3 = evaluar_muestras_rfc3(piezas_gen, tr_p, te_p, compases=compases)
    for fila in filas:
        info_p = rfc3["por_id"].get(fila["id"], {})
        fila["gim_lambda"] = info_p.get("gim_lambda", 0)
        fila["ech_anomalia"] = info_p.get("ech_anomalia")
        fila["bucle_d7"] = info_p.get("bucle_d7", False)
    return {
        "ckpt": ckpt.replace(os.sep, "/"),
        "compases": compases,
        "base_real": base,
        "muestras": filas,
        "gim": rfc3["gim"],
        "ech": rfc3["ech"],
        "compuerta_rfc3": rfc3["compuerta_rfc3"],
    }


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="Copia, escala y repetición de las muestras de un checkpoint")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--compases", type=int, default=16)
    ap.add_argument("--datos", default="data/corpus_pd.jsonl")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--exigir_compuerta", action="store_true",
                    help="falla con codigo 2 si compuerta_rfc3 no pasa")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = analizar(a.ckpt, a.n, a.datos, a.device, a.compases)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print("BASE REAL", json.dumps(res["base_real"]), flush=True)
    print("COMPUERTA RFC-FUGA-3", json.dumps(res["compuerta_rfc3"]), flush=True)
    if a.exigir_compuerta and not res["compuerta_rfc3"]["pasa"]:
        print(f"ERROR: compuerta RFC-FUGA-3 rechazada: {res['compuerta_rfc3']['motivos_fallo']}", file=sys.stderr, flush=True)
        raise SystemExit(2)
    return res


if __name__ == "__main__":
    main()
