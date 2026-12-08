"""Ensayo CPU pre-registrado de RFC-FUGA-3: escalera metamórfica (E3-0) y auditoría GIM (E2-0).

Uso:
    python scripts/ensayo_rfc3.py --datos data/corpus_pd.jsonl --out ensayo/rfc3_resultados.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import mido
import numpy as np

_RAIZ = str(Path(__file__).resolve().parents[1])
if _RAIZ not in sys.path:
    sys.path.insert(0, _RAIZ)

DESTRUCTORES = ("D1", "D2", "D3", "D4", "D5", "D6", "D7")
TRANSFORMACIONES = ("T1", "T2", "T3", "T4", "T5", "T6")


def cargar_midi_como_pieza(ruta: str | Path, pieza_id: str | None = None) -> dict:
    """Convierte un archivo MIDI en diccionario estándar `{id, tpq, tempo, compases, notas}`."""
    path = Path(ruta)
    mid = mido.MidiFile(path)
    tpq_orig = max(1, int(mid.ticks_per_beat))
    tpq_dest = 12

    tempo_us = 500000
    activas: dict[tuple[int, int], tuple[int, int]] = {}  # (canal, pitch) -> (tick_on, parte)
    notas_raw: list[tuple[int, int, int, int]] = []
    max_tick = 0

    for t_idx, track in enumerate(mid.tracks):
        tick = 0
        for msg in track:
            tick += int(msg.time)
            if tick > max_tick:
                max_tick = tick
            if msg.type == "set_tempo":
                tempo_us = int(msg.tempo)
            elif msg.type == "note_on" and msg.velocity > 0:
                if getattr(msg, "channel", 0) == 9:
                    continue
                clave = (getattr(msg, "channel", 0), int(msg.note))
                if clave in activas:
                    on_prev, parte_prev = activas.pop(clave)
                    dur_t = max(1, tick - on_prev)
                    notas_raw.append((on_prev, dur_t, clave[1], parte_prev))
                parte = getattr(msg, "channel", 0) if getattr(msg, "channel", 0) > 0 else t_idx
                activas[clave] = (tick, parte)
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                if getattr(msg, "channel", 0) == 9:
                    continue
                clave = (getattr(msg, "channel", 0), int(msg.note))
                if clave in activas:
                    on_prev, parte_prev = activas.pop(clave)
                    dur_t = max(1, tick - on_prev)
                    notas_raw.append((on_prev, dur_t, clave[1], parte_prev))

    for ( _canal, pitch), (on_prev, parte_prev) in activas.items():
        notas_raw.append((on_prev, max(1, max_tick - on_prev), pitch, parte_prev))

    escala = tpq_dest / float(tpq_orig)
    notas = sorted(
        (
            (
                int(round(on * escala)),
                max(1, int(round(dur * escala))),
                int(pitch),
                int(parte),
            )
            for on, dur, pitch, parte in notas_raw
        ),
        key=lambda x: (x[0], x[2], x[3]),
    )
    fin = max((o + d for o, d, _, _ in notas), default=48)
    paso = 4 * tpq_dest
    compases = list(range(0, max(paso, fin + 1), paso))
    bpm = round(60_000_000.0 / max(1, tempo_us), 3)
    return {
        "id": pieza_id or path.stem,
        "tpq": tpq_dest,
        "tempo": bpm,
        "compases": compases,
        "notas": notas,
    }


def _es_elegible(pieza: dict, min_compases: int = 16) -> bool:
    return len(pieza.get("compases", [])) >= min_compases and len(pieza.get("notas", [])) >= 16


def _vectores_metricas(piezas: list[dict]) -> dict[str, np.ndarray]:
    from fuga.ech import compresibilidad_global, espectro_ech, perfil_lags_ssm

    ech_l = []
    c64_l = []
    ssm_l = []
    for p in piezas:
        v_ech = espectro_ech(p)
        ech_l.append(v_ech)
        c64_l.append(compresibilidad_global(p))
        ssm_l.append(perfil_lags_ssm(p))
    return {
        "ECH": np.vstack(ech_l),
        "C64_C0": np.vstack(c64_l),
        "SSM_lag": np.vstack(ssm_l),
    }


def _testigo_mmd(vectores: np.ndarray, ajuste) -> np.ndarray:
    Z = (vectores - ajuste.media) / ajuste.escala
    z2 = np.sum(Z * Z, axis=1, keepdims=True)
    r2 = np.sum(ajuste.z_ref * ajuste.z_ref, axis=1, keepdims=True).T
    d2 = np.maximum(0.0, z2 + r2 - 2.0 * (Z @ ajuste.z_ref.T))
    K = np.zeros_like(d2)
    for g in ajuste.gammas:
        K += np.exp(-g * d2)
    K /= len(ajuste.gammas)
    return -K.mean(axis=1)


def ejecutar_e3_0(todos: list[dict], semilla: int = 20261208, n_muestra: int = 500) -> dict:
    """Ejecuta el experimento pre-registrado E3-0 (escalera metamórfica)."""
    from fuga.data import particion
    from fuga.ech import (
        ajustar_referencia,
        auc_pareado,
        bootstrap_delta_auc,
        destruir,
        mmd2_rbf,
        puntaje_anomalia,
        transformar_invariante,
    )

    t0 = time.monotonic()
    tr = [p for p in todos if particion(p) == "train" and _es_elegible(p)]
    vt = [p for p in todos if particion(p) in ("val", "test") and _es_elegible(p)]

    n_ref = min(n_muestra, len(tr))
    n_ev = min(n_muestra, len(vt))
    r_ref = random.Random(semilla).sample(tr, n_ref)
    r_eval = random.Random(semilla + 1).sample(vt, n_ev)

    mats_ref = _vectores_metricas(r_ref)
    mats_eval = _vectores_metricas(r_eval)

    # Verifica KE4: monotonía C(L1) >= C(L2) en 100% de piezas reales evaluadas
    violaciones_monotonia = 0
    for row in mats_eval["ECH"]:
        for off in (0, 8, 16):
            bloque = row[off : off + 8]
            if np.any(np.diff(bloque) > 1e-12):
                violaciones_monotonia += 1
                break

    ajustes = {m: ajustar_referencia(mat) for m, mat in mats_ref.items()}
    umbrales_q95 = {m: float(np.quantile(aj.dist_ref_knn, 0.95)) for m, aj in ajustes.items()}
    eval_knn = {m: puntaje_anomalia(mats_eval[m], ajustes[m]) for m in mats_eval}
    eval_rbf = {m: _testigo_mmd(mats_eval[m], ajustes[m]) for m in mats_eval}

    # Baseline direccional de RFC-FUGA-1 (promedio simple de similitud multi-lag)
    ssm_dir_eval = mats_eval["SSM_lag"][:, :5].mean(axis=1)

    resultados_d: dict[str, dict] = {}
    for idx_d, d in enumerate(DESTRUCTORES):
        piezas_d = [
            destruir(p, d, semilla + 100 * (idx_d + 1) + i, pareja=r_eval[(i + 1) % n_ev])
            for i, p in enumerate(r_eval)
        ]
        mats_d = _vectores_metricas(piezas_d)
        fila_d: dict[str, dict] = {}
        knn_por_metrica = {}
        for m in ("ECH", "C64_C0", "SSM_lag"):
            sk = puntaje_anomalia(mats_d[m], ajustes[m])
            sr = _testigo_mmd(mats_d[m], ajustes[m])
            knn_por_metrica[m] = sk
            mmd_val, mmd_p = mmd2_rbf(mats_eval[m], mats_d[m], ajuste=ajustes[m], n_perm=200, semilla=semilla + idx_d)
            fila_d[m] = {
                "auc_knn": float(auc_pareado(eval_knn[m], sk)),
                "auc_rbf": float(auc_pareado(eval_rbf[m], sr)),
                "fpr_q95": float((sk > umbrales_q95[m]).mean()),
                "mmd2": float(mmd_val),
                "mmd2_p": float(mmd_p if mmd_p is not None else 1.0),
            }
        ssm_dir_d = mats_d["SSM_lag"][:, :5].mean(axis=1)
        fila_d["SSM_direccional"] = {
            "auc_menor_es_anomalo": float(auc_pareado(-ssm_dir_eval, -ssm_dir_d)),
            "media_eval": float(ssm_dir_eval.mean()),
            "media_destruido": float(ssm_dir_d.mean()),
        }
        fila_d["delta_auc_ech_vs_c64"] = bootstrap_delta_auc(
            eval_knn["ECH"], knn_por_metrica["ECH"], eval_knn["C64_C0"], knn_por_metrica["C64_C0"], semilla=semilla + idx_d
        )
        fila_d["delta_auc_rbf_ech_vs_c64"] = bootstrap_delta_auc(
            eval_rbf["ECH"], _testigo_mmd(mats_d["ECH"], ajustes["ECH"]),
            eval_rbf["C64_C0"], _testigo_mmd(mats_d["C64_C0"], ajustes["C64_C0"]),
            semilla=semilla + 50 + idx_d,
        )
        resultados_d[d] = fila_d

    resultados_t: dict[str, dict] = {}
    for idx_t, t in enumerate(TRANSFORMACIONES):
        piezas_t = [transformar_invariante(p, t, semilla + 1000 * (idx_t + 1) + i) for i, p in enumerate(r_eval)]
        mats_t = _vectores_metricas(piezas_t)
        fila_t: dict[str, dict] = {}
        for m in ("ECH", "C64_C0", "SSM_lag"):
            sk = puntaje_anomalia(mats_t[m], ajustes[m])
            mmd_val, mmd_p = mmd2_rbf(mats_eval[m], mats_t[m], ajuste=ajustes[m], n_perm=200, semilla=semilla + 500 + idx_t)
            fila_t[m] = {
                "auc_knn": float(auc_pareado(eval_knn[m], sk)),
                "fpr_q95": float((sk > umbrales_q95[m]).mean()),
                "mmd2": float(mmd_val),
                "mmd2_p": float(mmd_p if mmd_p is not None else 1.0),
            }
        resultados_t[t] = fila_t

    # Evaluación estricta de criterios pre-registrados KE1..KE4
    ke1_auc_ok = resultados_d["D4"]["ECH"]["auc_knn"] >= 0.80 and resultados_d["D5"]["ECH"]["auc_knn"] >= 0.80
    d4_ic = resultados_d["D4"]["delta_auc_ech_vs_c64"]["ic95"]
    d5_ic = resultados_d["D5"]["delta_auc_ech_vs_c64"]["ic95"]
    ke1_supera = (d4_ic[0] > 0 or d5_ic[0] > 0) and (d4_ic[1] >= 0 and d5_ic[1] >= 0)
    ke1_pasa = bool(ke1_auc_ok and ke1_supera)

    auc_ech_d7 = resultados_d["D7"]["ECH"]["auc_knn"]
    auc_ssm_knn_d7 = resultados_d["D7"]["SSM_lag"]["auc_knn"]
    auc_ssm_dir_d7 = resultados_d["D7"]["SSM_direccional"]["auc_menor_es_anomalo"]
    ke2_pasa = bool(auc_ech_d7 >= 0.85 and (auc_ech_d7 > auc_ssm_knn_d7 or auc_ssm_dir_d7 < 0.75))

    ke3_pasa = True
    for t in TRANSFORMACIONES:
        tope_fpr = 0.08 if t in ("T1", "T2", "T3", "T5") else 0.10
        if resultados_t[t]["ECH"]["fpr_q95"] > tope_fpr or resultados_t[t]["ECH"]["auc_knn"] >= 0.60:
            ke3_pasa = False

    ke4_pasa = violaciones_monotonia == 0

    return {
        "n_ref": n_ref,
        "n_eval": n_ev,
        "duracion_s": round(time.monotonic() - t0, 2),
        "violaciones_monotonia": violaciones_monotonia,
        "umbrales_q95": umbrales_q95,
        "eval_fpr_q95": {m: float((eval_knn[m] > umbrales_q95[m]).mean()) for m in mats_eval},
        "destructores": resultados_d,
        "transformaciones": resultados_t,
        "veredictos": {
            "KE1": ke1_pasa,
            "KE2": ke2_pasa,
            "KE3": ke3_pasa,
            "KE4": ke4_pasa,
        },
    }


def _tiene_duplicados_invariantes_transpuestos(p_a: dict, p_b: dict) -> bool:
    from fuga.gim import secuencia_invariante

    return secuencia_invariante(p_a)[:12] == secuencia_invariante(p_b)[:12]


def ejecutar_e2_0(todos: list[dict], dirs_midis: list[str], semilla: int = 20261208) -> dict:
    """Ejecuta el experimento pre-registrado E2-0 (GIM: deduplicación, control positivo, nulo humano y muestras)."""
    from fuga.data import particion
    from fuga.gim import (
        _tokens_crudos,
        agrupar_duplicados,
        auditar_memorizacion,
        coincidencia_maxima,
        construir_indice,
        secuencia_invariante,
    )

    t0 = time.monotonic()
    tr = [p for p in todos if particion(p) == "train"]
    te = [p for p in todos if particion(p) == "test"]

    indice = construir_indice(tr, k_gram=4)

    # Control positivo: 16 piezas de train transpuestas +5 st y tempo ×1.25
    elegibles_ctrl = [p for p in tr if len(secuencia_invariante(p)) >= 16]
    ctrl_base = random.Random(semilla + 2).sample(elegibles_ctrl, min(16, len(elegibles_ctrl)))
    ctrl_transp = [
        {
            **p,
            "id": f"{p['id']}::ctrl_t5_125",
            "tempo": float(p.get("tempo", 120.0) or 120.0) * 1.25,
            "notas": [(o, d, min(127, pitch + 5), v) for o, d, pitch, v in p["notas"]],
        }
        for p in ctrl_base
    ]
    lambdas_ctrl = [coincidencia_maxima(p, indice)["longitud_max"] for p in ctrl_transp]
    # Verificar recuperación cruda sobre tuplas crudas de 8-gramas (hash de 8-gramas para memoria acotada)
    crudos_train = {
        hash(toks[j : j + 8])
        for p in tr
        for toks in (_tokens_crudos(p),)
        for j in range(max(0, len(toks) - 8 + 1))
    }
    ctrl_crudo_hits = 0
    for p in ctrl_transp:
        toks_c = _tokens_crudos(p)
        if any(hash(toks_c[j : j + 8]) in crudos_train for j in range(max(0, len(toks_c) - 8 + 1))):
            ctrl_crudo_hits += 1

    # Deduplicación invariante vs cruda sobre train
    dedup_inv = agrupar_duplicados(tr, h=8, umbral_jaccard=0.5, modo="invariante")
    dedup_crudo = agrupar_duplicados(tr, h=8, umbral_jaccard=0.5, modo="crudo")

    # Muestras MIDI generadas
    muestras = []
    for d in dirs_midis:
        dp = Path(d)
        if not dp.exists():
            continue
        for mid_f in sorted(dp.glob("*.mid")):
            muestras.append(cargar_midi_como_pieza(mid_f, pieza_id=f"{dp.parent.name}/{dp.name}/{mid_f.name}"))

    auditoria = auditar_memorizacion(muestras, indice, humano_nulo=te, umbrales=(6, 8, 10, 12, 16))
    # Resumir distribución del nulo humano sin almacenar los 478 enteros crudos si se prefiere compacto
    lh = np.array(auditoria["lambdas_humano"], dtype=np.float64)
    resumen_hum = {
        "n": int(len(lh)),
        "media": float(lh.mean()) if len(lh) else 0.0,
        "p50": float(np.quantile(lh, 0.50)) if len(lh) else 0.0,
        "p95": float(np.quantile(lh, 0.95)) if len(lh) else 0.0,
        "p99": float(np.quantile(lh, 0.99)) if len(lh) else 0.0,
        "max": int(lh.max()) if len(lh) else 0,
    }
    auditoria_compacta = {k: v for k, v in auditoria.items() if k != "lambdas_humano"}
    auditoria_compacta["resumen_humano"] = resumen_hum

    tasa_ctrl_inv = sum(1 for lam in lambdas_ctrl if lam >= 12) / max(1, len(lambdas_ctrl))
    tasa_ctrl_crudo = ctrl_crudo_hits / max(1, len(ctrl_transp))
    set_clusters_inv = {tuple(c) for c in dedup_inv["clusters"]}
    set_clusters_crudo = {tuple(c) for c in dedup_crudo["clusters"]}

    kg1_pasa = bool(
        tasa_ctrl_inv == 1.0
        and tasa_ctrl_crudo == 0.0
        and (
            dedup_inv["n_pares_duplicados"] >= max(1, dedup_crudo["n_pares_duplicados"])
            and set_clusters_inv != set_clusters_crudo
        )
    )
    kg2_pasa = bool(len(te) > 0 and len(muestras) > 0 and auditoria["h_star"] in (6, 8, 10, 12, 16))

    return {
        "n_train_indexadas": len(tr),
        "n_test_humano": len(te),
        "n_muestras_midi": len(muestras),
        "duracion_s": round(time.monotonic() - t0, 2),
        "control_positivo": {
            "n": len(ctrl_transp),
            "lambdas_inv": lambdas_ctrl,
            "tasa_inv_ge_12": tasa_ctrl_inv,
            "tasa_crudo_ge_8": tasa_ctrl_crudo,
        },
        "deduplicacion": {
            "invariante": {k: v for k, v in dedup_inv.items() if k != "clusters"} | {"n_clusters_top5": dedup_inv["clusters"][:5]},
            "crudo": {k: v for k, v in dedup_crudo.items() if k != "clusters"} | {"n_clusters_top5": dedup_crudo["clusters"][:5]},
            "clusters_solo_invariantes": len(set_clusters_inv - set_clusters_crudo),
        },
        "auditoria": auditoria_compacta,
        "veredictos": {
            "KG1": kg1_pasa,
            "KG2": kg2_pasa,
        },
    }


def main(argv: list[str] | None = None) -> int:
    from fuga.data import cargar

    ap = argparse.ArgumentParser(description="Ensayo pre-registrado RFC-FUGA-3 (CPU)")
    ap.add_argument("--datos", default="data/corpus_pd.jsonl")
    ap.add_argument("--out", default="ensayo/rfc3_resultados.json")
    ap.add_argument("--semilla", type=int, default=20261208)
    ap.add_argument("--n_muestra", type=int, default=500)
    ap.add_argument(
        "--muestras",
        nargs="+",
        default=["muestras/final_publicado", "muestras/fuga_s_rel_3h/romantico12"],
    )
    args = ap.parse_args(argv)

    todos = cargar(args.datos)
    e3 = ejecutar_e3_0(todos, semilla=args.semilla, n_muestra=args.n_muestra)
    e2 = ejecutar_e2_0(todos, args.muestras, semilla=args.semilla)

    salida = {
        "prerregistro": "ensayo/prerregistro_rfc3.md",
        "semilla": args.semilla,
        "E3_0": e3,
        "E2_0": e2,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(salida, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"E3_0": e3["veredictos"], "E2_0": e2["veredictos"], "dur_s": round(e3["duracion_s"] + e2["duracion_s"], 2)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
