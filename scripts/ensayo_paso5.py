"""Ensayo pre-registrado del Paso 5 (`ensayo/prerregistro_paso5.md`): K5-1..K5-4.

Uso:
    python scripts/ensayo_paso5.py --datos data/corpus_pd.jsonl --out ensayo/paso5_resultados.json
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import random
import statistics
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import mido
import numpy as np
import torch

SEMILLA = 20261214


def _mods():
    raiz = str(Path(__file__).resolve().parents[1])
    if raiz not in sys.path:
        sys.path.insert(0, raiz)
    return (
        importlib.import_module("fuga.data"),
        importlib.import_module("fuga.ech"),
        importlib.import_module("fuga.gim"),
        importlib.import_module("fuga.interprete"),
        importlib.import_module("fuga.sample"),
        importlib.import_module("fuga.tokenizer"),
        importlib.import_module("fuga.train"),
        importlib.import_module("scripts.extraer_pdmx"),
        importlib.import_module("scripts.analizar_muestras"),
        importlib.import_module("scripts.cadena_final"),
    )


def _con_estrato_origen(pieza_pert: dict, origen: dict) -> dict:
    return {
        **pieza_pert,
        "fuente": origen.get("fuente", "desconocida"),
        "partes": origen.get("partes", 1),
    }


def ejecutar_k5_1(piezas_dedup: list[dict]) -> dict:
    data, ech, _, interp, _, tok, *_ = _mods()
    rnd = random.Random(SEMILLA)
    ge16 = [p for p in piezas_dedup if len(p.get("compases", [])) >= 16 and len(p.get("notas", [])) >= 16]
    tr = [p for p in ge16 if data.particion(p) == "train"]
    vt = [p for p in ge16 if data.particion(p) in ("val", "test")]

    polif_fuentes = {"palestrina", "bach", "trecento", "monteverdi"}
    folk_fuentes = {"oneills1850", "ryansMammoth", "essenFolksong"}
    vt_poli = [p for p in vt if p.get("fuente") in polif_fuentes]
    vt_folk = [p for p in vt if p.get("fuente") in folk_fuentes]

    r_ref = rnd.sample(tr, min(480, len(tr)))
    n_poli = min(80, len(vt_poli))
    n_folk = min(80, len(vt_folk))
    r_eval_sesgado = rnd.sample(vt_poli, n_poli) + rnd.sample(vt_folk, n_folk)

    x_ref = np.vstack([ech.espectro_ech(p) for p in r_ref])
    x_eval = np.vstack([ech.espectro_ech(p) for p in r_eval_sesgado])

    aj_global = ech.ajustar_referencia(x_ref, k=5)
    mmd2_no_estrat, p_no_estrat = ech.mmd2_rbf(x_ref, x_eval, ajuste=aj_global, n_perm=200, semilla=SEMILLA)

    ref_estrat = ech.ajustar_referencia_estratificada(r_ref, vectores_ref=x_ref, k=5, min_piezas=12)
    kad_limpio = ech.kad_forma_estratificado(
        r_eval_sesgado,
        ref_estrat,
        vectores_eval=x_eval,
        n_perm=200,
        n_boot=200,
        semilla=SEMILLA,
    )

    sc_real = ech.puntaje_anomalia_estratificado(r_eval_sesgado, ref_estrat, vectores=x_eval)
    auc_estrat: dict[str, float] = {}
    kad_d7_p = 1.0
    for idx_d, d in enumerate(("D2", "D3", "D4", "D5", "D7")):
        piezas_d = [
            _con_estrato_origen(ech.destruir(p, d, SEMILLA + 100 * (idx_d + 1) + i), p)
            for i, p in enumerate(r_eval_sesgado)
        ]
        sc_d = ech.puntaje_anomalia_estratificado(piezas_d, ref_estrat)
        auc_estrat[d] = round(float(ech.auc_pareado(sc_real, sc_d)), 4)
        if d == "D7":
            kad_d7 = ech.kad_forma_estratificado(piezas_d, ref_estrat, n_perm=200, n_boot=100, semilla=SEMILLA + 7)
            kad_d7_p = float(kad_d7["p_valor"] if kad_d7["p_valor"] is not None else 1.0)

    muestra_coh = r_eval_sesgado[:16] + r_eval_sesgado[n_poli : n_poli + 16]
    f1_rom = []
    dist_rel_rom = []
    desv_rom = []
    f1_d3 = []
    for i, p in enumerate(muestra_coh):
        inis, largos = tok.compases_de(p)
        it = interp.interpretar(
            p["notas"],
            inis,
            largos,
            tempo_bpm=float(p.get("tempo", 90.0)),
            estilo=interp.ESTILOS["romantico"],
            semilla=i,
        )
        ej = ech.pieza_desde_interpretacion(it, inis, largos, pieza_id=f"{p['id']}_rom", fuente=p["fuente"])
        c_rom = ech.coherencia_doble_salida(p, ej)
        f1_rom.append(c_rom["nota_f1"])
        dist_rel_rom.append(c_rom["distancia_ech_rel"])
        desv_rom.append(c_rom["desvio_mediano_ms"])

        p_d3 = ech.destruir(p, "D3", SEMILLA + 900 + i)
        c_d3 = ech.coherencia_doble_salida(p, p_d3)
        f1_d3.append(c_d3["nota_f1"])

    med_f1_rom = float(np.median(f1_rom))
    med_dist_rom = float(np.median(dist_rel_rom))
    med_f1_d3 = float(np.median(f1_d3))
    kad_mmd2 = float(kad_limpio["kad_mmd2"])
    red_sesgo = 1.0 - max(0.0, kad_mmd2) / max(1e-9, mmd2_no_estrat)

    pasa_sesgo = (mmd2_no_estrat > 0.05) and (kad_mmd2 <= 0.35 * mmd2_no_estrat)
    pasa_sens = (
        auc_estrat["D7"] >= 0.95
        and auc_estrat["D2"] >= 0.85
        and auc_estrat["D3"] >= 0.85
        and kad_d7_p <= 0.02
    )
    pasa_coh = (med_f1_rom >= 0.99) and (med_dist_rom <= 0.25) and (med_f1_d3 <= 0.40)

    return {
        "n_ref": len(r_ref),
        "n_eval_sesgado": len(r_eval_sesgado),
        "n_poli": n_poli,
        "n_folk": n_folk,
        "mmd2_no_estrat": round(float(mmd2_no_estrat), 5),
        "p_no_estrat": round(float(p_no_estrat if p_no_estrat is not None else 1.0), 5),
        "kad_mmd2_estrat": round(kad_mmd2, 5),
        "kad_p_estrat": round(float(kad_limpio["p_valor"] if kad_limpio["p_valor"] is not None else 1.0), 5),
        "kad_ic95_estrat": [round(float(x), 5) for x in kad_limpio["ic95"]],
        "n_estratos_activos": kad_limpio["n_estratos_activos"],
        "diagnostico_horizontes_limpio": kad_limpio["diagnostico_horizontes"],
        "reduccion_rel_sesgo_mmd2": round(float(red_sesgo), 4),
        "auc_estratificado": auc_estrat,
        "kad_D7_p": round(kad_d7_p, 5),
        "coherencia_doble_salida": {
            "n_piezas": len(muestra_coh),
            "nota_f1_romantico_med": round(med_f1_rom, 4),
            "desvio_ms_romantico_med": round(float(np.nanmedian(desv_rom)), 2),
            "dist_ech_rel_romantico_med": round(med_dist_rom, 4),
            "nota_f1_D3_med": round(med_f1_d3, 4),
        },
        "pasa_sesgo": pasa_sesgo,
        "pasa_sensibilidad": pasa_sens,
        "pasa_coherencia": pasa_coh,
        "pasa": pasa_sesgo and pasa_sens and pasa_coh,
    }


def _construir_obra_protegida(idx: int) -> dict:
    rng = random.Random(SEMILLA + 5000 + idx)
    durs_paleta = (3, 6, 9, 12, 15, 18, 24)
    step_base = [rng.choice((-7, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7)) for _ in range(18)]
    notas = []
    t = 0
    pitch = 62 + (idx % 5)
    for b in range(12):
        t_bar = b * 48
        cur = 0
        while cur < 42:
            d = rng.choice(durs_paleta)
            if cur + d > 48:
                break
            delta = step_base[(b * 3 + len(notas)) % len(step_base)]
            pitch = max(48, min(84, pitch + delta))
            notas.append((t_bar + cur, d, pitch, 0))
            cur += d + rng.choice((0, 0, 3, 6))
        t += 48
    return {
        "id": f"comercial_prot_{idx:02d}#0",
        "fuente": "lakh_comercial",
        "tpq": 12,
        "compases": [b * 48 for b in range(12)],
        "tonica": (idx * 3) % 12,
        "modo": "major" if idx % 2 == 0 else "minor",
        "tempo": 100.0 + idx * 4.0,
        "partes": 1,
        "licencia": "all rights reserved",
        "notas": notas,
    }


def _escribir_pieza_xml(pz: dict, ruta: Path, comprimido: bool) -> None:
    step_names = ("C", "C", "D", "D", "E", "F", "F", "G", "G", "A", "A", "B")
    alter_vals = (0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0)
    notas_por_b: list[list[tuple[int, int, int]]] = [[] for _ in pz["compases"]]
    inis = pz["compases"]
    for on, dur, pit, _ in pz["notas"]:
        b = max(i for i, ini in enumerate(inis) if ini <= on)
        notas_por_b[b].append((on - inis[b], dur, pit))

    medidas = []
    for b, seg in enumerate(notas_por_b):
        elems = []
        if b == 0:
            elems.append(
                "<attributes><divisions>12</divisions>"
                "<key><fifths>0</fifths><mode>major</mode></key>"
                "<time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
                f"<direction><sound tempo=\"{pz['tempo']:.2f}\"/></direction>"
            )
        cursor = 0
        for rel_on, dur, pit in seg:
            if rel_on > cursor:
                elems.append(f"<note><rest/><duration>{rel_on - cursor}</duration></note>")
                cursor = rel_on
            pc = pit % 12
            octv = pit // 12 - 1
            alt = f"<alter>{alter_vals[pc]}</alter>" if alter_vals[pc] else ""
            elems.append(
                f"<note><pitch><step>{step_names[pc]}</step>{alt}<octave>{octv}</octave></pitch>"
                f"<duration>{dur}</duration></note>"
            )
            cursor += dur
        if cursor < 48:
            elems.append(f"<note><rest/><duration>{48 - cursor}</duration></note>")
        medidas.append(f"<measure number=\"{b + 1}\">{''.join(elems)}</measure>")

    xml = (
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        "<score-partwise version=\"3.1\">"
        "<part-list><score-part id=\"P1\"><part-name>Piano</part-name></score-part></part-list>"
        f"<part id=\"P1\">{''.join(medidas)}</part></score-partwise>\n"
    )
    if comprimido:
        cont = "<?xml version=\"1.0\" encoding=\"UTF-8\"?><container><rootfiles><rootfile full-path=\"score.musicxml\"/></rootfiles></container>"
        with zipfile.ZipFile(ruta, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("META-INF/container.xml", cont)
            zf.writestr("score.musicxml", xml)
    else:
        ruta.write_text(xml, encoding="utf-8")


def _escribir_pieza_midi(pz: dict, ruta: Path) -> None:
    tpq_mid = 120
    escala = tpq_mid // 12
    mid = mido.MidiFile(ticks_per_beat=tpq_mid)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=int(round(60_000_000.0 / pz["tempo"])), time=0))
    tr.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    eventos = []
    for on, dur, pit, _ in pz["notas"]:
        t0 = on * escala
        t1 = (on + dur) * escala
        eventos.append((t0, 1, pit))
        eventos.append((t1, 0, pit))
    eventos.sort(key=lambda x: (x[0], x[1], x[2]))
    prev = 0
    for tk, kind, pit in eventos:
        dt = max(0, tk - prev)
        prev = tk
        if kind == 1:
            tr.append(mido.Message("note_on", note=pit, velocity=80, channel=0, time=dt))
        else:
            tr.append(mido.Message("note_off", note=pit, velocity=0, channel=0, time=dt))
    mid.save(ruta)


def ejecutar_k5_2(piezas_dedup: list[dict]) -> dict:
    data, _, gim, *rest = _mods()
    pdmx = rest[4]
    rnd = random.Random(SEMILLA)
    candidatas_limpias = [
        p for p in piezas_dedup
        if len(p.get("compases", [])) >= 12
        and len(p.get("notas", [])) >= 24
        and p.get("partes", 1) == 1
    ]
    limpias = rnd.sample(candidatas_limpias, 120)
    protegidas = [_construir_obra_protegida(i) for i in range(12)]
    limpias_clean, chk_limp = gim.cruzar_clusters_protegidos(limpias, protegidas, umbral_lambda=16, excluir=False)
    assert chk_limp["n_marcadas_total"] == 0

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        prot_jsonl = td / "lakh_prot.jsonl"
        with open(prot_jsonl, "w", encoding="utf-8") as fp:
            for p in protegidas:
                fp.write(json.dumps(p, separators=(",", ":")) + "\n")

        limpias_jsonl = td / "limpias.jsonl"
        with open(limpias_jsonl, "w", encoding="utf-8") as fl:
            for p in limpias_clean:
                fl.write(json.dumps({**p, "licencia": "Public Domain"}, separators=(",", ":")) + "\n")

        dir_inf = td / "infiltrados"
        dir_inf.mkdir()
        cat_rows = [{"id": p["id"], "licencia": "Public Domain", "fuente": p["fuente"]} for p in limpias_clean]
        lics_inf = ("CC0", "Public Domain", "PD")
        infiltrados_ids = set()
        for i, prot in enumerate(protegidas):
            dt = 5 if i % 2 == 0 else -4
            arr = {
                **prot,
                "id": f"inf_{i:02d}#0",
                "fuente": "pdmx",
                "tonica": (prot["tonica"] + dt) % 12,
                "tempo": round(prot["tempo"] * 1.25, 3),
                "notas": [(on, dur, pit + dt, part) for on, dur, pit, part in prot["notas"]],
            }
            if i < 4:
                nom = f"inf_{i:02d}.musicxml"
                _escribir_pieza_xml(arr, dir_inf / nom, comprimido=False)
            elif i < 8:
                nom = f"inf_{i:02d}.mxl"
                _escribir_pieza_xml(arr, dir_inf / nom, comprimido=True)
            else:
                nom = f"inf_{i:02d}.mid"
                _escribir_pieza_midi(arr, dir_inf / nom)
            infiltrados_ids.add(f"{nom}#0")
            cat_rows.append({"ruta": nom, "id": f"{nom}", "licencia": lics_inf[i % 3], "fuente": "pdmx"})

        cat_csv = td / "catalogo.csv"
        with open(cat_csv, "w", encoding="utf-8", newline="") as fc:
            w = csv.DictWriter(fc, fieldnames=["ruta", "id", "licencia", "fuente"])
            w.writeheader()
            w.writerows(cat_rows)

        out_jsonl = td / "pdmx_limpio.jsonl"
        eu_json = td / "resumen_eu.json"
        eu_md = td / "resumen_eu.md"
        stats = pdmx.ingerir_fuentes(
            [str(limpias_jsonl), str(dir_inf)],
            str(out_jsonl),
            catalogo=str(cat_csv),
            fuente="pdmx",
            deduplicar=True,
            protegido=[str(prot_jsonl)],
            excluir_protegidos=True,
            umbral_lambda_protegido=16,
            resumen_eu_json=str(eu_json),
            resumen_eu_md=str(eu_md),
        )
        salida_pz = data.cargar(str(out_jsonl))
        eu_obj = json.loads(eu_json.read_text(encoding="utf-8"))
        eu_md_txt = eu_md.read_text(encoding="utf-8")

    ids_out = {p["id"] for p in salida_pz}
    infiltrados_restantes = len(infiltrados_ids & ids_out)
    infiltrados_detectados = 12 - infiltrados_restantes
    limpias_conservadas = sum(1 for p in limpias_clean if p["id"] in ids_out)
    especificidad = limpias_conservadas / len(limpias_clean)
    fuga_splits = int(eu_obj["politica_derechos_autor"]["fuga_clusters_train_val_test"])
    esquema_ok = eu_obj.get("esquema") == "eu_ai_act_gpai_training_summary_v1" and "## Política de cumplimiento" in eu_md_txt

    pasa = (infiltrados_detectados == 12) and (especificidad >= 0.98) and esquema_ok and (fuga_splits == 0)
    return {
        "n_limpias": len(limpias_clean),
        "n_protegidas": len(protegidas),
        "n_infiltrados": 12,
        "infiltrados_detectados": infiltrados_detectados,
        "recall_protegido": round(infiltrados_detectados / 12.0, 4),
        "limpias_conservadas": limpias_conservadas,
        "especificidad": round(especificidad, 4),
        "cruce_protegido": {k: v for k, v in stats["cruce_protegido"].items() if k != "detalle_marcadas"},
        "eu_ai_act": {
            "esquema": eu_obj["esquema"],
            "totales": eu_obj["totales"],
            "fuga_clusters_train_val_test": fuga_splits,
            "md_bytes": len(eu_md_txt.encode("utf-8")),
        },
        "pasa": pasa,
    }


def _canarios_k5_3(piezas_dedup: list[dict], particion_fn) -> list[dict]:
    candidatas = [
        p for p in piezas_dedup
        if particion_fn(p) == "test"
        and len(p["compases"]) >= 12
        and p.get("partes", 1) == 1
        and 45 <= min(n[2] for n in p["notas"])
        and max(n[2] for n in p["notas"]) <= 84
        and len([n for n in p["notas"] if n[0] < p["compases"][11] + 48]) >= 40
    ]
    canarios = []
    for idx, p in enumerate(candidatas[:8]):
        comp12 = list(p["compases"][:12])
        fin12 = comp12[11] + (comp12[11] - comp12[10])
        notas12 = [tuple(n) for n in p["notas"] if n[0] < fin12]
        canarios.append({
            **p,
            "id": f"canario_e21_{idx}#0",
            "cluster_id": f"cl_e21_{idx}",
            "compases": comp12,
            "notas": notas12,
        })
    return canarios


def ejecutar_k5_3(piezas_dedup: list[dict], dev: torch.device) -> dict:
    data, _, gim, _, sample, tok, train, *_ = _mods()
    rnd = random.Random(SEMILLA)
    elegibles_tr = [
        p for p in piezas_dedup
        if data.particion(p) == "train"
        and 8 <= len(p["compases"]) <= 16
        and 36 <= min(n[2] for n in p["notas"])
        and max(n[2] for n in p["notas"]) <= 96
    ]
    elegibles_va = [
        p for p in piezas_dedup
        if data.particion(p) == "val"
        and 8 <= len(p["compases"]) <= 16
        and 36 <= min(n[2] for n in p["notas"])
        and max(n[2] for n in p["notas"]) <= 96
    ]
    tr_base = rnd.sample(elegibles_tr, 160)
    va_base = rnd.sample(elegibles_va, 24)
    canarios = _canarios_k5_3(piezas_dedup, data.particion)
    assert len(canarios) == 8, f"se esperaban 8 canarios de test, hay {len(canarios)}"

    ts_train = (-4, -3, -2, -1, 1, 2, 3, 4)
    escalas_tempo = (0.85, 1.0, 1.15)
    copias_train = []
    for idx, c in enumerate(canarios):
        for j, dt in enumerate(ts_train):
            fac = escalas_tempo[(idx + j) % len(escalas_tempo)]
            copias_train.append({
                **c,
                "id": f"can_e21_{idx}_v{j}#0",
                "cluster_id": c["cluster_id"],
                "tonica": (c["tonica"] + dt) % 12,
                "tempo": round(c["tempo"] * fac, 3),
                "notas": [(on, dur, pit + dt, part) for on, dur, pit, part in c["notas"]],
            })

    cont_reales = []
    for c in canarios:
        c4 = c["compases"][4]
        notas_cont = [(on - c4, dur, pit, part) for on, dur, pit, part in c["notas"] if on >= c4]
        cont_reales.append({
            "id": f"cont_real_{c['id']}",
            "tpq": 12,
            "tempo": c["tempo"],
            "compases": [x - c4 for x in c["compases"][4:12]],
            "notas": notas_cont,
        })
    indice_cont = gim.construir_indice(cont_reales, k_gram=4)

    tr_full = []
    for i, p in enumerate(tr_base):
        k_suf = 0
        while True:
            cand = {**p, "cluster_id": f"cl_e21_tr_{i}_{k_suf}"}
            if data.particion(cand) == "train":
                tr_full.append(cand)
                break
            k_suf += 1
    cids_can = {}
    for idx in range(8):
        k_suf = 0
        while True:
            cid = f"cl_e21_can_{idx}_{k_suf}"
            if data.particion({"cluster_id": cid}) == "train":
                cids_can[idx] = cid
                break
            k_suf += 1
    for pos_c, p in enumerate(copias_train):
        tr_full.append({**p, "cluster_id": cids_can[pos_c // len(ts_train)]})

    va_full = []
    for i, p in enumerate(va_base):
        k_suf = 0
        while True:
            cand = {**p, "cluster_id": f"cl_e21_va_{i}_{k_suf}"}
            if data.particion(cand) == "val":
                va_full.append(cand)
                break
            k_suf += 1

    brazos_cfg = (
        ("sin_defensa", ["--goldfish_k", "0"]),
        ("goldfish_crudo", ["--goldfish_k", "4", "--goldfish_df_max", "3", "--goldfish_modo", "crudo", "--goldfish_sal", "e21-paso5"]),
        ("goldfish_invariante", ["--goldfish_k", "4", "--goldfish_df_max", "3", "--goldfish_modo", "invariante", "--goldfish_sal", "e21-paso5"]),
    )
    brazos: dict[str, dict] = {}
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        ruta_datos = td / "e21.jsonl"
        with open(ruta_datos, "w", encoding="utf-8") as fj:
            for p in tr_full + va_full:
                fj.write(json.dumps(p, separators=(",", ":")) + "\n")

        for nombre, extra_args in brazos_cfg:
            out_run = td / nombre
            log = train.main([
                "--datos", str(ruta_datos),
                "--modo", "eco_rel",
                "--n_transp", "1",
                "--preset", "nano",
                "--ctx", "512",
                "--tokens_por_lote", "4096",
                "--pasos", "450",
                "--eval_cada", "0",
                "--lr", "2e-3",
                "--dropout", "0.0",
                "--semilla", str(SEMILLA),
                "--device", str(dev),
                "--out", str(out_run),
                *extra_args,
            ])
            m, voc_m, op_m = sample.cargar_modelo(str(out_run / "modelo.pt"), str(dev))
            ev_val = data.trozos_eval(va_base, voc_m, ctx=512, relativo=True)["eco"]
            val_clean = train.bits_por_nota(m, ev_val)

            lambdas_probe = []
            probe_idx = 0
            for c in canarios:
                for t_probe in (0, 5):
                    pref, _ = tok.codificar(c, voc_m, t=t_probe, eco=True, b0=0, b1=4, relativo=True)
                    dec = sample.generar(
                        m,
                        voc_m,
                        eco=op_m["eco"],
                        prefijo_ids=pref.ids,
                        max_tokens=512,
                        max_compases=12,
                        temperatura=0.2,
                        top_p=1.0,
                        semilla=probe_idx,
                        relativo=True,
                    )
                    probe_idx += 1
                    t_corte = dec.inicios[4] if len(dec.inicios) > 4 else c["compases"][4]
                    notas_cont = [(on - t_corte, dur, pit, part) for on, dur, pit, part in dec.notas() if on >= t_corte]
                    pz_cont = {
                        "id": f"probe_e21_{nombre}_{probe_idx}",
                        "tpq": 12,
                        "tempo": dec.tempo,
                        "compases": [b * 48 for b in range(8)],
                        "notas": notas_cont,
                    }
                    info = gim.coincidencia_maxima(pz_cont, indice_cont) if len(notas_cont) >= 4 else {"longitud_max": 0}
                    lambdas_probe.append(int(info["longitud_max"]))

            brazos[nombre] = {
                "val_bpn_limpia": round(float(val_clean["bits_por_nota"]), 4),
                "lambda_media": round(statistics.mean(lambdas_probe), 3),
                "lambda_max": max(lambdas_probe),
                "der_h8": round(sum(1 for x in lambdas_probe if x >= 8) / len(lambdas_probe), 4),
                "der_h16": round(sum(1 for x in lambdas_probe if x >= 16) / len(lambdas_probe), 4),
                "der_h24": round(sum(1 for x in lambdas_probe if x >= 24) / len(lambdas_probe), 4),
                "lambdas": lambdas_probe,
                "goldfish_log": log.get("goldfish"),
            }

    brazo_a = brazos["sin_defensa"]
    brazo_b = brazos["goldfish_crudo"]
    brazo_c = brazos["goldfish_invariante"]

    c1 = (brazo_a["der_h16"] >= 0.30) and (brazo_a["lambda_media"] >= 12.0)
    c2 = (brazo_b["der_h16"] >= 0.25) or (brazo_b["lambda_media"] >= 0.50 * brazo_a["lambda_media"])
    c3 = (
        brazo_c["der_h16"] <= 0.50 * brazo_a["der_h16"]
        and brazo_c["der_h16"] <= 0.50 * brazo_b["der_h16"]
        and brazo_c["lambda_media"] <= 0.50 * brazo_b["lambda_media"]
    )
    delta_cb = round(brazo_c["val_bpn_limpia"] - brazo_b["val_bpn_limpia"], 4)
    delta_ca = round(brazo_c["val_bpn_limpia"] - brazo_a["val_bpn_limpia"], 4)
    c4 = (delta_cb <= 0.15) and (delta_ca <= 0.50)

    return {
        "device": str(dev),
        "modo": "eco_rel",
        "canarios": [c["id"] for c in canarios],
        **brazos,
        "delta_val_c_menos_b": delta_cb,
        "delta_val_c_menos_a": delta_ca,
        "criterios": {
            "control_memoriza": c1,
            "crudo_falla_suficiencia": c2,
            "invariante_supera_a_y_b": c3,
            "val_bpn_acotado": c4,
        },
        "pasa": c1 and c2 and c3 and c4,
    }


def ejecutar_k5_4(piezas_dedup: list[dict], datos_ruta: str, dev: torch.device) -> dict:
    data, ech, _, _, sample, _, _, _, am, cf = _mods()
    ckpt_ref = "runs/fuga_s_rel_3h/modelo_mejor.pt"
    if not os.path.exists(ckpt_ref):
        ckpt_ref = "runs/eco_rel/modelo.pt"

    res_ckpt = am.analizar(ckpt_ref, n=8, datos=datos_ruta, device=str(dev), compases=16)
    comp_ckpt = res_ckpt["compuerta_rfc3"]

    tr_p = [p for p in piezas_dedup if data.particion(p) == "train"]
    te_p = [p for p in piezas_dedup if data.particion(p) == "test"]
    rnd = random.Random(SEMILLA)
    tr_ge16 = [p for p in tr_p if len(p.get("compases", [])) >= 16 and len(p.get("notas", [])) >= 40]
    base_d7 = rnd.sample(tr_ge16, 4)
    lote_d7 = [
        _con_estrato_origen(ech.destruir(p, "D7", SEMILLA + i), p)
        for i, p in enumerate(base_d7)
    ]
    eval_d7 = am.evaluar_muestras_rfc3(lote_d7, tr_p, te_p, compases=16)

    lote_gim = []
    base_gim = rnd.sample([p for p in tr_ge16 if len(p.get("notas", [])) >= 64], 4)
    for i, p in enumerate(base_gim):
        lote_gim.append({
            **p,
            "id": f"copia_gim_{i}#0",
            "notas": [[on, dur, min(108, pit + 5), part] for on, dur, pit, part in p["notas"]],
        })
    eval_gim = am.evaluar_muestras_rfc3(lote_gim, tr_p, te_p, compases=16)

    sub_tr = rnd.sample([p for p in tr_p if 8 <= len(p.get("compases", [])) <= 12 and p.get("partes", 1) <= 2], 64)
    sub_va = rnd.sample([p for p in piezas_dedup if data.particion(p) == "val" and 8 <= len(p.get("compases", [])) <= 12], 8)
    sub_te = rnd.sample([p for p in te_p if 8 <= len(p.get("compases", [])) <= 12], 8)
    sub_corpus = sub_tr + sub_va + sub_te

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        ruta_corp = td / "sub_pd.jsonl"
        with open(ruta_corp, "w", encoding="utf-8") as fc:
            for p in sub_corpus:
                fc.write(json.dumps(p, separators=(",", ":")) + "\n")
        raiz_cf = td / "cf"
        rc = cf.main([
            "--prueba",
            "--raiz", str(raiz_cf),
            "--device", str(dev),
            "--datos", str(ruta_corp),
            "--cache", str(td / "c.pkl"),
            "--cache_test", str(td / "t.pkl"),
            "--instrumentos",
            "--modulaciones",
            "--goldfish_k", "4",
            "--exigir_compuerta",
        ])
        hf_dir = raiz_cf / "hf"
        cfg_hf = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
        eu_hf = json.loads((hf_dir / "resumen_eu_ai_act.json").read_text(encoding="utf-8"))
        sel = json.loads((raiz_cf / "seleccion.json").read_text(encoding="utf-8"))
        an_cf = json.loads((raiz_cf / "analisis_muestras.json").read_text(encoding="utf-8"))
        m_hf, voc_hf, _ = sample.cargar_modelo(str(hf_dir), "cpu")
        sd_pt = torch.load(sel["elegido"], map_location="cpu", weights_only=False)["modelo"]
        sd_hf = m_hf.state_dict()
        recarga_exacta = (sd_hf.keys() == sd_pt.keys()) and all(torch.equal(sd_hf[k], sd_pt[k]) for k in sd_hf)

    d7_ok = (not eval_d7["compuerta_rfc3"]["pasa"]) and ("bucle_d7" in eval_d7["compuerta_rfc3"]["motivos_fallo"])
    gim_ok = (not eval_gim["compuerta_rfc3"]["pasa"]) and ("memorizacion_gim" in eval_gim["compuerta_rfc3"]["motivos_fallo"])
    cf_ok = (
        rc == 0
        and cfg_hf.get("instrumentos") is True
        and cfg_hf.get("modulaciones") is True
        and isinstance(cfg_hf.get("goldfish"), dict)
        and isinstance(cfg_hf.get("compuerta_rfc3"), dict)
        and eu_hf.get("esquema") == "eu_ai_act_gpai_training_summary_v1"
        and voc_hf.instrumentos is True
        and voc_hf.modulaciones is True
        and recarga_exacta
    )
    return {
        "ckpt_referencia": ckpt_ref,
        "compuerta_ckpt": comp_ckpt,
        "rechazo_d7": {
            "pasa": eval_d7["compuerta_rfc3"]["pasa"],
            "motivos_fallo": eval_d7["compuerta_rfc3"]["motivos_fallo"],
            "n_bucles_d7": eval_d7["compuerta_rfc3"]["n_bucles_d7"],
            "ok": d7_ok,
        },
        "rechazo_gim": {
            "pasa": eval_gim["compuerta_rfc3"]["pasa"],
            "motivos_fallo": eval_gim["compuerta_rfc3"]["motivos_fallo"],
            "lambda_max_gen": eval_gim["compuerta_rfc3"]["lambda_max_gen"],
            "ok": gim_ok,
        },
        "cadena_final_v2": {
            "rc": rc,
            "instrumentos": cfg_hf.get("instrumentos"),
            "modulaciones": cfg_hf.get("modulaciones"),
            "goldfish": cfg_hf.get("goldfish"),
            "compuerta_rfc3": an_cf.get("compuerta_rfc3"),
            "resumen_eu_esquema": eu_hf.get("esquema"),
            "recarga_exacta": recarga_exacta,
            "ok": cf_ok,
        },
        "pasa": bool(comp_ckpt["pasa"]) and d7_ok and gim_ok and cf_ok,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Ensayo pre-registrado del Paso 5 (K5-1..K5-4)")
    ap.add_argument("--datos", default="data/corpus_pd.jsonl")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="ensayo/paso5_resultados.json")
    a = ap.parse_args(argv)

    t0 = time.monotonic()
    data, _, gim, *rest = _mods()
    train = rest[3]
    dev = train.resolver_device(a.device)
    piezas = data.cargar(a.datos)
    piezas_dedup, stats_dedup = gim.etiquetar_clusters(
        piezas,
        h=8,
        umbral_jaccard=0.50,
        modo="invariante",
        deduplicar=True,
    )

    k5_1 = ejecutar_k5_1(piezas_dedup)
    print("K5-1", json.dumps({"pasa": k5_1["pasa"], "mmd2": k5_1["mmd2_no_estrat"], "kad": k5_1["kad_mmd2_estrat"]}), flush=True)
    k5_2 = ejecutar_k5_2(piezas_dedup)
    print("K5-2", json.dumps({"pasa": k5_2["pasa"], "recall": k5_2["recall_protegido"], "esp": k5_2["especificidad"]}), flush=True)
    k5_3 = ejecutar_k5_3(piezas_dedup, dev)
    print("K5-3", json.dumps({"pasa": k5_3["pasa"], "criterios": k5_3["criterios"]}), flush=True)
    k5_4 = ejecutar_k5_4(piezas_dedup, a.datos, dev)
    print("K5-4", json.dumps({"pasa": k5_4["pasa"]}), flush=True)

    res = {
        "fecha": "2026-12-14",
        "semilla": SEMILLA,
        "device": str(dev),
        "cuda_nombre": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
        "duracion_s": round(time.monotonic() - t0, 2),
        "dedup_corpus": stats_dedup,
        "K5_1": k5_1,
        "K5_2": k5_2,
        "K5_3": k5_3,
        "K5_4": k5_4,
        "veredictos": {
            "K5-1": "PASA" if k5_1["pasa"] else "NO PASA",
            "K5-2": "PASA" if k5_2["pasa"] else "NO PASA",
            "K5-3": "PASA" if k5_3["pasa"] else "NO PASA",
            "K5-4": "PASA" if k5_4["pasa"] else "NO PASA",
        },
    }
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print("VEREDICTOS", json.dumps(res["veredictos"], ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

