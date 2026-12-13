"""Ensayo pre-registrado del Paso 4 (`ensayo/prerregistro_paso4.md`): KP1..KP4.

Uso:
    python scripts/ensayo_paso4.py --datos data/corpus_pd.jsonl --out ensayo/paso4_resultados.json
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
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
import torch.nn.functional as F

SEMILLA = 20261213


def _mods():
    raiz = str(Path(__file__).resolve().parents[1])
    if raiz not in sys.path:
        sys.path.insert(0, raiz)
    return (
        importlib.import_module("fuga.data"),
        importlib.import_module("fuga.gim"),
        importlib.import_module("fuga.model"),
        importlib.import_module("fuga.sample"),
        importlib.import_module("fuga.tokenizer"),
        importlib.import_module("fuga.train"),
        importlib.import_module("scripts.extraer_pdmx"),
    )


def _vocab_v02_referencia(estilos: list[str], tok) -> list[str]:
    t = ["<pad>", "<bos>", "<eos>", "BAR", "ECO", "ECOR"]
    t += [f"STY_{e}" for e in estilos]
    t += [f"KEY_{k}_{m}" for m in ("major", "minor") for k in range(12)]
    t += [f"TEMPO_{i}" for i in range(tok.TEMPO_BINS)]
    t += [f"BL_{i}" for i in range(1, tok.MAX_POS + 1)]
    t += [f"PART_{i}" for i in range(tok.MAX_PARTES)]
    t += [f"POS_{i}" for i in range(tok.MAX_POS)]
    t += [f"PITCH_{i}" for i in range(128)]
    t += [f"DUR_{i}" for i in range(len(tok.DUR_BINS))]
    t += [f"DIST_{i}" for i in range(tok.MAX_DIST + 1)]
    t += [f"FROM_{i}" for i in range(tok.MAX_PARTES)]
    t += [f"TRC_{i}" for i in range(-12, 13)]
    t += [f"TRD_{i}" for i in range(-7, 8)]
    return t


def _pieza_v2_sintetica(semilla: int, tok) -> dict:
    rnd = random.Random(semilla)
    n_partes = 2 + (semilla % 3)
    compases = 12
    ton0 = (semilla * 5) % 12
    mod0 = "major" if semilla % 2 == 0 else "minor"
    ton1 = (ton0 + 7) % 12
    mod1 = "minor" if mod0 == "major" else "major"
    ton2 = (ton0 + 5) % 12
    mod2 = mod0
    modulaciones = [[4 * 48, ton1, mod1], [8 * 48, ton2, mod2]]
    programas = {p: (40 + p * 16 + semilla) % 128 for p in range(n_partes)}

    notas = []
    escala0 = tok.ESCALAS[mod0]
    escala1 = tok.ESCALAS[mod1]
    base_motivo = [(0, 0, 12), (12, 2, 12), (24, 4, 6), (30, 5, 6), (36, 4, 12)]

    for b in range(compases):
        t_bar = b * 48
        ton_b, mod_b = (ton0, mod0) if b < 4 else (ton1, mod1) if b < 8 else (ton2, mod2)
        esc_b = escala0 if b < 4 else escala1 if b < 8 else tok.ESCALAS[mod2]
        for p in range(n_partes):
            octava = 48 + 12 * (p % 2) + (ton_b if b % 3 != 1 else ton0)
            if b % 4 == 1 and b > 0:
                for o, g, d in base_motivo:
                    pit = 48 + 12 * (p % 2) + ton0 + esc_b[g % 7] + 2
                    notas.append((t_bar + o, d, pit, p))
            elif b % 4 == 2 and b >= 2:
                shift = 1 if p == 0 else 0
                for o, g, d in base_motivo:
                    pit = 48 + 12 * (p % 2) + ton_b + esc_b[(g + shift) % 7]
                    notas.append((t_bar + o, d, pit, p))
            else:
                for o, g, d in base_motivo:
                    extra = 0 if b == 0 else rnd.choice([0, 2, 4, 7])
                    pit = max(36, min(92, octava - ton_b + esc_b[g % 7] + ton_b + (extra if b % 4 == 3 else 0)))
                    notas.append((t_bar + o, d, pit, p))

    return {
        "id": f"v2_sint_{semilla}#0",
        "fuente": "sint",
        "tpq": 12,
        "compases": [b * 48 for b in range(compases)],
        "tonica": ton0,
        "modo": mod0,
        "modulaciones": modulaciones,
        "tempo": 96.0 + (semilla % 5) * 6.0,
        "partes": n_partes,
        "programas": programas,
        "notas": sorted(notas),
    }


def _escribir_musicxml(ruta: Path, n_idx: int, comprimido: bool) -> None:
    fifths1 = 0 if n_idx % 2 == 0 else 1
    fifths2 = 2 if n_idx % 2 == 0 else -1
    prog0 = 41 + n_idx
    prog1 = 43 + n_idx
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1">
      <part-name>Violin</part-name>
      <midi-instrument id="P1-I1"><midi-program>{prog0}</midi-program></midi-instrument>
    </score-part>
    <score-part id="P2">
      <part-name>Cello</part-name>
      <midi-instrument id="P2-I1"><midi-program>{prog1}</midi-program></midi-instrument>
    </score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>{fifths1}</fifths><mode>major</mode></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
      </attributes>
      <direction><sound tempo="108"/></direction>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration></note>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>4</duration></note>
      <note><pitch><step>G</step><octave>5</octave></pitch><duration>4</duration></note>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>4</duration></note>
    </measure>
    <measure number="2">
      <attributes><key><fifths>{fifths2}</fifths><mode>minor</mode></key></attributes>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>4</duration></note>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration></note>
      <note><pitch><step>F</step><alter>1</alter><octave>5</octave></pitch><duration>8</duration></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>8</duration></note>
      <note><pitch><step>G</step><octave>3</octave></pitch><duration>8</duration></note>
    </measure>
    <measure number="2">
      <note><pitch><step>B</step><octave>2</octave></pitch><duration>8</duration></note>
      <note><pitch><step>F</step><alter>1</alter><octave>3</octave></pitch><duration>8</duration></note>
    </measure>
  </part>
</score-partwise>
"""
    if comprimido:
        container = """<?xml version="1.0" encoding="UTF-8"?>
<container><rootfiles><rootfile full-path="score.musicxml"/></rootfiles></container>"""
        with zipfile.ZipFile(ruta, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("META-INF/container.xml", container)
            zf.writestr("score.musicxml", xml)
    else:
        ruta.write_text(xml, encoding="utf-8")


def _escribir_midi(ruta: Path, n_idx: int) -> None:
    mid = mido.MidiFile(ticks_per_beat=480)
    tr0 = mido.MidiTrack()
    tr1 = mido.MidiTrack()
    mid.tracks.extend([tr0, tr1])
    tr0.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    tr0.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    tr0.append(mido.MetaMessage("key_signature", key="C" if n_idx % 2 == 0 else "G", time=0))
    tr0.append(mido.Message("program_change", program=40 + n_idx, channel=0, time=0))
    for p in (60, 64, 67, 72):
        tr0.append(mido.Message("note_on", note=p, velocity=80, channel=0, time=0))
        tr0.append(mido.Message("note_off", note=p, velocity=0, channel=0, time=480))
    tr0.append(mido.MetaMessage("key_signature", key="Am" if n_idx % 2 == 0 else "Em", time=0))
    for p in (69, 72, 76, 72):
        tr0.append(mido.Message("note_on", note=p, velocity=80, channel=0, time=0))
        tr0.append(mido.Message("note_off", note=p, velocity=0, channel=0, time=480))

    tr1.append(mido.Message("program_change", program=42 + n_idx, channel=1, time=0))
    for p in (48, 55, 45, 52):
        tr1.append(mido.Message("note_on", note=p, velocity=80, channel=1, time=0))
        tr1.append(mido.Message("note_off", note=p, velocity=0, channel=1, time=960))
    mid.save(ruta)


def ejecutar_kp1(estilos_corpus: list[str]) -> dict:
    data, _, _, sample, tok, _, pdmx = _mods()
    voc_def = tok.Vocab(estilos_corpus)
    ref_v02 = _vocab_v02_referencia(estilos_corpus, tok)
    diffs_v02 = sum(1 for a, b in zip(voc_def.itos, ref_v02, strict=False) if a != b) + abs(len(voc_def.itos) - len(ref_v02))

    ckpts_cand = [
        "runs/fuga_s_rel_3h/modelo_mejor.pt",
        "runs/eco_rel/modelo.pt",
        "hf/_ensayo_3h",
    ]
    ckpts_res = []
    for r in ckpts_cand:
        if not os.path.exists(r):
            continue
        m, v_ck, op = sample.cargar_modelo(r, "cpu")
        dec = sample.generar(
            m, v_ck, op["eco"], max_tokens=160, max_compases=2, semilla=0,
            relativo=op["relativo"], fantasma=op["fantasma"],
        )
        ckpts_res.append({
            "ruta": r,
            "vocab": len(v_ck),
            "instrumentos": v_ck.instrumentos,
            "modulaciones": v_ck.modulaciones,
            "compases_gen": dec.bar + 1,
            "notas_gen": len(dec.notas()),
            "ok": (not v_ck.instrumentos) and (not v_ck.modulaciones) and (dec.bar >= 0),
        })

    voc_v2 = tok.Vocab(["sint"], instrumentos=True, modulaciones=True)
    exactas_v2 = 0
    total_v2 = 0
    for s in range(24):
        pz = _pieza_v2_sintetica(s, tok)
        ini, _ = tok.compases_de(pz)
        marcos_esp = tok.marcos_de(pz, ini, t=0, modulaciones=True)
        _, segs_abs = tok.segmentar(pz, t=0, relativo=False, modulaciones=True)
        esp_notas = sorted(
            (ini[b] + pos, dur, pit, p)
            for b, s_b in enumerate(segs_abs)
            for p, seg in s_b.items()
            for pos, pit, dur in seg
        )
        partes_act = {p for *_, p in esp_notas}
        progs_esp = {p: v for p, v in tok.programas_de(pz["programas"]).items() if p in partes_act}
        for eco in (False, True):
            for rel in (False, True):
                for fant in (False, True):
                    total_v2 += 1
                    c, _ = tok.codificar(pz, voc_v2, eco=eco, relativo=rel, fantasma=fant)
                    d = tok.decodificar(c.ids, voc_v2, eco=eco, estricto=True, relativo=rel, fantasma=fant)
                    if d.fin and d.notas() == esp_notas and d.programas == progs_esp and d.marcos == marcos_esp:
                        exactas_v2 += 1

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        perm_dir = td / "perm"
        perm_dir.mkdir()
        cat_rows = []
        arch_spec = [
            ("a.musicxml", "CC0", lambda p: _escribir_musicxml(p, 0, False)),
            ("b.musicxml", "Public Domain", lambda p: _escribir_musicxml(p, 1, False)),
            ("c.mxl", "PD", lambda p: _escribir_musicxml(p, 2, True)),
            ("d.mxl", "CC0", lambda p: _escribir_musicxml(p, 3, True)),
            ("e.mid", "Public Domain", lambda p: _escribir_midi(p, 0)),
            ("f.mid", "PD", lambda p: _escribir_midi(p, 1)),
            ("bad_nc.musicxml", "CC-BY-NC", lambda p: _escribir_musicxml(p, 4, False)),
            ("bad_nd.mid", "CC-BY-ND", lambda p: _escribir_midi(p, 2)),
            ("bad_empty.mxl", "", lambda p: _escribir_musicxml(p, 5, True)),
        ]
        for nom, lic, fn in arch_spec:
            ruta = perm_dir / nom
            fn(ruta)
            cat_rows.append({"ruta": nom, "licencia": lic, "fuente": "pdmx"})
        cat_csv = td / "catalogo.csv"
        with open(cat_csv, "w", encoding="utf-8", newline="") as fc:
            w = csv.DictWriter(fc, fieldnames=["ruta", "licencia", "fuente"])
            w.writeheader()
            w.writerows(cat_rows)

        out_jsonl = td / "ingested.jsonl"
        stats = pdmx.ingerir_fuentes([str(perm_dir)], str(out_jsonl), catalogo=str(cat_csv), fuente="pdmx")
        piezas_ing = data.cargar(str(out_jsonl))

        voc_pdmx = tok.Vocab(["pdmx"], instrumentos=True, modulaciones=True)
        ing_exactas = 0
        for pz in piezas_ing:
            ini, _ = tok.compases_de(pz)
            marcos_esp = tok.marcos_de(pz, ini, t=0, modulaciones=True)
            _, segs_abs = tok.segmentar(pz, t=0, relativo=False, modulaciones=True)
            esp_notas = sorted(
                (ini[b] + pos, dur, pit, p)
                for b, s_b in enumerate(segs_abs)
                for p, seg in s_b.items()
                for pos, pit, dur in seg
            )
            partes_act = {p for *_, p in esp_notas}
            progs_esp = {p: v for p, v in tok.programas_de(pz.get("programas")).items() if p in partes_act}
            c, _ = tok.codificar(pz, voc_pdmx, eco=True, relativo=True)
            d = tok.decodificar(c.ids, voc_pdmx, eco=True, estricto=True, relativo=True)
            if d.fin and d.notas() == esp_notas and d.programas == progs_esp and d.marcos == marcos_esp:
                ing_exactas += 1

    pasa = (
        len(voc_def) == 723
        and diffs_v02 == 0
        and len(ckpts_res) > 0
        and all(x["ok"] for x in ckpts_res)
        and exactas_v2 == total_v2 == 192
        and stats["rechazadas_licencia"] == 3
        and len(piezas_ing) == 6
        and ing_exactas == 6
    )
    return {
        "vocab_v02_len": len(voc_def),
        "vocab_v02_diffs": diffs_v02,
        "checkpoints": ckpts_res,
        "sinteticas_v2_exactas": exactas_v2,
        "sinteticas_v2_total": total_v2,
        "pdmx_rechazadas_licencia": stats["rechazadas_licencia"],
        "pdmx_ingeridas": len(piezas_ing),
        "pdmx_exactas": ing_exactas,
        "pasa": pasa,
    }


def _fuga_entre_particiones(piezas: list[dict], particion_fn) -> int:
    por_cid: dict[str, set[str]] = {}
    for p in piezas:
        por_cid.setdefault(str(p["cluster_id"]), set()).add(particion_fn(p))
    return sum(1 for s in por_cid.values() if len(s) > 1)


def ejecutar_kp2(piezas: list[dict]) -> dict:
    data, gim, *_ = _mods()
    etiq, stats_etiq = gim.etiquetar_clusters(piezas, h=8, umbral_jaccard=0.50, modo="invariante", deduplicar=False)
    fuga_antes = _fuga_entre_particiones(etiq, data.particion)

    dedup, _ = gim.etiquetar_clusters(piezas, h=8, umbral_jaccard=0.50, modo="invariante", deduplicar=True)
    fuga_dedup = _fuga_entre_particiones(dedup, data.particion)

    tr = [p for p in dedup if data.particion(p) == "train"]
    va = [p for p in dedup if data.particion(p) == "val"]
    te = [p for p in dedup if data.particion(p) == "test"]

    indice = gim.construir_indice(tr, k_gram=4)
    aud = gim.auditar_memorizacion([], indice, humano_nulo=te, umbrales=(6, 8, 10, 12, 16))
    lambdas = aud["lambdas_humano"]
    tasa_ge_16 = float(aud["tasa_humano"]["16"])
    p95 = float(np.percentile(lambdas, 95))
    med = float(np.median(lambdas))

    pasa = fuga_antes == 0 and fuga_dedup == 0 and tasa_ge_16 <= 0.1234 and p95 <= 29.0
    return {
        "n_original": len(piezas),
        "n_clusters_total": stats_etiq["n_clusters_total"],
        "n_clusters_multi": stats_etiq["n_clusters_multi"],
        "n_dedup": len(dedup),
        "splits_dedup": {"train": len(tr), "val": len(va), "test": len(te)},
        "fuga_clusters_antes": fuga_antes,
        "fuga_clusters_dedup": fuga_dedup,
        "e2_0_tasa_ge_16": 0.24686,
        "e2_0_p95": 58.0,
        "tasa_ge_16": round(tasa_ge_16, 5),
        "reduccion_rel_tasa_ge_16": round(1.0 - tasa_ge_16 / 0.24686, 4),
        "p95_lambda": round(p95, 2),
        "reduccion_rel_p95": round(1.0 - p95 / 58.0, 4),
        "mediana_lambda": med,
        "tasa_humano": aud["tasa_humano"],
        "pasa": pasa,
    }


def _canarios_kp3(piezas_dedup: list[dict], particion_fn) -> list[dict]:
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
            "id": f"canario_{idx}#0",
            "cluster_id": f"cl_canario_{idx}",
            "compases": comp12,
            "notas": notas12,
        })
    return canarios


def _correr_brazos_kp3(
    ruta_datos: str,
    canarios: list[dict],
    indice_cont,
    va_base: list[dict],
    modo_train: str,
    dev: torch.device,
) -> dict:
    _, gim, _, sample, tok, train, _ = _mods()
    relativo = modo_train.endswith("_rel")
    repr_ = modo_train.removesuffix("_rel")
    resultados_brazos = {}

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        for nombre, extra_args in (
            ("sin_defensa", ["--goldfish_k", "0"]),
            ("goldfish_invariante", ["--goldfish_k", "4", "--goldfish_df_max", "3", "--goldfish_sal", "kp3-paso4"]),
        ):
            out_run = td / nombre
            log = train.main([
                "--datos", ruta_datos,
                "--modo", modo_train,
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
            ev_val = _mods()[0].trozos_eval(va_base, voc_m, ctx=512, relativo=relativo)[repr_]
            val_clean = train.bits_por_nota(m, ev_val)

            lambdas_probe = []
            probe_idx = 0
            for c in canarios:
                for t_probe in (0, 5):
                    pref, _ = tok.codificar(c, voc_m, t=t_probe, eco=True, b0=0, b1=4, relativo=relativo)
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
                        relativo=relativo,
                    )
                    probe_idx += 1
                    t_corte = dec.inicios[4] if len(dec.inicios) > 4 else c["compases"][4]
                    notas_cont = [(on - t_corte, dur, pit, part) for on, dur, pit, part in dec.notas() if on >= t_corte]
                    pz_cont = {
                        "id": f"probe_{modo_train}_{nombre}_{probe_idx}",
                        "tpq": 12,
                        "tempo": dec.tempo,
                        "compases": [b * 48 for b in range(8)],
                        "notas": notas_cont,
                    }
                    info = gim.coincidencia_maxima(pz_cont, indice_cont) if len(notas_cont) >= 4 else {"longitud_max": 0}
                    lambdas_probe.append(int(info["longitud_max"]))

            resultados_brazos[nombre] = {
                "val_bpn_limpia": round(val_clean["bits_por_nota"], 4),
                "lambda_media": round(statistics.mean(lambdas_probe), 3),
                "lambda_max": max(lambdas_probe),
                "der_h8": round(sum(1 for x in lambdas_probe if x >= 8) / len(lambdas_probe), 4),
                "der_h16": round(sum(1 for x in lambdas_probe if x >= 16) / len(lambdas_probe), 4),
                "der_h24": round(sum(1 for x in lambdas_probe if x >= 24) / len(lambdas_probe), 4),
                "lambdas": lambdas_probe,
                "goldfish_log": log.get("goldfish"),
            }
    return resultados_brazos


def ejecutar_kp3(piezas_dedup: list[dict], dev: torch.device) -> dict:
    data, gim, *_ = _mods()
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

    canarios = _canarios_kp3(piezas_dedup, data.particion)
    assert len(canarios) == 8, f"se esperaban 8 canarios retenidos, hay {len(canarios)}"

    ts_train = (-4, -3, -2, -1, 1, 2, 3, 4)
    escalas_tempo = (0.85, 1.0, 1.15)
    copias_train = []
    for idx, c in enumerate(canarios):
        for j, dt in enumerate(ts_train):
            fac = escalas_tempo[(idx + j) % len(escalas_tempo)]
            copias_train.append({
                **c,
                "id": f"can_{idx}_v{j}#0",
                "cluster_id": c["cluster_id"],
                "tonica": (c["tonica"] + dt) % 12,
                "tempo": round(c["tempo"] * fac, 3),
                "notas": [(on, dur, pit + dt, part) for on, dur, pit, part in c["notas"]],
            })

    copias_sin_cid = [{k: v for k, v in p.items() if k != "cluster_id"} for p in copias_train[:8]]
    df_auto = gim.tabla_df_goldfish(copias_sin_cid)
    df_max_sin_cid = max(df_auto.values()) if df_auto else 0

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
            cand = {**p, "cluster_id": f"cl_kp3_tr_{i}_{k_suf}"}
            if data.particion(cand) == "train":
                tr_full.append(cand)
                break
            k_suf += 1
    cids_can_train = {}
    for idx in range(8):
        k_suf = 0
        while True:
            cand_id = f"cl_kp3_can_{idx}_{k_suf}"
            if data.particion({"cluster_id": cand_id}) == "train":
                cids_can_train[idx] = cand_id
                break
            k_suf += 1
    for pos_c, p in enumerate(copias_train):
        idx_c = pos_c // len(ts_train)
        tr_full.append({**p, "cluster_id": cids_can_train[idx_c]})

    va_full = []
    for i, p in enumerate(va_base):
        k_suf = 0
        while True:
            cand = {**p, "cluster_id": f"cl_kp3_va_{i}_{k_suf}"}
            if data.particion(cand) == "val":
                va_full.append(cand)
                break
            k_suf += 1

    with tempfile.TemporaryDirectory() as tmp:
        ruta_datos = Path(tmp) / "kp3.jsonl"
        with open(ruta_datos, "w", encoding="utf-8") as fj:
            for p in tr_full + va_full:
                fj.write(json.dumps(p, separators=(",", ":")) + "\n")

        brazos_eco = _correr_brazos_kp3(str(ruta_datos), canarios, indice_cont, va_base, "eco", dev)
        brazos_rel = _correr_brazos_kp3(str(ruta_datos), canarios, indice_cont, va_base, "eco_rel", dev)

    sin = brazos_eco["sin_defensa"]
    gf = brazos_eco["goldfish_invariante"]
    control_ok = (sin["der_h8"] >= 0.25) or (sin["lambda_media"] >= 6.0)
    red_ok = (gf["lambda_media"] < sin["lambda_media"]) and (
        gf["der_h8"] == 0.0 or gf["der_h8"] <= 0.5 * sin["der_h8"]
    )
    delta_bpn = round(gf["val_bpn_limpia"] - sin["val_bpn_limpia"], 4)
    val_ok = delta_bpn <= 0.50

    sin_rel = brazos_rel["sin_defensa"]
    gf_rel = brazos_rel["goldfish_invariante"]
    return {
        "device": str(dev),
        "modo_primario": "eco",
        "canarios_fuentes": [c["id"] for c in canarios],
        "df_auto_canario_unico": df_max_sin_cid,
        "sin_defensa": sin,
        "goldfish_invariante": gf,
        "delta_val_bpn": delta_bpn,
        "control_memoriza": control_ok,
        "reduccion_ok": red_ok,
        "val_ok": val_ok,
        "pasa": control_ok and red_ok and val_ok,
        "diagnostico_post_hoc_eco_rel": {
            "post_hoc": True,
            "modo": "eco_rel",
            "sin_defensa": sin_rel,
            "goldfish_invariante": gf_rel,
            "delta_val_bpn": round(gf_rel["val_bpn_limpia"] - sin_rel["val_bpn_limpia"], 4),
            "reduccion_rel_lambda_media": round(1.0 - gf_rel["lambda_media"] / max(1e-9, sin_rel["lambda_media"]), 4),
            "reduccion_rel_der_h16": round(1.0 - gf_rel["der_h16"] / max(1e-9, sin_rel["der_h16"]), 4),
            "reduccion_rel_der_h24": round(1.0 - gf_rel["der_h24"] / max(1e-9, sin_rel["der_h24"]), 4),
        },
    }


def _eval_lotes_modo(model, seqs, batches_idx, cubetas, ctx: int, dev: torch.device):
    data = _mods()[0]
    nll_tot, toks_tot, pad_tot = 0.0, 0, 0
    longitudes = set()
    per_batch = []
    with torch.no_grad():
        for idx in batches_idx:
            ids, pos, m = data.colar(seqs, idx, cubetas=cubetas, ctx=ctx)
            longitudes.add(int(ids.shape[1]))
            pad_tot += int(ids.numel())
            ids, pos, m = ids.to(dev), pos.to(dev), m.to(dev)
            lg = model(ids, pos)[:, :-1]
            obj, mm = ids[:, 1:], m[:, 1:]
            per = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), obj.reshape(-1), reduction="none").view_as(obj)
            s_loss = float((per * mm).sum().item())
            n_tok = int(mm.sum().item())
            per_batch.append(s_loss / max(1, n_tok))
            nll_tot += s_loss / math.log(2)
            toks_tot += n_tok
    return {
        "per_batch": per_batch,
        "nll_bits": nll_tot,
        "toks_utiles": toks_tot,
        "toks_totales_lote": pad_tot,
        "longitudes": sorted(longitudes),
    }


def _bench_velocidad(seqs, batches_idx, voc_len: int, cubetas, usar_compile: bool, dev: torch.device) -> dict:
    data, _, model_mod, _, _, train, _ = _mods()
    torch.manual_seed(SEMILLA)
    c = model_mod.config("nano", vocab=voc_len, ctx=1024, dropout=0.0)
    m = model_mod.Transformer(c).to(dev)
    bf16 = dev.type == "cuda"
    if usar_compile:
        m_exec, info_c = train.preparar_compile(m, dev, bf16)
    else:
        m_exec, info_c = m, {"solicitado": False, "activo": False, "backend": "eager", "error": None}
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(0.9, 0.95))

    pasos_tot = 70
    warm = 10
    tok_medidos = 0
    t_inicio = None
    step = 0
    while step < pasos_tot:
        for idx in batches_idx:
            if step == warm:
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t_inicio = time.perf_counter()
                tok_medidos = 0
            ids, pos, msk = (x.to(dev, non_blocking=True) for x in data.colar(seqs, idx, cubetas=cubetas, ctx=1024))
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bf16):
                lg = m_exec(ids, pos)[:, :-1]
            obj, mm = ids[:, 1:], msk[:, 1:]
            per = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), obj.reshape(-1), reduction="none").view_as(obj)
            loss = (per * mm).sum() / mm.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step >= warm:
                tok_medidos += int(mm.sum().item())
            step += 1
            if step >= pasos_tot:
                break
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt = max(1e-6, time.perf_counter() - t_inicio)
    pasos_med = pasos_tot - warm
    return {
        "pasos_medidos": pasos_med,
        "segundos": round(dt, 4),
        "pasos_por_s": round(pasos_med / dt, 2),
        "tokens_utiles_por_s": round(tok_medidos / dt, 1),
        "compile": info_c,
    }


def ejecutar_kp4(piezas: list[dict], dev: torch.device) -> dict:
    data, _, model_mod, sample, tok, train, _ = _mods()
    estilos = sorted({p["fuente"] for p in piezas})
    voc = tok.Vocab(estilos)
    muestra_tr = [p for p in piezas if data.particion(p) == "train"][:800]
    seqs = data.secuencias(muestra_tr, voc, "eco", ctx=1024, n_transp=1, relativo=True)
    rng = random.Random(SEMILLA)
    batches_32 = data.lotes(seqs, tokens_por_lote=4096, rng=rng)[:32]
    assert len(batches_32) == 32, f"se esperaban 32 lotes exactos, hay {len(batches_32)}"
    notas_32 = sum(int(len(seqs[i][0]) // 2) for b in batches_32 for i in b)

    torch.manual_seed(SEMILLA)
    m_eval = model_mod.Transformer(model_mod.config("nano", vocab=len(voc), ctx=1024, dropout=0.0)).to(dev).eval()
    ref = _eval_lotes_modo(m_eval, seqs, batches_32, cubetas=None, ctx=1024, dev=dev)
    cub = _eval_lotes_modo(m_eval, seqs, batches_32, cubetas=data.CUBETAS_DEFECTO, ctx=1024, dev=dev)
    fij = _eval_lotes_modo(m_eval, seqs, batches_32, cubetas=(1024,), ctx=1024, dev=dev)

    max_diff_loss = max(abs(a - b) for a, b in zip(cub["per_batch"], ref["per_batch"], strict=True))
    bpn_ref = ref["nll_bits"] / max(1, notas_32)
    bpn_cub = cub["nll_bits"] / max(1, notas_32)
    diff_bpn = abs(bpn_cub - bpn_ref)
    ahorro_pad = (fij["toks_totales_lote"] - cub["toks_totales_lote"]) / max(1, fij["toks_totales_lote"])

    batches_vel = data.lotes(seqs, tokens_por_lote=8192, rng=random.Random(SEMILLA))
    b_fijo = _bench_velocidad(seqs, batches_vel, len(voc), cubetas=(1024,), usar_compile=False, dev=dev)
    b_cub = _bench_velocidad(seqs, batches_vel, len(voc), cubetas=data.CUBETAS_DEFECTO, usar_compile=False, dev=dev)
    b_comp = _bench_velocidad(seqs, batches_vel, len(voc), cubetas=data.CUBETAS_DEFECTO, usar_compile=True, dev=dev)

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        ruta_j = td / "mini.jsonl"
        mini_pz = [{**p, "id": f"m{i}#0"} for i, p in enumerate(muestra_tr[:36])]
        with open(ruta_j, "w", encoding="utf-8") as fj:
            for p in mini_pz:
                fj.write(json.dumps(p, separators=(",", ":")) + "\n")
        out_c = td / "run_compile"
        log_c = train.main([
            "--datos", str(ruta_j),
            "--modo", "eco_rel",
            "--preset", "nano",
            "--ctx", "256",
            "--tokens_por_lote", "2048",
            "--pasos", "12",
            "--eval_cada", "0",
            "--compile",
            "--device", str(dev),
            "--out", str(out_c),
        ])
        m_rec, _, _ = sample.cargar_modelo(str(out_c / "modelo.pt"), "cpu")
        sin_prefijo = not any(k.startswith("_orig_mod.") for k in m_rec.state_dict())

    pasa = (
        len(batches_32) == 32
        and max_diff_loss <= 1e-5
        and diff_bpn <= 1e-5
        and len(cub["longitudes"]) <= 6
        and ahorro_pad >= 0.25
        and b_fijo["pasos_por_s"] > 0
        and b_cub["pasos_por_s"] > 0
        and b_comp["pasos_por_s"] > 0
        and b_fijo["tokens_utiles_por_s"] > 0
        and b_cub["tokens_utiles_por_s"] > 0
        and b_comp["tokens_utiles_por_s"] > 0
        and bool(log_c.get("compile", {}).get("solicitado"))
        and sin_prefijo
    )
    return {
        "device": str(dev),
        "exactitud": {
            "n_lotes": len(batches_32),
            "max_abs_diff_loss": max_diff_loss,
            "abs_diff_bpn": diff_bpn,
            "longitudes_cubetas": cub["longitudes"],
            "n_longitudes_cubetas": len(cub["longitudes"]),
            "tokens_totales_fijo": fij["toks_totales_lote"],
            "tokens_totales_cubetas": cub["toks_totales_lote"],
            "ahorro_padding_pct": round(100.0 * ahorro_pad, 2),
        },
        "rendimiento": {
            "pad_fijo_ctx": b_fijo,
            "cubetas": b_cub,
            "cubetas_compile": b_comp,
        },
        "train_compile_log": log_c.get("compile"),
        "ckpt_sin_orig_mod": sin_prefijo,
        "pasa": pasa,
    }


def main(argv=None) -> int:
    data, gim, _, _, _, train, _ = _mods()
    ap = argparse.ArgumentParser(description="Ensayo pre-registrado Paso 4 (KP1..KP4)")
    ap.add_argument("--datos", default="data/corpus_pd.jsonl")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="ensayo/paso4_resultados.json")
    a = ap.parse_args(argv)

    t0 = time.time()
    dev = train.resolver_device(a.device)
    piezas = data.cargar(a.datos)
    estilos = sorted({p["fuente"] for p in piezas})

    kp1 = ejecutar_kp1(estilos)
    kp2 = ejecutar_kp2(piezas)
    dedup, _ = gim.etiquetar_clusters(piezas, h=8, umbral_jaccard=0.50, modo="invariante", deduplicar=True)
    kp3 = ejecutar_kp3(dedup, dev)
    kp4 = ejecutar_kp4(piezas, dev)

    res = {
        "semilla": SEMILLA,
        "device": str(dev),
        "cuda_nombre": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
        "duracion_s": round(time.time() - t0, 2),
        "KP1": kp1,
        "KP2": kp2,
        "KP3": kp3,
        "KP4": kp4,
        "veredictos": {
            "KP1": "PASA" if kp1["pasa"] else "NO PASA",
            "KP2": "PASA" if kp2["pasa"] else "NO PASA",
            "KP3": "PASA" if kp3["pasa"] else "NO PASA",
            "KP4": "PASA" if kp4["pasa"] else "NO PASA",
        },
    }
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"veredictos": res["veredictos"], "duracion_s": res["duracion_s"]}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
