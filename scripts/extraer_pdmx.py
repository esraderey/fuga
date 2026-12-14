"""Ingestión de corpus PDMX / MusicXML (.xml, .musicxml, .mxl) y MIDI (.mid) a JSONL de FUGA (TPQ=12).

Sin dependencia de `music21`: usa únicamente stdlib + `mido` + `fuga.ech` + `fuga.gim`.
Extrae programas General MIDI por parte, cambios de tonalidad por compás (`modulaciones`), filtra por
licencias permisivas (`CC0`, `Public Domain`, `PD`, rechazando NC/ND o no confirmadas) y estampa
`cluster_id` invariante (con opción `--deduplicar`) para particionar sin fugas en `fuga.data.particion`.

Uso:
  python scripts/extraer_pdmx.py --entrada data/pdmx --catalogo data/pdmx/PDMX.csv --deduplicar --out data/pdmx.jsonl
  python scripts/extraer_pdmx.py --entrada data/corpus_pd.jsonl --deduplicar --out data/corpus_pd_dedup.jsonl
"""
from __future__ import annotations

import argparse
import bisect
import csv
import importlib
import io
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

import mido

TPQ = 12
_RE_NUM = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")


def _fuga_mods():
    raiz = str(Path(__file__).resolve().parents[1])
    if raiz not in sys.path:
        sys.path.insert(0, raiz)
    return (
        importlib.import_module("fuga.ech"),
        importlib.import_module("fuga.gim"),
        importlib.import_module("fuga.tokenizer"),
    )


def _parse_float(txt: str) -> float | None:
    s = (txt or "").strip()
    return float(s) if _RE_NUM.match(s) else None


def _parse_int(txt: str) -> int | None:
    val = _parse_float(txt)
    return int(val) if val is not None else None

_STEP_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

_KEY_SIG_MAP = {
    "C": (0, "major"), "G": (7, "major"), "D": (2, "major"), "A": (9, "major"),
    "E": (4, "major"), "B": (11, "major"), "F#": (6, "major"), "C#": (1, "major"),
    "F": (5, "major"), "Bb": (10, "major"), "Eb": (3, "major"), "Ab": (8, "major"),
    "Db": (1, "major"), "Gb": (6, "major"), "Cb": (11, "major"),
    "Am": (9, "minor"), "Em": (4, "minor"), "Bm": (11, "minor"), "F#m": (6, "minor"),
    "C#m": (1, "minor"), "G#m": (8, "minor"), "D#m": (3, "minor"), "A#m": (10, "minor"),
    "Dm": (2, "minor"), "Gm": (7, "minor"), "Cm": (0, "minor"), "Fm": (5, "minor"),
    "Bbm": (10, "minor"), "Ebm": (3, "minor"), "Abm": (8, "minor"),
}

_GM_KEYWORDS: tuple[tuple[str, int], ...] = (
    ("harpsichord", 6),
    ("clavichord", 7),
    ("celesta", 8),
    ("organ", 19),
    ("accordion", 21),
    ("guitar", 24),
    ("harp", 46),
    ("timpani", 47),
    ("violin", 40),
    ("viola", 41),
    ("cello", 42),
    ("violoncello", 42),
    ("contrabass", 43),
    ("double bass", 43),
    ("string", 48),
    ("choir", 52),
    ("voice", 52),
    ("soprano", 52),
    ("alto", 52),
    ("tenor", 52),
    ("bass", 32),
    ("trumpet", 56),
    ("trombone", 57),
    ("tuba", 58),
    ("horn", 60),
    ("saxophone", 65),
    ("sax", 65),
    ("oboe", 68),
    ("english horn", 69),
    ("bassoon", 70),
    ("clarinet", 71),
    ("piccolo", 72),
    ("flute", 73),
    ("recorder", 74),
    ("piano", 0),
    ("keyboard", 0),
)

_RE_TOKENS_NEG = re.compile(r"\b(nc|nd|noncommercial|non-commercial|noderiv|no-deriv|noderivatives|all\s+rights\s+reserved)\b")
_RE_PERMISIVO = re.compile(
    r"(cc\s*-?\s*(?:0|zero)|public\s*-?\s*domain|publicdomain|creativecommons\.org/publicdomain/(zero|mark)|\bpdm?\b|\bpd-us\b|dominio\s+p[uú]blico)"
)


def es_licencia_permisiva(licencia: str | None) -> bool:
    """Acepta únicamente CC0 / Public Domain / PD explícitos y rechaza ausentes o con cláusulas NC/ND."""
    if not licencia:
        return False
    txt = str(licencia).strip().lower()
    if not txt:
        return False
    if _RE_TOKENS_NEG.search(txt):
        return False
    return bool(_RE_PERMISIVO.search(txt))


def programa_gm_de_nombre(nombre: str) -> int:
    """Mapea un nombre de instrumento o parte a un programa General MIDI (0..127)."""
    txt = (nombre or "").strip().lower()
    if not txt:
        return 0
    for clave, prog in _GM_KEYWORDS:
        if clave in txt:
            return prog
    return 0


def _tag(el: ET.Element) -> str:
    return el.tag.rsplit("}", 1)[-1]


def _hijos(el: ET.Element, nombre: str) -> list[ET.Element]:
    return [h for h in el if _tag(h) == nombre]


def _hijo(el: ET.Element, nombre: str) -> ET.Element | None:
    for h in el:
        if _tag(h) == nombre:
            return h
    return None


def _texto(el: ET.Element | None, defecto: str = "") -> str:
    if el is None or el.text is None:
        return defecto
    return el.text.strip()


def _fifths_a_tonica(fifths: int, modo_raw: str) -> tuple[int, str]:
    m_low = (modo_raw or "major").strip().lower()
    modo = "minor" if m_low in ("minor", "aeolian") else "major"
    if modo == "minor":
        ton = (fifths * 7 + 9) % 12
    else:
        ton = (fifths * 7) % 12
    return ton, modo


def _q(quarter_pos: Fraction | float) -> int:
    return int(round(float(quarter_pos) * TPQ))


def _asegurar_partwise(root: ET.Element) -> ET.Element:
    if _tag(root) != "score-timewise":
        return root
    pw = ET.Element("score-partwise")
    pl = _hijo(root, "part-list")
    if pl is not None:
        pw.append(pl)
    partes_map: dict[str, ET.Element] = {}
    for meas in _hijos(root, "measure"):
        m_num = meas.attrib.get("number", "1")
        for p in _hijos(meas, "part"):
            pid = p.attrib.get("id", "P1")
            if pid not in partes_map:
                pe = ET.Element("part", id=pid)
                partes_map[pid] = pe
                pw.append(pe)
            m_new = ET.Element("measure", number=m_num, **({k: v for k, v in meas.attrib.items() if k != "number"}))
            for ch in p:
                m_new.append(ch)
            partes_map[pid].append(m_new)
    return pw


def parsear_musicxml_bytes(datos: bytes, pieza_id: str, fuente: str = "pdmx") -> dict | None:
    """Convierte bytes XML de MusicXML (partwise o timewise) al formato FUGA a TPQ=12."""
    ech_mod, _, tok_mod = _fuga_mods()
    max_partes = tok_mod.MAX_PARTES
    root = ET.fromstring(datos)
    root = _asegurar_partwise(root)

    part_list = _hijo(root, "part-list")
    info_partes: dict[str, dict] = {}
    if part_list is not None:
        for sp in _hijos(part_list, "score-part"):
            pid = sp.attrib.get("id", "")
            nombre = _texto(_hijo(sp, "part-name"))
            inst_el = _hijo(sp, "score-instrument")
            if inst_el is not None:
                nombre = f"{nombre} {_texto(_hijo(inst_el, 'instrument-name'))}".strip()
            prog = programa_gm_de_nombre(nombre)
            es_perc = False
            midi_inst = _hijo(sp, "midi-instrument")
            if midi_inst is not None:
                ch_txt = _texto(_hijo(midi_inst, "midi-channel"))
                if ch_txt.isdigit() and int(ch_txt) == 10:
                    es_perc = True
                if _hijo(midi_inst, "midi-unpitched") is not None:
                    es_perc = True
                mp_val = _parse_int(_texto(_hijo(midi_inst, "midi-program")))
                if mp_val is not None:
                    prog = max(0, min(127, mp_val - 1))
            info_partes[pid] = {"prog": -1 if es_perc else prog, "perc": es_perc}

    partes_xml = _hijos(root, "part")
    if not partes_xml:
        return None

    # Pasada por compás alineado globalmente para conservar la rejilla métrica compartida
    n_compases = max(len(_hijos(p, "measure")) for p in partes_xml)
    if n_compases == 0:
        return None

    div_por_parte = [Fraction(1) for _ in partes_xml]
    time_sig_q = Fraction(4)
    tempo_bpm = 90.0
    tempo_fijado = False
    cambios_key: list[tuple[int, int, str]] = []
    notas_raw: list[tuple[Fraction, Fraction, int, int]] = []
    compases_ticks: list[int] = []

    programas: dict[int, int] = {}
    mapa_parte: dict[int, int] = {}
    sig_parte = 0
    for p_idx, p_el in enumerate(partes_xml):
        pid_attr = p_el.attrib.get("id", f"P{p_idx + 1}")
        meta = info_partes.get(pid_attr, {"prog": 0, "perc": False})
        if meta["perc"]:
            continue
        if sig_parte < max_partes:
            mapa_parte[p_idx] = sig_parte
            programas[sig_parte] = int(meta["prog"])
            sig_parte += 1

    # Ligaduras abiertas por (parte_fuga, pitch) -> (onset_q, dur_q)
    ligadas: dict[tuple[int, int], tuple[Fraction, Fraction]] = {}
    tick_global_q = Fraction(0)
    medidas_por_parte = [_hijos(p, "measure") for p in partes_xml]

    for m_idx in range(n_compases):
        tick_m = _q(tick_global_q)
        compases_ticks.append(tick_m)
        max_span_q = Fraction(0)
        ts_en_compas = False
        es_implicito = False

        for p_idx, medidas in enumerate(medidas_por_parte):
            if m_idx >= len(medidas):
                continue
            meas = medidas[m_idx]
            if meas.attrib.get("implicit", "").lower() == "yes":
                es_implicito = True
            cursor_q = Fraction(0)
            ult_on_q = Fraction(0)
            span_parte_q = Fraction(0)
            p_fuga = mapa_parte.get(p_idx)

            for el in meas:
                tag = _tag(el)
                if tag == "attributes":
                    div_el = _hijo(el, "divisions")
                    if div_el is not None:
                        val_div = _parse_int(_texto(div_el))
                        if val_div is not None and val_div > 0:
                            div_por_parte[p_idx] = Fraction(val_div)
                    ts_el = _hijo(el, "time")
                    if ts_el is not None:
                        b_txt = _texto(_hijo(ts_el, "beats"))
                        bt_txt = _texto(_hijo(ts_el, "beat-type"))
                        if b_txt.isdigit() and bt_txt.isdigit() and int(bt_txt) > 0:
                            time_sig_q = Fraction(4 * int(b_txt), int(bt_txt))
                            ts_en_compas = True
                    key_el = _hijo(el, "key")
                    if key_el is not None:
                        f_val = _parse_int(_texto(_hijo(key_el, "fifths")))
                        if f_val is not None:
                            ton_k, mod_k = _fifths_a_tonica(f_val, _texto(_hijo(key_el, "mode"), "major"))
                            if not cambios_key or cambios_key[-1][0] != tick_m:
                                cambios_key.append((tick_m, ton_k, mod_k))
                elif tag == "direction":
                    snd = _hijo(el, "sound")
                    if snd is not None and "tempo" in snd.attrib and not tempo_fijado:
                        t_val = _parse_float(snd.attrib["tempo"])
                        if t_val is not None:
                            tempo_bpm = max(20.0, min(300.0, t_val))
                            tempo_fijado = True
                    dt_el = _hijo(el, "direction-type")
                    if dt_el is not None and not tempo_fijado:
                        met = _hijo(dt_el, "metronome")
                        pm = _texto(_hijo(met, "per-minute")) if met is not None else ""
                        t_val = _parse_float(pm)
                        if t_val is not None:
                            tempo_bpm = max(20.0, min(300.0, t_val))
                            tempo_fijado = True
                elif tag == "sound" and "tempo" in el.attrib and not tempo_fijado:
                    t_val = _parse_float(el.attrib["tempo"])
                    if t_val is not None:
                        tempo_bpm = max(20.0, min(300.0, t_val))
                        tempo_fijado = True
                elif tag == "backup":
                    dur_txt = _texto(_hijo(el, "duration"))
                    if dur_txt:
                        cursor_q = max(Fraction(0), cursor_q - Fraction(int(float(dur_txt))) / div_por_parte[p_idx])
                elif tag == "forward":
                    dur_txt = _texto(_hijo(el, "duration"))
                    if dur_txt:
                        cursor_q += Fraction(int(float(dur_txt))) / div_por_parte[p_idx]
                        span_parte_q = max(span_parte_q, cursor_q)
                elif tag == "note":
                    if _hijo(el, "grace") is not None:
                        continue
                    dur_txt = _texto(_hijo(el, "duration"), "0")
                    dur_q = Fraction(max(0, int(float(dur_txt)))) / div_por_parte[p_idx]
                    es_acorde = _hijo(el, "chord") is not None
                    on_q = ult_on_q if es_acorde else cursor_q
                    if not es_acorde:
                        ult_on_q = cursor_q
                        cursor_q += dur_q
                    span_parte_q = max(span_parte_q, on_q + dur_q)

                    if p_fuga is None or _hijo(el, "rest") is not None:
                        continue
                    pitch_el = _hijo(el, "pitch")
                    if pitch_el is None:
                        continue
                    step = _texto(_hijo(pitch_el, "step"))
                    oct_txt = _texto(_hijo(pitch_el, "octave"))
                    if step not in _STEP_PC or not oct_txt:
                        continue
                    alter_txt = _texto(_hijo(pitch_el, "alter"), "0")
                    midi_p = 12 * (int(oct_txt) + 1) + _STEP_PC[step] + int(round(float(alter_txt)))
                    if not (0 <= midi_p <= 127):
                        continue

                    tie_types = {t.attrib.get("type", "") for t in _hijos(el, "tie")}
                    nots_el = _hijo(el, "notations")
                    if nots_el is not None:
                        tie_types |= {t.attrib.get("type", "") for t in _hijos(nots_el, "tied")}

                    clave_lig = (p_fuga, midi_p)
                    on_abs_q = tick_global_q + on_q
                    if "stop" in tie_types and clave_lig in ligadas:
                        on_orig_q, dur_acum_q = ligadas.pop(clave_lig)
                        if "start" in tie_types:
                            ligadas[clave_lig] = (on_orig_q, dur_acum_q + dur_q)
                        else:
                            notas_raw.append((on_orig_q, dur_acum_q + dur_q, midi_p, p_fuga))
                    elif "start" in tie_types:
                        ligadas[clave_lig] = (on_abs_q, dur_q)
                    else:
                        notas_raw.append((on_abs_q, dur_q, midi_p, p_fuga))

            max_span_q = max(max_span_q, span_parte_q)

        if es_implicito and Fraction(0) < max_span_q < time_sig_q:
            largo_m_q = max_span_q
        elif ts_en_compas or max_span_q == Fraction(0):
            largo_m_q = time_sig_q
        else:
            largo_m_q = max(time_sig_q, max_span_q)
        tick_global_q += largo_m_q

    for (p_fuga, midi_p), (on_orig_q, dur_acum_q) in ligadas.items():
        notas_raw.append((on_orig_q, dur_acum_q, midi_p, p_fuga))

    notas = sorted(
        ((_q(on_q), max(1, _q(dur_q)), int(p), int(part)) for on_q, dur_q, p, part in notas_raw),
        key=lambda x: (x[0], x[2], x[3]),
    )
    if len(notas) < 4:
        return None

    # Marco inicial y modulaciones seccionales
    if cambios_key:
        cambios_key.sort(key=lambda x: x[0])
        ton0, mod0 = cambios_key[0][1], cambios_key[0][2]
        mods = [[tk, ton, mod] for tk, ton, mod in cambios_key if tk > 0]
    else:
        pieza_tmp = {"tpq": TPQ, "tempo": tempo_bpm, "compases": compases_ticks, "notas": notas}
        ev_s, _ = ech_mod.a_segundos(pieza_tmp, max_compases=64)
        ton0, mod0 = ech_mod.estimar_tonica_kk(ev_s) if ev_s else (0, "major")
        mods = []

    partes_activas = sorted({part for *_, part in notas})
    progs_activos = {str(p): programas.get(p, 0) for p in partes_activas}
    res = {
        "id": pieza_id,
        "fuente": fuente,
        "tpq": TPQ,
        "compases": compases_ticks,
        "tonica": int(ton0),
        "modo": mod0,
        "tempo": round(float(tempo_bpm), 3),
        "partes": len(partes_activas),
        "programas": progs_activos,
        "notas": [list(n) for n in notas],
    }
    if mods:
        res["modulaciones"] = mods
    return res


def cargar_mxl_bytes(raw_bytes: bytes, pieza_id: str, fuente: str = "pdmx") -> dict | None:
    """Lee un archivo `.mxl` comprimido desde bytes en memoria y lo convierte a diccionario FUGA."""
    with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
        candidato = None
        if "META-INF/container.xml" in zf.namelist():
            cont = ET.fromstring(zf.read("META-INF/container.xml"))
            for rf in cont.iter():
                if _tag(rf) == "rootfile" and "full-path" in rf.attrib:
                    candidato = rf.attrib["full-path"]
                    break
        if not candidato or candidato not in zf.namelist():
            xmls = [
                n for n in sorted(zf.namelist())
                if n.lower().endswith((".xml", ".musicxml")) and not n.upper().startswith("META-INF/")
            ]
            if not xmls:
                raise ValueError(f"MXL sin archivo MusicXML interno: {pieza_id}")
            candidato = xmls[0]
        datos = zf.read(candidato)
    return parsear_musicxml_bytes(datos, pieza_id=pieza_id, fuente=fuente)


def cargar_musicxml(ruta: str | Path, pieza_id: str | None = None, fuente: str = "pdmx") -> dict | None:
    """Carga `.xml`, `.musicxml` o `.mxl` comprimido como diccionario FUGA a TPQ=12."""
    path = Path(ruta)
    pid = pieza_id or path.stem
    if path.suffix.lower() == ".mxl":
        return cargar_mxl_bytes(path.read_bytes(), pieza_id=pid, fuente=fuente)
    return parsear_musicxml_bytes(path.read_bytes(), pieza_id=pid, fuente=fuente)


def cargar_midi(ruta: str | Path, pieza_id: str | None = None, fuente: str = "pdmx") -> dict | None:
    """Carga un archivo `.mid`/`.midi` cuantizado a TPQ=12 con programas GM y cambios de tonalidad."""
    ech_mod, _, tok_mod = _fuga_mods()
    max_partes = tok_mod.MAX_PARTES
    path = Path(ruta)
    mid = mido.MidiFile(path)
    tpq_orig = max(1, int(mid.ticks_per_beat))
    escala = TPQ / float(tpq_orig)

    tempo_us = 500000
    tempo_fijado = False
    ts_eventos: list[tuple[int, int, int]] = []  # (tick_orig, num, den)
    ks_eventos: list[tuple[int, int, str]] = []  # (tick_orig, ton, modo)
    progs_clave: dict[tuple[int, int], int] = {}  # (track_o_canal_key) -> gm_prog
    activas: dict[tuple[int, int, int], int] = {}  # (track_idx, canal, pitch) -> tick_on
    notas_raw: list[tuple[int, int, int, tuple[int, int]]] = []
    max_tick = 0

    for t_idx, track in enumerate(mid.tracks):
        tick = 0
        for msg in track:
            tick += int(msg.time)
            if tick > max_tick:
                max_tick = tick
            if msg.type == "set_tempo" and not tempo_fijado:
                tempo_us = int(msg.tempo)
                tempo_fijado = True
            elif msg.type == "time_signature":
                ts_eventos.append((tick, max(1, int(msg.numerator)), max(1, int(msg.denominator))))
            elif msg.type == "key_signature" and msg.key in _KEY_SIG_MAP:
                ton_k, mod_k = _KEY_SIG_MAP[msg.key]
                ks_eventos.append((tick, ton_k, mod_k))
            elif msg.type == "program_change":
                ch = int(msg.channel)
                if ch != 9:
                    clave_p = (0 if ch > 0 else 1, ch if ch > 0 else t_idx)
                    progs_clave[clave_p] = max(0, min(127, int(msg.program)))
            elif msg.type == "note_on" and msg.velocity > 0:
                ch = int(getattr(msg, "channel", 0))
                if ch == 9:
                    continue
                clave_n = (t_idx, ch, int(msg.note))
                if clave_n in activas:
                    on_prev = activas.pop(clave_n)
                    clave_p = (0 if ch > 0 else 1, ch if ch > 0 else t_idx)
                    notas_raw.append((on_prev, max(1, tick - on_prev), int(msg.note), clave_p))
                activas[clave_n] = tick
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                ch = int(getattr(msg, "channel", 0))
                if ch == 9:
                    continue
                clave_n = (t_idx, ch, int(msg.note))
                if clave_n in activas:
                    on_prev = activas.pop(clave_n)
                    clave_p = (0 if ch > 0 else 1, ch if ch > 0 else t_idx)
                    notas_raw.append((on_prev, max(1, tick - on_prev), int(msg.note), clave_p))

    for (t_idx, ch, pitch), on_prev in activas.items():
        clave_p = (0 if ch > 0 else 1, ch if ch > 0 else t_idx)
        notas_raw.append((on_prev, max(1, max_tick - on_prev), pitch, clave_p))

    if not notas_raw:
        return None

    claves_orden = sorted({c for *_, c in notas_raw})[:max_partes]
    mapa_parte = {c: idx for idx, c in enumerate(claves_orden)}
    notas = sorted(
        (
            (
                int(round(on * escala)),
                max(1, int(round(dur * escala))),
                int(pitch),
                mapa_parte[cp],
            )
            for on, dur, pitch, cp in notas_raw
            if cp in mapa_parte and 0 <= pitch <= 127
        ),
        key=lambda x: (x[0], x[2], x[3]),
    )
    if len(notas) < 4:
        return None

    # Rejilla de compases respetando cambios de compás en TPQ=12
    fin_q = max(o + d for o, d, _, _ in notas)
    ts_q = sorted((int(round(tk * escala)), int(round(4 * TPQ * num / den))) for tk, num, den in ts_eventos)
    ts_q = [(max(0, tk), max(1, lar)) for tk, lar in ts_q]
    compases_ticks = [0]
    paso_cur = ts_q[0][1] if ts_q and ts_q[0][0] == 0 else 4 * TPQ
    ts_idx = 1 if (ts_q and ts_q[0][0] == 0) else 0
    while compases_ticks[-1] + paso_cur <= fin_q:
        sig_tk = compases_ticks[-1] + paso_cur
        while ts_idx < len(ts_q) and ts_q[ts_idx][0] <= sig_tk:
            paso_cur = ts_q[ts_idx][1]
            ts_idx += 1
        compases_ticks.append(sig_tk)

    bpm = round(60_000_000.0 / max(1, tempo_us), 3)
    if ks_eventos:
        ks_q = sorted((int(round(tk * escala)), ton, mod) for tk, ton, mod in ks_eventos)
        ton0, mod0 = ks_q[0][1], ks_q[0][2]
        mods_map: dict[int, tuple[int, str]] = {}
        for tk, ton, mod in ks_q:
            b_idx = max(0, bisect.bisect_right(compases_ticks, tk) - 1)
            tk_b = compases_ticks[b_idx]
            if tk_b > 0:
                mods_map[tk_b] = (ton, mod)
        mods = [[tk_b, ton, mod] for tk_b, (ton, mod) in sorted(mods_map.items())]
    else:
        pieza_tmp = {"tpq": TPQ, "tempo": bpm, "compases": compases_ticks, "notas": notas}
        ev_s, _ = ech_mod.a_segundos(pieza_tmp, max_compases=64)
        ton0, mod0 = ech_mod.estimar_tonica_kk(ev_s) if ev_s else (0, "major")
        mods = []

    progs = {str(idx): progs_clave.get(cp, 0) for cp, idx in mapa_parte.items()}
    res = {
        "id": pieza_id or path.stem,
        "fuente": fuente,
        "tpq": TPQ,
        "compases": compases_ticks,
        "tonica": int(ton0),
        "modo": mod0,
        "tempo": bpm,
        "partes": len(mapa_parte),
        "programas": progs,
        "notas": [list(n) for n in notas],
    }
    if mods:
        res["modulaciones"] = mods
    return res


def _leer_catalogo(ruta: Path) -> dict[str, dict]:
    """Lee un catálogo PDMX en CSV o JSONL indexando por ruta normalizada y nombre de archivo."""
    idx: dict[str, dict] = {}
    if ruta.suffix.lower() == ".jsonl":
        with open(ruta, encoding="utf-8") as f:
            filas = [json.loads(ln) for ln in f if ln.strip()]
    else:
        with open(ruta, encoding="utf-8", newline="") as f:
            filas = list(csv.DictReader(f))
    for fila in filas:
        rutas_val = [
            fila[k]
            for k in ("ruta", "mxl", "xml", "musicxml", "mid", "midi", "path", "file", "filename")
            if fila.get(k)
        ]
        lic_base = next(
            (fila[k] for k in ("licencia", "license", "licence", "rights", "copyright") if k in fila),
            "",
        )
        lic_url = str(fila.get("license_url") or "").strip()
        lic = f"{lic_base or ''} {lic_url}".strip()
        conflicto = str(fila.get("license_conflict", "")).strip().lower() in ("1", "true", "yes")
        if "subset:no_license_conflict" in fila and str(fila.get("subset:no_license_conflict", "")).strip():
            if str(fila.get("subset:no_license_conflict")).strip().lower() not in ("1", "true", "yes"):
                conflicto = True
        info = {
            "licencia": "" if conflicto else lic,
            "fuente": str(fila.get("fuente") or fila.get("source") or "").strip(),
            "id": str(fila.get("id") or "").strip(),
        }
        for ruta_val in rutas_val:
            norm = Path(ruta_val).as_posix().lstrip("./")
            idx[norm] = info
            idx[Path(norm).name] = info
        if info["id"]:
            idx[info["id"]] = info
    return idx


def _buscar_en_catalogo(catalogo: dict[str, dict], rel: str, nombre: str) -> dict | None:
    return catalogo.get(rel) or catalogo.get(nombre)


def _cargar_coleccion_simple(entradas: Sequence[str], fuente_defecto: str = "protegido") -> list[dict]:
    """Carga piezas de referencia (JSONL, MusicXML, MXL o MIDI) para cruce contra obras protegidas."""
    piezas: list[dict] = []
    exts = {".xml", ".musicxml", ".mxl", ".mid", ".midi"}
    for ent in entradas:
        p = Path(ent)
        rutas: list[tuple[Path, str]] = []
        if p.is_file():
            if p.suffix.lower() == ".jsonl":
                with open(p, encoding="utf-8") as f:
                    for ln in f:
                        if ln.strip():
                            piezas.append(json.loads(ln))
                continue
            if p.suffix.lower() in exts:
                rutas.append((p, p.name))
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and f.suffix.lower() in exts:
                    rutas.append((f, f.relative_to(p).as_posix()))
        for ruta, rel in rutas:
            ext = ruta.suffix.lower()
            pz = (
                cargar_midi(ruta, pieza_id=f"{rel}#0", fuente=fuente_defecto)
                if ext in (".mid", ".midi")
                else cargar_musicxml(ruta, pieza_id=f"{rel}#0", fuente=fuente_defecto)
            )
            if pz is not None:
                piezas.append(pz)
    return piezas


def ingerir_fuentes(
    entradas: list[str],
    out_jsonl: str,
    catalogo: str = "",
    fuente: str = "pdmx",
    deduplicar: bool = False,
    h_cluster: int = 8,
    umbral_jaccard: float = 0.5,
    limite: int = 0,
    exigir_licencia: bool = False,
    protegido: Sequence[str] | None = None,
    excluir_protegidos: bool = True,
    umbral_lambda_protegido: int = 16,
    resumen_eu_json: str = "",
    resumen_eu_md: str = "",
) -> dict:
    """Ingiere XML/MusicXML/MXL/MIDI o JSONL existente, filtra licencias, cruza protegidos y estampa `cluster_id`."""
    cat = _leer_catalogo(Path(catalogo)) if catalogo else None
    exigir = exigir_licencia or (cat is not None)

    archivos: list[tuple[Path, str]] = []
    piezas_brutas: list[dict] = []
    exts = {".xml", ".musicxml", ".mxl", ".mid", ".midi"}

    for ent in entradas:
        p = Path(ent)
        if p.is_file():
            if p.suffix.lower() == ".jsonl":
                with open(p, encoding="utf-8") as f:
                    for ln in f:
                        if ln.strip():
                            piezas_brutas.append(json.loads(ln))
            elif p.suffix.lower() in exts:
                archivos.append((p, p.name))
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and f.suffix.lower() in exts:
                    archivos.append((f, f.relative_to(p).as_posix()))

    rechazadas_licencia = 0
    errores: list[tuple[str, str]] = []
    descartadas_cortas = 0

    if cat is not None and piezas_brutas:
        filtradas: list[dict] = []
        for pz in piezas_brutas:
            pid = str(pz.get("id", ""))
            meta = cat.get(pid) or cat.get(pid.split("#")[0]) or cat.get(Path(pid.split("#")[0]).name)
            lic = meta["licencia"] if meta else str(pz.get("licencia", ""))
            if not es_licencia_permisiva(lic):
                rechazadas_licencia += 1
                continue
            filtradas.append({**pz, "licencia": lic})
        piezas_brutas = filtradas

    for ruta, rel in archivos:
        if limite and len(piezas_brutas) >= limite:
            break
        lic = ""
        fuente_pz = fuente
        pid = rel
        if cat is not None:
            meta = _buscar_en_catalogo(cat, rel, ruta.name)
            lic = meta["licencia"] if meta else ""
            if meta and meta["fuente"]:
                fuente_pz = meta["fuente"]
            if meta and meta["id"]:
                pid = meta["id"]
        if exigir and not es_licencia_permisiva(lic):
            rechazadas_licencia += 1
            continue
        try:
            ext = ruta.suffix.lower()
            if ext in (".mid", ".midi"):
                pz = cargar_midi(ruta, pieza_id=f"{pid}#0", fuente=fuente_pz)
            else:
                pz = cargar_musicxml(ruta, pieza_id=f"{pid}#0", fuente=fuente_pz)
        except Exception as exc:
            errores.append((rel, f"{type(exc).__name__}: {exc}"[:200]))
            continue
        if pz is None:
            descartadas_cortas += 1
            continue
        if lic:
            pz["licencia"] = lic
        piezas_brutas.append(pz)

    if limite and len(piezas_brutas) > limite:
        piezas_brutas = piezas_brutas[:limite]

    _, gim_mod, _ = _fuga_mods()
    n_brutas = len(piezas_brutas)
    cruce_protegido = None
    if protegido:
        piezas_prot = _cargar_coleccion_simple(protegido)
        piezas_brutas, cruce_protegido = gim_mod.cruzar_clusters_protegidos(
            piezas_brutas,
            piezas_prot,
            h=h_cluster,
            umbral_jaccard=umbral_jaccard,
            umbral_lambda=umbral_lambda_protegido,
            excluir=excluir_protegidos,
        )

    etiquetadas, stats_cl = gim_mod.etiquetar_clusters(
        piezas_brutas,
        h=h_cluster,
        umbral_jaccard=umbral_jaccard,
        modo="invariante",
        deduplicar=deduplicar,
    )

    out_path = Path(out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for pz in etiquetadas:
            f.write(json.dumps(pz, ensure_ascii=False, separators=(",", ":")) + "\n")

    resumen_ing = {
        "entrada_archivos": len(archivos),
        "piezas_ingeridas": n_brutas,
        "rechazadas_licencia": rechazadas_licencia,
        "descartadas_cortas": descartadas_cortas,
        "errores": errores,
        "deduplicado": bool(deduplicar),
        **stats_cl,
    }
    if cruce_protegido is not None:
        resumen_ing["cruce_protegido"] = cruce_protegido

    if resumen_eu_json or resumen_eu_md:
        resumen_eu = gim_mod.resumen_contenido_eu_ai_act(etiquetadas, estadisticas_ingestion=resumen_ing)
        if resumen_eu_json:
            p_eu = Path(resumen_eu_json)
            p_eu.parent.mkdir(parents=True, exist_ok=True)
            p_eu.write_text(json.dumps(resumen_eu, indent=2, ensure_ascii=False), encoding="utf-8")
        if resumen_eu_md:
            p_md = Path(resumen_eu_md)
            p_md.parent.mkdir(parents=True, exist_ok=True)
            p_md.write_text(gim_mod.formatear_resumen_eu_md(resumen_eu), encoding="utf-8")

    return resumen_ing


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Ingestión PDMX / MusicXML / MIDI sin fugas por clúster")
    ap.add_argument("--entrada", nargs="+", required=True, help="carpetas o archivos (.xml, .musicxml, .mxl, .mid, .jsonl)")
    ap.add_argument("--catalogo", default="", help="CSV o JSONL de metadatos con columna de licencia")
    ap.add_argument("--fuente", default="pdmx", help="etiqueta de estilo por defecto si no la fija el catálogo")
    ap.add_argument("--deduplicar", action="store_true", help="conserva solo la versión más completa de cada clúster")
    ap.add_argument("--h_cluster", type=int, default=8)
    ap.add_argument("--umbral_jaccard", type=float, default=0.5)
    ap.add_argument("--limite", type=int, default=0)
    ap.add_argument("--exigir_licencia", action="store_true")
    ap.add_argument("--protegido", nargs="*", default=[], help="referencias protegidas para cruce invariante PDMX x Lakh")
    ap.add_argument("--solo_marcar_protegidos", action="store_true", help="marca sospechosas sin excluirlas de la salida")
    ap.add_argument("--umbral_lambda_protegido", type=int, default=16)
    ap.add_argument("--resumen_eu_json", default="", help="ruta JSON para resumen publico EU AI Act")
    ap.add_argument("--resumen_eu_md", default="", help="ruta Markdown para resumen publico EU AI Act")
    ap.add_argument("--resumen", default="", help="ruta JSON opcional con estadísticas de ingestión")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    res = ingerir_fuentes(
        a.entrada,
        a.out,
        catalogo=a.catalogo,
        fuente=a.fuente,
        deduplicar=a.deduplicar,
        h_cluster=a.h_cluster,
        umbral_jaccard=a.umbral_jaccard,
        limite=a.limite,
        exigir_licencia=a.exigir_licencia,
        protegido=a.protegido or None,
        excluir_protegidos=not a.solo_marcar_protegidos,
        umbral_lambda_protegido=a.umbral_lambda_protegido,
        resumen_eu_json=a.resumen_eu_json,
        resumen_eu_md=a.resumen_eu_md,
    )
    if a.resumen:
        os.makedirs(os.path.dirname(a.resumen) or ".", exist_ok=True)
        with open(a.resumen, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps(res, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
