"""Pruebas unitarias y de integración para RFC-FUGA-3 (fuga.ech, fuga.gim, veto SMC y ensayo)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import mido
import numpy as np

from fuga.ech import (
    ajustar_referencia,
    bootstrap_delta_auc,
    compresibilidad_global,
    costes_horizontes,
    destruir,
    espectro_ech,
    extraer_vistas,
    mmd2_rbf,
    perfil_lags_ssm,
    puntaje_anomalia,
    transformar_invariante,
)
from fuga.gim import (
    agrupar_duplicados,
    auditar_memorizacion,
    coincidencia_maxima,
    construir_indice,
    secuencia_invariante,
    veto_gim_smc,
)
from fuga.model import ConfigModelo, Transformer
from fuga.smc import generar_smc
from fuga.tokenizer import Decodificador, Vocab, compases_de


def _pieza_periodica(semilla: int = 0, compases: int = 24, tempo: float = 120.0) -> dict:
    notas = []
    motivo = [(0, 6, 60, 0), (6, 6, 64, 0), (12, 12, 67, 0), (24, 6, 65, 0), (30, 6, 64, 0), (36, 12, 62, 0)]
    bajo = [(0, 24, 48, 1), (24, 24, 55, 1)]
    desp_ciclo = (0, 2, 4, 0)
    for b in range(compases):
        d = desp_ciclo[(b // 2 + semilla) % 4]
        for on, dur, p, v in motivo + bajo:
            notas.append((b * 48 + on, dur, p + d, v))
    return {
        "id": f"orig_{semilla}#0",
        "tpq": 12,
        "tempo": tempo,
        "compases": [b * 48 for b in range(compases)],
        "notas": notas,
    }


def _cargar_ensayo():
    ruta = Path(__file__).resolve().parents[1] / "scripts" / "ensayo_rfc3.py"
    spec = importlib.util.spec_from_file_location("ensayo_rfc3", ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_costes_horizontes_monotonia():
    p = _pieza_periodica(compases=24)
    va, vb, vh = extraer_vistas(p)
    for seq in (va, vb, vh):
        c = costes_horizontes(seq)
        assert len(c) == 8
        assert all(c[i] >= c[i + 1] - 1e-12 for i in range(len(c) - 1))
        assert c[0] > c[-1]


def test_invariancias_vistas_t1_t2_t3_t5_t6():
    p = _pieza_periodica(compases=24)
    va0, vb0, vh0 = extraer_vistas(p)
    for t in ("T1", "T2", "T3", "T6"):
        pt = transformar_invariante(p, t, semilla=7)
        vat, vbt, vht = extraer_vistas(pt)
        assert (vat, vbt, vht) == (va0, vb0, vh0), f"falló invariancia exacta en {t}"

    # T5 introduce microtiempo continuo ±10 ms; el espectro y vistas deben permanecer casi idénticos
    p5 = transformar_invariante(p, "T5", semilla=11)
    va5, vb5, vh5 = extraer_vistas(p5)
    assert va5 == va0
    assert vb5 == vb0
    assert sum(1 for a, b in zip(vh0, vh5, strict=True) if a == b) >= 0.9 * len(vh0)


def test_destructores_d1_a_d7_y_punto_ciego_ssm():
    p_a = _pieza_periodica(semilla=0, compases=24)
    p_b = _pieza_periodica(semilla=3, compases=24)
    ech_orig = espectro_ech(p_a)
    c64_orig = compresibilidad_global(p_a)
    assert len(ech_orig) == 24 and len(c64_orig) == 3

    for d in ("D1", "D2", "D3", "D4", "D5", "D6", "D7"):
        pd = destruir(p_a, d, semilla=5, pareja=p_b)
        assert pd["id"].endswith(f"::{d}")
        assert len(pd["notas"]) > 0

    # D7 (repetición degenerada de 4 compases) colapsa C(∞) por debajo de la pieza real mientras infla SSM-lag
    p_d7 = destruir(p_a, "D7", semilla=5)
    ech_d7 = espectro_ech(p_d7)
    ssm_orig = perfil_lags_ssm(p_a)
    ssm_d7 = perfil_lags_ssm(p_d7)
    assert ech_d7[7] < ech_orig[7]
    assert ssm_d7[2] >= ssm_orig[2]  # lag=4 es 1.0 en repetición periódica de 4 compases


def test_estadisticos_mmd2_knn_y_bootstrap():
    ref = np.vstack([espectro_ech(_pieza_periodica(semilla=i, compases=24)) for i in range(12)])
    aj = ajustar_referencia(ref, k=3)
    igual = np.vstack([espectro_ech(transformar_invariante(_pieza_periodica(semilla=i, compases=24), "T1", i)) for i in range(6)])
    destr = np.vstack([espectro_ech(destruir(_pieza_periodica(semilla=i, compases=24), "D1", i)) for i in range(6)])

    s_ig = puntaje_anomalia(igual, aj, k=3)
    s_de = puntaje_anomalia(destr, aj, k=3)
    assert s_de.mean() > s_ig.mean()

    mmd_ig, p_ig = mmd2_rbf(ref[:6], igual, ajuste=aj, n_perm=50, semilla=1)
    mmd_de, p_de = mmd2_rbf(ref[:6], destr, ajuste=aj, n_perm=50, semilla=1)
    assert mmd_de > mmd_ig
    assert p_ig is not None and p_de is not None and p_de < p_ig

    boot = bootstrap_delta_auc(
        [0.1] * 8,
        [0.9] * 8,
        [0.5, 0.6, 0.5, 0.6, 0.5, 0.6, 0.5, 0.6],
        [0.3, 0.4, 0.3, 0.4, 0.3, 0.4, 0.3, 0.4],
        n_boot=200,
    )
    assert boot["delta_auc"] > 0.5 and boot["ic95"][0] > 0.3


def test_gim_coincidencia_bajo_transposicion_y_tempo():
    base = _pieza_periodica(semilla=1, compases=16, tempo=110.0)
    otra = _pieza_periodica(semilla=9, compases=16, tempo=95.0)
    otra["notas"] = [(o, d, p + (i % 7), v) for i, (o, d, p, v) in enumerate(otra["notas"])]
    indice = construir_indice([base, otra], k_gram=4)

    copia = {
        **base,
        "id": "copia_transpuesta#0",
        "tempo": 148.5,
        "notas": [(o, d, p + 5, v) for o, d, p, v in base["notas"]],
    }
    res = coincidencia_maxima(copia, indice)
    assert res["longitud_max"] >= 12
    assert res["origen_match"] == "orig_1"
    assert res["df_origen_match"] >= 1


def test_gim_agrupar_duplicados_invariante_vs_crudo():
    p1 = _pieza_periodica(semilla=2, compases=12, tempo=100.0)
    p2 = {
        **p1,
        "id": "orig_2#transp",
        "tempo": 135.0,
        "notas": [(o, d, p + 7, v) for o, d, p, v in p1["notas"]],
    }
    p3 = _pieza_periodica(semilla=4, compases=12, tempo=100.0)
    p3["notas"] = [(o, d, 40 + ((i * 5) % 29), v) for i, (o, d, _, v) in enumerate(p3["notas"])]

    inv = agrupar_duplicados([p1, p2, p3], h=8, umbral_jaccard=0.5, modo="invariante")
    crudo = agrupar_duplicados([p1, p2, p3], h=8, umbral_jaccard=0.5, modo="crudo")
    assert inv["n_clusters_multi"] == 1
    assert inv["clusters"][0] == ["orig_2#0", "orig_2#transp"]
    assert crudo["n_clusters_multi"] == 0


def test_gim_auditoria_nulo_humano_y_err():
    corpus = [_pieza_periodica(semilla=i, compases=16) for i in range(4)]
    indice = construir_indice(corpus, k_gram=4)
    nulo = []
    for k in range(4):
        p = _pieza_periodica(semilla=10 + k, compases=16)
        p["id"] = f"humano_{k}#0"
        p["notas"] = [(o, d, 45 + ((i * 7 + k * 3) % 24), v) for i, (o, d, _, v) in enumerate(p["notas"])]
        nulo.append(p)
    muestras = [
        {**corpus[0], "id": "copia_gen", "notas": [(o, d, p + 3, v) for o, d, p, v in corpus[0]["notas"]]},
        nulo[0],
    ]
    aud = auditar_memorizacion(muestras, indice, humano_nulo=nulo, umbrales=(6, 8, 10, 12))
    assert aud["h_star"] in (6, 8, 10, 12)
    assert len(aud["alertas"]) >= 1
    assert any(a["id"] == "copia_gen" for a in aud["alertas"])


def test_veto_gim_smc_integracion_y_midi(tmp_path):
    voc = Vocab(["camara"])
    cfg = ConfigModelo(vocab=len(voc), d=32, capas=1, cabezas=2, cabezas_kv=1, ffn=64, ctx=256)
    modelo = Transformer(cfg)
    corpus = [_pieza_periodica(semilla=i, compases=8) for i in range(3)]
    indice = construir_indice(corpus, k_gram=4)
    veto = veto_gim_smc(indice, voc, h=8)

    res_smc = generar_smc(
        modelo,
        voc,
        eco=False,
        max_compases=4,
        particulas=2,
        temperatura=1.0,
        semilla=123,
        max_tokens=160,
        restriccion=veto,
    )
    assert res_smc.particulas_vivas >= 1
    assert len(res_smc.dec.segs) >= 1
    assert isinstance(res_smc.dec.notas(), list)

    # Comprobar enmascaramiento activo en veto_gim_smc sobre 8-grama transpuesto (+3 st) y fallback seguro
    p_mem = {
        "id": "mem#0",
        "tpq": 12,
        "tempo": 120.0,
        "compases": [0, 48, 96],
        "notas": [
            (i * 12, 12, pitch, 0)
            for i, pitch in enumerate((60, 62, 64, 65, 67, 69, 71, 72, 74, 76, 77, 79))
        ],
    }
    idx_mem = construir_indice([p_mem], k_gram=4)
    veto_mem = veto_gim_smc(idx_mem, voc, h=8)

    dec_mem = Decodificador(voc, eco=False)
    tokens_prefijo = [
        "<bos>", "STY_camara", "KEY_0_major", "TEMPO_8",
        "BAR", "BL_48", "PART_0",
        "POS_0", "PITCH_63", "DUR_3",
        "POS_12", "PITCH_65", "DUR_3",
        "POS_24", "PITCH_67", "DUR_3",
        "POS_36", "PITCH_68", "DUR_3",
        "BAR", "BL_48", "PART_0",
        "POS_0", "PITCH_70", "DUR_3",
        "POS_12", "PITCH_72", "DUR_3",
        "POS_24", "PITCH_74", "DUR_3",
        "POS_36", "PITCH_75", "DUR_3",
        "BAR", "BL_48", "PART_0", "POS_0",
    ]
    for s_tok in tokens_prefijo:
        dec_mem.paso(voc[s_tok])
    assert dec_mem.fase == "pos"
    assert veto_mem(dec_mem, [voc["PITCH_77"], voc["PITCH_61"]]) == [voc["PITCH_61"]]
    assert veto_mem(dec_mem, [voc["PITCH_77"], voc["PITCH_77"]]) == [voc["PITCH_77"], voc["PITCH_77"]]

    # Verificar ronda completa desde archivo MIDI vía scripts/ensayo_rfc3.py
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    for _ in range(12):
        for p in (60, 62, 64, 67):
            tr.append(mido.Message("note_on", note=p, velocity=80, time=0))
            tr.append(mido.Message("note_off", note=p, velocity=0, time=240))
    ruta_mid = tmp_path / "prueba.mid"
    mid.save(ruta_mid)

    ens = _cargar_ensayo()
    pieza_mid = ens.cargar_midi_como_pieza(ruta_mid)
    assert len(pieza_mid["notas"]) == 48
    assert len(compases_de(pieza_mid)[0]) >= 4
    assert len(secuencia_invariante(pieza_mid)) >= 40
