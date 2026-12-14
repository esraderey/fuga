"""Pruebas deterministas y ligeras del Paso 5: cierre RFC-FUGA-3 y Cadena Final v2."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import pickle
import random

import numpy as np
import pytest

from fuga import ech, gim
from fuga.data import colar
from fuga.interprete import ESTILOS, interpretar
from fuga.smc import _clonar_dec
from fuga.tokenizer import Decodificador, Vocab, codificar
from fuga.train import main as entrenar_main
from test_fuga import pieza_sintetica

RAIZ = pathlib.Path(__file__).resolve().parents[1]


def _cargar_script(nombre: str, rel: str | None = None):
    ruta = RAIZ / (rel or f"scripts/{nombre}.py")
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pieza_melodica(semilla: int, compases: int = 12, fuente: str = "folk", partes: int = 1, base_pitch: int = 60) -> dict:
    rnd = random.Random(semilla)
    pasos = [rnd.choice((-4, -3, -2, -1, 1, 2, 3, 4, 5)) for _ in range(16)]
    durs = (6, 9, 12, 3, 6, 12)
    notas = []
    pit = base_pitch + (semilla % 5)
    for b in range(compases):
        t_bar = b * 48
        cur = 0
        idx_d = 0
        while cur < 42:
            d = durs[(b + idx_d + semilla) % len(durs)]
            if cur + d > 48:
                break
            for p in range(partes):
                pit_p = max(42, min(88, pit + (12 if p % 2 == 0 else 0)))
                notas.append((t_bar + cur, d, pit_p, p))
            pit = max(48, min(78, pit + pasos[(b * 3 + idx_d) % len(pasos)]))
            cur += d + 3
            idx_d += 1
    return {
        "id": f"{fuente}_{semilla}#0",
        "fuente": fuente,
        "tpq": 12,
        "compases": [b * 48 for b in range(compases)],
        "tonica": semilla % 12,
        "modo": "major" if semilla % 2 == 0 else "minor",
        "tempo": 100.0 + (semilla % 4) * 5.0,
        "partes": partes,
        "notas": sorted(notas),
    }


def test_ajustar_referencia_bloques_y_escala_sin_oom():
    rng = np.random.default_rng(20261214)
    X_chico = rng.normal(size=(64, 24))
    aj = ech.ajustar_referencia(X_chico, k=5)

    Z = (X_chico - aj.media) / aj.escala
    diff = Z[:, None, :] - Z[None, :, :]
    d2_ref = np.sum(diff * diff, axis=-1) + np.eye(64) * 1e18
    part_ref = np.partition(d2_ref, kth=4, axis=1)[:, :5]
    knn_ref = np.sqrt(np.maximum(part_ref, 0.0)).mean(axis=1)
    assert np.allclose(aj.dist_ref_knn, knn_ref, atol=1e-10)

    X_grande = rng.normal(size=(1500, 24))
    aj_g = ech.ajustar_referencia(X_grande, k=5)
    assert aj_g.dist_ref_knn.shape == (1500,)
    assert np.all(np.isfinite(aj_g.dist_ref_knn))
    assert len(aj_g.gammas) == 4 and all(g > 0 for g in aj_g.gammas)


def test_kad_forma_estratificado_mitiga_sesgo_y_respalda_unitarios():
    rng = np.random.default_rng(7)
    folk_ref = [_pieza_melodica(i, compases=16, fuente="folk", partes=1) for i in range(18)]
    poli_ref = [_pieza_melodica(100 + i, compases=16, fuente="poli", partes=2) for i in range(18)]
    piezas_ref = folk_ref + poli_ref

    # Emula mezcla con distinto perfil entre estratos para comprobar reduccion de sesgo entre proporciones
    X_ref = np.vstack([
        rng.normal(loc=0.0, scale=0.25, size=(18, 24)),
        rng.normal(loc=4.0, scale=0.25, size=(18, 24)),
    ])
    ref_global = ech.ajustar_referencia(X_ref, k=5)
    ref_est = ech.ajustar_referencia_estratificada(piezas_ref, vectores_ref=X_ref, k=5, min_piezas=12)
    assert ("folk", "media", "monofonica") in ref_est.por_estrato
    assert ("poli", "media", "polifonica") in ref_est.por_estrato

    # Evaluacion con 4 folk + 14 poli (cambio de proporciones respecto a 50/50) y validacion aparte de estrato unitario
    eval_pz = (
        [_pieza_melodica(200 + i, compases=16, fuente="folk", partes=1) for i in range(4)]
        + [_pieza_melodica(300 + i, compases=16, fuente="poli", partes=2) for i in range(14)]
    )
    X_eval = np.vstack([
        rng.normal(loc=0.0, scale=0.25, size=(4, 24)),
        rng.normal(loc=4.0, scale=0.25, size=(14, 24)),
    ])
    mmd_sin, _ = ech.mmd2_rbf(X_ref, X_eval, ajuste=ref_global, n_perm=0)
    res_kad = ech.kad_forma_estratificado(eval_pz, ref_est, vectores_eval=X_eval, n_perm=40, n_boot=40, semilla=1)
    assert res_kad["kad_mmd2"] < 0.25 * mmd_sin
    assert res_kad["ic95"][0] <= res_kad["kad_mmd2"] <= res_kad["ic95"][1]
    assert res_kad["p_valor"] is not None and 0.0 < res_kad["p_valor"] <= 1.0
    assert len(res_kad["ic95"]) == 2 and res_kad["n_estratos_activos"] == 2

    eval_unit = eval_pz + [_pieza_melodica(400, compases=16, fuente="rara", partes=1)]
    X_unit = np.vstack([X_eval, rng.normal(loc=0.0, scale=0.25, size=(1, 24))])
    res_unit = ech.kad_forma_estratificado(eval_unit, ref_est, vectores_eval=X_unit, n_perm=20, n_boot=20, semilla=2)
    assert np.isfinite(res_unit["kad_mmd2"]) and res_unit["n_eval"] == len(eval_unit)
    assert res_unit["ic95"][0] <= res_unit["kad_mmd2"] <= res_unit["ic95"][1]

    # Discrimina por_estrato vs por_estructura cuando dos fuentes comparten textura monofonica
    coro_ref = [_pieza_melodica(500 + i, compases=16, fuente="coro_mono", partes=1) for i in range(18)]
    folk_ref2 = [_pieza_melodica(600 + i, compases=16, fuente="folk_mono", partes=1) for i in range(18)]
    X_misma_tex = np.vstack([
        rng.normal(loc=0.0, scale=0.25, size=(18, 24)),
        rng.normal(loc=4.0, scale=0.25, size=(18, 24)),
    ])
    ref_misma = ech.ajustar_referencia_estratificada(coro_ref + folk_ref2, vectores_ref=X_misma_tex, k=5, min_piezas=12)
    eval_misma = coro_ref[:3] + folk_ref2[:15]
    X_eval_misma = np.vstack([
        rng.normal(loc=0.0, scale=0.25, size=(3, 24)),
        rng.normal(loc=4.0, scale=0.25, size=(15, 24)),
    ])
    res_misma = ech.kad_forma_estratificado(eval_misma, ref_misma, vectores_eval=X_eval_misma, n_perm=20, n_boot=20, semilla=3)
    assert "coro_mono|media|monofonica" in res_misma["por_estrato"] and res_misma["kad_mmd2"] < 0.05
    assert res_misma["ic95"][0] <= res_misma["kad_mmd2"] <= res_misma["ic95"][1]

    # Diagnostico direccional sobre perturbacion seccional y puntaje_anomalia_estratificado
    X_mal = X_eval.copy()
    X_mal[:, 5:8] += 5.0
    diag = ech.diagnostico_horizontes(X_mal, ref_global)
    assert diag["dominante"] in ("local", "frase", "seccional")
    assert set(diag["por_vista"]) == {"A", "B", "H"}
    sc_ok = ech.puntaje_anomalia_estratificado(eval_pz, ref_est, vectores=X_eval)
    sc_mal = ech.puntaje_anomalia_estratificado(eval_pz, ref_est, vectores=X_mal)
    assert float(np.median(sc_mal)) > float(np.median(sc_ok))


def test_coherencia_doble_salida_y_compases_largos():
    from dataclasses import replace

    from fuga.tokenizer import compases_de

    pz = _pieza_melodica(15, compases=8, fuente="palestrina", partes=2)
    # Alarga el tercer compas a > MAX_POS (240 ticks) para verificar alineacion de compases sin corte asimetrico
    shift = 240 - 48
    pz_larga = {
        **pz,
        "compases": [0, 48, 96] + [144 + shift + k * 48 for k in range(5)],
        "notas": [(on + (shift if on >= 144 else 0), dur, pit, part) for on, dur, pit, part in pz["notas"]],
    }

    inis_c, largos_c = compases_de(pz_larga)
    assert len(inis_c) > len(pz_larga["compases"])
    it_sin_rit = interpretar(
        pz_larga["notas"],
        inis_c,
        largos_c,
        tempo_bpm=pz_larga["tempo"],
        estilo=replace(ESTILOS["romantico"], rit_final=0.0),
        semilla=3,
    )
    ej_sin_rit = ech.pieza_desde_interpretacion(it_sin_rit, inis_c, largos_c, pieza_id="ej0", fuente="palestrina")
    coh_sin_rit = ech.coherencia_doble_salida(pz_larga, ej_sin_rit)
    assert coh_sin_rit["nota_f1"] >= 0.99
    assert coh_sin_rit["distancia_ech_rel"] <= 0.20

    it_rom = interpretar(pz_larga["notas"], inis_c, largos_c, tempo_bpm=pz_larga["tempo"], estilo=ESTILOS["romantico"], semilla=3)
    ej_rom = ech.pieza_desde_interpretacion(it_rom, inis_c, largos_c, pieza_id="ej", fuente="palestrina")
    coh_rom = ech.coherencia_doble_salida(pz_larga, ej_rom)
    coh_rom_tol = ech.coherencia_doble_salida(pz_larga, ej_rom, tol_onset_s=0.16)
    assert coh_rom["nota_f1"] >= 0.80 and coh_rom_tol["nota_f1"] >= 0.99

    pz_rota = ech.destruir(pz_larga, "D3", semilla=9)
    coh_d3 = ech.coherencia_doble_salida(pz_larga, pz_rota)
    assert coh_d3["nota_f1"] <= 0.30


def test_goldfish_crudo_vs_invariante_bajo_transposiciones():
    pz = _pieza_melodica(21, compases=12, fuente="test_gf", partes=1)
    copias = []
    for dt in (-4, -3, -2, -1, 1, 2, 3, 4):
        copias.append({
            **pz,
            "id": f"c_{dt}#0",
            "cluster_id": "cl_can_unico",
            "tempo": pz["tempo"] * (1.15 if dt % 2 == 0 else 0.85),
            "notas": [(on, dur, pit + dt, part) for on, dur, pit, part in pz["notas"]],
        })
    df_inv = gim.tabla_df_goldfish(copias, modo="invariante")
    df_crudo = gim.tabla_df_goldfish(copias, modo="crudo")

    mascaras_inv = [
        frozenset(gim.ataques_goldfish_pieza(p, k=2, df_max=3, sal="sal-gf", df_tabla=df_inv, modo="invariante"))
        for p in copias
    ]
    mascaras_crudo = [
        frozenset(gim.ataques_goldfish_pieza(p, k=2, df_max=3, sal="sal-gf", df_tabla=df_crudo, modo="crudo"))
        for p in copias
    ]
    assert len(mascaras_inv[0]) >= 3
    assert len(set(mascaras_inv)) == 1
    assert len(set(mascaras_crudo)) > 1
    assert len(frozenset.intersection(*mascaras_crudo)) < len(mascaras_inv[0])


def test_cruce_protegido_eu_ai_act_y_extraer_pdmx(tmp_path):
    pdmx = _cargar_script("extraer_pdmx")
    limpias = [_pieza_melodica(300 + i, compases=8, fuente="pdmx", partes=1) for i in range(6)]
    prot = {**_pieza_melodica(999, compases=12, fuente="lakh_prot", partes=1), "id": "comercial_0#0"}
    infiltrado = {
        **prot,
        "id": "infiltrado_0#0",
        "fuente": "pdmx",
        "licencia": "CC0",
        "tonica": (prot["tonica"] + 5) % 12,
        "tempo": prot["tempo"] * 1.25,
        "notas": [(on, dur, pit + 5, part) for on, dur, pit, part in prot["notas"]],
    }

    marcadas, stats_c = gim.cruzar_clusters_protegidos(limpias + [infiltrado], [prot], umbral_lambda=16, excluir=False)
    assert stats_c["n_marcadas_total"] == 1
    assert marcadas[-1]["sospechosa_protegida"] is True
    assert marcadas[-1]["match_protegido_id"] == "comercial_0#0"

    ent_jsonl = tmp_path / "cand.jsonl"
    prot_jsonl = tmp_path / "prot.jsonl"
    out_jsonl = tmp_path / "limpio.jsonl"
    eu_json = tmp_path / "eu.json"
    eu_md = tmp_path / "eu.md"
    with open(ent_jsonl, "w", encoding="utf-8") as f:
        for p in limpias + [infiltrado]:
            f.write(json.dumps({**p, "licencia": "Public Domain"}) + "\n")
    with open(prot_jsonl, "w", encoding="utf-8") as f:
        f.write(json.dumps(prot) + "\n")

    res = pdmx.ingerir_fuentes(
        [str(ent_jsonl)],
        str(out_jsonl),
        deduplicar=True,
        protegido=[str(prot_jsonl)],
        excluir_protegidos=True,
        umbral_lambda_protegido=16,
        resumen_eu_json=str(eu_json),
        resumen_eu_md=str(eu_md),
    )
    assert res["cruce_protegido"]["n_marcadas_total"] == 1
    assert res["n_conservadas"] == len(limpias)
    eu = json.loads(eu_json.read_text(encoding="utf-8"))
    assert eu["esquema"] == "eu_ai_act_gpai_training_summary_v1"
    assert eu["politica_derechos_autor"]["fuga_clusters_train_val_test"] == 0
    assert "## Desglose por origen" in eu_md.read_text(encoding="utf-8")


def test_decodificador_estilo_clonacion_smc_y_cache_train(tmp_path):
    voc = Vocab(["bach", "folk"])
    pz = _pieza_melodica(5, compases=8, fuente="bach", partes=1)
    c, _ = codificar(pz, voc, eco=True, relativo=True)
    dec = Decodificador(voc, eco=True, relativo=True)
    for tok_id in c.ids[:6]:
        dec.paso(tok_id)
    assert dec.estilo == "bach"
    clon = _clonar_dec(dec)
    assert clon.estilo == "bach"

    piezas = []
    for k in range(36):
        p = pieza_sintetica(semilla=k, compases=8)
        p["id"] = f"lib_{k}#0"
        piezas.append(p)
    ruta_datos = tmp_path / "mini.jsonl"
    ruta_datos.write_text("\n".join(json.dumps(p) for p in piezas) + "\n", encoding="utf-8")
    ruta_cache = tmp_path / "cache.pkl"

    entrenar_main([
        "--datos", str(ruta_datos), "--modo", "eco_rel", "--preset", "nano", "--ctx", "192",
        "--pasos", "2", "--eval_cada", "0", "--device", "cpu", "--tokens_por_lote", "384",
        "--hilos", "1", "--cache", str(ruta_cache), "--out", str(tmp_path / "r1"),
    ])
    with open(ruta_cache, "rb") as fc:
        assert len(pickle.load(fc)) == 3

    ev_mod = _cargar_script("evaluar_ckpts")
    with pytest.warns(RuntimeWarning, match="incompatible"):
        log2 = entrenar_main([
            "--datos", str(ruta_datos), "--modo", "eco_rel", "--preset", "nano", "--ctx", "192",
            "--pasos", "2", "--eval_cada", "0", "--device", "cpu", "--tokens_por_lote", "384",
            "--hilos", "1", "--cache", str(ruta_cache), "--goldfish_k", "4",
            "--goldfish_modo", "crudo", "--out", str(tmp_path / "r2"),
        ])
    assert log2["goldfish"]["modo"] == "crudo"
    with open(ruta_cache, "rb") as fc:
        carg = pickle.load(fc)
    assert len(carg) == 4 and carg[3]["goldfish_modo"] == "crudo"

    with pytest.warns(RuntimeWarning, match="incompatible"):
        entrenar_main([
            "--datos", str(ruta_datos), "--modo", "eco_rel", "--preset", "nano", "--ctx", "192",
            "--pasos", "2", "--eval_cada", "0", "--device", "cpu", "--tokens_por_lote", "384",
            "--hilos", "1", "--cache", str(ruta_cache), "--goldfish_k", "4",
            "--goldfish_modo", "crudo", "--goldfish_df_max", "1", "--out", str(tmp_path / "r3"),
        ])
    with open(ruta_cache, "rb") as fc:
        carg2 = pickle.load(fc)
    assert len(carg2) == 4 and carg2[3]["goldfish_df_max"] == 1 and carg2[3]["goldfish_sal"] == "fuga-gim-v1"

    # evaluar_ckpts carga cache de 4 elementos sin ValueError
    res_ev = ev_mod.evaluar([str(tmp_path / "r2" / "modelo.pt")], str(ruta_cache), str(tmp_path / "t.pkl"), str(ruta_datos), device="cpu")
    assert len(res_ev["evaluaciones"]) == 1
    _, _, m_col = colar(carg[0], [0])
    assert bool(m_col.any()) and any(seq[2] is not None for seq in carg[0])


def test_compuerta_rfc3_detecta_d7_y_gim_y_bloquea_export(tmp_path):
    am = _cargar_script("analizar_muestras")
    ex = _cargar_script("exportar_hf")

    tr = []
    for i in range(28):
        p = _pieza_melodica(50 + i, compases=16, fuente="folk" if i % 2 == 0 else "bach", partes=1 if i % 2 == 0 else 2)
        p["cluster_id"] = f"cl_tr_{i}"
        tr.append(p)
    te = []
    for i in range(6):
        p = _pieza_melodica(150 + i, compases=16, fuente="folk", partes=1)
        p["cluster_id"] = f"cl_te_{i}"
        te.append(p)
    buenas = [_pieza_melodica(250 + i, compases=16, fuente="folk" if i % 2 == 0 else "bach", partes=1 if i % 2 == 0 else 2) for i in range(4)]

    ok_res = am.evaluar_muestras_rfc3(buenas, tr, te, compases=16)
    assert ok_res["compuerta_rfc3"]["pasa"] is True
    assert am.es_bucle_d7(buenas[0], min_compases=12) is False

    lote_d7 = [ech.destruir(buenas[0], "D7", semilla=0), ech.destruir(buenas[1], "D7", semilla=1)]
    assert am.es_bucle_d7(lote_d7[0], min_compases=12) is True
    notas_tardias = [n for n in buenas[0]["notas"] if n[0] < 4 * 48] + [
        (4 * 48 + b * 48 + (b % 2) * 0 + off, 12, 60 + (b % 2) * 4 + k * 2, 0)
        for b in range(12)
        for k, off in enumerate((0, 24))
    ]
    bucle_tardio = {**buenas[0], "compases": [i * 48 for i in range(16)], "notas": sorted(notas_tardias)}
    assert am.es_bucle_d7(bucle_tardio, min_compases=12) is True
    res_d7 = am.evaluar_muestras_rfc3(lote_d7, tr, te, compases=16)
    assert res_d7["compuerta_rfc3"]["pasa"] is False and "bucle_d7" in res_d7["compuerta_rfc3"]["motivos_fallo"]

    copia_tr = {**tr[0], "id": "copia_tr#0", "notas": [[o, d, p + 5, v] for o, d, p, v in tr[0]["notas"]]}
    res_gim = am.evaluar_muestras_rfc3([copia_tr, buenas[1]], tr, te, compases=16)
    assert res_gim["compuerta_rfc3"]["pasa"] is False and "memorizacion_gim" in res_gim["compuerta_rfc3"]["motivos_fallo"]

    # Verifica bloqueo efectivo de exportar_hf --exigir_compuerta cuando analisis_muestras falla
    piezas = [{**pieza_sintetica(semilla=k, compases=8), "id": f"p{k}#0"} for k in range(36)]
    ruta_d = tmp_path / "d.jsonl"
    ruta_d.write_text("\n".join(json.dumps(p) for p in piezas) + "\n", encoding="utf-8")
    run_dir = tmp_path / "run"
    entrenar_main(["--datos", str(ruta_d), "--modo", "eco_rel", "--preset", "nano", "--ctx", "192",
                   "--pasos", "2", "--eval_cada", "0", "--device", "cpu", "--tokens_por_lote", "384",
                   "--hilos", "1", "--out", str(run_dir)])
    pytest.importorskip("safetensors")
    with pytest.raises(RuntimeError, match="requiere compuerta_rfc3"):
        ex.main(["--ckpt", str(run_dir / "modelo.pt"), "--run", str(run_dir), "--out", str(tmp_path / "hf_sin_an"), "--exigir_compuerta"])
    (run_dir / "analisis_muestras.json").write_text(json.dumps({
        "base_real": {"test_real_copia4": 0.0, "test_real_copia2": 0.0, "test_real_repeticion": 0.1, "test_real_en_escala": 0.9},
        "muestras": [{"muestra": 0, "notas": 10, "copia4": 0.0, "copia2": 0.0, "en_escala": 0.9, "repeticion": 0.1, "modo": "major"}],
    }), encoding="utf-8")
    with pytest.raises(RuntimeError, match="requiere compuerta_rfc3"):
        ex.main(["--ckpt", str(run_dir / "modelo.pt"), "--run", str(run_dir), "--out", str(tmp_path / "hf_sin_clave"), "--exigir_compuerta"])
    (run_dir / "analisis_muestras.json").write_text(json.dumps({
        "base_real": {"test_real_copia4": 0.0, "test_real_copia2": 0.0, "test_real_repeticion": 0.1, "test_real_en_escala": 0.9},
        "muestras": [{"muestra": 0, "notas": 10, "copia4": 0.0, "copia2": 0.0, "en_escala": 0.9, "repeticion": 0.1, "modo": "major"}],
        "compuerta_rfc3": {"pasa": False, "motivos_fallo": ["bucle_d7"]},
    }), encoding="utf-8")
    with pytest.raises(RuntimeError, match="compuerta RFC-FUGA-3 rechazada"):
        ex.main(["--ckpt", str(run_dir / "modelo.pt"), "--run", str(run_dir), "--out", str(tmp_path / "hf"), "--exigir_compuerta"])


def test_runpod_lanzar_ensayo_paso5_sin_red():
    lz = _cargar_script("lanzar", "scripts/runpod/lanzar.py")
    spec = lz.especificacion(
        "NVIDIA L40S",
        "SECURE",
        "7ab7fced",
        plan="ensayo_paso5",
        max_horas=1,
        bundle_hf="corridas/ensayo_paso5/codigo.tar.gz",
        bundle_sha256="abc123",
    )
    assert spec["env"]["FUGA_PLAN"] == "ensayo_paso5"
    assert spec["env"]["FUGA_BUNDLE_HF"] == "corridas/ensayo_paso5/codigo.tar.gz"
    assert spec["env"]["FUGA_BUNDLE_SHA256"] == "abc123"
    assert "FUGA_BUNDLE_HF" in lz.ARRANQUE

    class _CliStub:
        def __init__(self):
            self.detenidos = []

        def pod(self, _pid):
            return {"status": "RUNNING", "cost": 1.09}

        def detener(self, pid):
            self.detenidos.append(pid)

    cli = _CliStub()
    reloj = iter([0.0, 50.0, 200.0])
    res_ok = lz.vigilar(
        cli,
        "pod1",
        creado=0.0,
        max_horas=1.0,
        cada_s=25,
        leer=lambda: {"cadena.log": "", "arranque.log": "### 2026-12-14 ENSAYO PASO 5 TERMINADO"},
        dormir=lambda _s: None,
        ahora=lambda: next(reloj, 300.0),
        decir=lambda _m: None,
    )
    assert res_ok == "ok" and cli.detenidos == ["pod1"]
