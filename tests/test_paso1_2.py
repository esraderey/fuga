"""Tests de Paso 1 y Paso 2: export HF, Z-Space en mejor checkpoint, prefill en bloque, FluidSynth y SMC."""
import importlib.util
import json
import math
import os
import pathlib
import stat
import sys

import numpy as np
import pytest
import torch

from fuga.interprete import main as interprete_main
from fuga.model import Transformer, config
from fuga.render import (
    a_audio_eventos_fluidsynth,
    a_audio_fluidsynth,
    buscar_fluidsynth,
    midi_a_audio_fluidsynth,
)
from fuga.sample import generar
from fuga.sample import main as sample_main
from fuga.smc import expandir_plan, generar_smc
from fuga.smc import main as smc_main
from fuga.tokenizer import Vocab
from fuga.train import main as train_main
from test_fuga import pieza_sintetica
from test_train import _args, _corpus

RAIZ = pathlib.Path(__file__).resolve().parents[1]


def _cargar_script(nombre: str):
    ruta = RAIZ / "scripts" / f"{nombre}.py"
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_export_hf_exige_torch_2_4(tmp_path):
    datos = _corpus(tmp_path)
    train_main(_args(datos, tmp_path / "run", "--guardar_mejor"))
    exportar = _cargar_script("exportar_hf")
    out = exportar.main([
        "--ckpt", str(tmp_path / "run" / "modelo_mejor.pt"),
        "--run", str(tmp_path / "run"),
        "--out", str(tmp_path / "hf"),
        "--datos", datos,
    ])
    reqs = (pathlib.Path(out) / "requirements.txt").read_text(encoding="utf-8").splitlines()
    assert "torch>=2.4" in reqs


def test_zspace_registra_mejor_checkpoint_fuera_de_multiplo(tmp_path):
    datos = _corpus(tmp_path)
    run = tmp_path / "run"
    log = train_main(_args(
        datos, run, "--pasos", "5", "--eval_cada", "3", "--guardar_cada", "2", "--guardar_mejor", "--zspace_mejor"
    ))
    pasos_z = [v["paso"] for v in log["zspace"]["versiones"]]
    assert log["mejor"]["paso"] == 3
    assert pasos_z == [2, 3, 4, 5]
    assert len(pasos_z) == len(set(pasos_z))
    vz = _cargar_script("verificar_zspace").verificar(str(run))
    assert vz["exacto_modelo_mejor.pt"] is True
    assert vz["exacto_modelo.pt"] is True

    run2 = tmp_path / "run2"
    log2 = train_main(_args(
        datos, run2, "--pasos", "5", "--eval_cada", "5", "--guardar_cada", "2", "--guardar_mejor", "--zspace_mejor"
    ))
    pasos_z2 = [v["paso"] for v in log2["zspace"]["versiones"]]
    assert pasos_z2 == [2, 4, 5]

    run3 = tmp_path / "run3"
    log3 = train_main(_args(datos, run3, "--pasos", "5", "--eval_cada", "3", "--guardar_cada", "2", "--guardar_mejor"))
    pasos_z3 = [v["paso"] for v in log3["zspace"]["versiones"]]
    assert pasos_z3 == [2, 4, 5]


def test_atencion_prefill_con_cache_previa_y_eje_compas():
    torch.manual_seed(0)
    m = Transformer(config("nano", vocab=80)).eval()
    ids = torch.randint(0, 80, (1, 18))
    tok = torch.arange(18)[None]
    pos = torch.stack([tok, tok // 4], 1)
    with torch.no_grad():
        ref = m(ids, pos)[0]
        caches = [{} for _ in m.bloques]
        y0 = m(ids[:, :7], pos[:, :, :7], caches)[0]
        y1 = m(ids[:, 7:13], pos[:, :, 7:13], caches)[0]
        y2 = torch.stack([m(ids[:, t:t + 1], pos[:, :, t:t + 1], caches)[0, -1] for t in range(13, 18)])
        inc = torch.cat([y0, y1, y2], dim=0)
        assert torch.allclose(inc, ref, atol=1e-4)
        with pytest.raises(ValueError, match="incompatible"):
            m.bloques[0].att(
                torch.zeros(1, 5, m.c.d),
                (m.cos[pos[:, :, :5]], m.sin[pos[:, :, :5]]),
                mascara=torch.ones(3, 3, dtype=torch.bool),
            )


def _generar_referencia_paso_a_paso(model, voc, eco, prefijo_ids, max_tokens, max_compases,
                                    temperatura=1.0, top_p=0.95, sesgo_eco=0.0, semilla=0,
                                    relativo=False, fantasma=False):
    from fuga.tokenizer import Decodificador
    g = torch.Generator().manual_seed(semilla)
    dev = next(model.parameters()).device
    dec = Decodificador(voc, eco, relativo, fantasma)
    caches = [{} for _ in model.bloques]
    forzados = list(prefijo_ids or [])
    ids_eco = {voc["ECO"], voc["ECOR"]}
    t = 0
    lg = None
    emitidos = []
    while not dec.fin and t < max_tokens:
        perm = dec.permitidos()
        if not perm:
            break
        if forzados:
            i = forzados.pop(0)
        elif len(perm) == 1:
            i = perm[0]
        elif t == 0:
            i = voc["<bos>"]
        else:
            x = lg / max(temperatura, 1e-4)
            mask = torch.full_like(x, float("-inf"))
            mask[perm] = 0.0
            x = x + mask
            if sesgo_eco:
                for j in ids_eco & set(perm):
                    x[j] += sesgo_eco
            p = torch.softmax(x, -1)
            if top_p < 1.0:
                ps, orden = p.sort(descending=True)
                corte = (ps.cumsum(-1) - ps) > top_p
                ps[corte] = 0
                p = torch.zeros_like(p).scatter(0, orden, ps)
            i = int(torch.multinomial(p / p.sum(), 1, generator=g))
            if i == voc["BAR"] and dec.bar + 1 >= max_compases:
                i = voc["<eos>"]
        dec.paso(i)
        emitidos.append(i)
        pos = torch.tensor([[[t], [dec.bar + 1]]], device=dev)
        lg = model(torch.tensor([[i]], device=dev), pos, caches)[0, -1].float().cpu()
        t += 1
    return dec, emitidos


def test_sample_prefill_reduce_forwards_y_conserva_salida():
    from fuga.tokenizer import codificar
    voc = Vocab(["sint"])
    pz = pieza_sintetica(2, compases=6)
    cod, _ = codificar(pz, voc, eco=True, b1=3)
    pref = cod.ids[:-1]

    torch.manual_seed(0)
    m = Transformer(config("nano", vocab=len(voc))).eval()
    tamanos_forward = []
    orig_forward = m.forward

    def contando(ids, pos=None, caches=None):
        tamanos_forward.append(int(ids.shape[1]))
        return orig_forward(ids, pos, caches)

    m.forward = contando
    dec_pref = generar(m, voc, True, prefijo_ids=pref, max_tokens=220, max_compases=6, semilla=3, sesgo_eco=1.5)
    assert tamanos_forward[0] == len(pref)
    assert len(tamanos_forward) < len(pref) + 160

    m.forward = orig_forward
    dec_ref, _ = _generar_referencia_paso_a_paso(
        m, voc, True, prefijo_ids=pref, max_tokens=220, max_compases=6, semilla=3, sesgo_eco=1.5
    )
    assert dec_pref.notas() == dec_ref.notas()
    assert dec_pref.segs == dec_ref.segs

    tamanos_forward.clear()
    m.forward = contando
    dec_fant = generar(m, voc, True, max_tokens=260, max_compases=6, semilla=1, sesgo_eco=4.0, fantasma=True)
    m.forward = orig_forward
    dec_fant_ref, toks_fant = _generar_referencia_paso_a_paso(
        m, voc, True, prefijo_ids=None, max_tokens=260, max_compases=6, semilla=1, sesgo_eco=4.0, fantasma=True
    )
    assert dec_fant.notas() == dec_fant_ref.notas()
    assert max(tamanos_forward) >= 2
    assert len(tamanos_forward) < len(toks_fant)


def _crear_fake_fluidsynth(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    log_json = tmp_path / "fs_llamadas.json"
    script_py = tmp_path / "fake_fs.py"
    script_py.write_text(
        "\n".join([
            "import json, math, sys, wave, numpy as np",
            "args = sys.argv[1:]",
            "if args and args[0] == '--fail':",
            "    sys.stderr.write('error simulado')",
            "    sys.exit(2)",
            "out = args[args.index('-F') + 1]",
            "sr = int(args[args.index('-r') + 1])",
            f"log_path = {str(log_json)!r}",
            "prev = json.loads(open(log_path, encoding='utf-8').read()) if __import__('os').path.exists(log_path) else []",
            "prev.append(args)",
            "open(log_path, 'w', encoding='utf-8').write(json.dumps(prev))",
            "t = np.arange(sr // 2) / sr",
            "sig = (0.4 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)",
            "stereo = np.stack([sig, 0.5 * sig], axis=1)",
            "pcm = (np.clip(stereo, -1, 1) * 32767).astype('<i2')",
            "with wave.open(out, 'wb') as w:",
            "    w.setnchannels(2)",
            "    w.setsampwidth(2)",
            "    w.setframerate(sr)",
            "    w.writeframes(pcm.tobytes())",
        ]),
        encoding="utf-8",
    )
    if os.name == "nt":
        wrapper = tmp_path / "fake_fs.cmd"
        wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{script_py}" %*\r\n', encoding="utf-8")
        wrapper_fail = tmp_path / "fake_fs_fail.cmd"
        wrapper_fail.write_text(f'@echo off\r\n"{sys.executable}" "{script_py}" --fail %*\r\n', encoding="utf-8")
    else:
        wrapper = tmp_path / "fake_fs.sh"
        wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script_py}" "$@"\n', encoding="utf-8")
        wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)
        wrapper_fail = tmp_path / "fake_fs_fail.sh"
        wrapper_fail.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script_py}" --fail "$@"\n', encoding="utf-8")
        wrapper_fail.chmod(wrapper_fail.stat().st_mode | stat.S_IXUSR)
    return wrapper, wrapper_fail


def test_fluidsynth_backend_hermetico_cli_y_local(tmp_path, monkeypatch):
    wrapper, wrapper_fail = _crear_fake_fluidsynth(tmp_path)
    sf = tmp_path / "falso.sf3"
    sf.write_bytes(b"SF3_DUMMY")

    assert buscar_fluidsynth(str(wrapper)) == str(wrapper)
    monkeypatch.setenv("FUGA_FLUIDSYNTH", str(wrapper))
    assert buscar_fluidsynth() == str(wrapper)
    monkeypatch.delenv("FUGA_FLUIDSYNTH", raising=False)

    notas = [(0, 12, 60, 0), (12, 12, 64, 1)]
    y1 = a_audio_fluidsynth(notas, str(sf), ejecutable=str(wrapper))
    y2 = a_audio_eventos_fluidsynth([(0.0, 0.5, 60, 90, 0)], str(sf), ejecutable=str(wrapper))
    for y in (y1, y2):
        assert y.dtype == np.float32
        assert abs(float(np.abs(y).max()) - 0.9) < 1e-4

    llamadas = json.loads((tmp_path / "fs_llamadas.json").read_text(encoding="utf-8"))
    assert len(llamadas) == 2
    assert "-ni" in llamadas[0] and "synth.reverb.active=0" in llamadas[0]
    assert "synth.reverb.active=1" in llamadas[1]

    with pytest.raises(FileNotFoundError, match="SoundFont"):
        midi_a_audio_fluidsynth(str(sf), str(tmp_path / "no_existe.sf3"), ejecutable=str(wrapper))
    with pytest.raises(FileNotFoundError, match="fluidsynth"):
        buscar_fluidsynth(str(tmp_path / "no_existe_fs"))
    with pytest.raises(RuntimeError, match="error simulado"):
        a_audio_fluidsynth(notas, str(sf), ejecutable=str(wrapper_fail))

    datos = _corpus(tmp_path)
    train_main(_args(datos, tmp_path / "run"))
    out_s = tmp_path / "muestras_s"
    sample_main([
        "--ckpt", str(tmp_path / "run" / "modelo.pt"),
        "--n", "1", "--compases", "3", "--wav", "--interpretar", "neutro",
        "--soundfont", str(sf), "--fluidsynth", str(wrapper), "--out", str(out_s),
    ])
    assert (out_s / "muestra_00.wav").exists() and (out_s / "muestra_00_neutro.wav").exists()

    out_i = tmp_path / "muestras_i"
    interprete_main([
        "--datos", datos, "--indice", "0", "--estilo", "romantico",
        "--wav", "--soundfont", str(sf), "--fluidsynth", str(wrapper), "--out", str(out_i),
    ])
    wavs_i = list(out_i.glob("*.wav"))
    assert len(wavs_i) == 2

    sf_real = RAIZ / "data" / "fma_e1" / "tools" / "soundfont" / "MuseScore_General.sf3"
    if sf_real.is_file():
        fs_real = buscar_fluidsynth()
        y_real = a_audio_eventos_fluidsynth(
            [(0.0, 0.5, 60, 90, 0), (0.0, 0.5, 64, 80, 1), (0.5, 0.5, 67, 85, 0)],
            str(sf_real),
            ejecutable=fs_real,
        )
        assert y_real.dtype == np.float32
        assert 0.89 < float(np.abs(y_real).max()) <= 0.9 + 1e-5
        assert float(np.sqrt(np.mean(y_real ** 2))) > 0.01


def test_smc_una_particula_sin_plan_equivale_a_generar():
    voc = Vocab(["sint"])
    torch.manual_seed(0)
    m = Transformer(config("nano", vocab=len(voc))).eval()
    for sem in (0, 1, 2):
        ref = generar(m, voc, True, max_tokens=220, max_compases=4, semilla=sem, sesgo_eco=1.0)
        res = generar_smc(m, voc, True, particulas=1, plan="", max_tokens=220, max_compases=4,
                          semilla=sem, sesgo_eco=1.0)
        assert res.dec.notas() == ref.notas()
        assert res.dec.segs == ref.segs
        assert abs(res.log_z) < 1e-9
        assert res.reamuestreos == 0


def test_smc_plan_aaba_cumple_longitud_repeticion_y_contraste():
    voc = Vocab(["sint"])
    torch.manual_seed(1)
    m = Transformer(config("nano", vocab=len(voc))).eval()
    res = generar_smc(
        m, voc, True, particulas=6, plan="AABA", compases_seccion=2, exacto=True,
        max_tokens=900, temperatura=1.0, top_p=0.95, cadencia_final=True, semilla=0,
    )
    dec = res.dec
    assert dec.fin is True
    assert dec.bar + 1 == 8
    assert all(any(seg.values()) for seg in dec.segs)
    for sub in (0, 1):
        b0 = dec.segs[sub]
        b2 = dec.segs[2 + sub]
        b6 = dec.segs[6 + sub]
        for q, s0 in b0.items():
            if s0:
                assert b2.get(q) == s0
                assert b6.get(q) == s0
    assert dec.segs[4] != dec.segs[0] or dec.segs[5] != dec.segs[1]

    res_var = generar_smc(
        m, voc, True, particulas=4, plan="AA'BA", compases_seccion=1,
        max_tokens=600, cadencia_final=True, semilla=2,
    )
    assert res_var.dec.fin is True and res_var.dec.bar + 1 == 4
    assert all(any(seg.values()) for seg in res_var.dec.segs)

    with pytest.raises(ValueError, match="inválido"):
        expandir_plan("A1B")


def test_smc_pesos_log_z_y_muestreo_proporcional():
    voc = Vocab(["sint"])
    torch.manual_seed(3)
    m = Transformer(config("nano", vocab=len(voc))).eval()

    def solo_mitad_superior(dec, cand):
        if dec.bar == 0 and dec.fase == "pos":
            altas = [i for i in cand if int(voc.itos[i][6:]) >= 64]
            if altas:
                return altas
        return cand

    res1 = generar_smc(
        m, voc, True, particulas=1, plan="AA", compases_seccion=1, exacto=True,
        max_tokens=400, restriccion=solo_mitad_superior, semilla=0,
    )
    assert math.isfinite(res1.log_z) and res1.log_z < 0.0
    assert all(p >= 64 for _, _, p, _ in res1.dec.notas())

    indices = set()
    for sem in range(12):
        r = generar_smc(
            m, voc, True, particulas=4, plan="ABA", compases_seccion=1,
            max_tokens=500, densidad_objetivo=4.0, sigma_densidad=2.0, semilla=sem,
        )
        assert r.pesos[r.indice] > 0.0
        assert math.isclose(sum(r.pesos), 1.0, rel_tol=1e-6)
        indices.add(r.indice)
    assert len(indices) >= 2


def test_smc_cli_end_to_end(tmp_path):
    datos = _corpus(tmp_path)
    train_main(_args(datos, tmp_path / "run"))
    out = tmp_path / "smc_out"
    resumen = smc_main([
        "--ckpt", str(tmp_path / "run" / "modelo.pt"),
        "--n", "2", "--particulas", "4", "--plan", "ABA", "--compases_seccion", "2",
        "--wav", "--interpretar", "neutro", "--out", str(out),
    ])
    assert len(resumen) == 2
    for k, fila in enumerate(resumen):
        assert fila["plan"] == "ABA"
        assert fila["particulas"] == 4
        assert fila["compases"] == 6
        assert (out / f"muestra_{k:02d}.mid").exists()
        assert (out / f"muestra_{k:02d}.wav").exists()
        assert (out / f"muestra_{k:02d}_neutro.mid").exists()
        assert (out / f"muestra_{k:02d}_neutro.wav").exists()
    assert (out / "resumen.json").exists()
