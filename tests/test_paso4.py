"""Pruebas unitarias y de integración del Paso 4: PDMX/MIDI, Tokenizador v2, cubetas, compile y Goldfish."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import zipfile
from pathlib import Path

import mido
import torch
import torch.nn.functional as F

from fuga.data import CUBETAS_DEFECTO, colar, largo_cubeta, particion, secuencias, trozos_eval
from fuga.gim import (
    ataques_goldfish_pieza,
    construir_indice,
    etiquetar_clusters,
    indices_ataques_goldfish,
    tabla_df_goldfish,
    veto_gim_smc,
)
from fuga.interprete import main as interprete_main
from fuga.model import Transformer, config
from fuga.render import a_midi, a_midi_eventos
from fuga.sample import cargar_modelo
from fuga.sample import main as sample_main
from fuga.smc import generar_smc
from fuga.tokenizer import Decodificador, Vocab, codificar, decodificar, segmentar
from fuga.train import main as train_main

RAIZ = Path(__file__).resolve().parents[1]


def _cargar_pdmx():
    spec = importlib.util.spec_from_file_location("extraer_pdmx", RAIZ / "scripts" / "extraer_pdmx.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pieza_modulada(semilla: int = 0) -> dict:
    notas = []
    # Compases 0..3 en Do mayor (tonica=0, desp=0), compases 4..7 en Fa mayor (tonica=5, desp=5),
    # compases 8..11 en La menor (tonica=9, desp=-3)
    mot_c = [(0, 12, 60), (12, 12, 62), (24, 6, 64), (30, 6, 65), (36, 12, 67)]
    mot_f = [(0, 12, 65), (12, 12, 67), (24, 6, 69), (30, 6, 70), (36, 12, 72)]
    mot_a = [(0, 12, 69), (12, 12, 71), (24, 6, 72), (30, 6, 74), (36, 12, 76)]
    for b in range(12):
        base = b * 48
        mot = mot_c if b < 4 else mot_f if b < 8 else mot_a
        shift = 2 if b in (1, 5, 9) else 0
        for o, d, pit in mot:
            notas.append((base + o, d, pit + shift, 0))
            notas.append((base + o, d, pit - 12 + shift, 1))
    return {
        "id": f"mod_{semilla}#0",
        "fuente": "sint",
        "tpq": 12,
        "compases": [b * 48 for b in range(12)],
        "tonica": 0,
        "modo": "major",
        "modulaciones": [[4 * 48, 5, "major"], [8 * 48, 9, "minor"]],
        "tempo": 100.0,
        "partes": 2,
        "programas": {0: 40, 1: 73},
        "notas": sorted(notas),
    }


def test_vocab_v02_bit_identico_y_extensiones_opt_in():
    estilos = ["bach", "mozart", "sint"]
    v_def = Vocab(estilos)
    v_exp = Vocab(estilos, instrumentos=False, modulaciones=False)
    assert v_def.itos == v_exp.itos
    assert v_def.stoi == v_exp.stoi
    assert v_def.instrumentos is False and v_def.modulaciones is False
    assert not any(tok.startswith("PROG_") for tok in v_def.itos)

    v_inst = Vocab(estilos, instrumentos=True, modulaciones=False)
    assert len(v_inst) == len(v_def) + 128
    assert v_inst.itos[: len(v_def)] == v_def.itos
    assert v_inst["PROG_0"] == len(v_def) and v_inst["PROG_127"] == len(v_def) + 127

    v_ambos = Vocab(estilos, instrumentos=True, modulaciones=True)
    assert len(v_ambos) == len(v_inst)
    assert v_ambos.instrumentos is True and v_ambos.modulaciones is True


def test_tokenizador_v2_instrumentos_ida_y_vuelta_y_midi(tmp_path):
    voc = Vocab(["sint"], instrumentos=True, modulaciones=False)
    pz = {
        "id": "inst#0",
        "fuente": "sint",
        "tpq": 12,
        "compases": [0, 48, 96],
        "tonica": 0,
        "modo": "major",
        "tempo": 120.0,
        "partes": 2,
        "programas": {0: 40, 1: 73},
        "notas": [
            (0, 12, 64, 0), (12, 12, 67, 0), (24, 12, 72, 0), (36, 12, 67, 0),
            (0, 24, 48, 1), (24, 24, 55, 1),
            (48, 12, 64, 0), (60, 12, 67, 0), (72, 12, 72, 0), (84, 12, 67, 0),
            (48, 24, 48, 1), (72, 24, 55, 1),
        ],
    }
    cod, _ = codificar(pz, voc, eco=True, relativo=False)
    toks = [voc.itos[i] for i in cod.ids]
    assert toks.count("PROG_40") == 1 and toks.count("PROG_73") == 1
    dec = decodificar(cod.ids, voc, eco=True, estricto=True, relativo=False)
    assert dec.fin is True
    assert dec.programas == {0: 40, 1: 73}
    assert dec.notas() == sorted(pz["notas"])

    # Verificar escritura MIDI con program_change en canales != 9 y percusión -1 en canal 9
    ruta_mid = tmp_path / "multi.mid"
    a_midi(dec.notas(), str(ruta_mid), programas=dec.programas)
    mf = mido.MidiFile(ruta_mid)
    progs_mid = [(m.channel, m.program) for tr in mf.tracks for m in tr if m.type == "program_change"]
    assert (0, 40) in progs_mid and (1, 73) in progs_mid
    assert all(ch != 9 for ch, _ in progs_mid)

    ruta_ev = tmp_path / "ev_perc.mid"
    a_midi_eventos([(0.0, 0.4, 60, 80, 0), (0.0, 0.2, 36, 90, 9)], str(ruta_ev), programas={0: 24, 9: -1})
    mf_ev = mido.MidiFile(ruta_ev)
    progs_ev = [(m.channel, m.program) for tr in mf_ev.tracks for m in tr if m.type == "program_change"]
    assert progs_ev == [(0, 24)]
    canales_notas = {m.channel for tr in mf_ev.tracks for m in tr if m.type == "note_on"}
    assert canales_notas == {0, 9}


def test_tokenizador_v2_modulaciones_seccionales_eco_y_relativo():
    voc_v2 = Vocab(["sint"], instrumentos=True, modulaciones=True)
    voc_v02 = Vocab(["sint"], instrumentos=False, modulaciones=False)
    pz = _pieza_modulada(0)
    _, segs_ref = segmentar(pz, t=0, relativo=False, modulaciones=True)
    esperado = sorted(
        (b * 48 + pos, dur, pit, p)
        for b, sb in enumerate(segs_ref)
        for p, seg in sb.items()
        for pos, pit, dur in seg
    )

    for eco in (False, True):
        for rel in (False, True):
            for fant in (False, True):
                cod, _ = codificar(pz, voc_v2, eco=eco, relativo=rel, fantasma=fant)
                toks = [voc_v2.itos[i] for i in cod.ids]
                assert "KEY_5_major" in toks and "KEY_9_minor" in toks
                dec = decodificar(cod.ids, voc_v2, eco=eco, estricto=True, relativo=rel, fantasma=fant)
                assert dec.fin is True
                assert dec.notas() == esperado
                assert dec.programas == {0: 40, 1: 73}
                assert dec.marcos[:4] == [(0, "major")] * 4
                assert dec.marcos[4:8] == [(5, "major")] * 4
                assert dec.marcos[8:12] == [(9, "minor")] * 4
                assert dec.desps[:4] == ([0] * 4)
                assert dec.desps[4:8] == ([5] * 4 if rel else [0] * 4)
                assert dec.desps[8:12] == ([-3] * 4 if rel else [0] * 4)

    # Trozos consecutivos con b0 > 0 (secuencias y trozos_eval) deben decodificarse estrictamente
    seqs = secuencias([pz], voc_v2, "eco", ctx=120, n_transp=1, relativo=True)
    assert len(seqs) >= 2
    for arr, _, _ in seqs:
        decodificar(arr.tolist(), voc_v2, eco=True, estricto=True, relativo=True)
    tev = trozos_eval([pz], voc_v2, ctx=140, relativo=True)
    assert len(tev["eco"]) >= 2

    # Gramática estricta rechaza KEY_* seccional cuando modulaciones=False o cuando aparece doble KEY_* en el mismo compás
    dec_no_mod = Decodificador(voc_v02, eco=True, relativo=True)
    for s in ("<bos>", "STY_sint", "KEY_0_major", "TEMPO_8", "BAR", "BL_48"):
        dec_no_mod.paso(voc_v02[s])
    assert voc_v02["KEY_5_major"] not in dec_no_mod.permitidos()

    dec_mod = Decodificador(voc_v2, eco=True, relativo=True)
    for s in ("<bos>", "STY_sint", "KEY_0_major", "TEMPO_8", "BAR", "BL_48", "KEY_5_major"):
        dec_mod.paso(voc_v2[s])
    assert dec_mod.fase == "post_key"
    assert voc_v2["KEY_9_minor"] not in dec_mod.permitidos()


def test_persistencia_checkpoint_cargar_modelo_sample_y_smc(tmp_path):
    piezas = []
    for k in range(32):
        pz = _pieza_modulada(k)
        pz["id"] = f"lib_{k}#0"
        piezas.append(pz)
    datos = tmp_path / "corpus_v2.jsonl"
    datos.write_text("\n".join(json.dumps(p) for p in piezas) + "\n", encoding="utf-8")

    run_dir = tmp_path / "run_v2"
    log = train_main([
        "--datos", str(datos),
        "--modo", "eco_rel",
        "--preset", "nano",
        "--ctx", "256",
        "--pasos", "3",
        "--eval_cada", "0",
        "--tokens_por_lote", "512",
        "--device", "cpu",
        "--instrumentos",
        "--modulaciones",
        "--out", str(run_dir),
    ])
    assert log["final"]["paso"] == 3

    ck = torch.load(run_dir / "modelo.pt", map_location="cpu", weights_only=False)
    assert ck["instrumentos"] is True and ck["modulaciones"] is True
    assert ck["config"]["extra"] == {"instrumentos": True, "modulaciones": True}

    modelo, voc, op = cargar_modelo(str(run_dir / "modelo.pt"), "cpu")
    assert op == {"eco": True, "fantasma": False, "relativo": True}
    assert voc.instrumentos is True and voc.modulaciones is True

    out_sample = tmp_path / "sample_out"
    sample_main([
        "--ckpt", str(run_dir / "modelo.pt"),
        "--n", "1",
        "--compases", "4",
        "--interpretar", "neutro",
        "--out", str(out_sample),
    ])
    assert (out_sample / "muestra_00.mid").exists()
    assert (out_sample / "muestra_00_neutro.mid").exists()

    res_smc = generar_smc(
        modelo,
        voc,
        op["eco"],
        particulas=2,
        plan="AABA",
        compases_seccion=1,
        max_tokens=200,
        semilla=0,
        relativo=op["relativo"],
        fantasma=op["fantasma"],
    )
    assert res_smc.particulas_vivas >= 1
    assert res_smc.dec.bar + 1 == 4

    # También verificar interprete CLI reenviando programas de la pieza
    out_it = tmp_path / "it_out"
    interprete_main(["--datos", str(datos), "--indice", "0", "--estilo", "neutro", "--out", str(out_it)])
    mid_it = mido.MidiFile(next(out_it.glob("*_neutro.mid")))
    progs_it = {m.program for tr in mid_it.tracks for m in tr if m.type == "program_change"}
    assert {40, 73} <= progs_it


def test_extraer_pdmx_musicxml_mxl_midi_licencias_y_clusters(tmp_path):
    pdmx = _cargar_pdmx()
    assert pdmx.es_licencia_permisiva("CC0") is True
    assert pdmx.es_licencia_permisiva("Public Domain") is True
    assert pdmx.es_licencia_permisiva("PD") is True
    assert pdmx.es_licencia_permisiva("CC-BY-NC") is False
    assert pdmx.es_licencia_permisiva("CC-BY-ND") is False
    assert pdmx.es_licencia_permisiva("CC0 NonCommercial") is False
    assert pdmx.es_licencia_permisiva("") is False

    # MusicXML con anacrusa (implicit="yes"), acorde (<chord/>), ligadura (<tie/>), <backup/>,
    # <midi-program> y nombre de instrumento sin <midi-program>
    xml_ok = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1">
      <part-name>Violin</part-name>
      <midi-instrument id="P1-I1"><midi-program>41</midi-program></midi-instrument>
    </score-part>
    <score-part id="P2">
      <part-name>Cello Solo</part-name>
    </score-part>
  </part-list>
  <part id="P1">
    <measure number="0" implicit="yes">
      <attributes><divisions>2</divisions><key><fifths>0</fifths><mode>major</mode></key><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <direction><sound tempo="120"/></direction>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>2</duration></note>
    </measure>
    <measure number="1">
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><tie type="start"/></note>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><tie type="stop"/></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>4</duration></note>
      <note><chord/><pitch><step>G</step><octave>5</octave></pitch><duration>4</duration></note>
    </measure>
    <measure number="2">
      <attributes><key><fifths>1</fifths><mode>major</mode></key></attributes>
      <note><pitch><step>G</step><octave>5</octave></pitch><duration>2</duration></note>
      <note><pitch><step>F</step><alter>1</alter><octave>5</octave></pitch><duration>2</duration></note>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>2</duration></note>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>2</duration></note>
    </measure>
    <measure number="3">
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>2</duration></note>
      <note><pitch><step>F</step><alter>1</alter><octave>5</octave></pitch><duration>2</duration></note>
      <note><pitch><step>G</step><octave>5</octave></pitch><duration>4</duration></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="0" implicit="yes">
      <attributes><divisions>2</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><rest/><duration>2</duration></note>
    </measure>
    <measure number="1">
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>8</duration></note>
    </measure>
    <measure number="2">
      <note><pitch><step>D</step><octave>3</octave></pitch><duration>8</duration></note>
    </measure>
    <measure number="3">
      <note><pitch><step>G</step><octave>2</octave></pitch><duration>8</duration></note>
    </measure>
  </part>
</score-partwise>
"""
    # Versión casi idéntica con una nota menos en el bajo para probar --deduplicar (conserva la más completa)
    xml_dup = xml_ok.replace("<note><pitch><step>G</step><octave>2</octave></pitch><duration>8</duration></note>", "")

    ent_dir = tmp_path / "raw"
    ent_dir.mkdir()
    (ent_dir / "p1.musicxml").write_text(xml_ok, encoding="utf-8")
    with zipfile.ZipFile(ent_dir / "p2.mxl", "w") as zf:
        zf.writestr("META-INF/container.xml", "<container><rootfiles><rootfile full-path='a.xml'/></rootfiles></container>")
        zf.writestr("a.xml", xml_dup)

    # MIDI con program_change, time_signature 3/4 y modulación
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    tr.append(mido.MetaMessage("time_signature", numerator=3, denominator=4, time=0))
    tr.append(mido.MetaMessage("key_signature", key="D", time=0))
    tr.append(mido.Message("program_change", program=68, channel=0, time=0))
    for p in (62, 66, 69):
        tr.append(mido.Message("note_on", note=p, velocity=80, channel=0, time=0))
        tr.append(mido.Message("note_off", note=p, velocity=0, channel=0, time=480))
    tr.append(mido.MetaMessage("key_signature", key="Bm", time=0))
    for p in (71, 74, 78):
        tr.append(mido.Message("note_on", note=p, velocity=80, channel=0, time=0))
        tr.append(mido.Message("note_off", note=p, velocity=0, channel=0, time=480))
    mid.save(ent_dir / "p3.mid")
    (ent_dir / "rechazada.musicxml").write_text(xml_ok, encoding="utf-8")

    cat = tmp_path / "cat.csv"
    with open(cat, "w", encoding="utf-8", newline="") as fc:
        w = csv.DictWriter(fc, fieldnames=["ruta", "licencia", "fuente"])
        w.writeheader()
        w.writerows([
            {"ruta": "p1.musicxml", "licencia": "CC0", "fuente": "pdmx"},
            {"ruta": "p2.mxl", "licencia": "Public Domain", "fuente": "pdmx"},
            {"ruta": "p3.mid", "licencia": "PD", "fuente": "pdmx"},
            {"ruta": "rechazada.musicxml", "licencia": "CC-BY-NC", "fuente": "pdmx"},
        ])

    out_all = tmp_path / "all.jsonl"
    res_all = pdmx.ingerir_fuentes([str(ent_dir)], str(out_all), catalogo=str(cat), deduplicar=False)
    assert res_all["rechazadas_licencia"] == 1
    assert res_all["piezas_ingeridas"] == 3
    piezas_all = [json.loads(ln) for ln in out_all.read_text(encoding="utf-8").splitlines()]
    por_id = {p["id"]: p for p in piezas_all}
    p1 = por_id["p1.musicxml#0"]
    assert p1["tpq"] == 12
    assert p1["compases"][0] == 0 and p1["compases"][1] == 12  # anacrusa de 1 negra = 12 ticks
    assert p1["programas"] == {"0": 40, "1": 42}              # midi-program 41->40 y nombre Cello->42
    assert p1["modulaciones"] == [[60, 7, "major"]]
    assert any(n[1] == 48 and n[2] == 72 and n[3] == 0 for n in p1["notas"])  # tie fusionada 24+24=48

    p3 = por_id["p3.mid#0"]
    assert p3["programas"] == {"0": 68}
    assert p3["compases"] == [0, 36, 72]
    assert p3["modulaciones"] == [[36, 11, "minor"]]

    # Deduplicación (--deduplicar) y partición sin fuga por cluster_id
    out_dedup = tmp_path / "dedup.jsonl"
    res_dedup = pdmx.ingerir_fuentes([str(ent_dir)], str(out_dedup), catalogo=str(cat), deduplicar=True, h_cluster=6)
    assert res_dedup["n_conservadas"] < res_dedup["piezas_ingeridas"]

    pz_extra_dup = {
        **p1,
        "id": "otro_origen_lejano/copia.xml#0",
        "tempo": 135.0,
        "notas": [[on, dur, pit + 5, pt] for on, dur, pit, pt in p1["notas"][:-1]],
    }
    et, _ = etiquetar_clusters([p1, pz_extra_dup], h=6, umbral_jaccard=0.5, deduplicar=False)
    assert et[0]["cluster_id"] == et[1]["cluster_id"]
    dedup, _ = etiquetar_clusters([p1, pz_extra_dup], h=6, umbral_jaccard=0.5, deduplicar=True)
    assert len(dedup) == 1 and dedup[0]["id"] == p1["id"]

    # particion() usa cluster_id cuando existe y mantiene SHA-1 histórico de id.split("#")[0] si falta
    p_a = {"id": "lib_alpha/a.mid#0", "cluster_id": "cl_fijo_0"}
    p_b = {"id": "lib_beta/b.mid#0", "cluster_id": "cl_fijo_0"}
    assert particion(p_a) == particion(p_b)
    for k in range(30):
        pid = f"origen_{k}/obra.mxl#0"
        h = int(hashlib.sha1(pid.split("#")[0].encode()).hexdigest(), 16) % 100
        esp = "val" if h < 5 else "test" if h < 10 else "train"
        assert particion({"id": pid}) == esp


def test_colar_cubetas_exactitud_tope_ctx_y_compile_fallback(tmp_path):
    voc = Vocab(["sint"])
    pz = _pieza_modulada(1)
    seqs = secuencias([pz], voc, "eco", ctx=300, n_transp=1, relativo=True)
    # Secuencia de longitud ~180..240 con tope ctx=200 o ctx=300
    assert largo_cubeta(200, CUBETAS_DEFECTO, ctx=300) == 256
    assert largo_cubeta(270, CUBETAS_DEFECTO, ctx=300) == 300
    assert largo_cubeta(100, CUBETAS_DEFECTO, ctx=300) == 128

    # Colar con cubetas da exactamente la misma pérdida que colar sin cubetas
    torch.manual_seed(0)
    m = Transformer(config("nano", vocab=len(voc), ctx=300, dropout=0.0)).eval()
    idx = [0]
    ids_e, pos_e, m_e = colar(seqs, idx, cubetas=None, ctx=300)
    ids_c, pos_c, m_c = colar(seqs, idx, cubetas=CUBETAS_DEFECTO, ctx=300)
    assert ids_c.shape[1] in (128, 256, 300)
    assert ids_c.shape[1] <= 300
    with torch.no_grad():
        def _loss(ids, pos, mask):
            lg = m(ids, pos)[:, :-1]
            obj, mm = ids[:, 1:], mask[:, 1:]
            per = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), obj.reshape(-1), reduction="none").view_as(obj)
            return float(((per * mm).sum() / mm.sum()).item())

        assert abs(_loss(ids_e, pos_e, m_e) - _loss(ids_c, pos_c, m_c)) < 1e-6

    # Verificar --compile en train_main (activo o fallback limpio) sin prefijos _orig_mod.
    piezas = [{**pz, "id": f"c{i}#0"} for i in range(30)]
    datos = tmp_path / "c.jsonl"
    datos.write_text("\n".join(json.dumps(p) for p in piezas) + "\n", encoding="utf-8")
    run_c = tmp_path / "run_compile"
    log_c = train_main([
        "--datos", str(datos),
        "--modo", "eco_rel",
        "--preset", "nano",
        "--ctx", "256",
        "--pasos", "2",
        "--eval_cada", "0",
        "--tokens_por_lote", "512",
        "--device", "cpu",
        "--compile",
        "--out", str(run_c),
    ])
    assert log_c["compile"]["solicitado"] is True
    assert log_c["compile"]["backend"] in ("inductor", "eager_fallback")
    ck = torch.load(run_c / "modelo.pt", map_location="cpu", weights_only=False)
    assert not any(k.startswith("_orig_mod.") for k in ck["modelo"])


def test_goldfish_invariante_df_cluster_primera_aparicion_y_train(tmp_path):
    # Pieza canario con 10 notas idiosincráticas + repetición interna exacta en la segunda mitad
    notas_mitad = [(i * 12, 12, pit, 0) for i, pit in enumerate((60, 67, 61, 70, 63, 72, 65, 74))]
    notas_rep = [(96 + on, dur, pit, pt) for on, dur, pit, pt in notas_mitad]
    can = {
        "id": "can#0",
        "fuente": "sint",
        "tpq": 12,
        "compases": [b * 48 for b in range(4)],
        "tonica": 0,
        "modo": "major",
        "tempo": 100.0,
        "partes": 1,
        "notas": notas_mitad + notas_rep,
    }
    can_tr = {
        **can,
        "id": "can_tr#0",
        "tempo": 135.0,
        "notas": [(on, dur, pit + 5, pt) for on, dur, pit, pt in can["notas"]],
    }

    # Invariancia exacta a transposición (+5) y tempo (x1.35)
    idx_a = indices_ataques_goldfish(can, k=2, df_max=3, sal="sal-test")
    idx_b = indices_ataques_goldfish(can_tr, k=2, df_max=3, sal="sal-test")
    assert len(idx_a) > 0
    assert idx_a == idx_b

    # Exención de repetición interna: la primera aparición puede enmascararse, la repetición interna estricta (g >= 12) queda exenta
    idx_k1 = indices_ataques_goldfish(can, k=1, df_max=10, sal="sal-test", eximir_repeticion_interna=True)
    assert {4, 5, 6, 7} <= idx_k1
    assert not any(g >= 12 for g in idx_k1)

    # Exención por DF_cluster: motivo común en 5 clústeres distintos -> DF=5 > df_max=3 -> 0 enmascarados con k=1
    comun_piezas = [
        {
            **can,
            "id": f"comun_{j}#0",
            "cluster_id": f"cl_comun_{j}",
            "notas": [(on, dur, pit + j, pt) for on, dur, pit, pt in notas_mitad],
        }
        for j in range(5)
    ]
    df_comun = tabla_df_goldfish(comun_piezas)
    assert min(df_comun.values()) == 5
    assert indices_ataques_goldfish(comun_piezas[0], k=1, df_max=3, df_tabla=df_comun) == set()

    # Copias transpuestas de un mismo canario sin cluster_id previo deben contarse como DF=1 (un solo clúster)
    df_can_auto = tabla_df_goldfish([can, can_tr])
    assert max(df_can_auto.values()) == 1
    assert len(ataques_goldfish_pieza(can, k=1, df_max=3, df_tabla=df_can_auto)) > 0

    # Integración con secuencias() y train_main --goldfish_k 1 (para verificar >0 tokens enmascarados)
    voc = Vocab(["sint"])
    seqs_gf = secuencias([can], voc, "eco", ctx=256, n_transp=1, goldfish_k=1, goldfish_df_max=3)
    assert seqs_gf[0][2] is not None and (~seqs_gf[0][2]).sum() > 0

    datos = tmp_path / "gf.jsonl"
    corpus_gf = [{**can, "id": f"p_{i}#0"} for i in range(25)]
    datos.write_text("\n".join(json.dumps(p) for p in corpus_gf) + "\n", encoding="utf-8")
    log_gf = train_main([
        "--datos", str(datos),
        "--modo", "eco",
        "--n_transp", "1",
        "--preset", "nano",
        "--ctx", "256",
        "--pasos", "2",
        "--eval_cada", "0",
        "--tokens_por_lote", "512",
        "--device", "cpu",
        "--goldfish_k", "1",
        "--goldfish_df_max", "50",
        "--out", str(tmp_path / "run_gf"),
    ])
    assert log_gf["goldfish"]["fraccion_enmascarada"] > 0.0


def test_veto_gim_smc_eco_tr_prefijo_corto():
    """Ancla del hallazgo G4: con < h_eff - 1 notas previas, eco_tr debe vetar TRC infractor si el segmento completa >= h_eff tokens."""
    voc = Vocab(["sint"])
    p_mem10 = {
        "id": "mem10#0",
        "tpq": 12,
        "tempo": 120.0,
        "compases": [0, 48],
        "notas": [
            (0, 6, 60, 0), (6, 6, 62, 0), (12, 12, 64, 0), (24, 12, 65, 0), (36, 12, 67, 0),
            (48, 6, 69, 0), (54, 6, 71, 0), (60, 12, 73, 0), (72, 12, 74, 0), (84, 12, 76, 0),
        ],
    }
    idx10 = construir_indice([p_mem10], k_gram=4)
    veto10 = veto_gim_smc(idx10, voc, h=8)
    dec10 = Decodificador(voc, eco=True, relativo=False)
    for tok in [
        "<bos>", "STY_sint", "KEY_0_major", "TEMPO_8",
        "BAR", "BL_48", "PART_0",
        "POS_0", "PITCH_63", "DUR_2",
        "POS_6", "PITCH_65", "DUR_2",
        "POS_12", "PITCH_67", "DUR_3",
        "POS_24", "PITCH_68", "DUR_3",
        "POS_36", "PITCH_70", "DUR_3",
        "BAR", "PART_0", "ECO", "DIST_1", "FROM_0",
    ]:
        dec10.paso(voc[tok])
    assert dec10.fase == "eco_tr"
    # 5 eventos previos (< h_eff - 1 = 7); TRC_9 produce 10 notas (+3 st de p_mem10) -> 9 tokens invariantes (>= 8)
    cand = [voc["TRC_9"], voc["TRC_0"]]
    assert veto10(dec10, cand) == [voc["TRC_0"]]
