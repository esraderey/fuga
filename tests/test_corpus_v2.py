"""Pruebas deterministas sin red para preparar_corpus_v2, PDMX.csv y especificación final_v2."""
from __future__ import annotations

import csv
import importlib.util
import io
import json
import tarfile
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


def _cargar(nombre: str, rel: str | None = None):
    ruta = RAIZ / (rel or f"scripts/{nombre}.py")
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _crear_mxl_bytes(transp: int = 0, modular: bool = True) -> bytes:
    notas_vln = [(60 + transp, 12), (62 + transp, 12), (64 + transp, 12), (65 + transp, 12)]
    notas_flt = [(72 + transp, 12), (71 + transp, 12), (69 + transp, 12), (67 + transp, 12)]
    step_map = ["C", "C", "D", "D", "E", "F", "F", "G", "G", "A", "A", "B"]
    alt_map = [0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0]

    def _medidas(seq_base: list[tuple[int, int]], shift_mod: int) -> str:
        out = []
        for b in range(4):
            sh = shift_mod if (modular and b >= 2) else 0
            key_xml = ""
            if b == 0:
                key_xml = "<attributes><divisions>12</divisions><key><fifths>0</fifths><mode>major</mode></key><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
            elif modular and b == 2:
                key_xml = "<attributes><key><fifths>1</fifths><mode>major</mode></key></attributes>"
            ns = []
            for pit, dur in seq_base:
                p = pit + sh
                pc = p % 12
                octv = p // 12 - 1
                alt = f"<alter>{alt_map[pc]}</alter>" if alt_map[pc] else ""
                ns.append(f"<note><pitch><step>{step_map[pc]}</step>{alt}<octave>{octv}</octave></pitch><duration>{dur}</duration></note>")
            out.append(f"<measure number=\"{b + 1}\">{key_xml}{''.join(ns)}</measure>")
        return "".join(out)

    xml = (
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        "<score-partwise version=\"3.1\">"
        "<part-list>"
        "<score-part id=\"P1\"><part-name>Violin</part-name></score-part>"
        "<score-part id=\"P2\"><part-name>Flute</part-name></score-part>"
        "</part-list>"
        f"<part id=\"P1\">{_medidas(notas_vln, 7)}</part>"
        f"<part id=\"P2\">{_medidas(notas_flt, 7)}</part>"
        "</score-partwise>\n"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("META-INF/container.xml", "<container><rootfiles><rootfile full-path=\"score.musicxml\"/></rootfiles></container>")
        zf.writestr("score.musicxml", xml)
    return buf.getvalue()


def test_licencias_pdmx_cc_zero_y_catalogo(tmp_path):
    pdmx = _cargar("extraer_pdmx")
    assert pdmx.es_licencia_permisiva("cc-zero") is True
    assert pdmx.es_licencia_permisiva("Public Domain") is True
    assert pdmx.es_licencia_permisiva("cc-by-nc") is False
    assert pdmx.es_licencia_permisiva("all-rights-reserved") is False

    csv_p = tmp_path / "PDMX.csv"
    with open(csv_p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["id", "path", "mxl", "license", "license_url", "license_conflict", "subset:no_license_conflict"],
        )
        w.writeheader()
        w.writerow({
            "id": "qm1",
            "path": "./data/0/Qm1.json",
            "mxl": "./mxl/0/Qm1.mxl",
            "license": "cc-zero",
            "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
            "license_conflict": "False",
            "subset:no_license_conflict": "True",
        })
        w.writerow({
            "id": "qm2",
            "path": "./data/0/Qm2.json",
            "mxl": "./mxl/0/Qm2.mxl",
            "license": "cc-zero",
            "license_url": "",
            "license_conflict": "True",
            "subset:no_license_conflict": "False",
        })
    cat = pdmx._leer_catalogo(csv_p)
    assert pdmx.es_licencia_permisiva(cat["mxl/0/Qm1.mxl"]["licencia"]) is True
    assert cat["Qm2.mxl"]["licencia"] == ""


def test_construir_corpus_v2_streaming_y_dedup_sin_red(tmp_path):
    pdmx = _cargar("extraer_pdmx")
    prep = _cargar("preparar_corpus_v2")

    mxl_limpio = _crear_mxl_bytes(transp=0, modular=True)
    pz_limpio = pdmx.cargar_mxl_bytes(mxl_limpio, "ref#0", fuente="pdmx")
    assert pz_limpio is not None and pz_limpio["programas"] == {"0": 40, "1": 73}
    assert len(pz_limpio.get("modulaciones", [])) == 1

    # Duplicado invariante exacto de mxl_limpio (transpuesto +5 en corpus_pd) para verificar deduplicación entre orígenes
    pz_dup_pd = {
        **pz_limpio,
        "id": "bach/dup#0",
        "fuente": "bach",
        "tonica": (pz_limpio["tonica"] + 5) % 12,
        "notas": [[o, d, p + 5, v] for o, d, p, v in pz_limpio["notas"]],
    }
    import random
    piezas_pd = [pz_dup_pd]
    for i in range(5):
        rnd_i = random.Random(100 + i)
        notas_i = []
        pit = 56 + i * 2
        for b in range(6):
            cur = 0
            while cur < 42:
                dur = rnd_i.choice((3, 6, 9, 12))
                if cur + dur > 48:
                    break
                pit = max(48, min(80, pit + rnd_i.choice((-5, -3, -2, 1, 2, 4, 5))))
                notas_i.append([b * 48 + cur, dur, pit, 0])
                cur += dur + rnd_i.choice((0, 3))
        piezas_pd.append({
            "id": f"folk/p{i}#0",
            "fuente": "folk",
            "tpq": 12,
            "compases": [b * 48 for b in range(6)],
            "tonica": i % 12,
            "modo": "major",
            "tempo": 100.0 + i * 7,
            "partes": 1,
            "notas": notas_i,
        })

    corpus_pd_p = tmp_path / "corpus_pd.jsonl"
    with open(corpus_pd_p, "w", encoding="utf-8") as f:
        for p in piezas_pd:
            f.write(json.dumps(p) + "\n")

    # MXL extra distinto en PDMX + MXL con license_conflict=True (debe excluirse)
    mxl_extra = _crear_mxl_bytes(transp=3, modular=True)
    # alterar ritmo ligeramente para no colisionar con el clúster anterior
    buf_alt = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(mxl_extra), "r") as zin, zipfile.ZipFile(buf_alt, "w") as zout:
        for nm in zin.namelist():
            txt = zin.read(nm)
            if nm.endswith(".musicxml"):
                txt = txt.replace(b"<pitch><step>F</step>", b"<pitch><step>G</step>")
            zout.writestr(nm, txt)
    mxl_extra_dist = buf_alt.getvalue()
    mxl_conf = _crear_mxl_bytes(transp=2, modular=False)

    tar_p = tmp_path / "mxl.tar.gz"
    with tarfile.open(tar_p, "w:gz") as tf:
        for rel, blob in (("mxl/0/QmLim.mxl", mxl_limpio), ("mxl/0/QmExt.mxl", mxl_extra_dist), ("mxl/0/QmConf.mxl", mxl_conf)):
            ti = tarfile.TarInfo(rel)
            ti.size = len(blob)
            tf.addfile(ti, io.BytesIO(blob))

    csv_p = tmp_path / "PDMX.csv"
    with open(csv_p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["mxl", "license", "license_url", "license_conflict", "subset:no_license_conflict", "subset:rated_deduplicated", "n_tracks"],
        )
        w.writeheader()
        w.writerow({"mxl": "./mxl/0/QmLim.mxl", "license": "cc-zero", "license_url": "", "license_conflict": "False", "subset:no_license_conflict": "True", "subset:rated_deduplicated": "True", "n_tracks": "2"})
        w.writerow({"mxl": "./mxl/0/QmExt.mxl", "license": "cc-zero", "license_url": "", "license_conflict": "False", "subset:no_license_conflict": "True", "subset:rated_deduplicated": "True", "n_tracks": "2"})
        w.writerow({"mxl": "./mxl/0/QmConf.mxl", "license": "cc-zero", "license_url": "", "license_conflict": "True", "subset:no_license_conflict": "False", "subset:rated_deduplicated": "True", "n_tracks": "2"})

    out_p = tmp_path / "corpus_v2.jsonl"
    eu_json = tmp_path / "eu.json"
    eu_md = tmp_path / "eu.md"
    stats_p = tmp_path / "stats.json"
    stats = prep.construir_corpus_v2(
        corpus_pd_ruta=corpus_pd_p,
        out_ruta=out_p,
        pdmx_csv=csv_p,
        mxl_tar=tar_p,
        max_pdmx=10,
        procs=1,
        resumen_eu_json=eu_json,
        resumen_eu_md=eu_md,
        stats_json=stats_p,
    )
    assert stats["n_corpus_pd"] == 6
    assert stats["n_pdmx_extraidas"] == 2
    assert stats["n_combinadas"] == 8
    assert stats["n_final"] == 7
    assert stats["fuga_clusters_train_val_test"] == 0
    assert 40 in stats["instrumentos_gm_distintos"] and 73 in stats["instrumentos_gm_distintos"]
    assert stats["piezas_con_modulaciones"] >= 1
    assert eu_json.exists() and eu_md.exists() and stats_p.exists()


def test_construir_corpus_v2_crea_dir_tmp_inexistente_y_filtra_na(tmp_path, monkeypatch):
    import shutil
    prep = _cargar("preparar_corpus_v2")
    mxl_ok = _crear_mxl_bytes(transp=0, modular=True)

    tar_p = tmp_path / "mxl.tar.gz"
    with tarfile.open(tar_p, "w:gz") as tf:
        ti = tarfile.TarInfo("mxl/0/QmOk.mxl")
        ti.size = len(mxl_ok)
        tf.addfile(ti, io.BytesIO(mxl_ok))

    csv_p = tmp_path / "PDMX.csv"
    with open(csv_p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "mxl", "license", "license_url", "license_conflict",
                "subset:no_license_conflict", "subset:all_valid",
                "subset:rated_deduplicated", "tracks", "n_notes", "song_length.bars",
            ],
        )
        w.writeheader()
        w.writerow({
            "mxl": "NA", "license": "cc-zero", "license_url": "", "license_conflict": "False",
            "subset:no_license_conflict": "True", "subset:all_valid": "True",
            "subset:rated_deduplicated": "True", "tracks": "40-73", "n_notes": "32", "song_length.bars": "4",
        })
        w.writerow({
            "mxl": "./mxl/0/QmOk.mxl", "license": "publicdomain",
            "license_url": "https://creativecommons.org/publicdomain/mark/1.0/",
            "license_conflict": "False", "subset:no_license_conflict": "True",
            "subset:all_valid": "True", "subset:rated_deduplicated": "True",
            "tracks": "40-73", "n_notes": "32", "song_length.bars": "4",
        })

    corpus_pd_p = tmp_path / "pd.jsonl"
    corpus_pd_p.write_text("", encoding="utf-8")

    monkeypatch.setattr(prep, "resolver_urls_zenodo", lambda: ("https://ejemplo/PDMX.csv", "https://ejemplo/mxl.tar.gz"))

    def _fake_dl(url, dest):
        src = csv_p if url.endswith("PDMX.csv") else tar_p
        shutil.copyfile(src, dest)
        return Path(dest)

    monkeypatch.setattr(prep, "descargar_archivo", _fake_dl)
    dir_inexistente = tmp_path / "no_existe" / "_tmp_pdmx"
    out_p = tmp_path / "corpus_v2.jsonl"
    stats = prep.construir_corpus_v2(
        corpus_pd_ruta=corpus_pd_p,
        out_ruta=out_p,
        max_pdmx=5,
        procs=1,
        dir_tmp=dir_inexistente,
    )
    assert stats["n_pdmx_extraidas"] == 1
    assert stats["n_final"] == 1
    assert not list(dir_inexistente.iterdir())


def test_runpod_especificacion_final_v2():
    lz = _cargar("lanzar", "scripts/runpod/lanzar.py")
    spec = lz.especificacion(
        "NVIDIA L40S",
        "SECURE",
        "a2d14c5",
        plan="final_v2",
        repo_hf="esraderey/fuga-s-eco-rel-v2",
        max_horas=4,
    )
    assert spec["env"]["FUGA_PLAN"] == "final_v2"
    assert spec["env"]["FUGA_REPO_HF"] == "esraderey/fuga-s-eco-rel-v2"
    assert spec["env"]["FUGA_MAX_HORAS"] == "4"
    assert lz.RUTA_LATIDO_V2 == "corridas/final_v2"
