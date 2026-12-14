"""Construye data/corpus_v2.jsonl (corpus_pd limpio + PDMX CC0/PD desde Zenodo en streaming)."""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import importlib.util
import json
import os
import random
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from fuga import gim  # noqa: E402


def _cargar_extraer_pdmx():
    ruta = RAIZ / "scripts" / "extraer_pdmx.py"
    spec = importlib.util.spec_from_file_location("extraer_pdmx", ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_PDMX = _cargar_extraer_pdmx()

ZENODO_RECORDS: tuple[str, ...] = ("15571083", "14648209", "13763756")


def _verdadero(val) -> bool:
    return str(val or "").strip().lower() in ("1", "true", "yes")


def _falso_explicito(val) -> bool:
    txt = str(val or "").strip().lower()
    return bool(txt) and txt in ("0", "false", "no")


def resolver_urls_zenodo(records: tuple[str, ...] = ZENODO_RECORDS) -> tuple[str, str]:
    """Consulta la API de Zenodo para localizar las URLs de PDMX.csv y mxl.tar.gz."""
    ultimo_err = ""
    for rec in records:
        api_url = f"https://zenodo.org/api/records/{rec}"
        req = urllib.request.Request(api_url, headers={"User-Agent": "fuga-corpus-v2/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            ultimo_err = f"{rec}: {type(exc).__name__}: {exc}"
            continue
        archivos = data.get("files") or []
        por_nombre: dict[str, str] = {}
        for f in archivos:
            key = str(f.get("key") or f.get("filename") or "").strip()
            if not key:
                continue
            links = f.get("links") or {}
            url = str(links.get("self") or links.get("download") or "").strip()
            if not url:
                url = f"https://zenodo.org/records/{rec}/files/{key}?download=1"
            por_nombre[Path(key).name] = url
        if "PDMX.csv" in por_nombre and "mxl.tar.gz" in por_nombre:
            return por_nombre["PDMX.csv"], por_nombre["mxl.tar.gz"]
        ultimo_err = f"{rec}: faltan PDMX.csv/mxl.tar.gz (claves={sorted(por_nombre)[:10]})"
    raise RuntimeError(f"No se pudo resolver PDMX en Zenodo: {ultimo_err}")


def descargar_archivo(url: str, destino: str | Path, reintentos: int = 3) -> Path:
    """Descarga una URL por bloques de 1 MB con reintentos exponenciales."""
    dest = Path(destino)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ultimo_exc: Exception | None = None
    for intento in range(reintentos):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "fuga-corpus-v2/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out:
                descargado = 0
                proximo_hito = 250 * 1024 * 1024
                while True:
                    trozo = resp.read(1 << 20)
                    if not trozo:
                        break
                    out.write(trozo)
                    descargado += len(trozo)
                    if descargado >= proximo_hito:
                        print(f"descargando {dest.name}: {descargado / (1024 * 1024):.0f} MB", flush=True)
                        proximo_hito += 250 * 1024 * 1024
            return dest
        except Exception as exc:
            ultimo_exc = exc
            if intento + 1 < reintentos:
                time.sleep(2 ** intento)
    raise RuntimeError(f"Fallo descargando {url}: {ultimo_exc}")


def seleccionar_candidatas_pdmx(
    ruta_csv: str | Path,
    max_pdmx: int = 6000,
    semilla: int = 20261214,
) -> dict[str, tuple[str, int]]:
    """Filtra PDMX.csv por licencia CC0/PD limpia y prioriza ensambles rated_deduplicated."""
    rnd = random.Random(semilla)
    filas_ok: list[tuple[int, float, str, str]] = []
    tiene_col_nc = False
    con_mxl = 0
    rechazadas_lic = 0
    total_filas = 0

    with open(ruta_csv, encoding="utf-8", errors="replace", newline="") as f:
        lector = csv.DictReader(f)
        fieldnames = set(lector.fieldnames or ())
        tiene_col_nc = "subset:no_license_conflict" in fieldnames
        tiene_col_av = "subset:all_valid" in fieldnames
        tiene_col_tracks = "tracks" in fieldnames
        for row in lector:
            total_filas += 1
            mxl_raw = (row.get("mxl") or "").strip()
            if not mxl_raw or not mxl_raw.lower().endswith(".mxl"):
                continue
            con_mxl += 1
            if (
                _verdadero(row.get("license_conflict"))
                or _verdadero(row.get("has_paywall"))
                or (tiene_col_nc and _falso_explicito(row.get("subset:no_license_conflict")))
                or (tiene_col_av and _falso_explicito(row.get("subset:all_valid")))
            ):
                rechazadas_lic += 1
                continue
            lic = f"{row.get('license') or row.get('licencia') or ''} {row.get('license_url') or ''}".strip()
            if not _PDMX.es_licencia_permisiva(lic):
                rechazadas_lic += 1
                continue
            n_not_raw = str(row.get("n_notes") or "").strip()
            if n_not_raw and n_not_raw.upper() != "NA":
                try:
                    n_not_csv = int(float(n_not_raw))
                    if n_not_csv < 8 or n_not_csv > 4000:
                        continue
                except (TypeError, ValueError):
                    pass
            bars_raw = str(row.get("song_length.bars") or "").strip()
            if bars_raw and bars_raw.upper() != "NA":
                try:
                    if int(float(bars_raw)) < 4:
                        continue
                except (TypeError, ValueError):
                    pass
            rated_dedup = _verdadero(row.get("subset:rated_deduplicated"))
            if tiene_col_tracks:
                tracks_raw = str(row.get("tracks") or "").replace(",", "-")
                tiene_inst_gm = any(tok.isdigit() and 0 < int(tok) < 128 for tok in tracks_raw.split("-"))
            else:
                try:
                    n_tracks = int(float(row.get("n_tracks") or 1))
                except (TypeError, ValueError):
                    n_tracks = 1
                tiene_inst_gm = n_tracks >= 2
            if rated_dedup and tiene_inst_gm:
                prio = 0
            elif rated_dedup:
                prio = 1
            elif tiene_inst_gm:
                prio = 2
            else:
                prio = 3
            norm_rel = Path(mxl_raw).as_posix().lstrip("./")
            filas_ok.append((prio, rnd.random(), norm_rel, lic))

    filas_ok.sort(key=lambda x: (x[0], x[1]))
    pool_max = max(1, int(max_pdmx)) * 3
    seleccion = filas_ok[:pool_max]
    candidatas: dict[str, tuple[str, int]] = {}
    for prio, _tie, norm_rel, lic in seleccion:
        candidatas[norm_rel] = (lic, prio)
        candidatas.setdefault(Path(norm_rel).name, (lic, prio))

    print(
        f"PDMX.csv: filas={total_filas} con_mxl={con_mxl} rechazadas_lic={rechazadas_lic} "
        f"elegibles={len(filas_ok)} candidatas_pool={len(seleccion)}",
        flush=True,
    )
    return candidatas


def _worker_mxl(item: tuple[bytes, str, str]) -> dict | None:
    raw_bytes, stem, lic = item
    try:
        pz = _PDMX.cargar_mxl_bytes(raw_bytes, pieza_id=f"pdmx/{stem}#0", fuente="pdmx")
    except Exception:
        return None
    if pz is None:
        return None
    n_not = len(pz.get("notas", []))
    n_comp = len(pz.get("compases", []))
    if n_not < 8 or n_not > 4000 or n_comp < 4:
        return None
    pz["licencia"] = lic
    return pz


def _procesar_lote(lote: list[tuple[bytes, str, str]], executor: concurrent.futures.Executor | None) -> tuple[list[dict], int]:
    res = [_worker_mxl(it) for it in lote] if executor is None else list(executor.map(_worker_mxl, lote))
    validas = [pz for pz in res if pz is not None]
    descartadas = len(res) - len(validas)
    return validas, descartadas


def extraer_mxl_streaming(
    ruta_tar_gz: str | Path,
    candidatas: dict[str, tuple[str, int]],
    max_pdmx: int = 6000,
    procs: int = 8,
) -> tuple[list[dict], dict]:
    """Recorre mxl.tar.gz en streaming (una sola pasada) extrayendo hasta max_pdmx piezas válidas."""
    objetivo = max(0, int(max_pdmx))
    if objetivo == 0 or not candidatas:
        return [], {"miembros_vistos": 0, "coincidencias": 0, "extraidas": 0, "descartadas": 0}

    piezas: list[dict] = []
    ids_vistos: set[str] = set()
    miembros_vistos = 0
    coincidencias = 0
    descartadas = 0
    lote: list[tuple[bytes, str, str]] = []

    def _drenar(ex_pool: concurrent.futures.Executor | None) -> None:
        nonlocal descartadas
        if not lote:
            return
        validas, desc = _procesar_lote(lote, ex_pool)
        descartadas += desc
        lote.clear()
        for pz in validas:
            if len(piezas) >= objetivo:
                break
            pid = str(pz["id"])
            if pid in ids_vistos:
                stem = pid.removesuffix("#0")
                idx = 1
                while f"{stem}_{idx}#0" in ids_vistos:
                    idx += 1
                pid = f"{stem}_{idx}#0"
                pz["id"] = pid
            ids_vistos.add(pid)
            piezas.append(pz)

    ex_ctx = (
        concurrent.futures.ProcessPoolExecutor(max_workers=procs)
        if procs > 1
        else None
    )
    try:
        with tarfile.open(ruta_tar_gz, "r|gz") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                miembros_vistos += 1
                norm = Path(member.name).as_posix().lstrip("./")
                info = candidatas.get(norm) or candidatas.get(Path(norm).name)
                if info is None:
                    continue
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                raw = fh.read()
                coincidencias += 1
                stem = Path(norm).with_suffix("").as_posix().replace("/", "__")
                lote.append((raw, stem, info[0]))
                if len(lote) >= 256:
                    _drenar(ex_ctx)
                    if len(piezas) >= objetivo:
                        break
            if len(piezas) < objetivo:
                _drenar(ex_ctx)
    finally:
        if ex_ctx is not None:
            ex_ctx.shutdown(wait=True)

    piezas.sort(key=lambda p: str(p["id"]))
    stats = {
        "miembros_vistos": miembros_vistos,
        "coincidencias": coincidencias,
        "extraidas": len(piezas),
        "descartadas": descartadas,
    }
    return piezas, stats


def construir_corpus_v2(
    corpus_pd_ruta: str | Path,
    out_ruta: str | Path,
    pdmx_csv: str | Path = "",
    mxl_tar: str | Path = "",
    max_pdmx: int = 6000,
    procs: int = 8,
    semilla: int = 20261214,
    resumen_eu_json: str | Path = "",
    resumen_eu_md: str | Path = "",
    stats_json: str | Path = "",
    dir_tmp: str | Path | None = None,
) -> dict:
    """Combina corpus_pd y PDMX limpio, deduplica por clúster invariante y genera métricas."""
    with open(corpus_pd_ruta, encoding="utf-8") as f:
        piezas_pd = [json.loads(ln) for ln in f if ln.strip()]
    for p in piezas_pd:
        p.setdefault("licencia", "Public Domain (music21 corpus)")

    if max_pdmx > 0:
        if pdmx_csv and mxl_tar:
            candidatas = seleccionar_candidatas_pdmx(pdmx_csv, max_pdmx=max_pdmx, semilla=semilla)
            piezas_pdmx, stats_tar = extraer_mxl_streaming(mxl_tar, candidatas, max_pdmx=max_pdmx, procs=procs)
        else:
            url_csv, url_tar = resolver_urls_zenodo()
            if dir_tmp is not None:
                base_tmp: str | None = str(dir_tmp)
            elif os.path.isdir("/workspace"):
                base_tmp = "/workspace/_tmp_pdmx"
            else:
                base_tmp = None
            if base_tmp:
                os.makedirs(base_tmp, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=base_tmp) as td:
                td_p = Path(td)
                csv_p = Path(pdmx_csv) if pdmx_csv else descargar_archivo(url_csv, td_p / "PDMX.csv")
                tar_p = Path(mxl_tar) if mxl_tar else descargar_archivo(url_tar, td_p / "mxl.tar.gz")
                candidatas = seleccionar_candidatas_pdmx(csv_p, max_pdmx=max_pdmx, semilla=semilla)
                piezas_pdmx, stats_tar = extraer_mxl_streaming(tar_p, candidatas, max_pdmx=max_pdmx, procs=procs)
    else:
        piezas_pdmx, stats_tar = [], {"miembros_vistos": 0, "coincidencias": 0, "extraidas": 0, "descartadas": 0}

    combinadas = piezas_pd + piezas_pdmx
    dedup, stats_cl = gim.etiquetar_clusters(
        combinadas,
        h=8,
        umbral_jaccard=0.5,
        modo="invariante",
        deduplicar=True,
    )
    resumen_eu = gim.resumen_contenido_eu_ai_act(
        dedup,
        nombre_corpus="FUGA-S v2 (corpus_pd + PDMX CC0/PD)",
        estadisticas_ingestion={
            "n_corpus_pd": len(piezas_pd),
            "n_pdmx_extraidas": len(piezas_pdmx),
            **stats_tar,
            **stats_cl,
        },
    )
    if int(resumen_eu["politica_derechos_autor"]["fuga_clusters_train_val_test"]) != 0:
        raise RuntimeError("Fuga de clústeres entre particiones detectada tras deduplicación")

    out_p = Path(out_ruta)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        for p in dedup:
            f.write(json.dumps(p, ensure_ascii=False, separators=(",", ":")) + "\n")

    if resumen_eu_json:
        p_eu = Path(resumen_eu_json)
        p_eu.parent.mkdir(parents=True, exist_ok=True)
        p_eu.write_text(json.dumps(resumen_eu, indent=2, ensure_ascii=False), encoding="utf-8")
    if resumen_eu_md:
        p_md = Path(resumen_eu_md)
        p_md.parent.mkdir(parents=True, exist_ok=True)
        p_md.write_text(gim.formatear_resumen_eu_md(resumen_eu), encoding="utf-8")

    progs_dist: set[int] = set()
    con_no_piano = 0
    con_mods = 0
    por_fuente: dict[str, int] = {}
    for p in dedup:
        fu = str(p.get("fuente") or "desconocida")
        por_fuente[fu] = por_fuente.get(fu, 0) + 1
        if p.get("modulaciones"):
            con_mods += 1
        progs = p.get("programas")
        vals = list(progs.values()) if isinstance(progs, dict) else list(progs or [])
        progs_int = [int(v) for v in vals]
        progs_dist.update(progs_int)
        if any(v != 0 for v in progs_int):
            con_no_piano += 1

    stats = {
        "n_corpus_pd": len(piezas_pd),
        "n_pdmx_extraidas": len(piezas_pdmx),
        "n_combinadas": len(combinadas),
        "n_final": len(dedup),
        "extraccion_tar": stats_tar,
        "clusters": stats_cl,
        "particiones": resumen_eu["totales"]["particiones"],
        "fuga_clusters_train_val_test": resumen_eu["politica_derechos_autor"]["fuga_clusters_train_val_test"],
        "instrumentos_gm_distintos": sorted(progs_dist),
        "piezas_con_instrumentos_no_piano": con_no_piano,
        "piezas_con_modulaciones": con_mods,
        "por_fuente": dict(sorted(por_fuente.items())),
    }
    if stats_json:
        p_st = Path(stats_json)
        p_st.parent.mkdir(parents=True, exist_ok=True)
        p_st.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Prepara corpus_v2.jsonl (corpus_pd + PDMX Zenodo CC0/PD)")
    ap.add_argument("--corpus_pd", default="data/corpus_pd.jsonl")
    ap.add_argument("--out", default="data/corpus_v2.jsonl")
    ap.add_argument("--pdmx_csv", default="", help="ruta local opcional a PDMX.csv (si falta, descarga de Zenodo)")
    ap.add_argument("--mxl_tar", default="", help="ruta local opcional a mxl.tar.gz (si falta, descarga de Zenodo)")
    ap.add_argument("--max_pdmx", type=int, default=6000)
    ap.add_argument("--procs", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    ap.add_argument("--semilla", type=int, default=20261214)
    ap.add_argument("--resumen_eu_json", default="")
    ap.add_argument("--resumen_eu_md", default="")
    ap.add_argument("--stats_json", default="")
    a = ap.parse_args(argv)

    stats = construir_corpus_v2(
        corpus_pd_ruta=a.corpus_pd,
        out_ruta=a.out,
        pdmx_csv=a.pdmx_csv,
        mxl_tar=a.mxl_tar,
        max_pdmx=a.max_pdmx,
        procs=a.procs,
        semilla=a.semilla,
        resumen_eu_json=a.resumen_eu_json,
        resumen_eu_md=a.resumen_eu_md,
        stats_json=a.stats_json,
    )
    print(json.dumps(stats, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
