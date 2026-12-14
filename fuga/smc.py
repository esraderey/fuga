"""Decodificador SMC (Sequential Monte Carlo) sincronizado por compás para FUGA.

Muestrea aproximadamente de π(x) ∝ p_LM(x | c) · 1[x cumple restricciones] · Φ(x) sin reentrenar:
- mantiene N partículas con KV-cache independiente,
- acumula la masa superviviente log Z_t en cada máscara dura token-local,
- evalúa potenciales blandos al cierre de cada compás (densidad, cadencia final),
- remuestrea sistemáticamente cuando ESS < umbral_ess * N,
- elige la salida muestreando proporcionalmente a los pesos finales (nunca argmax).

Uso: python -m fuga.smc --ckpt runs/eco_rel/modelo.pt --plan AABA --compases_seccion 4 --particulas 8 --out muestras/
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
from collections.abc import Callable
from dataclasses import dataclass

import torch

from .interprete import ESTILOS, interpretar
from .render import (
    a_audio,
    a_audio_eventos,
    a_midi,
    a_midi_eventos,
    a_wav,
    midi_a_audio_fluidsynth,
)
from .sample import _resolver_vocab, cargar_modelo
from .tokenizer import MAX_DIST, Decodificador, Vocab


@dataclass
class ResultadoSMC:
    dec: Decodificador
    indice: int
    pesos: list[float]
    log_z: float
    ess_por_compas: list[float]
    reamuestreos: int
    particulas_vivas: int


@dataclass
class _Particula:
    dec: Decodificador
    caches: list[dict]
    lg: torch.Tensor | None
    pend_ids: list[int]
    pend_t: list[int]
    pend_compas: list[int]
    t: int
    logw: float = 0.0
    viva: bool = True


def _clonar_dec(d: Decodificador) -> Decodificador:
    c = Decodificador.__new__(Decodificador)
    c.v = d.v
    c.eco = d.eco
    c.relativo = d.relativo
    c.fantasma = d.fantasma
    c.cola = list(d.cola)
    c.tras_cola = d.tras_cola
    c.desp = d.desp
    c.desps = list(d.desps)
    c.marcos = list(d.marcos)
    c.programas = dict(d.programas)
    c.estilo = d.estilo
    c.tonica_abs = d.tonica_abs
    c.fase = d.fase
    c.tonica = d.tonica
    c.modo = d.modo
    c.tempo = d.tempo
    c.bar = d.bar
    c.bl = d.bl
    c.inicio = d.inicio
    c.inicios = list(d.inicios)
    c.segs = [{p: list(seg) for p, seg in s.items()} for s in d.segs]
    c.p = d.p
    c.modo_seg = d.modo_seg
    c.ult_pos = d.ult_pos
    c.ult_pitch = d.ult_pitch
    c.pend = copy.deepcopy(d.pend)
    c.fin = d.fin
    c.R = d.R
    return c


def _clonar_particula(p: _Particula) -> _Particula:
    caches = [
        {"k": c["k"].clone(), "v": c["v"].clone()} if "k" in c else {}
        for c in p.caches
    ]
    return _Particula(
        dec=_clonar_dec(p.dec),
        caches=caches,
        lg=p.lg.clone() if p.lg is not None else None,
        pend_ids=list(p.pend_ids),
        pend_t=list(p.pend_t),
        pend_compas=list(p.pend_compas),
        t=p.t,
        logw=p.logw,
        viva=p.viva,
    )


def expandir_plan(plan: str, compases_seccion: int = 1) -> list[dict]:
    """Convierte un plan formal (p. ej. 'AABA' o \"A A' B A\") en restricciones por compás."""
    if compases_seccion < 1:
        raise ValueError(f"compases_seccion debe ser >= 1 (llegó {compases_seccion})")
    limpio = re.sub(r"\s+", "", plan)
    if not limpio:
        return []
    if not re.fullmatch(r"([A-Z]'?)+", limpio):
        raise ValueError(f"plan de forma inválido: {plan!r} (usa letras A-Z con apóstrofe opcional para variación)")
    unidades = re.findall(r"[A-Z]'?", limpio)
    ranuras: list[dict] = []
    for u in unidades:
        letra = u[0]
        variada = len(u) > 1
        for k in range(compases_seccion):
            b = len(ranuras)
            clave = f"{letra}#{k}"
            fuentes = [r["compas"] for r in ranuras if r["clave"] == clave and b - r["compas"] <= MAX_DIST]
            otras = {r["compas"] for r in ranuras if r["seccion"] != letra and b - r["compas"] <= MAX_DIST}
            ranuras.append({
                "compas": b,
                "seccion": letra,
                "sub": k,
                "clave": clave,
                "variada": variada,
                "fuentes": fuentes,
                "otras_secciones": otras,
            })
    return ranuras


def _partes_en(dec: Decodificador, indices: list[int]) -> list[int]:
    return sorted({q for bp in indices for q, s in dec.segs[bp].items() if s})


def permitidos_smc(
    dec: Decodificador,
    perm: list[int],
    ranuras: list[dict],
    total_compases: int,
    exacto: bool = False,
) -> list[int]:
    """Máscara dura token-local para cumplir longitud exacta y plan formal (ECO/ECOR/contraste)."""
    if dec.bar < 0 or not perm:
        return list(perm)
    v = dec.v
    b = dec.bar
    cand = list(perm)
    tiene_notas = any(dec.segs[b].values())

    if total_compases > 0:
        if not tiene_notas:
            filt = [i for i in cand if i not in (v["BAR"], v["<eos>"])]
            if filt:
                cand = filt
        if b < total_compases - 1:
            filt = [i for i in cand if i != v["<eos>"]]
            if filt:
                cand = filt
        else:
            filt = [i for i in cand if i != v["BAR"]]
            if filt:
                cand = filt

    if b >= len(ranuras):
        return cand

    ran = ranuras[b]
    fuentes = [bp for bp in ran["fuentes"] if any(dec.segs[bp].values())]

    if fuentes and dec.eco:
        partes_fuente = _partes_en(dec, fuentes)
        f = dec.fase
        if f in ("post_bar", "post_bl", "post_key") and not tiene_notas and partes_fuente:
            primera = partes_fuente[0]
            filt = [i for i in cand if not v.itos[i].startswith("PART_") or int(v.itos[i][5:]) == primera]
            if filt:
                cand = filt
        elif f in ("dur", "seg_fin") and partes_fuente:
            restantes = sorted(q for q in partes_fuente if q > dec.p)
            if restantes:
                sig = restantes[0]
                filt = [i for i in cand if (not v.itos[i].startswith("PART_") or int(v.itos[i][5:]) == sig)
                        and i not in (v["BAR"], v["<eos>"])]
                if filt:
                    cand = filt
            else:
                filt = [i for i in cand if not v.itos[i].startswith("PART_")]
                if filt:
                    cand = filt
        elif f in ("part", "part_prog") and dec.p in partes_fuente:
            progs_cand = [i for i in cand if v.itos[i].startswith("PROG_")] if f == "part_prog" else []
            if not ran["variada"]:
                if v["ECO"] in cand:
                    objetivo = [v["ECO"]]
                else:
                    objetivo = [x for x in (v["ECO"], v["ECOR"]) if x in cand]
            else:
                objetivo = [x for x in (v["ECOR"], v["ECO"]) if x in cand]
            if objetivo:
                cand = progs_cand + objetivo
        elif f == "eco_dist":
            fuentes_p = [bp for bp in fuentes if dec.segs[bp].get(dec.p)] or fuentes
            dists = {v[f"DIST_{b - bp}"] for bp in fuentes_p}
            filt = [i for i in cand if i in dists]
            if filt:
                cand = filt
        elif f == "eco_from":
            tok_p = v[f"FROM_{dec.p}"]
            if tok_p in cand:
                cand = [tok_p]
        elif f == "eco_tr":
            if exacto and not ran["variada"]:
                filt = [x for x in (v["TRC_0"], v["TRD_0"]) if x in cand]
                if filt:
                    cand = filt
            elif ran["variada"]:
                no_cero = [i for i in cand if i not in (v["TRC_0"], v["TRD_0"])]
                if no_cero:
                    cand = no_cero
    elif not fuentes and ran["otras_secciones"]:
        otras = ran["otras_secciones"]
        f = dec.fase
        if f == "eco_dist":
            prohib = {v[f"DIST_{b - bp}"] for bp in otras}
            filt = [i for i in cand if i not in prohib]
            if filt:
                cand = filt
        elif f in ("part", "part_prog") and dec.eco and v["ECO"] in cand:
            hay_misma = any(
                (d == 0 and any(q < dec.p for q in dec.segs[b] if dec.segs[b][q]))
                or (d > 0 and (b - d) not in otras and any(dec.segs[b - d].values()))
                for d in dec._dists_validas()
            )
            if not hay_misma:
                cand = [i for i in cand if i != v["ECO"]]

    return cand


def log_potencial_compas(
    dec: Decodificador,
    b: int,
    total_compases: int,
    densidad_objetivo: float | list[float] | None = None,
    sigma_densidad: float = 2.0,
    cadencia_final: bool = False,
    peso_cadencia: float = 1.5,
) -> float:
    """Incremento logarítmico de potencial blando al cerrar el compás b."""
    if b < 0 or b >= len(dec.segs):
        return 0.0
    lp = 0.0
    if densidad_objetivo is not None:
        if isinstance(densidad_objetivo, (list, tuple)):
            obj = float(densidad_objetivo[min(b, len(densidad_objetivo) - 1)])
        else:
            obj = float(densidad_objetivo)
        n_b = sum(len(seg) for seg in dec.segs[b].values())
        sig = max(sigma_densidad, 1e-6)
        lp -= ((n_b - obj) ** 2) / (2.0 * sig * sig)
    if cadencia_final and total_compases > 0 and b == total_compases - 1:
        partes = sorted(p for p, seg in dec.segs[b].items() if seg)
        if partes:
            ton = dec.tonica_abs % 12
            resuelve = any(
                (max(dec.segs[b][q], key=lambda x: (x[0], x[1]))[1] + dec.desp) % 12 == ton
                for q in (partes[0], partes[-1])
            )
            if resuelve:
                lp += peso_cadencia
    return lp


def _dist_base(lg: torch.Tensor, perm: list[int], ids_eco: set[int], temperatura: float,
               top_p: float, sesgo_eco: float) -> tuple[torch.Tensor, torch.Tensor]:
    x = lg / max(temperatura, 1e-4)
    mask = torch.full_like(x, float("-inf"))
    mask[perm] = 0.0
    x = x + mask
    if sesgo_eco:
        for j in ids_eco & set(perm):
            x[j] += sesgo_eco
    p_full = torch.softmax(x, -1)
    p = p_full
    if top_p < 1.0:
        ps, orden = p.sort(descending=True)
        corte = (ps.cumsum(-1) - ps) > top_p
        ps[corte] = 0
        p = torch.zeros_like(p).scatter(0, orden, ps)
        s = p.sum()
        if s > 0:
            p = p / s
        else:
            p = p_full
    return p, p_full


def _normalizar_logw(logw: list[float]) -> tuple[list[float], float]:
    finitos = [lw for lw in logw if math.isfinite(lw)]
    if not finitos:
        return [0.0] * len(logw), float("-inf")
    m = max(finitos)
    ws = [math.exp(lw - m) if math.isfinite(lw) else 0.0 for lw in logw]
    s = sum(ws)
    if s <= 0:
        return [0.0] * len(logw), float("-inf")
    log_mean = m + math.log(s / len(logw))
    return [w / s for w in ws], log_mean


def _remuestrear_sistematico(pesos: list[float], g: torch.Generator) -> list[int]:
    n = len(pesos)
    u0 = float(torch.rand(1, generator=g).item()) / n
    cdf = []
    acc = 0.0
    for w in pesos:
        acc += w
        cdf.append(acc)
    cdf[-1] = 1.0
    idx = []
    j = 0
    for k in range(n):
        u = u0 + k / n
        while j < n - 1 and u > cdf[j]:
            j += 1
        idx.append(j)
    return idx


def _evaluar_pendientes(model, dev: torch.device, batch: list[_Particula]) -> None:
    grupos: dict[tuple[int, int], list[_Particula]] = {}
    for p in batch:
        kv_len = p.caches[0]["k"].shape[2] if p.caches and "k" in p.caches[0] else 0
        grupos.setdefault((len(p.pend_ids), kv_len), []).append(p)
    n_capas = len(model.bloques)
    for (t_len, kv_len), grp in grupos.items():
        if t_len == 0:
            continue
        ids_b = torch.tensor([p.pend_ids for p in grp], dtype=torch.long, device=dev)
        pos_b = torch.tensor([[p.pend_t, p.pend_compas] for p in grp], dtype=torch.long, device=dev)
        if len(grp) == 1:
            p0 = grp[0]
            out = model(ids_b, pos_b, p0.caches)[0, -1].float().cpu()
            p0.lg = out
            p0.pend_ids.clear()
            p0.pend_t.clear()
            p0.pend_compas.clear()
            continue
        caches_grp = [
            {
                "k": torch.cat([p.caches[li]["k"] for p in grp], dim=0),
                "v": torch.cat([p.caches[li]["v"] for p in grp], dim=0),
            }
            if kv_len > 0 else {}
            for li in range(n_capas)
        ]
        out = model(ids_b, pos_b, caches_grp)[:, -1].float().cpu()
        for idx, p in enumerate(grp):
            p.lg = out[idx]
            for li in range(n_capas):
                p.caches[li]["k"] = caches_grp[li]["k"][idx:idx + 1].clone()
                p.caches[li]["v"] = caches_grp[li]["v"][idx:idx + 1].clone()
            p.pend_ids.clear()
            p.pend_t.clear()
            p.pend_compas.clear()


@torch.no_grad()
def generar_smc(
    model,
    voc: Vocab,
    eco: bool,
    particulas: int = 8,
    plan: str = "",
    compases_seccion: int = 1,
    exacto: bool = False,
    prefijo: list[str] | None = None,
    prefijo_ids: list[int] | None = None,
    forzar: dict[str, str] | None = None,
    max_tokens: int = 1024,
    max_compases: int = 16,
    temperatura: float = 1.0,
    top_p: float = 0.95,
    sesgo_eco: float = 0.0,
    umbral_ess: float = 0.5,
    densidad_objetivo: float | list[float] | None = None,
    sigma_densidad: float = 2.0,
    cadencia_final: bool = False,
    peso_cadencia: float = 1.5,
    restriccion: Callable[[Decodificador, list[int]], list[int]] | None = None,
    semilla: int = 0,
    relativo: bool = False,
    fantasma: bool = False,
    instrumentos: bool | None = None,
    modulaciones: bool | None = None,
) -> ResultadoSMC:
    """Genera una pieza con N partículas sincronizadas por compás y control formal."""
    if particulas < 1:
        raise ValueError(f"particulas debe ser >= 1 (llegó {particulas})")
    voc = _resolver_vocab(model, voc, instrumentos=instrumentos, modulaciones=modulaciones)
    ranuras = expandir_plan(plan, compases_seccion) if plan.strip() else []
    total_compases = len(ranuras) if ranuras else max_compases
    hay_restr_compas = bool(ranuras) or restriccion is not None
    g = torch.Generator().manual_seed(semilla)
    dev = next(model.parameters()).device
    forzados = list(prefijo_ids or []) + [voc[s] for s in (prefijo or [])]
    forzar_ids = {k: voc[v] for k, v in (forzar or {}).items()}
    ids_eco = {voc["ECO"], voc["ECOR"]}

    # Avance determinista inicial compartido (al menos <bos> y cualquier prefijo)
    p0 = _Particula(
        dec=Decodificador(voc, eco, relativo, fantasma),
        caches=[{} for _ in model.bloques],
        lg=None,
        pend_ids=[],
        pend_t=[],
        pend_compas=[],
        t=0,
    )
    while not p0.dec.fin and p0.t < max_tokens:
        perm = p0.dec.permitidos()
        if not perm:
            break
        if forzados:
            tok = forzados.pop(0)
            if tok not in perm:
                raise ValueError(f"prefijo inválido en {voc.itos[tok]}")
        elif p0.dec.fase in forzar_ids:
            tok = forzar_ids[p0.dec.fase]
            if tok not in perm:
                raise ValueError(f"token forzado {voc.itos[tok]} inválido en fase {p0.dec.fase}")
        elif len(perm) == 1 or p0.t == 0:
            tok = perm[0] if len(perm) == 1 else voc["<bos>"]
        else:
            break
        p0.dec.paso(tok)
        p0.pend_ids.append(tok)
        p0.pend_t.append(p0.t)
        p0.pend_compas.append(p0.dec.bar + 1)
        p0.t += 1

    parts = [p0] + [_clonar_particula(p0) for _ in range(particulas - 1)]
    log_z = 0.0
    ess_hist: list[float] = []
    reamuestreos = 0

    for b in range(max(1, total_compases)):
        while True:
            activas = [p for p in parts if p.viva and not p.dec.fin and p.t < max_tokens and p.dec.bar <= b]
            if not activas:
                break
            pendientes_eval: list[_Particula] = []
            listas_muestreo: list[tuple[_Particula, list[int], list[int]]] = []
            for p in activas:
                while p.viva and not p.dec.fin and p.t < max_tokens and p.dec.bar <= b:
                    perm = p.dec.permitidos()
                    if not perm:
                        p.viva = False
                        p.logw = float("-inf")
                        break
                    if p.dec.fase in forzar_ids:
                        tok = forzar_ids[p.dec.fase]
                        if tok not in perm:
                            raise ValueError(f"token forzado {voc.itos[tok]} inválido en fase {p.dec.fase}")
                    elif len(perm) == 1:
                        tok = perm[0]
                    elif p.t == 0:
                        tok = voc["<bos>"]
                    else:
                        a_t = (
                            permitidos_smc(p.dec, perm, ranuras, total_compases if hay_restr_compas else 0, exacto)
                            if (hay_restr_compas or particulas > 1)
                            else list(perm)
                        )
                        if restriccion is not None:
                            a_t = restriccion(p.dec, a_t)
                        if not a_t:
                            p.viva = False
                            p.logw = float("-inf")
                            break
                        if p.lg is None:
                            pendientes_eval.append(p)
                        listas_muestreo.append((p, perm, a_t))
                        break
                    p.dec.paso(tok)
                    p.pend_ids.append(tok)
                    p.pend_t.append(p.t)
                    p.pend_compas.append(p.dec.bar + 1)
                    p.t += 1

            if pendientes_eval:
                _evaluar_pendientes(model, dev, pendientes_eval)

            for p, perm, a_t in listas_muestreo:
                p_base, p_full = _dist_base(p.lg, perm, ids_eco, temperatura, top_p, sesgo_eco)
                if len(a_t) == len(perm) and set(a_t) == set(perm):
                    tok = int(torch.multinomial(p_base / p_base.sum(), 1, generator=g))
                else:
                    z_t = float(p_base[a_t].sum().item())
                    fuente_p = p_base
                    if z_t <= 0.0:
                        z_t = float(p_full[a_t].sum().item())
                        fuente_p = p_full
                    if z_t <= 0.0:
                        p.viva = False
                        p.logw = float("-inf")
                        p.lg = None
                        continue
                    p.logw += math.log(z_t)
                    p_cond = torch.zeros_like(fuente_p)
                    p_cond[a_t] = fuente_p[a_t] / z_t
                    tok = int(torch.multinomial(p_cond, 1, generator=g))
                if not hay_restr_compas and tok == voc["BAR"] and p.dec.bar + 1 >= max_compases:
                    tok = voc["<eos>"]
                p.lg = None
                p.dec.paso(tok)
                p.pend_ids.append(tok)
                p.pend_t.append(p.t)
                p.pend_compas.append(p.dec.bar + 1)
                p.t += 1

        # Cierre del compás b: potenciales blandos y eventual remuestreo
        for p in parts:
            if p.viva and b < len(p.dec.segs):
                p.logw += log_potencial_compas(
                    p.dec, b, total_compases,
                    densidad_objetivo=densidad_objetivo,
                    sigma_densidad=sigma_densidad,
                    cadencia_final=cadencia_final,
                    peso_cadencia=peso_cadencia,
                )

        ws, _ = _normalizar_logw([p.logw if p.viva else float("-inf") for p in parts])
        sum_w2 = sum(w * w for w in ws)
        ess = (1.0 / sum_w2) if sum_w2 > 0 else 0.0
        ess_hist.append(ess)

        if not any(p.viva for p in parts):
            break

        if b < total_compases - 1 and any(p.viva and not p.dec.fin and p.t < max_tokens for p in parts):
            if ess < umbral_ess * particulas and particulas > 1:
                _, log_mean = _normalizar_logw([p.logw if p.viva else float("-inf") for p in parts])
                log_z += log_mean
                ancestros = _remuestrear_sistematico(ws, g)
                usados: set[int] = set()
                nuevas: list[_Particula] = []
                for idx_a in ancestros:
                    if idx_a not in usados:
                        usados.add(idx_a)
                        p_ref = parts[idx_a]
                        p_ref.logw = 0.0
                        nuevas.append(p_ref)
                    else:
                        p_cp = _clonar_particula(parts[idx_a])
                        p_cp.logw = 0.0
                        nuevas.append(p_cp)
                parts = nuevas
                reamuestreos += 1

        if all(not p.viva or p.dec.fin or p.t >= max_tokens for p in parts):
            break

    ws_fin, log_mean_fin = _normalizar_logw([p.logw if p.viva else float("-inf") for p in parts])
    if math.isfinite(log_mean_fin):
        log_z += log_mean_fin
    vivas = sum(1 for p in parts if p.viva)
    if vivas == 0:
        raise RuntimeError("SMC terminó sin partículas vivas bajo las restricciones dadas")
    if particulas == 1:
        elegido = 0
    else:
        elegido = int(torch.multinomial(torch.tensor(ws_fin, dtype=torch.float64), 1, generator=g))
    return ResultadoSMC(
        dec=parts[elegido].dec,
        indice=elegido,
        pesos=ws_fin,
        log_z=log_z,
        ess_por_compas=ess_hist,
        reamuestreos=reamuestreos,
        particulas_vivas=vivas,
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description="Generación SMC sincronizada por compás con plan de forma")
    ap.add_argument("--ckpt", required=True, help="modelo.pt, o directorio con model.safetensors + config.json")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--particulas", type=int, default=8)
    ap.add_argument("--plan", default="AABA", help="plan formal (p. ej. AABA, AA'BA o vacío sin plan)")
    ap.add_argument("--compases_seccion", type=int, default=4)
    ap.add_argument("--exacto", action="store_true", help="en secciones repetidas exige TRC_0/TRD_0")
    ap.add_argument("--compases", type=int, default=16, help="usado solo si --plan está vacío")
    ap.add_argument("--max_tokens", type=int, default=0, help="0 = contexto de entrenamiento del modelo")
    ap.add_argument("--temperatura", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--sesgo_eco", type=float, default=0.0)
    ap.add_argument("--umbral_ess", type=float, default=0.5)
    ap.add_argument("--cadencia_final", action="store_true")
    ap.add_argument("--prefijo", default="")
    ap.add_argument("--wav", action="store_true")
    ap.add_argument("--interpretar", default="", choices=["", *ESTILOS])
    ap.add_argument("--soundfont", default="", help="ruta a .sf2/.sf3 para renderizar WAV con FluidSynth")
    ap.add_argument("--fluidsynth", default="", help="ruta opcional al binario fluidsynth")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    model, voc, op = cargar_modelo(a.ckpt, a.device)
    os.makedirs(a.out, exist_ok=True)
    resumen = []
    for k in range(a.n):
        res = generar_smc(
            model, voc, op["eco"],
            particulas=a.particulas,
            plan=a.plan,
            compases_seccion=a.compases_seccion,
            exacto=a.exacto,
            prefijo=a.prefijo.split() or None,
            max_tokens=a.max_tokens or model.c.ctx,
            max_compases=a.compases,
            temperatura=a.temperatura,
            top_p=a.top_p,
            sesgo_eco=a.sesgo_eco,
            umbral_ess=a.umbral_ess,
            cadencia_final=a.cadencia_final,
            semilla=k,
            relativo=op["relativo"],
            fantasma=op["fantasma"],
        )
        dec = res.dec
        notas = dec.notas()
        base = os.path.join(a.out, f"muestra_{k:02d}")
        if notas:
            progs = dec.programas or None
            a_midi(notas, base + ".mid", tempo_bpm=dec.tempo, programas=progs)
            if a.wav:
                y_plano = (
                    midi_a_audio_fluidsynth(base + ".mid", a.soundfont, reverb=False, ejecutable=a.fluidsynth)
                    if a.soundfont else a_audio(notas, tempo_bpm=dec.tempo)
                )
                a_wav(y_plano, base + ".wav")
            if a.interpretar:
                inicios = list(dec.inicios)
                largos = [y - x for x, y in zip(inicios, inicios[1:], strict=False)] + [dec.bl]
                it = interpretar(notas, inicios, largos, tempo_bpm=dec.tempo, estilo=ESTILOS[a.interpretar], semilla=k)
                a_midi_eventos(it.eventos, f"{base}_{a.interpretar}.mid", programas=progs)
                if a.wav:
                    y_it = (
                        midi_a_audio_fluidsynth(f"{base}_{a.interpretar}.mid", a.soundfont, reverb=True, ejecutable=a.fluidsynth)
                        if a.soundfont else a_audio_eventos(it.eventos, semilla=k)
                    )
                    a_wav(y_it, f"{base}_{a.interpretar}.wav")
        fila = {
            "muestra": k,
            "notas": len(notas),
            "compases": dec.bar + 1,
            "tonica": dec.tonica_abs,
            "modo": dec.modo,
            "tempo": round(dec.tempo),
            "plan": a.plan,
            "particulas": a.particulas,
            "ess_min": round(min(res.ess_por_compas), 3) if res.ess_por_compas else 0.0,
            "reamuestreos": res.reamuestreos,
            "log_z": round(res.log_z, 4),
        }
        resumen.append(fila)
        print(fila, flush=True)
    with open(os.path.join(a.out, "resumen.json"), "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=1)
    return resumen


if __name__ == "__main__":
    main()
