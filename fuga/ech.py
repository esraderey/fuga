"""ECH — Espectro de Compresión por Horizonte y escalera metamórfica (RFC-FUGA-3).

Implementa vistas musicales invariantes en tiempo continuo (A skyline melódico, B textura acórdica y H armonía
normalizada a tónica Krumhansl-Kessler), compresión LZ77 exacta acotada por horizonte L ∈ {1,2,4,8,16,32,64,∞},
baselines justos (C64/C0 global invariante y SSM-lag), estadísticos distribucionales (MMD² RBF multiescala y
anomalía k-NN estandarizada) y la batería completa de destructores D1..D7 y transformaciones invariantes T1..T6.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .tokenizer import compases_de

HORIZONTES_DEFECTO: tuple[int | None, ...] = (1, 2, 4, 8, 16, 32, 64, None)
LAGS_SSM_DEFECTO: tuple[int, ...] = (1, 2, 4, 8, 16)
TOL_ACORDE_S = 0.022

# Perfiles Krumhansl-Kessler (1990) mayor y menor
_KK_MAYOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
_KK_MENOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)
_KK_MAYOR_Z = (_KK_MAYOR - _KK_MAYOR.mean()) / (_KK_MAYOR.std() + 1e-12)
_KK_MENOR_Z = (_KK_MENOR - _KK_MENOR.mean()) / (_KK_MENOR.std() + 1e-12)

EventoS = tuple[float, float, int, int]  # (t_on_s, dur_s, pitch, parte)


def _tempo_bpm(pieza: dict) -> float:
    t = pieza.get("tempo", 120.0)
    if isinstance(t, (list, tuple)) and t:
        for elem in t:
            if isinstance(elem, (list, tuple)) and len(elem) >= 2 and float(elem[1]) > 0:
                return float(elem[1])
            if isinstance(elem, (int, float)) and float(elem) > 0:
                return float(elem)
        return 120.0
    val = float(t) if t else 120.0
    return val if val > 1.0 else 120.0


def _compases_limpios(pieza: dict) -> tuple[list[int], list[int]]:
    """Inicios y largos de compás sin dividir arbitrariamente por MAX_POS."""
    ini = sorted(set(int(c) for c in pieza["compases"]))
    fin = max(int(o) + max(1, int(d)) for o, d, _, _ in pieza["notas"])
    tpq = float(pieza.get("tpq", 12) or 12)
    paso = (ini[-1] - ini[-2]) if len(ini) > 1 else max(1, int(round(4.0 * tpq)))
    paso = max(1, paso)
    if ini[0] > 0:
        ini.insert(0, 0)
    while ini[-1] + paso <= fin:
        ini.append(ini[-1] + paso)
    largos = [b - a for a, b in zip(ini, ini[1:], strict=False)] + [paso]
    return ini, largos


def a_segundos(pieza: dict, max_compases: int | None = 64) -> tuple[list[EventoS], list[float]]:
    """Convierte una pieza (ticks o segundos continuos) a eventos `(t_on_s, dur_s, pitch, parte)` e inicios de compás.

    Recorta silencios iniciales previos al primer compás ocupado y limita opcionalmente a `max_compases` compases.
    """
    if "eventos_s" in pieza:
        eventos = sorted(
            ((float(t), max(1e-4, float(d)), int(p), int(v)) for t, d, p, v in pieza["eventos_s"]),
            key=lambda x: (x[0], -x[2], x[3]),
        )
        comp_raw = [float(c) for c in pieza.get("compases_s", [])]
    else:
        notas = pieza.get("notas", [])
        if not notas:
            return [], []
        tpq = float(pieza.get("tpq", 12) or 12)
        bpm = _tempo_bpm(pieza)
        seg_por_tick = 60.0 / (bpm * tpq)
        if pieza.get("compases"):
            inis, largos = _compases_limpios(pieza)
            comp_ticks = inis + [inis[-1] + largos[-1]]
        else:
            fin_t = max(int(o) + max(1, int(d)) for o, d, *_ in notas)
            paso = max(1, int(round(4 * tpq)))
            comp_ticks = list(range(0, fin_t + paso, paso))
        comp_raw = [float(c) * seg_por_tick for c in comp_ticks]
        eventos = sorted(
            (
                (float(o) * seg_por_tick, max(1e-4, float(d) * seg_por_tick), int(p), int(v))
                for o, d, p, v in notas
            ),
            key=lambda x: (x[0], -x[2], x[3]),
        )

    if not eventos:
        return [], []

    # Descarta compases iniciales completamente vacíos antes de la primera nota (invariancia T3 y T5)
    t_primera = eventos[0][0]
    if len(comp_raw) >= 2:
        idx_ini = 0
        while idx_ini + 1 < len(comp_raw) and comp_raw[idx_ini + 1] <= t_primera + TOL_ACORDE_S:
            idx_ini += 1
        comp_raw = comp_raw[idx_ini:]
    else:
        paso_s = max(0.5, (eventos[-1][0] - t_primera) / 16.0) if eventos[-1][0] > t_primera else 2.0
        n_b = max(1, int(math.ceil((eventos[-1][0] + eventos[-1][1] - t_primera) / paso_s)))
        comp_raw = [t_primera + i * paso_s for i in range(n_b + 1)]

    if max_compases is not None and len(comp_raw) - 1 > max_compases:
        corte = comp_raw[max_compases]
        comp_raw = comp_raw[: max_compases + 1]
        eventos = [ev for ev in eventos if ev[0] < corte - 1e-6]

    if not eventos:
        return [], []
    return eventos, comp_raw


def estimar_tonica_kk(eventos_s: Sequence[EventoS]) -> tuple[int, str]:
    """Estima `(tonica 0..11, modo)` con perfiles Krumhansl-Kessler ponderados por duración."""
    hist = np.zeros(12, dtype=np.float64)
    for _, dur, pitch, _ in eventos_s:
        hist[pitch % 12] += dur
    s = hist.sum()
    if s <= 0:
        return 0, "mayor"
    best_corr = -2.0
    best = (0, "mayor")
    for tonica in range(12):
        rot = np.roll(hist, -tonica)
        std_r = rot.std()
        if std_r < 1e-12:
            continue
        rot_z = (rot - rot.mean()) / std_r
        c_maj = float(np.dot(rot_z, _KK_MAYOR_Z) / 12.0)
        if c_maj > best_corr + 1e-12:
            best_corr = c_maj
            best = (tonica, "mayor")
        c_min = float(np.dot(rot_z, _KK_MENOR_Z) / 12.0)
        if c_min > best_corr + 1e-12:
            best_corr = c_min
            best = (tonica, "menor")
    return best


def agrupar_ataques(eventos_s: Sequence[EventoS], tol_s: float = TOL_ACORDE_S) -> list[tuple[float, list[EventoS]]]:
    """Agrupa notas simultáneas (incluyendo microtiempo dentro de `tol_s`) devolviendo `(t_medio, notas)`."""
    if not eventos_s:
        return []
    grupos: list[tuple[float, list[EventoS]]] = []
    t_ancla = eventos_s[0][0]
    actual: list[EventoS] = [eventos_s[0]]
    for ev in eventos_s[1:]:
        if ev[0] - t_ancla <= tol_s:
            actual.append(ev)
        else:
            t_med = sum(x[0] for x in actual) / len(actual)
            grupos.append((t_med, actual))
            t_ancla = ev[0]
            actual = [ev]
    if actual:
        t_med = sum(x[0] for x in actual) / len(actual)
        grupos.append((t_med, actual))
    return grupos


def _bin_log_ratio(num: float, den: float) -> int:
    # Cuantización en pasos de 3/12 (1/4 de octava) para estabilidad bajo microtiempo T5 (±10 ms)
    ratio = max(1e-3, num) / max(1e-3, den)
    return 3 * max(-12, min(12, int(round(4.0 * math.log2(ratio)))))


def extraer_vistas(
    pieza: dict,
    max_compases: int | None = 64,
    tol_s: float = TOL_ACORDE_S,
) -> tuple[list[int], list[int], list[int]]:
    """Extrae las tres vistas invariantes discretizadas `(vista_A, vista_B, vista_H)`."""
    eventos, comp_s = a_segundos(pieza, max_compases=max_compases)
    if not eventos:
        return [0], [0], [0]

    grupos = agrupar_ataques(eventos, tol_s=tol_s)
    tonica, _ = estimar_tonica_kk(eventos)

    # Vista A (skyline melódico) y Vista B (textura acórdica sobre el bajo)
    vista_a: list[int] = [0]
    vista_b: list[int] = [0]
    b_vocab: dict[tuple[int, int, tuple[int, ...], int], int] = {}

    s_prev = max(ev[2] for ev in grupos[0][1])
    b_prev = min(ev[2] for ev in grupos[0][1])
    dur_prev = max(1e-3, max(ev[1] for ev in grupos[0][1]))
    iois = [max(0.025, grupos[i][0] - grupos[i - 1][0]) for i in range(1, len(grupos))]

    for idx in range(1, len(grupos)):
        _, notas_g = grupos[idx]
        s_cur = max(ev[2] for ev in notas_g)
        b_cur = min(ev[2] for ev in notas_g)
        dur_cur = max(1e-3, sum(ev[1] for ev in notas_g) / len(notas_g))

        dp = max(-36, min(36, s_cur - s_prev))
        r_ioi = 0 if idx == 1 else _bin_log_ratio(iois[idx - 1], iois[idx - 2])
        vista_a.append((dp + 36) * 73 + (r_ioi + 36) + 1)

        db = max(-24, min(24, b_cur - b_prev))
        pcs_bajo = tuple(sorted({(ev[2] - b_cur) % 12 for ev in notas_g}))
        card = min(4, len({ev[2] for ev in notas_g}))
        r_dur = _bin_log_ratio(dur_cur, dur_prev)
        clave_b = (db, card, pcs_bajo, r_dur)
        tok_b = b_vocab.setdefault(clave_b, len(b_vocab) + 1)
        vista_b.append(tok_b)

        s_prev, b_prev, dur_prev = s_cur, b_cur, dur_cur

    # Vista H (armonía por sub-compás, 4 subdivisiones por compás con solapamiento continuo, normalizada a tónica)
    vista_h: list[int] = []
    h_vocab: dict[tuple[int, ...], int] = {}
    n_comp = max(1, len(comp_s) - 1)
    n_slots = n_comp * 4
    slots = [np.zeros(12, dtype=np.float64) for _ in range(n_slots)]
    s_bounds = []
    for c in range(n_comp):
        d = (comp_s[c + 1] - comp_s[c]) / 4.0
        for s in range(4):
            s_bounds.append((comp_s[c] + s * d, comp_s[c] + (s + 1) * d))
    sb0 = np.array([x[0] for x in s_bounds], dtype=np.float64)
    sb1 = np.array([x[1] for x in s_bounds], dtype=np.float64)

    for t_on, dur, pitch, _ in eventos:
        t_end = t_on + dur
        i0 = max(0, int(np.searchsorted(sb1, t_on, side="right")))
        i1 = min(n_slots, int(np.searchsorted(sb0, t_end, side="left")))
        pc = (pitch - tonica) % 12
        for si in range(i0, i1):
            ov = min(t_end, float(sb1[si])) - max(t_on, float(sb0[si]))
            if ov > 0.0:
                slots[si][pc] += ov

    for hist in slots:
        tot = float(hist.sum())
        if tot <= 1e-9:
            clave_h: tuple[int, ...] = (-1,)
        else:
            orden = np.argsort(-hist, kind="stable")
            activos = [int(pc) for pc in orden[:3] if hist[pc] > 0.15 * tot]
            clave_h = tuple(sorted(activos)) if activos else (int(orden[0]),)
        vista_h.append(h_vocab.setdefault(clave_h, len(h_vocab) + 1))

    return vista_a, vista_b, vista_h


def _elias_len(x: int) -> int:
    # Longitud en bits del código Elias-gamma para entero >= 1: 1 + 2*floor(log2(x))
    return 1 + 2 * (x.bit_length() - 1)


def _pares_pareto(seq: Sequence[int], max_ocurrencias: int = 48) -> list[list[tuple[int, int]]]:
    """Para cada índice `i`, devuelve pares Pareto-óptimos `(dist, max_len)` con `dist = i - j` creciente."""
    n = len(seq)
    if n < 2:
        return [[] for _ in range(n)]

    pos_2: dict[tuple[int, int], list[int]] = {}
    salida: list[list[tuple[int, int]]] = [[] for _ in range(n)]

    for i in range(n - 1):
        par = (seq[i], seq[i + 1])
        prevs = pos_2.get(par)
        if prevs:
            mejor_len = 1
            pareto: list[tuple[int, int]] = []
            # Iterar de más reciente a más antiguo => `dist` estrictamente creciente
            for j in reversed(prevs[-max_ocurrencias:]):
                dist = i - j
                limite = n - i
                if limite <= mejor_len:
                    break
                # Extender coincidencia exacta desde 2
                k = 2
                while k < limite and seq[j + k] == seq[i + k]:
                    k += 1
                if k > mejor_len:
                    pareto.append((dist, k))
                    mejor_len = k
            salida[i] = pareto
            prevs.append(i)
        else:
            pos_2[par] = [i]

    return salida


def costes_horizontes(
    seq: Sequence[int],
    horizontes: Sequence[int | None] = HORIZONTES_DEFECTO,
) -> list[float]:
    """Bits/token mínimos mediante DP LZ77 exacto sobre `pareto` restringido a cada horizonte `L`.

    Por construcción (`matches(L1) ⊆ matches(L2)` cuando `L1 < L2`), `C(L)` es monótona no-creciente en `L`.
    """
    n = len(seq)
    if n == 0:
        return [0.0 for _ in horizontes]
    c_lit = math.log2(max(2, len(set(seq)))) + 1.0  # +1 bit bandera literal
    if n == 1:
        return [c_lit for _ in horizontes]

    pares = _pares_pareto(seq)
    resultados: list[float] = []

    for h in horizontes:
        dp = [math.inf] * (n + 1)
        dp[0] = 0.0
        for i in range(n):
            base = dp[i]
            if base + c_lit < dp[i + 1]:
                dp[i + 1] = base + c_lit
            pares_i = pares[i]
            if not pares_i:
                continue
            for dist, max_k in pares_i:
                if h is not None and dist > h:
                    break
                c_dist = 1 + _elias_len(dist)
                # Evaluar longitudes 2..min(max_k, 16) y puntos potencia-de-2 + max_k para preservar monotonía
                ks: Sequence[int]
                if max_k <= 16:
                    ks = range(2, max_k + 1)
                else:
                    pts = list(range(2, 17))
                    b = 31
                    while b < max_k:
                        pts.append(b)
                        pts.append(b + 1)
                        b = b * 2 + 1
                    pts.append(max_k)
                    ks = pts
                for k in ks:
                    cand = base + c_dist + _elias_len(k)
                    if cand < dp[i + k]:
                        dp[i + k] = cand
        resultados.append(dp[n] / n)

    return resultados


def espectro_ech(
    pieza: dict,
    horizontes: Sequence[int | None] = HORIZONTES_DEFECTO,
    max_compases: int | None = 64,
) -> np.ndarray:
    """Vector ECH de `3 * len(horizontes)` dimensiones (24 por defecto)."""
    va, vb, vh = extraer_vistas(pieza, max_compases=max_compases)
    ca = costes_horizontes(va, horizontes)
    cb = costes_horizontes(vb, horizontes)
    ch = costes_horizontes(vh, horizontes)
    return np.array(ca + cb + ch, dtype=np.float64)


def compresibilidad_global(pieza: dict, max_compases: int | None = 64) -> np.ndarray:
    """Baseline justo `C64/C0` (3 dims): compresión invariante a horizonte sin límite sobre `(A, B, H)`."""
    va, vb, vh = extraer_vistas(pieza, max_compases=max_compases)
    ca = costes_horizontes(va, (None,))[0]
    cb = costes_horizontes(vb, (None,))[0]
    ch = costes_horizontes(vh, (None,))[0]
    return np.array([ca, cb, ch], dtype=np.float64)


def perfil_lags_ssm(
    pieza: dict,
    lags: Sequence[int] = LAGS_SSM_DEFECTO,
    max_compases: int | None = 64,
) -> np.ndarray:
    """Baseline `SSM-lag` (7 dims por defecto): similitud coseno armónica por compás para `lags`, media y entropía."""
    eventos, comp_s = a_segundos(pieza, max_compases=max_compases)
    n_comp = max(1, len(comp_s) - 1) if comp_s else 1
    if not eventos:
        return np.zeros(len(lags) + 2, dtype=np.float64)

    tonica, _ = estimar_tonica_kk(eventos)
    mat = np.zeros((n_comp, 12), dtype=np.float64)
    c_idx = 0
    for t_on, dur, pitch, _ in eventos:
        while c_idx + 1 < n_comp and t_on >= comp_s[c_idx + 1] - 1e-6:
            c_idx += 1
        mat[c_idx, (pitch - tonica) % 12] += dur

    normas = np.linalg.norm(mat, axis=1, keepdims=True)
    mat_n = np.divide(mat, np.maximum(normas, 1e-12))

    sims = []
    for lag in lags:
        if n_comp <= lag:
            sims.append(0.0)
        else:
            sim = float(np.mean(np.sum(mat_n[:-lag] * mat_n[lag:], axis=1)))
            sims.append(sim)

    arr = np.array(sims, dtype=np.float64)
    media = float(arr.mean())
    p = np.maximum(arr, 0.0)
    s = float(p.sum())
    if s > 1e-12:
        q = p / s
        ent = float(-np.sum(q * np.log2(np.maximum(q, 1e-12))) / math.log2(max(2, len(lags))))
    else:
        ent = 0.0
    return np.concatenate([arr, np.array([media, ent], dtype=np.float64)])


@dataclass(frozen=True)
class AjusteReferencia:
    """Estadísticos estandarizados de referencia para anomalía k-NN y MMD² multiescala."""

    media: np.ndarray
    escala: np.ndarray
    z_ref: np.ndarray
    gammas: tuple[float, ...]
    dist_ref_knn: np.ndarray


def ajustar_referencia(vectores_ref: np.ndarray, k: int = 5) -> AjusteReferencia:
    """Ajusta media, desviación estándar, anchos RBF y distancias k-NN sobre `R_ref` en memoria acotada."""
    X = np.atleast_2d(np.asarray(vectores_ref, dtype=np.float64))
    media = X.mean(axis=0)
    escala = np.maximum(X.std(axis=0), 1e-6)
    Z = (X - media) / escala

    n = Z.shape[0]
    k_eff = max(1, min(k, n - 1))
    r2 = np.sum(Z * Z, axis=1, keepdims=True).T
    dist_knn = np.zeros(n, dtype=np.float64)
    bloque = 256

    if n <= 1:
        dist_knn[:] = 0.0
    else:
        for i0 in range(0, n, bloque):
            i1 = min(n, i0 + bloque)
            Zb = Z[i0:i1]
            z2b = np.sum(Zb * Zb, axis=1, keepdims=True)
            d2b = np.maximum(0.0, z2b + r2 - 2.0 * (Zb @ Z.T))
            filas_b = np.arange(i1 - i0)
            d2b[filas_b, i0 + filas_b] = 1e18
            part = np.partition(d2b, kth=k_eff - 1, axis=1)[:, :k_eff]
            dist_knn[i0:i1] = np.sqrt(np.maximum(part, 0.0)).mean(axis=1)

    Zs = Z if n <= 512 else Z[np.linspace(0, n - 1, 512, dtype=np.int64)]
    ns = Zs.shape[0]
    if ns <= 1:
        mediana_d2 = 1.0
    else:
        zs2 = np.sum(Zs * Zs, axis=1, keepdims=True)
        d2s = np.maximum(0.0, zs2 + zs2.T - 2.0 * (Zs @ Zs.T))
        tri = d2s[np.triu_indices(ns, k=1)]
        mediana_d2 = float(np.median(tri)) if len(tri) else 1.0
    mediana_d2 = max(mediana_d2, 1e-6)
    gammas = tuple(1.0 / (2.0 * mult * mediana_d2) for mult in (0.5, 1.0, 2.0, 4.0))
    return AjusteReferencia(media=media, escala=escala, z_ref=Z, gammas=gammas, dist_ref_knn=dist_knn)


def puntaje_anomalia(vectores: np.ndarray, ajuste: AjusteReferencia, k: int = 5) -> np.ndarray:
    """Distancia media bilateral a los `k` vecinos más cercanos de `R_ref` en espacio estandarizado."""
    X = np.atleast_2d(np.asarray(vectores, dtype=np.float64))
    Z = (X - ajuste.media) / ajuste.escala
    z2 = np.sum(Z * Z, axis=1, keepdims=True)
    r2 = np.sum(ajuste.z_ref * ajuste.z_ref, axis=1, keepdims=True).T
    d2 = np.maximum(0.0, z2 + r2 - 2.0 * (Z @ ajuste.z_ref.T))
    k_eff = max(1, min(k, ajuste.z_ref.shape[0]))
    part = np.partition(d2, kth=k_eff - 1, axis=1)[:, :k_eff]
    return np.sqrt(part).mean(axis=1)


def mmd2_rbf(
    x: np.ndarray,
    y: np.ndarray,
    ajuste: AjusteReferencia | None = None,
    n_perm: int = 0,
    semilla: int = 0,
) -> tuple[float, float | None]:
    """MMD² insesgada con kernel RBF multiescala (y p-valor por permutación opcional)."""
    X = np.asarray(x, dtype=np.float64)
    Y = np.asarray(y, dtype=np.float64)
    if ajuste is not None:
        ZX = (X - ajuste.media) / ajuste.escala
        ZY = (Y - ajuste.media) / ajuste.escala
        gammas = ajuste.gammas
    else:
        comb = np.vstack([X, Y])
        mu = comb.mean(axis=0)
        sd = np.maximum(comb.std(axis=0), 1e-6)
        ZX = (X - mu) / sd
        ZY = (Y - mu) / sd
        diff = ZX[:, None, :] - ZX[None, :, :]
        d2 = np.sum(diff * diff, axis=-1)
        tri = d2[np.triu_indices(len(ZX), k=1)]
        med = max(float(np.median(tri)) if len(tri) else 1.0, 1e-6)
        gammas = tuple(1.0 / (2.0 * mult * med) for mult in (0.5, 1.0, 2.0, 4.0))

    Z = np.vstack([ZX, ZY])
    n, m = len(ZX), len(ZY)
    zn = np.sum(Z * Z, axis=1, keepdims=True)
    d2_full = np.maximum(0.0, zn + zn.T - 2.0 * (Z @ Z.T))
    K = np.zeros_like(d2_full)
    for g in gammas:
        K += np.exp(-g * d2_full)
    K /= len(gammas)

    def _calc(idx_x: np.ndarray, idx_y: np.ndarray) -> float:
        Kxx = K[np.ix_(idx_x, idx_x)]
        Kyy = K[np.ix_(idx_y, idx_y)]
        Kxy = K[np.ix_(idx_x, idx_y)]
        t_x = (Kxx.sum() - np.trace(Kxx)) / max(1, n * (n - 1))
        t_y = (Kyy.sum() - np.trace(Kyy)) / max(1, m * (m - 1))
        return float(t_x + t_y - 2.0 * Kxy.mean())

    ix = np.arange(n)
    iy = np.arange(n, n + m)
    obs = _calc(ix, iy)
    if n_perm <= 0:
        return obs, None

    rng = np.random.default_rng(semilla)
    mayores = 0
    todos = np.arange(n + m)
    for _ in range(n_perm):
        perm = rng.permutation(todos)
        if _calc(perm[:n], perm[n:]) >= obs:
            mayores += 1
    p_val = float((mayores + 1) / (n_perm + 1))
    return obs, p_val


def auc_pareado(reales: Sequence[float], perturbados: Sequence[float]) -> float:
    """ROC-AUC para distinguir `perturbados` (etiqueta 1) frente a `reales` (etiqueta 0)."""
    r = np.asarray(reales, dtype=np.float64)
    p = np.asarray(perturbados, dtype=np.float64)
    if len(r) == 0 or len(p) == 0:
        return 0.5
    diff = p[:, None] - r[None, :]
    gana = float((diff > 0).sum() + 0.5 * (diff == 0).sum())
    return gana / float(len(r) * len(p))


def bootstrap_delta_auc(
    r_a: Sequence[float],
    p_a: Sequence[float],
    r_b: Sequence[float],
    p_b: Sequence[float],
    n_boot: int = 1000,
    semilla: int = 20261208,
) -> dict[str, float | list[float]]:
    """IC95 bootstrap pareado sobre piezas de `AUC(A) - AUC(B)`."""
    ra, pa = np.asarray(r_a, dtype=np.float64), np.asarray(p_a, dtype=np.float64)
    rb, pb = np.asarray(r_b, dtype=np.float64), np.asarray(p_b, dtype=np.float64)
    n_r, n_p = len(ra), len(pa)
    obs = auc_pareado(ra, pa) - auc_pareado(rb, pb)
    rng = np.random.default_rng(semilla)
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        ir = rng.integers(0, n_r, size=n_r)
        ip = rng.integers(0, n_p, size=n_p)
        deltas[b] = auc_pareado(ra[ir], pa[ip]) - auc_pareado(rb[ir], pb[ip])
    lo, hi = float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))
    return {"delta_auc": float(obs), "ic95": [lo, hi]}


@dataclass(frozen=True)
class ReferenciaEstratificada:
    """Referencia ECH estratificada por `(fuente, banda_compases, textura)` con respaldos."""

    global_ref: AjusteReferencia
    por_estrato: dict[tuple[str, str, str], AjusteReferencia]
    por_estructura: dict[tuple[str, str], AjusteReferencia]
    conteos: dict[tuple[str, str, str], int]
    min_piezas: int
    k: int


def estrato_pieza(pieza: dict) -> tuple[str, str, str]:
    """Devuelve el estrato `(fuente, banda_compases, textura)` de una pieza."""
    fuente = str(pieza.get("fuente") or "desconocida")
    if pieza.get("compases") and pieza.get("notas"):
        n_comp = len(_compases_limpios(pieza)[0])
    elif pieza.get("compases"):
        n_comp = len(pieza["compases"])
    else:
        _, comp_s = a_segundos(pieza, max_compases=None)
        n_comp = max(1, len(comp_s) - 1)
    banda = "corta" if n_comp < 16 else "media" if n_comp < 32 else "larga"
    n_partes = int(
        pieza.get("partes")
        or len({int(n[3]) for n in pieza.get("notas", [])})
        or len({int(e[3]) for e in pieza.get("eventos_s", [])})
        or 1
    )
    textura = "monofonica" if n_partes <= 1 else "polifonica"
    return fuente, banda, textura


def _matriz_ech(piezas: Sequence[dict], vectores: np.ndarray | None, max_compases: int | None) -> np.ndarray:
    if vectores is not None:
        return np.atleast_2d(np.asarray(vectores, dtype=np.float64))
    if not piezas:
        return np.empty((0, 24), dtype=np.float64)
    return np.vstack([espectro_ech(p, max_compases=max_compases) for p in piezas])


def ajustar_referencia_estratificada(
    piezas_ref: Sequence[dict],
    vectores_ref: np.ndarray | None = None,
    k: int = 5,
    min_piezas: int = 12,
    max_compases: int | None = 64,
) -> ReferenciaEstratificada:
    """Ajusta referencias ECH por estrato exacto, estructura `(banda, textura)` y global."""
    if not piezas_ref:
        raise ValueError("piezas_ref no puede estar vacio")
    X = _matriz_ech(piezas_ref, vectores_ref, max_compases=max_compases)
    global_ref = ajustar_referencia(X, k=k)
    grupos_est: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    grupos_struct: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, p in enumerate(piezas_ref):
        est = estrato_pieza(p)
        grupos_est[est].append(idx)
        grupos_struct[(est[1], est[2])].append(idx)

    umbral_n = max(2, int(min_piezas))
    por_estrato = {
        est: ajustar_referencia(X[idxs], k=k)
        for est, idxs in grupos_est.items()
        if len(idxs) >= umbral_n
    }
    por_estructura = {
        est_s: ajustar_referencia(X[idxs], k=k)
        for est_s, idxs in grupos_struct.items()
        if len(idxs) >= umbral_n
    }
    conteos = {est: len(idxs) for est, idxs in grupos_est.items()}
    return ReferenciaEstratificada(
        global_ref=global_ref,
        por_estrato=por_estrato,
        por_estructura=por_estructura,
        conteos=conteos,
        min_piezas=int(min_piezas),
        k=int(k),
    )


def _clave_ajuste_estrato(
    pieza: dict,
    ref: ReferenciaEstratificada,
) -> tuple[tuple[str, str, str] | tuple[str, str] | str, AjusteReferencia]:
    est = estrato_pieza(pieza)
    if est in ref.por_estrato:
        return est, ref.por_estrato[est]
    struct = (est[1], est[2])
    if struct in ref.por_estructura:
        return struct, ref.por_estructura[struct]
    return "global", ref.global_ref


def puntaje_anomalia_estratificado(
    piezas: Sequence[dict],
    ref: ReferenciaEstratificada,
    vectores: np.ndarray | None = None,
    max_compases: int | None = 64,
) -> np.ndarray:
    """Distancia k-NN en el estrato de cada pieza, normalizada por la mediana del estrato."""
    if not piezas:
        return np.empty(0, dtype=np.float64)
    X = _matriz_ech(piezas, vectores, max_compases=max_compases)
    salida = np.empty(len(piezas), dtype=np.float64)
    por_grupo: dict[tuple[str, str, str] | tuple[str, str] | str, tuple[AjusteReferencia, list[int]]] = {}
    for idx, p in enumerate(piezas):
        clave, aj = _clave_ajuste_estrato(p, ref)
        if clave not in por_grupo:
            por_grupo[clave] = (aj, [])
        por_grupo[clave][1].append(idx)

    for aj, idxs in por_grupo.values():
        crudos = puntaje_anomalia(X[idxs], aj, k=ref.k)
        escala_n = max(float(np.median(aj.dist_ref_knn)), 1e-6)
        salida[idxs] = crudos / escala_n
    return salida


def diagnostico_horizontes(vectores_gen: np.ndarray, ajuste: AjusteReferencia) -> dict:
    """Descompone el desvio ECH en bandas `local` (1-4), `frase` (8-16) y `seccional` (32+)."""
    X = np.atleast_2d(np.asarray(vectores_gen, dtype=np.float64))
    Z = (X - ajuste.media) / ajuste.escala
    n_h = max(1, Z.shape[1] // 3)
    bandas_idx = {
        "local": [v * n_h + j for v in range(3) for j in (0, 1, 2) if j < n_h],
        "frase": [v * n_h + j for v in range(3) for j in (3, 4) if j < n_h],
        "seccional": [v * n_h + j for v in range(3) for j in range(5, n_h)],
    }
    por_banda: dict[str, float] = {}
    magnitud_banda: dict[str, float] = {}
    for nombre, cols in bandas_idx.items():
        if not cols:
            por_banda[nombre] = 0.0
            magnitud_banda[nombre] = 0.0
        else:
            sub = Z[:, cols]
            por_banda[nombre] = float(np.mean(sub))
            magnitud_banda[nombre] = float(np.mean(np.abs(sub)))

    por_vista = {
        nombre: float(np.mean(np.abs(Z[:, v * n_h : (v + 1) * n_h])))
        for v, nombre in enumerate(("A", "B", "H"))
        if (v + 1) * n_h <= Z.shape[1]
    }
    dominante = max(magnitud_banda, key=lambda b: magnitud_banda[b])
    return {
        "por_banda": por_banda,
        "magnitud_banda": magnitud_banda,
        "por_vista": por_vista,
        "dominante": dominante,
    }


def _gram_mmd(ZX: np.ndarray, ZY: np.ndarray, gammas: tuple[float, ...]) -> np.ndarray:
    Z = np.vstack([ZX, ZY])
    zn = np.sum(Z * Z, axis=1, keepdims=True)
    d2 = np.maximum(0.0, zn + zn.T - 2.0 * (Z @ Z.T))
    K = np.zeros_like(d2)
    for g in gammas:
        K += np.exp(-g * d2)
    K /= len(gammas)
    return K


def _mmd2_de_gram(K: np.ndarray, ix: np.ndarray, iy: np.ndarray) -> float:
    Kxx = K[np.ix_(ix, ix)]
    Kyy = K[np.ix_(iy, iy)]
    Kxy = K[np.ix_(ix, iy)]
    mx = ix[:, None] != ix[None, :]
    my = iy[:, None] != iy[None, :]
    nx = int(mx.sum())
    ny = int(my.sum())
    tx = float((Kxx * mx).sum() / nx) if nx > 0 else 0.0
    ty = float((Kyy * my).sum() / ny) if ny > 0 else 0.0
    return float(tx + ty - 2.0 * Kxy.mean())


def _muestra_boot_indices(rng: np.random.Generator, low: int, high: int, size: int) -> np.ndarray:
    v = rng.integers(low, high, size=size)
    while size >= 2 and bool((v == v[0]).all()):
        v = rng.integers(low, high, size=size)
    return v


def kad_forma_estratificado(
    piezas_eval: Sequence[dict],
    ref: ReferenciaEstratificada,
    vectores_eval: np.ndarray | None = None,
    n_perm: int = 200,
    n_boot: int = 200,
    semilla: int = 0,
    max_compases: int | None = 64,
) -> dict:
    """KAD-forma estratificado (MMD² RBF ponderado por estrato con respaldo seguro para estratos chicos)."""
    X_eval = _matriz_ech(piezas_eval, vectores_eval, max_compases=max_compases)
    n_eval = len(X_eval)
    if n_eval < 2:
        diag0 = diagnostico_horizontes(X_eval, ref.global_ref) if n_eval else {
            "por_banda": {"local": 0.0, "frase": 0.0, "seccional": 0.0},
            "magnitud_banda": {"local": 0.0, "frase": 0.0, "seccional": 0.0},
            "por_vista": {"A": 0.0, "B": 0.0, "H": 0.0},
            "dominante": "local",
        }
        return {
            "kad_mmd2": 0.0,
            "p_valor": None,
            "ic95": [0.0, 0.0],
            "n_eval": n_eval,
            "n_estratos_activos": 0,
            "por_estrato": {},
            "diagnostico_horizontes": diag0,
        }

    # Asignacion con respaldo escalonado garantizando m_s >= 2 en todo grupo activo
    grupos: dict[tuple[str, str, str] | tuple[str, str] | str, list[int]] = defaultdict(list)
    ajustes_grupo: dict[tuple[str, str, str] | tuple[str, str] | str, AjusteReferencia] = {"global": ref.global_ref}
    for idx, p in enumerate(piezas_eval):
        clave, aj = _clave_ajuste_estrato(p, ref)
        grupos[clave].append(idx)
        ajustes_grupo[clave] = aj

    # 1) Estratos exactos de tamaño 1 caen a su estructura o a global
    for clave in list(grupos):
        if isinstance(clave, tuple) and len(clave) == 3 and len(grupos[clave]) < 2:
            idxs = grupos.pop(clave)
            struct = (clave[1], clave[2])
            dest = struct if struct in ref.por_estructura else "global"
            if struct in ref.por_estructura:
                ajustes_grupo[dest] = ref.por_estructura[struct]
            grupos[dest].extend(idxs)

    # 2) Estructuras con menos de 2 piezas caen a global
    for clave in list(grupos):
        if isinstance(clave, tuple) and len(clave) == 2 and len(grupos[clave]) < 2:
            idxs = grupos.pop(clave)
            grupos["global"].extend(idxs)

    # 3) Si global quedo unitario junto a otros grupos, absorber el grupo mas pequeno para asegurar m_global >= 2
    if "global" in grupos and len(grupos["global"]) == 1:
        otros = [k for k in grupos if k != "global" and grupos[k]]
        if otros:
            menor = min(otros, key=lambda k: len(grupos[k]))
            grupos["global"].extend(grupos.pop(menor))
    grupos = {k: v for k, v in grupos.items() if len(v) >= 2}
    if not grupos:
        grupos = {"global": list(range(n_eval))}
        ajustes_grupo["global"] = ref.global_ref

    estratos_info: list[dict] = []
    por_estrato_dict: dict[str, dict] = {}
    kad_obs = 0.0
    diag_bandas = {"local": 0.0, "frase": 0.0, "seccional": 0.0}
    diag_mag = {"local": 0.0, "frase": 0.0, "seccional": 0.0}
    diag_vistas = {"A": 0.0, "B": 0.0, "H": 0.0}

    for clave, idxs in grupos.items():
        aj = ajustes_grupo[clave]
        Z_ref = aj.z_ref
        Z_eval = (X_eval[idxs] - aj.media) / aj.escala
        n_r, m_s = len(Z_ref), len(Z_eval)
        K = _gram_mmd(Z_ref, Z_eval, aj.gammas)
        ix0 = np.arange(n_r)
        iy0 = np.arange(n_r, n_r + m_s)
        mmd_s = _mmd2_de_gram(K, ix0, iy0)
        peso = m_s / float(n_eval)
        kad_obs += peso * mmd_s

        diag_s = diagnostico_horizontes(X_eval[idxs], aj)
        for b in diag_bandas:
            diag_bandas[b] += peso * diag_s["por_banda"][b]
            diag_mag[b] += peso * diag_s["magnitud_banda"][b]
        for v in diag_vistas:
            diag_vistas[v] += peso * diag_s["por_vista"][v]

        etiqueta = "|".join(clave) if isinstance(clave, tuple) else str(clave)
        por_estrato_dict[etiqueta] = {
            "n_ref": n_r,
            "n_eval": m_s,
            "peso": round(peso, 6),
            "mmd2": float(mmd_s),
            "diagnostico": diag_s,
        }
        estratos_info.append({"n_r": n_r, "m_s": m_s, "peso": peso, "K": K, "ix0": ix0, "iy0": iy0})

    rng = np.random.default_rng(semilla)
    p_val: float | None = None
    if n_perm > 0:
        mayores = 0
        for _ in range(n_perm):
            stat_b = 0.0
            for info in estratos_info:
                todos = rng.permutation(info["n_r"] + info["m_s"])
                stat_b += info["peso"] * _mmd2_de_gram(info["K"], todos[: info["n_r"]], todos[info["n_r"] :])
            if stat_b >= kad_obs:
                mayores += 1
        p_val = float((mayores + 1) / (n_perm + 1))

    if n_boot > 0:
        boots = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            stat_b = 0.0
            for info in estratos_info:
                bx = _muestra_boot_indices(rng, 0, info["n_r"], info["n_r"])
                by = _muestra_boot_indices(rng, info["n_r"], info["n_r"] + info["m_s"], info["m_s"])
                stat_b += info["peso"] * _mmd2_de_gram(info["K"], bx, by)
            boots[b] = stat_b
        ic95 = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
    else:
        ic95 = [float(kad_obs), float(kad_obs)]

    dom = max(diag_mag, key=lambda b: diag_mag[b])
    return {
        "kad_mmd2": float(kad_obs),
        "p_valor": p_val,
        "ic95": ic95,
        "n_eval": n_eval,
        "n_estratos_activos": len(estratos_info),
        "por_estrato": por_estrato_dict,
        "diagnostico_horizontes": {
            "por_banda": diag_bandas,
            "magnitud_banda": diag_mag,
            "por_vista": diag_vistas,
            "dominante": dom,
        },
    }


def pieza_desde_interpretacion(
    it,
    inicios: Sequence[int],
    largos: Sequence[int],
    pieza_id: str = "interp",
    fuente: str = "interp",
) -> dict:
    """Convierte una `Interpretacion` de `fuga.interprete` a diccionario continuo para ECH/coherencia."""
    compases_s = (
        [float(it.segundos(tk)) for tk in (list(inicios) + [inicios[-1] + largos[-1]])]
        if inicios and largos
        else []
    )
    eventos_s = [(float(t0), float(dur), int(p), int(part)) for t0, dur, p, _vel, part in it.eventos]
    n_partes = len({int(e[4]) for e in it.eventos}) or 1
    return {
        "id": pieza_id,
        "fuente": fuente,
        "partes": n_partes,
        "eventos_s": eventos_s,
        "compases_s": compases_s,
    }


def _proyectar_en_reloj(t_s: float, comp_src: Sequence[float], comp_dst: Sequence[float]) -> float:
    if len(comp_src) < 2 or len(comp_src) != len(comp_dst):
        return t_s
    idx = int(np.searchsorted(comp_src, t_s, side="right")) - 1
    idx = max(0, min(len(comp_src) - 2, idx))
    span = max(1e-9, comp_src[idx + 1] - comp_src[idx])
    frac = (t_s - comp_src[idx]) / span
    return float(comp_dst[idx] + frac * (comp_dst[idx + 1] - comp_dst[idx]))


def coherencia_doble_salida(
    partitura: dict,
    ejecucion: dict,
    tol_onset_s: float = 0.055,
    max_compases: int | None = 64,
) -> dict:
    """Mide coherencia simbólica↔ejecución: Note-F1 alineado a compás y distancia estructural ECH."""
    part_eval = partitura
    if "notas" in partitura and "eventos_s" not in partitura:
        fusionadas: dict[tuple[int, int, int], int] = {}
        for on, dur, pit, part in partitura["notas"]:
            clave = (int(part), int(on), int(pit))
            d_i = max(1, int(dur))
            if clave not in fusionadas or d_i > fusionadas[clave]:
                fusionadas[clave] = d_i
        notas_u = sorted((on, d, pit, part) for (part, on, pit), d in fusionadas.items())
        part_eval = {**partitura, "notas": notas_u}

    ev_p, comp_p = a_segundos(part_eval, max_compases=None)
    ev_e, comp_e = a_segundos(ejecucion, max_compases=None)
    comp_src = comp_p
    comp_dst = comp_e
    usar_proy = len(comp_p) >= 2 and len(comp_e) == len(comp_p)
    if "notas" in part_eval and "compases" in part_eval and ejecucion.get("compases_s"):
        inis_t, largos_t = compases_de(part_eval)
        tpq_p = float(part_eval.get("tpq", 12) or 12)
        seg_tk = 60.0 / (_tempo_bpm(part_eval) * tpq_p)
        comp_tok_s = [float(tk) * seg_tk for tk in (inis_t + [inis_t[-1] + largos_t[-1]])]
        if len(comp_tok_s) >= 2 and len(comp_tok_s) == len(ejecucion["compases_s"]):
            comp_src = comp_tok_s
            comp_dst = ejecucion["compases_s"]
            usar_proy = True

    por_pitch: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for idx_e, (t_e, _, p_e, _) in enumerate(ev_e):
        por_pitch[int(p_e)].append((idx_e, float(t_e)))

    usados: set[int] = set()
    aciertos = 0
    desvios_ms: list[float] = []
    for t_p, _, p_p, _ in ev_p:
        t_esp = _proyectar_en_reloj(float(t_p), comp_src, comp_dst) if usar_proy else float(t_p)
        cands = por_pitch.get(int(p_p), [])
        mejor_idx = None
        mejor_dt = tol_onset_s + 1.0
        for idx_e, t_e in cands:
            if idx_e in usados:
                continue
            dt = abs(t_e - t_esp)
            if dt <= tol_onset_s and dt < mejor_dt:
                mejor_dt = dt
                mejor_idx = idx_e
        if mejor_idx is not None:
            usados.add(mejor_idx)
            aciertos += 1
            desvios_ms.append(mejor_dt * 1000.0)

    n_p, n_e = len(ev_p), len(ev_e)
    prec = aciertos / n_e if n_e else (1.0 if n_p == 0 else 0.0)
    rec = aciertos / n_p if n_p else (1.0 if n_e == 0 else 0.0)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    desv_med = float(np.median(desvios_ms)) if desvios_ms else float("nan")

    v_p = espectro_ech(part_eval, max_compases=max_compases)
    v_e = espectro_ech(ejecucion, max_compases=max_compases)
    dist_l2 = float(np.linalg.norm(v_e - v_p))
    dist_rel = float(dist_l2 / max(float(np.linalg.norm(v_p)), 1e-9))

    return {
        "n_partitura": n_p,
        "n_ejecucion": n_e,
        "aciertos": aciertos,
        "precision": float(prec),
        "recall": float(rec),
        "nota_f1": float(f1),
        "desvio_mediano_ms": desv_med,
        "distancia_ech_l2": dist_l2,
        "distancia_ech_rel": dist_rel,
    }


# ------------------------------------------------------------------ escalera metamórfica

def _segmentar_por_compas(pieza: dict) -> tuple[list[int], list[int], list[list[tuple[int, int, int, int]]]]:
    inis, largos = compases_de(pieza)
    bloques: list[list[tuple[int, int, int, int]]] = [[] for _ in inis]
    for on, dur, pitch, parte in pieza.get("notas", []):
        # Búsqueda binaria simple sobre inis
        lo, hi = 0, len(inis) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if inis[mid] <= on:
                lo = mid
            else:
                hi = mid - 1
        bloques[lo].append((int(on) - inis[lo], int(dur), int(pitch), int(parte)))
    return inis, largos, bloques


def _reconstruir_desde_bloques(
    base: dict,
    bloques: list[list[tuple[int, int, int, int]]],
    largos: list[int],
    sufijo_id: str,
) -> dict:
    notas = []
    compases = []
    tick = 0
    for seg, lar in zip(bloques, largos, strict=True):
        compases.append(tick)
        for rel_on, dur, pitch, parte in seg:
            notas.append((tick + rel_on, dur, pitch, parte))
        tick += lar
    notas.sort(key=lambda x: (x[0], x[2], x[3]))
    return {
        "id": f"{base.get('id', 'pieza')}::{sufijo_id}",
        "tpq": base.get("tpq", 12),
        "tempo": _tempo_bpm(base),
        "compases": compases,
        "notas": notas,
    }


def destruir(pieza: dict, tipo: str, semilla: int = 0, pareja: dict | None = None) -> dict:
    """Aplica el destructor metamórfico `tipo` (`D1..D7`) sin mutar `pieza`."""
    rng = random.Random(semilla)
    notas = [tuple(n) for n in pieza.get("notas", [])]
    if not notas:
        return dict(pieza)

    if tipo == "D1":
        # Barajado global de posiciones entre notas (rompe melodía, armonía y forma)
        on_dur = [(o, d) for o, d, _, _ in notas]
        p_v = [(p, v) for _, _, p, v in notas]
        rng.shuffle(p_v)
        nuevas = sorted(((o, d, p, v) for (o, d), (p, v) in zip(on_dur, p_v, strict=True)))
        return {**pieza, "id": f"{pieza.get('id', 'p')}::D1", "notas": nuevas}

    if tipo == "D2":
        # Colapso rítmico: ritmo uniforme manteniendo el orden de alturas
        tpq = int(pieza.get("tpq", 12) or 12)
        paso = max(2, tpq // 2)
        nuevas = []
        t_cur = 0
        notas_ord = sorted(notas, key=lambda x: (x[0], x[2], x[3]))
        ant_on = notas_ord[0][0]
        for on, _dur, pitch, parte in notas_ord:
            if on > ant_on:
                t_cur += paso
                ant_on = on
            nuevas.append((t_cur, paso, pitch, parte))
        compases = list(range(0, max(t_cur + paso, tpq * 4), max(tpq * 4, 48)))
        return {**pieza, "id": f"{pieza.get('id', 'p')}::D2", "compases": compases, "notas": nuevas}

    if tipo == "D3":
        # Ruido tonal local ±2..5 semitonos por nota (rompe tonalidad e intervalos)
        deltas = (-5, -4, -3, -2, 2, 3, 4, 5)
        nuevas = [
            (o, d, max(21, min(108, p + rng.choice(deltas))), v)
            for o, d, p, v in notas
        ]
        return {**pieza, "id": f"{pieza.get('id', 'p')}::D3", "notas": nuevas}

    inis, largos, bloques = _segmentar_por_compas(pieza)
    n_c = len(bloques)

    if tipo == "D4":
        # Permutación de compases completos
        idxs = list(range(n_c))
        if n_c > 1:
            rng.shuffle(idxs)
            if idxs == list(range(n_c)):
                idxs.reverse()
        return _reconstruir_desde_bloques(
            pieza, [bloques[i] for i in idxs], [largos[i] for i in idxs], "D4"
        )

    if tipo == "D5":
        # Permutación de bloques de 4 compases
        tam = 4
        grupos = [list(range(i, min(i + tam, n_c))) for i in range(0, n_c, tam)]
        if len(grupos) > 1:
            orig = list(grupos)
            rng.shuffle(grupos)
            if grupos == orig:
                grupos.reverse()
        idxs = [i for g in grupos for i in g]
        return _reconstruir_desde_bloques(
            pieza, [bloques[i] for i in idxs], [largos[i] for i in idxs], "D5"
        )

    if tipo == "D6":
        # Collage entre piezas distintas: primera mitad de `pieza` + segunda mitad de `pareja`
        mitad = max(1, n_c // 2)
        if pareja is not None and pareja.get("notas"):
            _, largos_b, bloques_b = _segmentar_por_compas(pareja)
            m_b = max(1, len(bloques_b) // 2)
            bl_comb = bloques[:mitad] + bloques_b[m_b:]
            la_comb = largos[:mitad] + largos_b[m_b:]
        else:
            tr_seg = [
                [(on, dur, max(21, min(108, pitch + 6)), parte) for on, dur, pitch, parte in b]
                for b in reversed(bloques[mitad:])
            ]
            bl_comb = bloques[:mitad] + tr_seg
            la_comb = largos[:mitad] + list(reversed(largos[mitad:]))
        return _reconstruir_desde_bloques(pieza, bl_comb, la_comb, "D6")

    if tipo == "D7":
        # Destructor adversarial: repetición periódica degenerada de los primeros 4 compases
        ventana = min(4, n_c)
        bl_rep = [bloques[i % ventana] for i in range(n_c)]
        la_rep = [largos[i % ventana] for i in range(n_c)]
        return _reconstruir_desde_bloques(pieza, bl_rep, la_rep, "D7")

    raise ValueError(f"Destructor desconocido: {tipo!r}")


def transformar_invariante(pieza: dict, tipo: str, semilla: int = 0) -> dict:
    """Aplica una transformación invariante `T1..T6` sin mutar `pieza`."""
    rng = random.Random(semilla)
    notas = [tuple(n) for n in pieza.get("notas", [])]
    if not notas:
        return dict(pieza)

    if tipo == "T1":
        # Transposición cromática uniforme dentro de [0, 127]
        min_p = min(n[2] for n in notas)
        max_p = max(n[2] for n in notas)
        cands = [k for k in range(-7, 8) if k != 0 and 0 <= min_p + k and max_p + k <= 127]
        k = rng.choice(cands) if cands else (1 if max_p < 127 else -1)
        return {
            **pieza,
            "id": f"{pieza.get('id', 'p')}::T1",
            "notas": [(o, d, p + k, v) for o, d, p, v in notas],
        }

    if tipo == "T2":
        # Escalado uniforme de tempo × alpha
        alpha = rng.choice((0.70, 0.85, 1.20, 1.35))
        return {
            **pieza,
            "id": f"{pieza.get('id', 'p')}::T2",
            "tempo": _tempo_bpm(pieza) * alpha,
        }

    if tipo == "T3":
        # Recorte o inserción de silencio inicial previo al primer compás ocupado
        min_on = min(o for o, *_ in notas)
        inis, largos = compases_de(pieza)
        if min_on >= (largos[0] if largos else 48):
            primer_ocupado = max((i for i, ini in enumerate(inis) if ini <= min_on), default=0)
            desp = inis[primer_ocupado]
            return {
                **pieza,
                "id": f"{pieza.get('id', 'p')}::T3",
                "compases": [c - desp for c in inis[primer_ocupado:]],
                "notas": [(o - desp, d, p, v) for o, d, p, v in notas],
            }
        # Si no había silencio inicial, inserta 2 compases vacíos al principio
        paso = largos[0] if largos else 48
        offset = 2 * paso
        return {
            **pieza,
            "id": f"{pieza.get('id', 'p')}::T3",
            "compases": [0, paso] + [c + offset for c in inis],
            "notas": [(o + offset, d, p, v) for o, d, p, v in notas],
        }

    if tipo == "T4":
        # Truncamiento de cola manteniendo >= 16 compases
        inis, largos, bloques = _segmentar_por_compas(pieza)
        n_c = len(bloques)
        keep = max(min(16, n_c), int(round(0.75 * n_c)))
        return _reconstruir_desde_bloques(pieza, bloques[:keep], largos[:keep], "T4")

    if tipo == "T5":
        # Enmienda X2: microtiming continuo gaussiano acotado en ±10 ms sobre ataques en segundos
        eventos_s, comp_s = a_segundos(pieza, max_compases=None)
        if not eventos_s:
            return dict(pieza)
        desplazados: list[EventoS] = []
        for t_on, dur, pitch, parte in eventos_s:
            eps = max(-0.010, min(0.010, rng.gauss(0.0, 0.004)))
            desplazados.append((max(0.0, t_on + eps), dur, pitch, parte))
        return {
            "id": f"{pieza.get('id', 'p')}::T5",
            "eventos_s": desplazados,
            "compases_s": comp_s,
        }

    if tipo == "T6":
        # Re-subdivisión de resolución temporal y pulso (tpq * 2, ticks * 2, preservando duración en s)
        tpq = int(pieza.get("tpq", 12) or 12)
        inis, _ = _compases_limpios(pieza)
        return {
            **pieza,
            "id": f"{pieza.get('id', 'p')}::T6",
            "tpq": tpq * 2,
            "compases": [c * 2 for c in inis],
            "notas": [(o * 2, d * 2, p, v) for o, d, p, v in notas],
        }

    raise ValueError(f"Transformación desconocida: {tipo!r}")
