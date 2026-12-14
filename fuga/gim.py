"""GIM — Guardia Invariante de Memorización (RFC-FUGA-3).

Implementa la secuencia skyline invariante φ_A(x) = [(Δp_i, Δτ_i)], el índice invertido con frecuencia
documental por libro/origen, la búsqueda de coincidencia máxima continua λ(x), calibración de nulo humano
(n*, ERR), deduplicación invariante frente a huella cruda y el callback de veto en decodificación SMC.
"""
from __future__ import annotations

import bisect
import hashlib
import math
import struct
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from .ech import TOL_ACORDE_S, EventoS, _tempo_bpm, a_segundos, agrupar_ataques
from .tokenizer import MAX_PARTES, Decodificador, Vocab, compases_de, transformar

TokenInv = tuple[int, int]  # (delta_pitch, bin_log_ioi)


def _codificar_token(tok: TokenInv) -> int:
    dp, rb = tok
    return (max(-48, min(48, dp)) + 48) * 73 + (max(-36, min(36, rb)) + 36) + 1


def _secuencia_desde_eventos(eventos: Sequence[EventoS], tol_s: float = TOL_ACORDE_S) -> list[TokenInv]:
    if not eventos:
        return []
    grupos = agrupar_ataques(eventos, tol_s=tol_s)
    if len(grupos) < 2:
        return []
    iois = [max(0.025, grupos[i][0] - grupos[i - 1][0]) for i in range(1, len(grupos))]
    s_prev = max(ev[2] for ev in grupos[0][1])
    out: list[TokenInv] = []
    for idx in range(1, len(grupos)):
        s_cur = max(ev[2] for ev in grupos[idx][1])
        dp = max(-48, min(48, s_cur - s_prev))
        if idx == 1:
            r_bin = 0
        else:
            ratio = iois[idx - 1] / iois[idx - 2]
            r_bin = max(-36, min(36, int(round(12.0 * math.log2(ratio)))))
        out.append((dp, r_bin))
        s_prev = s_cur
    return out


def secuencia_invariante(
    pieza: dict,
    max_compases: int | None = None,
    tol_s: float = TOL_ACORDE_S,
) -> list[TokenInv]:
    """Calcula la secuencia skyline invariante φ_A(x) = [(Δp_i, Δτ_i)] en tiempo continuo."""
    eventos, _ = a_segundos(pieza, max_compases=max_compases)
    return _secuencia_desde_eventos(eventos, tol_s=tol_s)


def _origen_de(pieza: dict, idx: int) -> str:
    pid = str(pieza.get("id", f"pieza_{idx}"))
    return pid.split("#", 1)[0]


@dataclass
class IndiceGIM:
    """Índice invertido por k-gramas invariantes con frecuencia documental por origen."""

    seqs: list[tuple[int, ...]]
    ids: list[str]
    origenes: list[str]
    k_gram: int
    invertido: dict[tuple[int, ...], list[tuple[int, int]]]
    df_origen: dict[tuple[int, ...], int]
    n_origenes: int
    df_max_postings: int = 800
    _avisados: set[tuple[int, ...]] = field(default_factory=set)

    def contiene_hgrama(self, gram: Sequence[int]) -> bool:
        """Comprueba en O(postings) si `gram` (longitud >= k_gram) aparece exactamente en el índice."""
        h = len(gram)
        if h < self.k_gram:
            return False
        ancla = tuple(gram[: self.k_gram])
        postings = self.invertido.get(ancla)
        if not postings:
            return False
        objetivo = tuple(gram)
        for p_idx, pos in postings[: self.df_max_postings]:
            seq = self.seqs[p_idx]
            if pos + h <= len(seq) and seq[pos : pos + h] == objetivo:
                return True
        return False


def construir_indice(
    piezas: Sequence[dict],
    k_gram: int = 4,
    df_max_postings: int = 800,
    max_compases: int | None = None,
) -> IndiceGIM:
    """Indexa `piezas` mediante k-gramas de su secuencia invariante φ_A."""
    seqs: list[tuple[int, ...]] = []
    ids: list[str] = []
    origenes: list[str] = []
    invertido: dict[tuple[int, ...], list[tuple[int, int]]] = defaultdict(list)
    df_sets: dict[tuple[int, ...], set[str]] = defaultdict(set)

    for idx, p in enumerate(piezas):
        toks = tuple(_codificar_token(t) for t in secuencia_invariante(p, max_compases=max_compases))
        pid = str(p.get("id", f"pieza_{idx}"))
        orig = _origen_de(p, idx)
        seqs.append(toks)
        ids.append(pid)
        origenes.append(orig)
        if len(toks) < k_gram:
            continue
        for pos in range(len(toks) - k_gram + 1):
            gram = toks[pos : pos + k_gram]
            invertido[gram].append((idx, pos))
            df_sets[gram].add(orig)

    df_origen = {g: len(origs) for g, origs in df_sets.items()}
    return IndiceGIM(
        seqs=seqs,
        ids=ids,
        origenes=origenes,
        k_gram=k_gram,
        invertido=dict(invertido),
        df_origen=df_origen,
        n_origenes=max(1, len(set(origenes))),
        df_max_postings=df_max_postings,
    )


def coincidencia_maxima(
    pieza: dict,
    indice: IndiceGIM,
    ignorar_id: str | None = None,
    max_compases: int | None = None,
) -> dict:
    """Longitud máxima de subcadena invariante continua λ(x) de `pieza` presente en `indice`."""
    toks = tuple(_codificar_token(t) for t in secuencia_invariante(pieza, max_compases=max_compases))
    k = indice.k_gram
    if len(toks) < k or not indice.invertido:
        return {
            "longitud_max": 0,
            "id_match": None,
            "origen_match": None,
            "df_origen_match": 0,
            "pos_consulta": None,
            "pos_origen": None,
            "n_tokens": len(toks),
        }

    mejor_len = 0
    mejor_info: tuple[int, int, int, tuple[int, ...]] | None = None  # (p_idx, pos_orig, pos_q, anchor)
    diags_vistas: set[tuple[int, int]] = set()
    m = len(toks)

    for pos_q in range(m - k + 1):
        if m - pos_q <= mejor_len:
            break
        ancla = toks[pos_q : pos_q + k]
        postings = indice.invertido.get(ancla)
        if not postings:
            continue
        # Saltar k-gramas hiper-frecuentes solo si superan el tope duro; aun así prioriza menores desplazamientos
        for p_idx, pos_o in postings[: indice.df_max_postings]:
            if ignorar_id is not None and indice.ids[p_idx] == ignorar_id:
                continue
            diag = (p_idx, pos_o - pos_q)
            if diag in diags_vistas:
                continue
            diags_vistas.add(diag)
            ref = indice.seqs[p_idx]
            n_ref = len(ref)
            if n_ref - pos_o <= mejor_len:
                continue
            l_ext = k
            while pos_q + l_ext < m and pos_o + l_ext < n_ref and toks[pos_q + l_ext] == ref[pos_o + l_ext]:
                l_ext += 1
            if l_ext > mejor_len:
                mejor_len = l_ext
                mejor_info = (p_idx, pos_o, pos_q, ancla)

    if mejor_info is None:
        return {
            "longitud_max": 0,
            "id_match": None,
            "origen_match": None,
            "df_origen_match": 0,
            "pos_consulta": None,
            "pos_origen": None,
            "n_tokens": m,
        }

    p_idx, pos_o, pos_q, ancla = mejor_info
    return {
        "longitud_max": int(mejor_len),
        "id_match": indice.ids[p_idx],
        "origen_match": indice.origenes[p_idx],
        "df_origen_match": int(indice.df_origen.get(ancla, 1)),
        "pos_consulta": int(pos_q),
        "pos_origen": int(pos_o),
        "n_tokens": m,
    }


def _tokens_crudos(pieza: dict) -> tuple[tuple[int, int, int], ...]:
    notas = sorted(pieza.get("notas", []), key=lambda x: (x[0], x[2], x[3]))
    if len(notas) < 2:
        return ()
    out = []
    ant_on = int(notas[0][0])
    for on, dur, pitch, _ in notas:
        out.append((int(pitch), int(dur), int(on) - ant_on))
        ant_on = int(on)
    return tuple(out)


def _componentes_duplicados(
    piezas: Sequence[dict],
    h: int = 8,
    umbral_jaccard: float = 0.5,
    modo: str = "invariante",
    max_postings: int = 1200,
) -> tuple[list[str], list[int], int]:
    """Calcula componentes conexas de piezas duplicadas mediante Union-Find sobre h-gramas."""
    n = len(piezas)
    ids = [str(p.get("id", f"pieza_{i}")) for i, p in enumerate(piezas)]
    conjuntos: list[frozenset] = []
    invertido: dict[tuple, list[int]] = defaultdict(list)

    for idx, p in enumerate(piezas):
        if modo == "invariante":
            seq = tuple(_codificar_token(t) for t in secuencia_invariante(p))
        elif modo == "crudo":
            seq = _tokens_crudos(p)
        else:
            raise ValueError(f"Modo desconocido en agrupar_duplicados: {modo!r}")
        if len(seq) < h:
            conjuntos.append(frozenset())
            continue
        grams = frozenset(seq[i : i + h] for i in range(len(seq) - h + 1))
        conjuntos.append(grams)
        for g in grams:
            invertido[g].append(idx)

    pares_comunes: Counter[tuple[int, int]] = Counter()
    for plist in invertido.values():
        m = len(plist)
        if m < 2 or m > max_postings:
            continue
        for a in range(m):
            ia = plist[a]
            sa = len(conjuntos[ia])
            for b in range(a + 1, m):
                ib = plist[b]
                sb = len(conjuntos[ib])
                if min(sa, sb) < umbral_jaccard * max(sa, sb):
                    continue
                pares_comunes[(ia, ib)] += 1

    padre = list(range(n))

    def _find(x: int) -> int:
        while padre[x] != x:
            padre[x] = padre[padre[x]]
            x = padre[x]
        return x

    def _union(x: int, y: int) -> None:
        rx, ry = _find(x), _find(y)
        if rx != ry:
            if rx < ry:
                padre[ry] = rx
            else:
                padre[rx] = ry

    n_pares = 0
    for (ia, ib), inter in pares_comunes.items():
        union_tam = len(conjuntos[ia]) + len(conjuntos[ib]) - inter
        if union_tam > 0 and (inter / union_tam) >= umbral_jaccard:
            n_pares += 1
            _union(ia, ib)

    for i in range(n):
        _find(i)
    return ids, padre, n_pares


def agrupar_duplicados(
    piezas: Sequence[dict],
    h: int = 8,
    umbral_jaccard: float = 0.5,
    modo: str = "invariante",
    max_postings: int = 1200,
) -> dict:
    """Agrupa piezas duplicadas o casi duplicadas mediante Jaccard ≥ `umbral_jaccard` sobre `h`-gramas."""
    n = len(piezas)
    ids, padre, n_pares = _componentes_duplicados(
        piezas, h=h, umbral_jaccard=umbral_jaccard, modo=modo, max_postings=max_postings
    )
    grupos_map: dict[int, list[str]] = defaultdict(list)
    for i in range(n):
        grupos_map[padre[i]].append(ids[i])

    multi = [sorted(g) for g in grupos_map.values() if len(g) > 1]
    multi.sort(key=lambda g: (-len(g), g[0]))
    return {
        "modo": modo,
        "h": h,
        "umbral_jaccard": umbral_jaccard,
        "n_piezas": n,
        "n_clusters_total": len(grupos_map),
        "n_clusters_multi": len(multi),
        "n_en_clusters_multi": sum(len(g) for g in multi),
        "n_pares_duplicados": n_pares,
        "clusters": multi,
    }


def _clave_completitud(pieza: dict) -> tuple[int, int, int, int]:
    progs = pieza.get("programas")
    n_prog = len(progs) if isinstance(progs, (dict, list, tuple)) else 0
    return (
        len(pieza.get("notas", [])),
        int(pieza.get("partes", 1) or 1),
        len(pieza.get("compases", [])),
        n_prog,
    )


def etiquetar_clusters(
    piezas: Sequence[dict],
    h: int = 8,
    umbral_jaccard: float = 0.5,
    modo: str = "invariante",
    max_postings: int = 1200,
    deduplicar: bool = False,
) -> tuple[list[dict], dict]:
    """Estampa `cluster_id` determinista por componente invariante y opcionalmente deduplica por clúster."""
    n = len(piezas)
    if n == 0:
        return [], {
            "modo": modo,
            "h": h,
            "umbral_jaccard": umbral_jaccard,
            "n_piezas": 0,
            "n_clusters_total": 0,
            "n_clusters_multi": 0,
            "n_en_clusters_multi": 0,
            "n_pares_duplicados": 0,
            "n_conservadas": 0,
        }

    ids, padre, n_pares = _componentes_duplicados(
        piezas, h=h, umbral_jaccard=umbral_jaccard, modo=modo, max_postings=max_postings
    )
    comps: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        comps[padre[idx]].append(idx)

    freq_ids = Counter(ids)
    etiquetadas: list[dict | None] = [None] * n
    representantes: list[int] = []
    n_multi = 0
    n_en_multi = 0

    for indices in comps.values():
        if len(indices) > 1:
            n_multi += 1
            n_en_multi += len(indices)
            clave = min(ids[j] for j in indices)
        else:
            j0 = indices[0]
            clave = f"{ids[j0]}@{j0}" if freq_ids[ids[j0]] > 1 else ids[j0]
        cid = f"cl_{hashlib.sha1(clave.encode('utf-8')).hexdigest()[:12]}"
        for j in indices:
            etiquetadas[j] = {**piezas[j], "cluster_id": cid}
        mejor = min(indices, key=lambda j: (tuple(-x for x in _clave_completitud(piezas[j])), ids[j], j))
        representantes.append(mejor)

    if deduplicar:
        salida = [etiquetadas[j] for j in sorted(representantes) if etiquetadas[j] is not None]
    else:
        salida = [p for p in etiquetadas if p is not None]

    resumen = {
        "modo": modo,
        "h": h,
        "umbral_jaccard": umbral_jaccard,
        "n_piezas": n,
        "n_clusters_total": len(comps),
        "n_clusters_multi": n_multi,
        "n_en_clusters_multi": n_en_multi,
        "n_pares_duplicados": n_pares,
        "n_conservadas": len(salida),
    }
    return salida, resumen


def _hash_goldfish(kappa: tuple[int, ...], sal: str) -> int:
    h = hashlib.blake2b(digest_size=8)
    h.update(sal.encode("utf-8") + b"|")
    h.update(struct.pack(f"<{len(kappa)}i", *kappa))
    return int.from_bytes(h.digest(), "little")


def _grupos_crudos_ticks(pieza: dict) -> list[tuple[int, list[tuple[int, int, int, int]]]]:
    notas = sorted(
        (
            (int(o), max(1, int(d)), int(p), int(v))
            for o, d, p, v in pieza.get("notas", [])
            if int(v) < MAX_PARTES
        ),
        key=lambda x: (x[0], -x[2], x[3]),
    )
    if not notas:
        return []
    grupos: list[tuple[int, list[tuple[int, int, int, int]]]] = []
    on_act = notas[0][0]
    buf: list[tuple[int, int, int, int]] = [notas[0]]
    for n in notas[1:]:
        if n[0] == on_act:
            buf.append(n)
        else:
            grupos.append((on_act, buf))
            on_act = n[0]
            buf = [n]
    grupos.append((on_act, buf))
    return grupos


def _secuencia_cruda_ataques(
    pieza: dict,
    grupos: Sequence[tuple[int, list[tuple[int, int, int, int]]]] | None = None,
) -> list[int]:
    """Tokens crudos por grupo de ataque (dependientes de altura absoluta, duracion e IOI en ticks)."""
    gr = _grupos_crudos_ticks(pieza) if grupos is None else grupos
    if len(gr) < 2:
        return []
    out: list[int] = []
    for i in range(1, len(gr)):
        on_i, notes_i = gr[i]
        ioi = min(512, max(1, on_i - gr[i - 1][0]))
        s_abs = max(n[2] for n in notes_i)
        d_max = min(256, max(1, max(n[1] for n in notes_i)))
        out.append(((s_abs + 1) * 513 + ioi) * 257 + d_max)
    return out


def tabla_df_goldfish(
    piezas: Sequence[dict],
    ventana: int = 4,
    h_cluster: int = 8,
    umbral_jaccard: float = 0.5,
    modo: str = "invariante",
) -> dict[tuple[int, ...], int]:
    """Frecuencia documental por clúster invariante (o por fuente/origen en modo crudo)."""
    if modo not in ("invariante", "crudo"):
        raise ValueError(f"Modo Goldfish desconocido: {modo!r}")
    if not piezas:
        return {}
    if modo == "crudo":
        cids = [str(p["cluster_id"]) if p.get("cluster_id") else _origen_de(p, i) for i, p in enumerate(piezas)]
        df_sets: dict[tuple[int, ...], set[str]] = defaultdict(set)
        for p, cid in zip(piezas, cids, strict=True):
            toks = tuple(_secuencia_cruda_ataques(p))
            if len(toks) < ventana:
                continue
            for i in range(len(toks) - ventana + 1):
                df_sets[toks[i : i + ventana]].add(cid)
        return {k: len(v) for k, v in df_sets.items()}

    if all(p.get("cluster_id") for p in piezas):
        cids = [str(p["cluster_id"]) for p in piezas]
    else:
        et, _ = etiquetar_clusters(piezas, h=h_cluster, umbral_jaccard=umbral_jaccard, modo="invariante")
        cids = [str(p["cluster_id"]) for p in et]
    df_sets = defaultdict(set)
    for p, cid in zip(piezas, cids, strict=True):
        toks = tuple(_codificar_token(t) for t in secuencia_invariante(p, max_compases=None))
        if len(toks) < ventana:
            continue
        for i in range(len(toks) - ventana + 1):
            df_sets[toks[i : i + ventana]].add(cid)
    return {k: len(v) for k, v in df_sets.items()}


def indices_ataques_goldfish(
    pieza: dict,
    k: int = 4,
    df_max: int = 3,
    sal: str = "fuga-gim-v1",
    df_tabla: dict[tuple[int, ...], int] | None = None,
    ventana: int = 4,
    eximir_repeticion_interna: bool = True,
    modo: str = "invariante",
) -> set[int]:
    """Índices de grupos de ataque de `pieza` cuya pérdida se enmascara (`invariante` o `crudo`)."""
    if modo not in ("invariante", "crudo"):
        raise ValueError(f"Modo Goldfish desconocido: {modo!r}")
    if k <= 0:
        return set()
    if modo == "crudo":
        grupos_tk = _grupos_crudos_ticks(pieza)
        toks = _secuencia_cruda_ataques(pieza, grupos_tk)
        n_grupos = len(grupos_tk)
    else:
        eventos, _ = a_segundos(pieza, max_compases=None)
        if not eventos:
            return set()
        grupos = agrupar_ataques(eventos, tol_s=TOL_ACORDE_S)
        toks = [_codificar_token(t) for t in _secuencia_desde_eventos(eventos, tol_s=TOL_ACORDE_S)]
        n_grupos = len(grupos)

    if len(toks) < ventana or n_grupos <= ventana:
        return set()
    enmascarados: set[int] = set()
    vistos: set[tuple[int, ...]] = set()
    for g in range(ventana, n_grupos):
        kappa = tuple(toks[g - ventana : g])
        if eximir_repeticion_interna and kappa in vistos:
            continue
        vistos.add(kappa)
        df = df_tabla.get(kappa, 1) if df_tabla is not None else 1
        if df <= df_max and (_hash_goldfish(kappa, sal) % k) == 0:
            enmascarados.add(g)
    return enmascarados


def ataques_goldfish_pieza(
    pieza: dict,
    k: int = 4,
    df_max: int = 3,
    sal: str = "fuga-gim-v1",
    df_tabla: dict[tuple[int, ...], int] | None = None,
    ventana: int = 4,
    eximir_repeticion_interna: bool = True,
    modo: str = "invariante",
) -> set[tuple[int, int]]:
    """Coordenadas cuantizadas `(compas, pos)` cuyos tokens de nota quedan exentos de pérdida Goldfish."""
    if modo not in ("invariante", "crudo"):
        raise ValueError(f"Modo Goldfish desconocido: {modo!r}")
    if k <= 0 or not pieza.get("notas"):
        return set()
    idx_g = indices_ataques_goldfish(
        pieza,
        k=k,
        df_max=df_max,
        sal=sal,
        df_tabla=df_tabla,
        ventana=ventana,
        eximir_repeticion_interna=eximir_repeticion_interna,
        modo=modo,
    )
    if not idx_g:
        return set()
    ini, largos = compases_de(pieza)
    if modo == "crudo":
        grupos_tk = _grupos_crudos_ticks(pieza)
        out_c: set[tuple[int, int]] = set()
        for g in sorted(idx_g):
            if g >= len(grupos_tk):
                continue
            on = grupos_tk[g][0]
            if on < ini[0]:
                continue
            b = bisect.bisect_right(ini, on) - 1
            pos = on - ini[b]
            if pos < largos[b]:
                out_c.add((b, pos))
        return out_c

    eventos, _ = a_segundos(pieza, max_compases=None)
    grupos = agrupar_ataques(eventos, tol_s=TOL_ACORDE_S)
    rangos = [
        (
            min(ev[0] for ev in grupos[g][1]) - 1e-7,
            max(ev[0] for ev in grupos[g][1]) + 1e-7,
        )
        for g in sorted(idx_g)
        if g < len(grupos)
    ]
    if not rangos:
        return set()
    tpq = float(pieza.get("tpq", 12) or 12)
    seg_por_tick = 60.0 / (_tempo_bpm(pieza) * tpq)
    inicios_r = [lo for lo, _ in rangos]
    out: set[tuple[int, int]] = set()
    for on, _dur, _pitch, parte in pieza["notas"]:
        if parte >= MAX_PARTES or on < ini[0]:
            continue
        t_on = float(on) * seg_por_tick
        pos_r = bisect.bisect_right(inicios_r, t_on) - 1
        if pos_r < 0:
            continue
        lo, hi = rangos[pos_r]
        if lo <= t_on <= hi:
            b = bisect.bisect_right(ini, on) - 1
            pos = on - ini[b]
            if pos < largos[b]:
                out.add((b, pos))
    return out


def cruzar_clusters_protegidos(
    piezas_candidatas: Sequence[dict],
    piezas_protegidas: Sequence[dict],
    h: int = 8,
    umbral_jaccard: float = 0.5,
    umbral_lambda: int = 16,
    excluir: bool = False,
) -> tuple[list[dict], dict]:
    """Cruza candidatas contra obras protegidas por clúster invariante (h-gramas) y subcadena GIM."""
    n_cand = len(piezas_candidatas)
    n_prot = len(piezas_protegidas)
    if n_prot == 0 or n_cand == 0:
        return list(piezas_candidatas), {
            "n_candidatas": n_cand,
            "n_protegidas": n_prot,
            "n_marcadas_cluster": 0,
            "n_marcadas_subcadena": 0,
            "n_marcadas_total": 0,
            "n_conservadas": n_cand,
            "excluir": bool(excluir),
            "detalle_marcadas": [],
        }

    combinadas = list(piezas_candidatas) + list(piezas_protegidas)
    ids, padre, _ = _componentes_duplicados(
        combinadas,
        h=h,
        umbral_jaccard=umbral_jaccard,
        modo="invariante",
    )
    prot_por_comp: dict[int, str] = {}
    for j in range(n_cand, len(combinadas)):
        prot_por_comp.setdefault(padre[j], ids[j])

    indice_prot = construir_indice(piezas_protegidas, k_gram=min(4, max(2, int(umbral_lambda or 4))))
    salida: list[dict] = []
    detalle: list[dict] = []
    n_cluster = 0
    n_sub = 0

    for i, p in enumerate(piezas_candidatas):
        comp_id = padre[i]
        prot_cl = prot_por_comp.get(comp_id)
        info = coincidencia_maxima(p, indice_prot) if umbral_lambda > 0 else {"longitud_max": 0, "id_match": None}
        lam = int(info["longitud_max"])
        es_cluster = prot_cl is not None
        es_sub = umbral_lambda > 0 and lam >= umbral_lambda
        if es_cluster or es_sub:
            if es_cluster:
                n_cluster += 1
            if es_sub:
                n_sub += 1
            motivo = "cluster_invariante" if es_cluster else "subcadena_invariante"
            match_id = prot_cl or str(info.get("id_match") or "")
            marcada = {
                **p,
                "sospechosa_protegida": True,
                "motivo_protegido": motivo,
                "match_protegido_id": match_id,
                "lambda_protegido": lam,
            }
            detalle.append(
                {
                    "id": str(p.get("id", f"cand_{i}")),
                    "fuente": str(p.get("fuente", "")),
                    "motivo": motivo,
                    "match_protegido_id": match_id,
                    "lambda_protegido": lam,
                }
            )
            if not excluir:
                salida.append(marcada)
        else:
            salida.append(dict(p))

    resumen = {
        "n_candidatas": n_cand,
        "n_protegidas": n_prot,
        "n_marcadas_cluster": n_cluster,
        "n_marcadas_subcadena": n_sub,
        "n_marcadas_total": len(detalle),
        "n_conservadas": len(salida),
        "excluir": bool(excluir),
        "detalle_marcadas": detalle,
    }
    return salida, resumen


def _particion_local(pieza: dict) -> str:
    clave = str(pieza["cluster_id"]) if pieza.get("cluster_id") else str(pieza.get("id", "pieza")).split("#", 1)[0]
    h_p = int(hashlib.sha1(clave.encode("utf-8")).hexdigest(), 16) % 100
    return "val" if h_p < 5 else "test" if h_p < 10 else "train"


def resumen_contenido_eu_ai_act(
    piezas: Sequence[dict],
    estadisticas_ingestion: dict | None = None,
    nombre_corpus: str = "FUGA Symbolic Corpus",
) -> dict:
    """Genera resumen estructurado del contenido de entrenamiento (plantilla EU AI Act GPAI)."""
    stats_ing = estadisticas_ingestion or {}
    particiones = {"train": 0, "val": 0, "test": 0}
    cids_parts: dict[str, set[str]] = defaultdict(set)
    clusters_vistos: set[str] = set()
    por_origen: dict[str, dict] = {}
    total_notas = 0
    total_compases = 0

    for p in piezas:
        part = _particion_local(p)
        particiones[part] += 1
        cid = p.get("cluster_id")
        if cid:
            scid = str(cid)
            clusters_vistos.add(scid)
            cids_parts[scid].add(part)

        fuente = str(p.get("fuente") or "desconocida")
        reg = por_origen.setdefault(
            fuente,
            {
                "fuente": fuente,
                "piezas": 0,
                "notas": 0,
                "licencias": set(),
                "progs": set(),
                "con_modulaciones": 0,
            },
        )
        n_not = len(p.get("notas", []))
        n_comp = len(p.get("compases", []))
        total_notas += n_not
        total_compases += n_comp
        reg["piezas"] += 1
        reg["notas"] += n_not
        lic = str(p.get("licencia") or "").strip()
        if lic:
            reg["licencias"].add(lic)
        progs = p.get("programas")
        if isinstance(progs, dict):
            reg["progs"].update(int(v) for v in progs.values())
        elif isinstance(progs, (list, tuple)):
            reg["progs"].update(int(v) for v in progs)
        if p.get("modulaciones"):
            reg["con_modulaciones"] += 1

    fuga_clusters = sum(1 for parts in cids_parts.values() if len(parts) > 1)
    fuentes_ord = sorted(
        (
            {
                "fuente": r["fuente"],
                "piezas": r["piezas"],
                "notas": r["notas"],
                "licencias": sorted(r["licencias"]),
                "instrumentos_gm_distintos": sorted(r["progs"]),
                "con_modulaciones": r["con_modulaciones"],
            }
            for r in por_origen.values()
        ),
        key=lambda x: (-x["piezas"], x["fuente"]),
    )

    cruce = stats_ing.get("cruce_protegido") or {
        "n_protegidas": 0,
        "n_marcadas_total": 0,
        "excluir": True,
    }
    return {
        "esquema": "eu_ai_act_gpai_training_summary_v1",
        "nombre_corpus": nombre_corpus,
        "totales": {
            "piezas": len(piezas),
            "clusters_invariantes": len(clusters_vistos) if clusters_vistos else len(piezas),
            "notas": total_notas,
            "compases": total_compases,
            "particiones": particiones,
        },
        "fuentes_por_origen": fuentes_ord,
        "politica_derechos_autor": {
            "licencias_admitidas": ["CC0", "Public Domain", "PD"],
            "clausulas_rechazadas": ["NC", "ND", "no_confirmada", "license_conflict"],
            "rechazadas_por_licencia": int(stats_ing.get("rechazadas_licencia", 0)),
            "cruce_protegido_invariante": {
                "obras_protegidas_comparadas": int(cruce.get("n_protegidas", 0)),
                "marcadas_total": int(cruce.get("n_marcadas_total", 0)),
                "excluidas": bool(cruce.get("excluir", True)),
            },
            "deduplicacion_previa_particion": bool(clusters_vistos) and fuga_clusters == 0,
            "fuga_clusters_train_val_test": fuga_clusters,
        },
    }


def formatear_resumen_eu_md(resumen: dict) -> str:
    """Formatea el resumen de contenido de entrenamiento en Markdown legible."""
    tot = resumen["totales"]
    pol = resumen["politica_derechos_autor"]
    parts = tot["particiones"]
    cruce = pol["cruce_protegido_invariante"]
    lineas = [
        f"# Resumen de contenido de entrenamiento — {resumen['nombre_corpus']}",
        "",
        f"- Esquema: `{resumen['esquema']}`",
        f"- Piezas: **{tot['piezas']}** (`{tot['clusters_invariantes']}` clústeres invariantes) · Notas: **{tot['notas']}** · Compases: **{tot['compases']}**",
        f"- Partición sin fuga: `train={parts['train']}`, `val={parts['val']}`, `test={parts['test']}` (clústeres compartidos: **{pol['fuga_clusters_train_val_test']}**)",
        "",
        "## Política de cumplimiento de derechos de autor",
        "",
        f"- Licencias admitidas: `{', '.join(pol['licencias_admitidas'])}`",
        f"- Cláusulas rechazadas: `{', '.join(pol['clausulas_rechazadas'])}` (rechazadas en ingestión: **{pol['rechazadas_por_licencia']}**)",
        f"- Cruce invariante contra obras protegidas: **{cruce['marcadas_total']}** coincidencias sobre **{cruce['obras_protegidas_comparadas']}** referencias (`excluidas={cruce['excluidas']}`)",
        "",
        "## Desglose por origen",
        "",
        "| Fuente | Piezas | Notas | Licencias | Programas GM | Con modulaciones |",
        "|---|---:|---:|---|---|---:|",
    ]
    for f in resumen["fuentes_por_origen"]:
        lics = ", ".join(f["licencias"]) or "—"
        progs = ", ".join(str(x) for x in f["instrumentos_gm_distintos"][:8]) or "—"
        lineas.append(f"| `{f['fuente']}` | {f['piezas']} | {f['notas']} | {lics} | {progs} | {f['con_modulaciones']} |")
    return "\n".join(lineas) + "\n"


def auditar_memorizacion(
    muestras: Sequence[dict],
    indice: IndiceGIM,
    humano_nulo: Sequence[dict] | None = None,
    umbrales: Sequence[int] = (6, 8, 10, 12, 16),
    h_star: int | None = None,
) -> dict:
    """Audita memorización de `muestras` contra `indice` y calibra umbral `h_star` y ERR sobre `humano_nulo`."""
    res_gen = []
    for i, m in enumerate(muestras):
        info = coincidencia_maxima(m, indice)
        res_gen.append({"id": str(m.get("id", f"muestra_{i}")), **info})

    lambdas_gen = [r["longitud_max"] for r in res_gen]
    tasa_gen = {
        str(u): float(sum(1 for lon in lambdas_gen if lon >= u) / max(1, len(lambdas_gen)))
        for u in umbrales
    }

    tasa_hum: dict[str, float] = {}
    lambdas_hum: list[int] = []
    if humano_nulo is not None:
        for i, h_p in enumerate(humano_nulo):
            info = coincidencia_maxima(h_p, indice, ignorar_id=str(h_p.get("id", f"h_{i}")))
            lambdas_hum.append(info["longitud_max"])
        tasa_hum = {
            str(u): float(sum(1 for lon in lambdas_hum if lon >= u) / max(1, len(lambdas_hum)))
            for u in umbrales
        }
        if h_star is None:
            elegibles = [u for u in sorted(umbrales) if tasa_hum[str(u)] <= 0.05]
            h_star = int(elegibles[0]) if elegibles else int(max(umbrales))
    elif h_star is None:
        h_star = int(max(umbrales))

    err: dict[str, float | None] = {}
    for u in umbrales:
        su = str(u)
        if su not in tasa_hum:
            err[su] = None
        else:
            tg, th = tasa_gen[su], tasa_hum[su]
            if th > 0:
                err[su] = float(tg / th)
            else:
                err[su] = 0.0 if tg == 0.0 else float("inf")

    alertas = [r for r in res_gen if r["longitud_max"] >= h_star]
    return {
        "n_muestras": len(res_gen),
        "n_humano_nulo": len(lambdas_hum),
        "h_star": int(h_star),
        "umbrales": list(umbrales),
        "tasa_gen": tasa_gen,
        "tasa_humano": tasa_hum,
        "err": err,
        "lambdas_gen": lambdas_gen,
        "lambdas_humano": lambdas_hum,
        "alertas": alertas,
        "detalle_muestras": res_gen,
    }


def _eventos_de_decodificador(dec: Decodificador) -> list[EventoS]:
    tpq = 12.0
    bpm = float(dec.tempo) if dec.tempo > 0 else 120.0
    seg_por_tick = 60.0 / (bpm * tpq)
    eventos: list[EventoS] = []
    for b, segs in enumerate(dec.segs):
        t_bar = dec.inicios[b] if b < len(dec.inicios) else 0
        desp_b = dec.desps[b] if hasattr(dec, "desps") and b < len(dec.desps) else dec.desp
        for part, seg in segs.items():
            for pos, pitch_rel, dur in seg:
                eventos.append(
                    (
                        (t_bar + pos) * seg_por_tick,
                        max(1e-4, dur * seg_por_tick),
                        int(pitch_rel + desp_b),
                        int(part),
                    )
                )
    eventos.sort(key=lambda x: (x[0], -x[2], x[3]))
    return eventos


def veto_gim_smc(
    indice: IndiceGIM,
    voc: Vocab,
    h: int = 8,
) -> Callable[[Decodificador, list[int]], list[int]]:
    """Construye una restricción `restriccion(dec, cand)` compatible con `fuga.smc.generar_smc`.

    Veta tokens que completarían o insertarían un h-grama invariante presente en `indice`.
    Si todos los candidatos fueran vetados, conserva `cand` intacto para preservar la estabilidad SMC.
    """
    h_eff = max(indice.k_gram, int(h))

    def _contiene_nuevo_hgrama(toks_antes: tuple[int, ...], toks_despues: Sequence[int]) -> bool:
        n_d = len(toks_despues)
        if n_d < h_eff:
            return False
        # Comprobar todos los h-gramas de toks_despues que difieran del prefijo previo (o el final si se alargó)
        n_a = len(toks_antes)
        inicio_cambio = 0
        limite_comun = min(n_a, n_d)
        while inicio_cambio < limite_comun and toks_antes[inicio_cambio] == toks_despues[inicio_cambio]:
            inicio_cambio += 1
        desde = max(0, inicio_cambio - h_eff + 1)
        for i in range(desde, n_d - h_eff + 1):
            if indice.contiene_hgrama(toks_despues[i : i + h_eff]):
                return True
        return False

    def _restriccion(dec: Decodificador, cand: list[int]) -> list[int]:
        if len(cand) <= 1 or dec.fase not in ("pos", "dur", "ecor_pitch", "eco_tr"):
            return cand

        eventos_base = _eventos_de_decodificador(dec)
        if dec.fase == "eco_tr":
            fuente = dec._fuente() if dec.pend else []
            if len(eventos_base) + len(fuente) < h_eff + 1:
                return cand
        elif len(eventos_base) < h_eff - 1:
            return cand

        seg_por_tick = 60.0 / ((float(dec.tempo) if dec.tempo > 0 else 120.0) * 12.0)
        grupos_base = agrupar_ataques(eventos_base)
        toks_antes = tuple(_codificar_token(t) for t in _secuencia_desde_eventos(eventos_base))
        t_bar = dec.inicios[dec.bar] if 0 <= dec.bar < len(dec.inicios) else 0

        # Via rápida secuencial: cuando `pos`/`dur`/`ecor_pitch` añade una nota estrictamente posterior al último ataque
        if dec.fase in ("pos", "dur", "ecor_pitch") and grupos_base and len(grupos_base) >= 2:
            if dec.fase == "ecor_pitch":
                pos_cand = dec.pend["ritmo"][dec.pend["k"]][0]
            else:
                pos_cand = dec.ult_pos
            t_cand_s = (t_bar + pos_cand) * seg_por_tick
            t_last, notas_last = grupos_base[-1]
            if t_cand_s > t_last + TOL_ACORDE_S and len(toks_antes) >= h_eff - 1:
                s_prev = max(ev[2] for ev in notas_last)
                ioi_prev = max(0.025, t_last - grupos_base[-2][0])
                ioi_cur = max(0.025, t_cand_s - t_last)
                r_bin = max(-36, min(36, int(round(12.0 * math.log2(ioi_cur / ioi_prev)))))
                prefijo = toks_antes[-(h_eff - 1) :]
                filtrados: list[int] = []
                for idx_tok in cand:
                    s_tok = voc.itos[idx_tok]
                    if not s_tok.startswith("PITCH_"):
                        filtrados.append(idx_tok)
                        continue
                    p_abs = int(s_tok[6:]) + dec.desp
                    tok_nuevo = _codificar_token((p_abs - s_prev, r_bin))
                    if not indice.contiene_hgrama(prefijo + (tok_nuevo,)):
                        filtrados.append(idx_tok)
                return filtrados if filtrados else cand

        # Ruta general (polifonía en mismo ataque o segmento ECO materializado)
        filtrados_gen: list[int] = []
        for idx_tok in cand:
            s_tok = voc.itos[idx_tok]
            nuevos: list[EventoS] = []
            if s_tok.startswith("PITCH_") and dec.fase in ("pos", "dur"):
                nuevos.append(((t_bar + dec.ult_pos) * seg_por_tick, 0.25, int(s_tok[6:]) + dec.desp, dec.p))
            elif s_tok.startswith("PITCH_") and dec.fase == "ecor_pitch":
                pos, dur = dec.pend["ritmo"][dec.pend["k"]]
                nuevos.append(((t_bar + pos) * seg_por_tick, max(1e-4, dur * seg_por_tick), int(s_tok[6:]) + dec.desp, dec.p))
            elif (s_tok.startswith("TRC_") or s_tok.startswith("TRD_")) and dec.fase == "eco_tr":
                seg = transformar(dec._fuente(), s_tok[:3], int(s_tok[4:]), dec.tonica, dec.modo)
                if seg:
                    for pos, pitch_rel, dur in seg:
                        nuevos.append(((t_bar + pos) * seg_por_tick, max(1e-4, dur * seg_por_tick), int(pitch_rel + dec.desp), dec.p))
            else:
                filtrados_gen.append(idx_tok)
                continue

            if not nuevos:
                filtrados_gen.append(idx_tok)
                continue
            ev_cand = sorted(eventos_base + nuevos, key=lambda x: (x[0], -x[2], x[3]))
            toks_desp = [_codificar_token(t) for t in _secuencia_desde_eventos(ev_cand)]
            if not _contiene_nuevo_hgrama(toks_antes, toks_desp):
                filtrados_gen.append(idx_tok)

        return filtrados_gen if filtrados_gen else cand

    return _restriccion
