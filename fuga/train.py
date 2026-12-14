"""Entrenamiento con presupuesto de tiempo o pasos, calendario WSD y evaluación en bits por nota.

Uso: python -m fuga.train --datos data/corpus_pd.jsonl --modo eco --preset nano --pasos 360 --out runs/eco
     --device auto usa CUDA si existe (bf16 + TF32); --pasos es reproducible, --minutos depende de la máquina.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import time
import warnings

import torch
import torch.nn.functional as F

from .data import CUBETAS_DEFECTO, cargar, colar, lotes, particion, secuencias, trozos_eval
from .model import Transformer, config, config_guardable, contar_parametros
from .tokenizer import Vocab


def lr_wsd(f: float, pico: float, calent: float = 0.05, decae: float = 0.2) -> float:
    """Warmup-Stable-Decay sobre la fracción f∈[0,1] del presupuesto."""
    if f < calent:
        return pico * f / calent
    if f < 1 - decae:
        return pico
    return pico * max(0.0, (1 - f) / decae)


def resolver_device(nombre: str) -> torch.device:
    """'auto' → cuda si existe, si no cpu."""
    if nombre == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(nombre)


def guardar_modelo(
    model,
    c,
    estilos,
    modo: str,
    ruta: str,
    instrumentos: bool = False,
    modulaciones: bool = False,
) -> None:
    """Checkpoint portable: pesos en CPU, config sin flags de ejecucion, estilos y modo."""
    estado = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    carga = {"modelo": estado, "config": config_guardable(c), "estilos": estilos, "modo": modo}
    inst = bool(instrumentos or (c.extra or {}).get("instrumentos", False))
    mod = bool(modulaciones or (c.extra or {}).get("modulaciones", False))
    if inst or mod:
        carga["instrumentos"] = inst
        carga["modulaciones"] = mod
    torch.save(carga, ruta)


def preparar_compile(model, dev: torch.device, bf16: bool):
    """Compila el modelo con torch.compile y verifica con una sonda; cae a eager con aviso si falla."""
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None
    era_train = model.training
    try:
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
            cur_lim = int(getattr(torch._dynamo.config, "cache_size_limit", 8))
            torch._dynamo.config.cache_size_limit = max(cur_lim, 64)
        compilado = torch.compile(model, dynamic=True)
        model.eval()
        ids_p = torch.zeros((1, min(16, model.c.ctx)), dtype=torch.long, device=dev)
        pos_p = torch.zeros((1, 2, ids_p.shape[1]), dtype=torch.long, device=dev)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bf16):
            out = compilado(ids_p, pos_p)
        (out.float().sum() * 0.0).backward()
        model.zero_grad(set_to_none=True)
        model.train(era_train)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, dev)
        return compilado, {"solicitado": True, "activo": True, "backend": "inductor", "error": None}
    except Exception as exc:
        if hasattr(torch, "_dynamo"):
            torch._dynamo.reset()
        model.zero_grad(set_to_none=True)
        model.train(era_train)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, dev)
        msg = f"torch.compile no disponible ({type(exc).__name__}: {exc}); usando modo eager"
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        print(f"AVISO --compile: {msg}", flush=True)
        return model, {"solicitado": True, "activo": False, "backend": "eager_fallback", "error": msg[:300]}


@torch.no_grad()
def bits_por_nota(model, trozos, lote: int = 16) -> dict:
    """Σ NLL (bits) de todos los tokens tras <bos> / Σ notas, en fp32 (TF32 si está activo) en el dispositivo del modelo."""
    model.eval()
    dev = next(model.parameters()).device
    ctx = getattr(getattr(model, "c", None), "ctx", None)
    nll, notas, toks = 0.0, 0, 0
    seqs = [(a, c, p) for a, c, p, _ in trozos]
    for i in range(0, len(seqs), lote):
        idx = list(range(i, min(i + lote, len(seqs))))
        ids, pos, m = (x.to(dev) for x in colar(seqs, idx, ctx=ctx))
        lg = model(ids, pos)[:, :-1]
        obj = ids[:, 1:]
        mm = m[:, 1:]
        per = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), obj.reshape(-1), reduction="none").view_as(obj)
        nll += (per * mm).sum().item() / math.log(2)
        toks += mm.sum().item()
    notas = sum(t[3] for t in trozos)
    model.train()
    return {"bits_por_nota": nll / max(1, notas), "bits_por_token": nll / max(1, toks),
            "tokens_por_nota": toks / max(1, notas), "notas": notas}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", required=True)
    ap.add_argument("--modo", choices=["base", "eco", "fant", "base_rel", "eco_rel", "fant_rel"], default="eco")
    ap.add_argument("--n_transp", type=int, default=2)
    ap.add_argument("--preset", default="nano")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--kv_compas", type=int, default=None)
    ap.add_argument("--tokens_por_lote", type=int, default=8192)
    ap.add_argument("--minutos", type=float, default=0)
    ap.add_argument("--pasos", type=int, default=0)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--hilos", type=int, default=2)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:N")
    ap.add_argument("--precision", choices=["bf16", "fp32"], default="bf16", help="bf16 solo aplica en CUDA")
    ap.add_argument("--ckpt", action="store_true", help="checkpointing de activaciones (menos memoria, más lento)")
    ap.add_argument("--eval_cada", type=int, default=400, help="pasos entre evaluaciones parciales (0 = solo final)")
    ap.add_argument("--max_piezas", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="", help="pickle con (seqs, ev, estilos); se crea si no existe")
    ap.add_argument("--solo_preparar", action="store_true")
    ap.add_argument("--guardar_mejor", action="store_true",
                    help="guarda modelo_mejor.pt cada vez que la evaluacion parcial mejora")
    ap.add_argument("--guardar_cada", type=int, default=0,
                    help="pasos entre checkpoints periodicos en un almacen Z-Space (0 = no); requiere z-space-core")
    ap.add_argument("--zspace", default="", help="raiz del almacen Z-Space (por defecto <out>/zspace)")
    ap.add_argument("--zspace_dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--zspace_mejor", action="store_true",
                    help="guarda también en Z-Space cada nuevo modelo_mejor.pt aunque el paso no sea múltiplo de --guardar_cada")
    ap.add_argument("--inicial", default="", help="checkpoint .pt del que partir (arranque en caliente; el optimizador empieza de cero)")
    ap.add_argument("--instrumentos", action="store_true", help="habilita tokens GM PROG_0..PROG_127 por parte (Vocab v2)")
    ap.add_argument("--modulaciones", action="store_true", help="habilita tokens KEY_* seccionales en fronteras de compas (Vocab v2)")
    ap.add_argument("--compile", action="store_true", help="activa torch.compile con formas fijas de cubeta y fallback limpio")
    ap.add_argument("--sin_cubetas", action="store_true", help="desactiva acolchado por cubetas de longitud")
    ap.add_argument("--goldfish_k", type=int, default=0, help="enmascara 1/k ataques idiosincraticos (0 = desactivado)")
    ap.add_argument("--goldfish_df_max", type=int, default=3, help="frecuencia documental maxima por cluster para aplicar Goldfish")
    ap.add_argument("--goldfish_sal", default="fuga-gim-v1", help="sal determinista para la mascara Goldfish")
    ap.add_argument("--goldfish_modo", choices=["invariante", "crudo"], default="invariante",
                    help="espacio de hash Goldfish: invariante (RFC-FUGA-3) o crudo (ablacion)")
    a = ap.parse_args(argv)
    assert a.minutos or a.pasos, "fija --minutos o --pasos"
    torch.manual_seed(a.semilla)
    torch.set_num_threads(a.hilos)
    dev = resolver_device(a.device)
    bf16 = dev.type == "cuda" and a.precision == "bf16"
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    rng = random.Random(a.semilla)
    os.makedirs(a.out, exist_ok=True)

    relativo = a.modo.endswith("_rel")
    repr_ = a.modo.removesuffix("_rel")
    t0 = time.time()
    cache_valida = False
    if a.cache and os.path.exists(a.cache):
        with open(a.cache, "rb") as fc:
            cargado = pickle.load(fc)
        if len(cargado) == 4:
            seqs, ev, estilos, meta_c = cargado
        else:
            seqs, ev, estilos = cargado
            meta_c = {
                "instrumentos": False,
                "modulaciones": False,
                "goldfish_k": 0,
                "goldfish_df_max": 3,
                "goldfish_sal": "fuga-gim-v1",
                "goldfish_modo": "invariante",
            }
        inst_c = bool(meta_c.get("instrumentos", False))
        mod_c = bool(meta_c.get("modulaciones", False))
        k_c = int(meta_c.get("goldfish_k", 0))
        df_c = int(meta_c.get("goldfish_df_max", 3))
        sal_c = str(meta_c.get("goldfish_sal", "fuga-gim-v1"))
        modo_c = str(meta_c.get("goldfish_modo", "invariante"))
        mismo_gf = (k_c == int(a.goldfish_k)) and (
            k_c == 0
            or (
                modo_c == a.goldfish_modo
                and df_c == int(a.goldfish_df_max)
                and sal_c == str(a.goldfish_sal)
            )
        )
        if inst_c == bool(a.instrumentos) and mod_c == bool(a.modulaciones) and mismo_gf:
            voc = Vocab(estilos, instrumentos=inst_c, modulaciones=mod_c)
            cache_valida = True
        else:
            aviso = (f"caché {a.cache} incompatible (meta={meta_c}); recomputando con "
                     f"instrumentos={a.instrumentos}, modulaciones={a.modulaciones}, "
                     f"goldfish_k={a.goldfish_k}, goldfish_df_max={a.goldfish_df_max}, "
                     f"goldfish_sal={a.goldfish_sal}, goldfish_modo={a.goldfish_modo}")
            warnings.warn(aviso, RuntimeWarning, stacklevel=2)
            print(f"AVISO --cache: {aviso}", flush=True)
    if not cache_valida:
        piezas = cargar(a.datos)
        if a.max_piezas:
            piezas = piezas[: a.max_piezas]
        estilos = sorted({p["fuente"] for p in piezas})
        voc = Vocab(estilos, instrumentos=a.instrumentos, modulaciones=a.modulaciones)
        tr = [p for p in piezas if particion(p) == "train"]
        va = [p for p in piezas if particion(p) == "val"]
        seqs = secuencias(
            tr,
            voc,
            repr_,
            a.ctx,
            n_transp=a.n_transp,
            relativo=relativo,
            goldfish_k=a.goldfish_k,
            goldfish_df_max=a.goldfish_df_max,
            goldfish_sal=a.goldfish_sal,
            goldfish_modo=a.goldfish_modo,
        )
        ev = trozos_eval(va, voc, a.ctx, relativo)[repr_]
        del piezas, tr, va
        if a.cache:
            os.makedirs(os.path.dirname(a.cache) or ".", exist_ok=True)
            with open(a.cache, "wb") as fc:
                if a.instrumentos or a.modulaciones or a.goldfish_k > 0:
                    pickle.dump(
                        (
                            seqs,
                            ev,
                            estilos,
                            {
                                "instrumentos": a.instrumentos,
                                "modulaciones": a.modulaciones,
                                "goldfish_k": a.goldfish_k,
                                "goldfish_df_max": a.goldfish_df_max,
                                "goldfish_sal": a.goldfish_sal,
                                "goldfish_modo": a.goldfish_modo,
                            },
                        ),
                        fc,
                    )
                else:
                    pickle.dump((seqs, ev, estilos), fc)
    print(f"secuencias={len(seqs)} tokens={sum(len(s[0]) for s in seqs)} val_trozos={len(ev)} "
          f"prep={time.time()-t0:.0f}s", flush=True)
    if a.solo_preparar:
        return {}

    kw = {"ctx": a.ctx, "dropout": a.dropout, "ckpt": a.ckpt}
    if a.kv_compas is not None:
        kw["kv_compas"] = a.kv_compas
    if a.instrumentos or a.modulaciones:
        kw["extra"] = {"instrumentos": bool(a.instrumentos), "modulaciones": bool(a.modulaciones)}
    c = config(a.preset, vocab=len(voc), **kw)
    model = Transformer(c).to(dev)
    if a.inicial:
        ini = torch.load(a.inicial, map_location="cpu", weights_only=False)
        assert ini["config"] == config_guardable(c), "el checkpoint inicial no coincide con la configuracion"
        model.load_state_dict({k: v.to(torch.float32) for k, v in ini["modelo"].items()})
        print(f"pesos iniciales de {a.inicial}", flush=True)
    model_exec, info_compile = (preparar_compile(model, dev, bf16) if a.compile
                                else (model, {"solicitado": False, "activo": False, "backend": "eager", "error": None}))
    n_par = contar_parametros(model)
    print(f"parámetros={n_par/1e6:.2f}M vocab={len(voc)} device={dev} precision={'bf16' if bf16 else 'fp32'}",
          flush=True)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    nodecay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd},
                             {"params": nodecay, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.95))

    log = {"args": vars(a), "parametros": n_par, "vocab": len(voc), "device": str(dev),
           "precision": "bf16" if bf16 else "fp32", "compile": info_compile, "curva": [], "val": []}
    if a.goldfish_k > 0:
        toks_obj = sum(max(0, len(s[0]) - 1) for s in seqs)
        toks_sup = sum((max(0, len(s[0]) - 1) if s[2] is None else int(s[2][1:].sum())) for s in seqs)
        log["goldfish"] = {
            "k": a.goldfish_k,
            "df_max": a.goldfish_df_max,
            "sal": a.goldfish_sal,
            "modo": a.goldfish_modo,
            "tokens_objetivo": toks_obj,
            "tokens_supervisados": toks_sup,
            "fraccion_enmascarada": (toks_obj - toks_sup) / max(1, toks_obj),
        }
    almacen = None
    extra_ckpt = {"config": config_guardable(c), "estilos": estilos, "modo": a.modo}
    if a.instrumentos or a.modulaciones:
        extra_ckpt["instrumentos"] = bool(a.instrumentos)
        extra_ckpt["modulaciones"] = bool(a.modulaciones)
    if a.guardar_cada:
        from .zcheckpoints import AlmacenZ
        almacen = AlmacenZ(a.zspace or os.path.join(a.out, "zspace"), dtype=a.zspace_dtype)
        log["zspace"] = {"raiz": almacen.raiz, "dtype": almacen.dtype, "guardar_cada": a.guardar_cada, "versiones": almacen.versiones}
    cubetas_act = None if a.sin_cubetas else CUBETAS_DEFECTO
    paso, tok_vistos, t_ini = 0, 0, time.time()
    presupuesto = a.minutos * 60
    hecho, mejor_bpn = False, float("inf")
    while not hecho:
        for idx in lotes(seqs, a.tokens_por_lote, rng):
            f = (time.time() - t_ini) / presupuesto if a.minutos else paso / a.pasos
            if f >= 1:
                hecho = True
                break
            for g in opt.param_groups:
                g["lr"] = lr_wsd(f, a.lr)
            ids, pos, m = (x.to(dev, non_blocking=True) for x in colar(seqs, idx, cubetas=cubetas_act, ctx=a.ctx))
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bf16):
                lg = model_exec(ids, pos)[:, :-1]
            obj, mm = ids[:, 1:], m[:, 1:]
            per = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), obj.reshape(-1), reduction="none").view_as(obj)
            loss = (per * mm).sum() / mm.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            paso += 1
            tok_vistos += int(mm.sum())
            if paso % 25 == 0:
                log["curva"].append({"paso": paso, "t": round(time.time() - t_ini, 1),
                                     "tokens": tok_vistos, "loss": round(loss.item(), 4)})
                print(f"paso {paso} f={f:.2f} loss={loss.item():.4f} tok={tok_vistos}", flush=True)
            nuevo_mejor = False
            if a.eval_cada and paso % a.eval_cada == 0:
                v = bits_por_nota(model, ev[:200])
                log["val"].append({"paso": paso, **v})
                print(f"  val(sub) bpn={v['bits_por_nota']:.3f}", flush=True)
                if a.guardar_mejor and v["bits_por_nota"] < mejor_bpn:
                    mejor_bpn = v["bits_por_nota"]
                    log["mejor"] = {"paso": paso, **v}
                    guardar_modelo(model, c, estilos, a.modo, os.path.join(a.out, "modelo_mejor.pt"),
                                   instrumentos=a.instrumentos, modulaciones=a.modulaciones)
                    nuevo_mejor = True
            if almacen is not None and (paso % a.guardar_cada == 0 or (a.zspace_mejor and nuevo_mejor)):
                t_z = time.time()
                v_z = almacen.guardar(model.state_dict(), paso, extra_ckpt)
                print(f"  zspace v{v_z['version']} paso {paso}: +{v_z['bytes_version']/1e6:.1f} MB, "
                      f"tienda {v_z['bytes_tienda']/1e6:.1f} MB, {time.time()-t_z:.1f}s", flush=True)
    v = bits_por_nota(model, ev)
    log["final"] = {"paso": paso, "tokens_vistos": tok_vistos, "segundos": round(time.time() - t_ini), **v}
    print("FINAL", json.dumps(log["final"]), flush=True)
    guardar_modelo(model, c, estilos, a.modo, os.path.join(a.out, "modelo.pt"),
                   instrumentos=a.instrumentos, modulaciones=a.modulaciones)
    if almacen is not None:
        if not almacen.versiones or almacen.versiones[-1]["paso"] != paso:          # ultima version = modelo final
            almacen.guardar(model.state_dict(), paso, extra_ckpt)
        almacen.cerrar()
    with open(os.path.join(a.out, "log.json"), "w") as fo:
        json.dump(log, fo, indent=1)
    return log


if __name__ == "__main__":
    main()
