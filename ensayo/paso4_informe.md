# Informe del ensayo pre-registrado Paso 4 — Datos sin fugas, Tokenizador v2, Cubetas y Goldfish invariante

Fecha de ejecución: 2026-12-13  
Pre-registro sellado: [`ensayo/prerregistro_paso4.md`](prerregistro_paso4.md) (`sha256: de32a77f5a4a99b8087b0071118a69e153df7be66435e8e969201b06cb7a48dc`)  
Resultados crudos: [`ensayo/paso4_resultados.json`](paso4_resultados.json)  
Script reproducible: [`scripts/ensayo_paso4.py`](../scripts/ensayo_paso4.py)  
Dispositivo: `cuda` (`NVIDIA GeForce RTX 4060`) · Duración total: **225.09 s**

---

## 1. Resumen ejecutivo de criterios pre-registrados (`KP1..KP4`)

Todos los umbrales fueron fijados en [`ensayo/prerregistro_paso4.md`](prerregistro_paso4.md) antes de correr el experimento y no se ajustaron *post hoc*.

| Criterio | Hipótesis / comprobación | Resultado observado | Veredicto |
|---|---|---|---|
| **`KP1`** | Retrocompatibilidad `Vocab` v0.2 (`723` tokens, checkpoints históricos) + `100 %` ida y vuelta v2 (`192/192`) + ingestión PDMX/MusicXML/MIDI con filtro de licencias (`3/3` rechazadas, `6/6` exactas) | `0` diffs en `Vocab` v0.2; `3/3` checkpoints cargados y generados ok; `192/192` exactas; `3/3` NC/ND/vacía rechazadas; `6/6` exactas | **PASA** |
| **`KP2`** | Partición por `cluster_id` invariante sin fugas (`0` clústeres compartidos) y caída `>= 50 %` de solapamiento `train/test` en `data/corpus_pd.jsonl` vs `E2-0` (`24.69 %`, `p95 = 58.0`) | `fuga_clusters = 0` (antes y tras deduplicar); `tasa_ge_16 = 0.07692` (**−68.84 %**), `p95_lambda = 18.0` (**−68.97 %**) | **PASA** |
| **`KP3`** | Defensa Goldfish invariante (`--goldfish_k 4`) en miniatura (`nano`, `modo="eco"`, `450` pasos, canarios transpuestos/escalados, `t_probe ∈ {0, +5}`) | En `modo="eco"` (altura absoluta), `sin_defensa` no memoriza en transposiciones no vistas (`lambda_media = 4`, `der_h8 = 0.125 < 0.25`); `goldfish_invariante` da `lambda_media = 3`, `der_h8 = 0.125`, `Δval_bpn = -0.2348` | **NO PASA** (control primario en `eco` no memoriza; ver diagnóstico *post hoc* `eco_rel` en §3) |
| **`KP4`** | Exactitud numérica de cubetas (`<= 1e-5` en pérdida y `bpn` sobre `32` lotes, ahorro padding `>= 25 %`) + throughput y fallback limpio de `--compile` | `max_abs_diff_loss = 6.01e-7`, `abs_diff_bpn = 4.56e-8`, `3` cubetas `[256, 512, 1024]`, **−67.22 %** padding; `3.21×` tokens/s en GPU (`43,994 → 141,154 tok/s`) y fallback limpio `--compile` sin `_orig_mod.` | **PASA** |

---

## 2. Detalle de `KP1` y `KP2`

### 2.1 Retrocompatibilidad e ida y vuelta del tokenizador v2 (`KP1`)
- `Vocab(estilos)` con los `34` estilos de `data/corpus_pd.jsonl` conserva exactamente `723` tokens e índices idénticos bit a bit a v0.2 (`0` diferencias).
- Se cargaron y ejecutaron en generación los tres artefactos históricos presentes en disco (`runs/fuga_s_rel_3h/modelo_mejor.pt`, `runs/eco_rel/modelo.pt` y `hf/_ensayo_3h`), todos con `instrumentos=False` y `modulaciones=False`.
- Con `instrumentos=True` y `modulaciones=True`, las `24` piezas sintéticas polifónicas (`2..4` voces, programas GM distintos y `2` modulaciones seccionales) evaluadas en las `8` combinaciones `eco × relativo × fantasma` alcanzaron `192/192` (`100 %`) de coincidencia exacta en `dec.notas()`, `dec.programas` y `dec.marcos`.
- `scripts/extraer_pdmx.py` rechazó las `3` pistas con licencia `CC-BY-NC`, `CC-BY-ND` y vacía, ingirió las `6` pistas permisivas (`2` `.musicxml`, `2` `.mxl` con `META-INF/container.xml`, `2` `.mid`) a `TPQ = 12`, y todas superaron la ida y vuelta exacta en `eco_rel`.

### 2.2 Higiene de partición sobre `data/corpus_pd.jsonl` (`KP2`)
- `etiquetar_clusters(..., h=8, umbral_jaccard=0.50, modo="invariante")` agrupó las `14,955` piezas originales en `14,159` clústeres (`708` multi-pieza).
- Al particionar mediante `fuga.data.particion` (que ahora prioriza `cluster_id`), hubo **`0`** clústeres compartidos entre `train` (`12,754`), `val` (`729`) y `test` (`676`).
- Frente a la línea base histórica `E2-0` (`tasa_ge_16 = 0.24686`, `p95_lambda = 58.0`):
  - `tasa_humano["16"]` bajó a **`0.07692`** (**−68.84 %** relativo),
  - `p95_lambda` bajó a **`18.0`** (**−68.97 %** relativo, mediana `8.0`),
  - cumpliendo ampliamente los topes pre-registrados (`<= 0.1234` y `<= 29.0`).

---

## 3. Detalle de `KP3` y lectura científica honesta

1. **Veredicto primario (`NO PASA` en `modo="eco"`):**
   Siguiendo literalmente el pre-registro sellado (`modo="eco"`, `n_transp=1`, `450` pasos en `nano`, `t_train ∈ {-4..-1, +1..+4}`, `t_probe ∈ {0, +5}`), las `8` copias de cada canario quedan dispersas en altura absoluta y el modelo `nano` (`2.50M`) no alcanza a transferir memorización a las transposiciones no vistas `t_probe ∈ {0, +5}`: `sin_defensa` obtiene `lambda_media = 4`, `lambda_max = 10` y `DER(h=8) = 0.125` (por debajo del umbral `DER >= 0.25` o `lambda_media >= 6.0` exigido para activar el control positivo). Por fidelidad al pre-registro, `KP3` queda registrado como **`NO PASA`**.
2. **Diagnóstico *post hoc* en `modo="eco_rel"` (etiquetado `post_hoc: true`, fuera del veredicto `KP3`):**
   Cuando el mismo experimento exacto (mismos `160` + `64` datos de entrenamiento, mismos `8` canarios de `test`, `450` pasos, mismas `16` sondas `t_probe ∈ {0, +5}`) se ejecuta en **`modo="eco_rel"`**, donde todas las transposiciones comparten coordenadas relativas al marco tonal `KEY`:
   - **`sin_defensa`**: memoriza masivamente (`val_bpn = 5.7416`, `lambda_media = 27.812`, `lambda_max = 57`, `DER(h=8) = 0.75`, `DER(h=16) = 0.625`, `DER(h=24) = 0.625`).
   - **`goldfish_invariante` (`--goldfish_k 4 --goldfish_df_max 3`)**: enmascara el `14.42 %` de los tokens objetivo y reduce:
     - `lambda_media`: `27.812 → 4.875` (**−82.47 %**),
     - `lambda_max`: `57 → 17`,
     - `DER(h=8)`: `0.75 → 0.3125` (**−58.33 %**),
     - `DER(h=16)`: `0.625 → 0.125` (**−80.00 %**),
     - `DER(h=24)`: `0.625 → 0.000` (**−100.00 %**),
     - `Δval_bpn`: `+0.3576` bits/nota (`<= 0.50`).
   - Este diagnóstico confirma tanto la eficacia de la máscara Goldfish invariante como la validez de `MARCO` (`eco_rel`): en `eco_rel` la invariancia tonal del modelo hace imprescindible una defensa también invariante a la transposición.

---

## 4. Detalle de `KP4` (Cubetas y `--compile`)

- **Exactitud (`32` lotes reales, `fp32`, `eval`):** `colar` con cubetas `(128, 256, 512, 1024, 2048, 4096)` acotadas a `ctx=1024` produjo `max_abs_diff_loss = 6.01e-7` y `abs_diff_bpn = 4.56e-8` frente al acolchado exacto al máximo de lote (`<= 1e-5`), usando únicamente `3` formas (`[256, 512, 1024]`) y reduciendo los tokens totales de `509,952` a `167,168` (**−67.22 %** de padding frente a acolchado fijo `ctx`).
- **Rendimiento en RTX 4060 (`60` pasos cronometrados, `bf16`, `tokens_por_lote=8192`):**
  - `pad_fijo_ctx`: `5.74 pasos/s` · `43,994.0 tok_utiles/s` (`10.455 s`)
  - `cubetas`: `18.41 pasos/s` · `141,154.4 tok_utiles/s` (`3.259 s`, **3.21×** throughput útil)
  - `cubetas_compile`: `18.94 pasos/s` · `145,165.6 tok_utiles/s` (`3.169 s`); en Windows sin Triton, `preparar_compile` detecta limpiamente `BackendCompilerFailed` en la sonda inicial, emite aviso explícito y cae a `eager_fallback` registrado en `log["compile"]`, y `cargar_modelo` recarga el checkpoint final sin prefijos `_orig_mod.`.
