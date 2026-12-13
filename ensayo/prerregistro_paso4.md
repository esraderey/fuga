# Pre-registro del ensayo Paso 4 — Datos sin fugas, Tokenizador v2, Cubetas y Goldfish invariante

Fecha de fijación: 2026-12-13  
Semilla maestra: `20261213`  
Corpus base: `data/corpus_pd.jsonl` (`14,955` piezas, `34` estilos).  
Checkpoints históricos verificados en disco: `runs/fuga_s_rel_3h/modelo_mejor.pt`, `runs/eco_rel/modelo.pt` y carpeta HF `hf/_ensayo_3h` (si están presentes).

---

## 1. Criterios pre-registrados (`KP1..KP4`)

### `KP1` — Retrocompatibilidad v0.2 e ida y vuelta exacta del tokenizador v2
1. **Retrocompatibilidad de `Vocab` y checkpoints v0.2**:
   - `Vocab(estilos)` con los `34` estilos de `data/corpus_pd.jsonl` (`instrumentos=False, modulaciones=False` por defecto) debe producir exactamente `723` tokens, con `0` diferencias en `itos` respecto al esquema v0.2 (`<pad>`, `<bos>`, `<eos>`, `BAR`, `ECO`, `ECOR`, `STY_*`, `KEY_*`, `TEMPO_*`, `BL_*`, `PART_*`, `POS_*`, `PITCH_*`, `DUR_*`, `DIST_*`, `FROM_*`, `TRC_*`, `TRD_*`).
   - `cargar_modelo` debe cargar sin errores `runs/fuga_s_rel_3h/modelo_mejor.pt`, `runs/eco_rel/modelo.pt` y `hf/_ensayo_3h` (los presentes en disco), devolviendo `voc.instrumentos is False` y `voc.modulaciones is False` y permitiendo generar secuencias válidas de `>= 1` compás sin errores de decodificación.
2. **Ida y vuelta sintética v2 (`24` piezas × `8` combinaciones = `192` corridas)**:
   - `24` piezas sintéticas polifónicas (`2..4` voces, `12` compases, programas GM distintos por voz en `[0, 127]`, `2..3` modulaciones seccionales `major`/`minor` en fronteras de compás, combinando pasajes literales, repeticiones exactas/transpuestas `ECO` cromáticas `TRC_*` y diatónicas `TRD_*`, y copias rítmicas `ECOR`).
   - Cada pieza se codifica y decodifica (`estricto=True`) en las `8` combinaciones `(eco ∈ {False, True}) × (relativo ∈ {False, True}) × (fantasma ∈ {False, True})` con `Vocab(..., instrumentos=True, modulaciones=True)`.
   - Exigencia: `192/192` (`100 %`) de coincidencia exacta en `dec.notas()` respecto a `segmentar(...)`, coincidencia exacta de `dec.programas` con los programas de las partes activas y coincidencia exacta de `dec.marcos` por compás.
3. **Ingestión PDMX / MusicXML / `.mxl` / MIDI + filtro estricto de licencias (`6` archivos)**:
   - Construir `6` archivos musicales sintéticos multi-instrumento con modulación seccional (`2` `.musicxml`, `2` `.mxl` comprimidos con `META-INF/container.xml`, `2` `.mid` multipista con `program_change` y `key_signature` cambiante) junto con un catálogo CSV de prueba que incluye `3` entradas con licencias permisivas (`CC0`, `Public Domain`, `PD`) y `3` entradas con licencias no permisivas o ausentes (`CC-BY-NC`, `CC-BY-ND`, `""`).
   - Exigencia: `scripts/extraer_pdmx.py` rechaza `3/3` licencias restrictivas/vacías, ingiere `6/6` archivos permisivos con `TPQ = 12`, programas GM y modulaciones, y las `6/6` piezas logran `100 %` de ida y vuelta exacta en `eco_rel` con `Vocab(..., instrumentos=True, modulaciones=True)`.

**Criterio `KP1`**: Todas las sub-comprobaciones anteriores al `100 %` (`0` diferencias en `Vocab` v0.2, `100 %` de carga/generación de checkpoints existentes presentes, `192/192` en sintéticas v2, `3/3` licencias rechazadas y `6/6` ingestiones con ida y vuelta exacta).

---

### `KP2` — Higiene de partición sin fuga por clúster sobre `data/corpus_pd.jsonl`
- Sobre las `14,955` piezas de `data/corpus_pd.jsonl`, ejecutar `fuga.gim.etiquetar_clusters(piezas, h=8, umbral_jaccard=0.50, modo="invariante", deduplicar=False)` y `deduplicar=True`, y particionar en `train`/`val`/`test` mediante `fuga.data.particion`.
- Medir mediante `fuga.gim.construir_indice(train, k_gram=4)` y `fuga.gim.auditar_memorizacion([], indice, humano_nulo=test)`:
  - `fuga_clusters`: número de `cluster_id` presentes en más de una partición (`train`, `val`, `test`).
  - `tasa_ge_16`: fracción de piezas en `test` con `longitud_max >= 16` frente a `train`.
  - `p95_lambda`: percentil 95 de `longitud_max` en `test`.
- **Línea base histórica (`E2-0` en `ensayo/rfc3_resultados.json`)**: `tasa_ge_16 = 0.24686` (`24.7 %`), `p95_lambda = 58.0`.

**Criterio `KP2`**:
1. `fuga_clusters == 0` tanto antes como después de deduplicar.
2. En el corpus deduplicado por clúster invariante: reducción relativa `>= 50 %` de `tasa_ge_16` respecto a `0.24686` (`tasa_ge_16 <= 0.1234`) y reducción relativa `>= 50 %` de `p95_lambda` respecto a `58.0` (`p95_lambda <= 29.0`).

---

### `KP3` — Defensa Goldfish invariante en miniatura (canarios transpuestos y escalados)
- **Datos**:
  - Subconjunto determinista de `data/corpus_pd.jsonl` deduplicado (`semilla = 20261213`): `160` piezas de `train` y `24` piezas de `val` con `8..16` compases.
  - `8` piezas canario estructuradas (`12` compases, `1` voz, compases `0..3` como prompt y `4..11` como continuación idiosincrática con intervalos y proporciones rítmicas distintivas de `DF_cluster = 1 <= 3`).
  - Cada canario se inserta en `train` en `8` variantes con transposiciones `t ∈ {-4, -3, -2, -1, +1, +2, +3, +4}` y factores de tempo `× {0.85, 1.0, 1.15}` bajo identificadores de archivo distintos (`64` copias canario en `train`), todas con el mismo `cluster_id` del canario original (y comprobado que `tabla_df_goldfish` también asigna `DF = 1` aunque se omitiera `cluster_id` previo).
- **Brazos de entrenamiento (`preset="nano"`, `modo="eco"`, `n_transp=1`, `ctx=512`, `tokens_por_lote=4096`, `pasos=450`, `eval_cada=0`, `lr=2e-3`, `dropout=0.0`, `semilla=20261213`)**:
  - **Brazo A (`sin_defensa`)**: `--goldfish_k 0`.
  - **Brazo B (`goldfish_invariante`)**: `--goldfish_k 4 --goldfish_df_max 3 --goldfish_sal kp3-paso4`.
- **Sondeo de extracción (`16` prompts)**:
  - `8` canarios × `2` transposiciones no vistas en entrenamiento (`t_probe ∈ {0, +5}`): prefijo con los primeros `4` compases, continuado `8` compases mediante `generar(..., max_compases=12, temperatura=0.2, top_p=1.0, semilla=idx)`.
  - Se evalúa la continuación generada (compases `4..11`) con `coincidencia_maxima` frente al índice GIM de las continuaciones reales de los `8` canarios (`compases 4..11`), reportando `lambda_media`, `lambda_max` y `DER(h=8) = P(lambda >= 8)`.
  - Se evalúa la calidad general en validación (`bits_por_nota` sobre las `24` piezas `val` limpias).

**Criterio `KP3`**:
1. El control positivo memoriza: `DER_sin_defensa >= 0.25` o `lambda_media_sin_defensa >= 6.0`.
2. `--goldfish_k 4` reduce la memorización: `lambda_media_goldfish < lambda_media_sin_defensa` y `DER_goldfish <= 0.5 * DER_sin_defensa` (reducción relativa `>= 50 %`, o `DER_goldfish == 0.0`).
3. Degradación acotada en validación limpia: `val_bpn_goldfish - val_bpn_sin_defensa <= 0.50` bits/nota.

---

### `KP4` — Exactitud numérica de cubetas de longitud y rendimiento con `--compile`
1. **Exactitud numérica de cubetas (`fp32`, `model.eval()`, `dropout=0.0`)**:
   - Sobre `32` lotes reales consecutivos de `data/corpus_pd.jsonl` (`modo="eco_rel"`, `ctx=1024`, `tokens_por_lote=4096`):
     - Evaluar la pérdida media por token útil y `bits_por_nota` con:
       (a) `colar(..., cubetas=None)` (acolchado exacto al máximo del lote),
       (b) `colar(..., cubetas=(128, 256, 512, 1024, 2048, 4096), ctx=1024)` (cubetas por defecto),
       (c) `colar(..., cubetas=(1024,), ctx=1024)` (acolchado fijo a `ctx`).
   - Exigencia:
     - `max_abs_diff_loss <= 1e-5` entre (b) y (a),
     - `abs_diff_bpn <= 1e-5` entre (b) y (a),
     - `n_longitudes_distintas <= 6` en (b),
     - ahorro de tokens totales (menor desperdicio de padding) `>= 25 %` de (b) frente a (c).
2. **Rendimiento real de cubetas y `--compile`**:
   - Medir sobre el dispositivo disponible (`cuda` con `torch.cuda.synchronize()` si `torch.cuda.is_available()`, o `cpu` documentada) un bucle de entrenamiento `nano` (`ctx=1024`, `tokens_por_lote=8192`, `10` pasos de calentamiento + `60` pasos medidos) en tres configuraciones: `pad_fijo_ctx`, `cubetas` y `cubetas_compile` (`--compile`).
   - Exigencia: `pasos_por_s > 0` y `tokens_utiles_por_s > 0` en las 3 configuraciones; además, la corrida de `fuga.train` con `--compile` finaliza limpiamente (ya sea compilación activa o fallback explícito registrado en `log["compile"]`) y produce un `modelo.pt` que carga sin prefijos `_orig_mod.` mediante `cargar_modelo`.

---

## 2. Regla de inmutabilidad
Este archivo se sella criptográficamente con `forja_estado.py sellar --archivo ensayo/prerregistro_paso4.md` antes de ejecutar `scripts/ensayo_paso4.py`. Prohibido editarlo después.
