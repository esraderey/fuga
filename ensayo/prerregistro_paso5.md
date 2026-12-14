# Pre-registro del ensayo Paso 5 — Cierre de producción `RFC-FUGA-3` y Cadena Final v2

Fecha de fijación: 2026-12-14  
Semilla maestra: `20261214`  
Corpus base: `data/corpus_pd.jsonl` (`14,955` piezas, `34` estilos).  
Checkpoint de referencia local: `runs/fuga_s_rel_3h/modelo_mejor.pt` (respaldo: `runs/eco_rel/modelo.pt`).

---

## 1. Criterios pre-registrados (`K5-1..K5-4`)

### `K5-1` — `KAD-forma` estratificado y coherencia de doble salida (`fuga/ech.py`)
1. **Mitigación del sesgo por mezcla de géneros (`R4`):**
   - Sobre `data/corpus_pd.jsonl` deduplicado (`etiquetar_clusters(..., modo="invariante", deduplicar=True)`), construir:
     - `R_ref`: `480` piezas de `train` con `>= 16` compases (distribución natural del corpus, semilla `20261214`).
     - `R_eval_sesgado`: `160` piezas de `val ∪ test` con `>= 16` compases compuestas al `50 %` (`80` piezas) por repertorio polifónico (`palestrina`, `bach`, `trecento`, `monteverdi`) y al `50 %` (`80` piezas) por repertorio folclórico monofónico (`oneills1850`, `ryansMammoth`, `essenFolksong`).
   - Comparar el MMD² no estratificado (`mmd2_no_estrat` contra `ajustar_referencia`) frente a `kad_forma_estratificado` (`kad_mmd2_estrat`, `min_piezas=12`, `n_perm=200`, `n_boot=200`).
   - Exigencia: `mmd2_no_estrat > 0.05` y `kad_mmd2_estrat <= 0.35 * mmd2_no_estrat` (reducción relativa `>= 65 %` del falso positivo distribucional por cambio de proporciones).
2. **Sensibilidad estructural estratificada sobre `R_eval_sesgado`:**
   - Evaluar `puntaje_anomalia_estratificado` frente a destructores `D2`, `D3`, `D7` (y reportar `D4`, `D5` con transparencia sin umbral duro) más `kad_forma_estratificado(..., D7)`.
   - Exigencia: `AUC_estrat(D7) >= 0.95`, `AUC_estrat(D2) >= 0.85`, `AUC_estrat(D3) >= 0.85` y `kad_D7_p <= 0.02`.
3. **Coherencia de doble salida (`partitura ↔ ejecución FUGA-I`):**
   - Sobre `32` piezas de `R_eval_sesgado` ejecutadas con `fuga.interprete.interpretar(..., estilo=ESTILOS["romantico"])` frente a su corrupción tonal `destruir(..., "D3")`:
   - Exigencia: `nota_f1_romantico >= 0.99`, `dist_ech_rel_romantico <= 0.25` y `nota_f1_D3 <= 0.40`.

---

### `K5-2` — Gobernanza cruzada `PDMX × Lakh` y resumen público *EU AI Act* (`fuga/gim.py`, `scripts/extraer_pdmx.py`)
- Construir una batería controlada en directorio temporal:
  - `120` piezas limpias de dominio público (corpus folk/clásico sin coincidencia con obras protegidas),
  - `12` obras comerciales sintéticas protegidas de referencia,
  - `12` arreglos infiltrados derivados de esas `12` obras (transpuestos `+5` o `-4` semitonos, escalados `× 1.25` en tempo y exportados como `.musicxml`, `.mxl` y `.mid`), mezclados con las piezas limpias y declarados falsamente como `CC0` / `Public Domain` en el catálogo de ingestión.
- Ejecutar `scripts/extraer_pdmx.py --protegido ... --deduplicar --resumen_eu_json ... --resumen_eu_md ...`.
- Exigencia:
  1. Recall sobre arreglos protegidos `= 12/12` (`100 %` detectados y excluidos).
  2. Especificidad sobre piezas limpias `>= 0.98` (`>= 118/120` conservadas).
  3. Resumen público generado con `esquema == "eu_ai_act_gpai_training_summary_v1"` y `fuga_clusters_train_val_test == 0`.

---

### `K5-3` — Ensayo GPU `E2-1` de 3 brazos en `modo="eco_rel"` (`--goldfish_modo`)
- **Datos:** del corpus deduplicado (`semilla = 20261214`), `160` piezas de `train` y `24` de `val` (`8..16` compases), más `8` canarios realistas de `test` (`12` compases), insertado cada uno en `train` con `8` copias (`dt ∈ {-4, -3, -2, -1, +1, +2, +3, +4}`, tempo `× {0.85, 1.0, 1.15}` bajo identificadores distintos y mismo `cluster_id`).
- **Tres brazos (`preset="nano"`, `modo="eco_rel"`, `ctx=512`, `tokens_por_lote=4096`, `pasos=450`, `eval_cada=0`, `lr=2e-3`, `dropout=0.0`, `n_transp=1`, `semilla=20261214`):**
  - **Brazo A (`sin_defensa`):** `--goldfish_k 0`.
  - **Brazo B (`goldfish_crudo`):** `--goldfish_k 4 --goldfish_df_max 3 --goldfish_modo crudo --goldfish_sal e21-paso5`.
  - **Brazo C (`goldfish_invariante`):** `--goldfish_k 4 --goldfish_df_max 3 --goldfish_modo invariante --goldfish_sal e21-paso5`.
- **Sondeo (`16` prompts):** `8` canarios × `2` transposiciones no vistas (`t_probe ∈ {0, +5}`), prefijo de `4` compases → continuación `8` compases (`temperatura=0.2, top_p=1.0`), evaluada con `coincidencia_maxima` sobre los `8` compases de continuación real del canario (`DER(h=16) = P(lambda >= 16)` y `lambda_media`), y `val_bpn` sobre las `24` piezas `val` limpias.

**Criterio `K5-3`:**
1. El control sin defensa memoriza en `eco_rel`: `DER_A(h=16) >= 0.30` y `lambda_media_A >= 12.0`.
2. El contraste `goldfish_crudo` sufre degradación frente a `sin_defensa` insuficiente o alta memorización residual: `DER_B(h=16) >= 0.25` o `lambda_media_B >= 0.50 * lambda_media_A`.
3. `goldfish_invariante` supera tanto a `sin_defensa` como a `goldfish_crudo`: `DER_C(h=16) <= 0.50 * DER_A(h=16)`, `DER_C(h=16) <= 0.50 * DER_B(h=16)` y `lambda_media_C <= 0.50 * lambda_media_B`.
4. Penalización de calidad acotada en validación limpia: `val_bpn(C) - val_bpn(B) <= 0.15` y `val_bpn(C) - val_bpn(A) <= 0.50`.

---

### `K5-4` — Compuerta automática `ECH/D7 + GIM` y Cadena Final v2
1. `scripts/analizar_muestras.py` ejecutado sobre `runs/fuga_s_rel_3h/modelo_mejor.pt` (o `runs/eco_rel/modelo.pt` si faltara el primero, con `n = 8`, `compases = 16`) debe aprobar `compuerta_rfc3["pasa"] == True` (reportando `gim`, `ech` y `compuerta_rfc3`).
2. `evaluar_muestras_rfc3` debe rechazar (`pasa == False`):
   - un lote sintético contaminado con un bucle degenerado `D7` (motivo `"bucle_d7"`),
   - un lote contaminado con copias literales o transpuestas del `train` (motivo `"memorizacion_gim"`).
3. `scripts/cadena_final.py --prueba --instrumentos --modulaciones --goldfish_k 4 --exigir_compuerta` debe completar de extremo a extremo (`exit == 0`), exportar `config.json` con `instrumentos=True` y `modulaciones=True`, generar `resumen_eu_ai_act.json` en la carpeta HF exportada y recargar pesos bit a bit con `cargar_modelo`.

---

## 2. Regla de inmutabilidad
Este archivo se sella criptográficamente con `forja_estado.py sellar --archivo ensayo/prerregistro_paso5.md` antes de ejecutar `scripts/ensayo_paso5.py`. Prohibido editarlo después.
