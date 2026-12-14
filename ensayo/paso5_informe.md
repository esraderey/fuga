# Informe del ensayo pre-registrado Paso 5 — Cierre de producción `RFC-FUGA-3` y Cadena Final v2

Fecha de ejecución: 2026-12-14  
Pre-registro sellado: [`ensayo/prerregistro_paso5.md`](prerregistro_paso5.md) (`sha256: 167c7407980c60f4bad9ff869942c8bd8c4c672e102883fbfac38533e07a7feb`)  
Resultados crudos: [`ensayo/paso5_resultados.json`](paso5_resultados.json)  
Script reproducible: [`scripts/ensayo_paso5.py`](../scripts/ensayo_paso5.py)  
Dispositivo: `cuda` (`NVIDIA L40S` en RunPod, pod `aaiqnil9rpu40i` detenido y eliminado tras descargar resultados; corrida previa `f758ousea13vp6` sustituida tras corregir el *bootstrap* de `KAD-forma`) · Duración del ensayo: **272.4 s**

---

## 1. Resumen ejecutivo de criterios pre-registrados (`K5-1..K5-4`)

Todos los umbrales fueron sellados en [`ensayo/prerregistro_paso5.md`](prerregistro_paso5.md) antes de correr el experimento y no se ajustaron *post hoc*.

| Criterio | Hipótesis / comprobación | Resultado observado | Veredicto |
|---|---|---|---|
| **`K5-1`** | `KAD-forma` estratificado (`−65 %` sesgo `R4` en `R_eval_sesgado` `80` poli / `80` folk), sensibilidad (`D7 >= 0.95`, `D2/D3 >= 0.85`, `kad_D7_p <= 0.02`) y coherencia (`F1 >= 0.99` en `romantico`, `ECH rel <= 0.25`, `F1_D3 <= 0.40`) | Sesgo MMD² cae `0.07846 → 0.00522` (**−93.35 %**, `p = 0.1791`); sensibilidad `D7 = 0.9883` (`kad_p = 0.00498`), `D2 = 0.9101`, `D3 = 0.8839`; coherencia `dist_ech_rel = 0.0759`, `F1_D3 = 0.0207`, pero `nota_f1_romantico_med = 0.9622 < 0.99` | **NO PASA** (`pasa_sesgo=true`, `pasa_sensibilidad=true`, `pasa_coherencia=false`) |
| **`K5-2`** | Cruce invariante `PDMX × Lakh` (`12` infiltrados `.musicxml`/`.mxl`/`.mid` entre `120` limpias declaradas `CC0`/`PD`) y resumen *EU AI Act* | `12/12` (**recall 1.0**) arreglos infiltrados detectados y excluidos; `120/120` (**especificidad 1.0**) limpias conservadas; `esquema = eu_ai_act_gpai_training_summary_v1`, `fuga_clusters_train_val_test = 0` | **PASA** |
| **`K5-3`** | Ensayo GPU `E2-1` en `modo="eco_rel"` (`450` pasos `nano`): `sin_defensa` (`A`) vs `goldfish_crudo` (`B`) vs `goldfish_invariante` (`C`) sobre `8` canarios (`8` copias transpuestas + tempo) | `A`: `DER(16)=0.8125`, `λ=33.812`, `val=9.6734`; `B`: `DER(16)=0.6875`, `λ=26.312`, `val=9.7397`; `C`: **`DER(16)=0.1875`**, **`DER(24)=0.0625`**, **`λ=10.625`** (`−59.6 %` vs `B`, `−68.6 %` vs `A`), **`val=9.9737`** (`ΔC−B = +0.234 > 0.15`, `ΔC−A = +0.3003 <= 0.50`) | **NO PASA** (`3/4`: pasan los 3 criterios de memorización; falla `val_bpn_acotado` en `ΔC−B`) |
| **`K5-4`** | Compuerta automática `ECH/D7 + GIM` sobre `runs/eco_rel/modelo.pt`, rechazo de `D7`/`GIM`, y `cadena_final.py --prueba --instrumentos --modulaciones --goldfish_k 4 --exigir_compuerta` | `runs/eco_rel/modelo.pt` aprueba (`λ_max=6 <= 129`, `anomalia_med=1.1839`); rechaza `D7` (`"bucle_d7"`) y `GIM` (`λ_max=322`); Cadena Final v2 termina `rc=0`, exporta v2 + `resumen_eu_ai_act.json` y recarga bit a bit | **PASA** |

---

## 2. Lectura técnica de `K5-1` (mitigación de `R4` y límite medido en `coherencia_doble_salida`)

1. **Superación de `KE1` (`R4`) mediante estratificación:**
   - En `E3-0`, una mezcla heterogénea no estratificada de polifonía y folclore inducía un falso positivo severo bajo cambio de proporciones (`mmd2_no_estrat = 0.07846`, `p = 0.00498`).
   - Con `ajustar_referencia_estratificada` (`9` estratos activos sobre `R_ref = 480`) y `kad_forma_estratificado`, el mismo conjunto sesgado `80` polifónicas / `80` folclóricas baja a **`kad_mmd2_estrat = 0.00522`** (`p = 0.1791`, IC95 insesgado `[-0.01233, 0.02352]`), una reducción relativa de **−93.35 %** respecto al estimador global.
   - Al mismo tiempo, la sensibilidad por estrato sube a `AUC(D7) = 0.9883` (`kad_D7_p = 0.00498`), `AUC(D2) = 0.9101` y `AUC(D3) = 0.8839` (mientras permutaciones de compases `D4 = 0.4591` y bloques `D5 = 0.4532` permanecen cerca del azar en ausencia de un indicador secuencial entre compases adyacentes, como se reporta explícitamente sin maquillar).
2. **Motivo exacto de `NO PASA` en `pasa_coherencia` (`0.9622 < 0.99`):**
   - El estilo `ESTILOS["romantico"]` de `FUGA-I` aplica un *ritardando* final **cuadrático** por pulso (`rit_final = 0.6` sobre los últimos `8` pulsos) además de adelanto de voz principal (`12 ms`) y microtiempo (`σ = 9 ms`).
   - Cuando `coherencia_doble_salida` proyecta los ataques de la partitura usando interpolación lineal solo entre bordes de compás (`compases_s`), la curvatura cuadrática intracompás del *ritardando* desplaza las últimas notas por encima de `tol_onset_s = 55 ms` (medido localmente en hasta `~139 ms` con `rit_final = 0.6`), reduciendo la mediana de `nota_f1` en las `32` piezas reales de `1.00` a **`0.9622`** (frente a `0.0207` en la corrupción tonal `D3`, y preservando intacto el espectro `dist_ech_rel = 0.0759`).
   - Por rigor frente al pre-registro sellado, `K5-1` queda clasificado como **`NO PASA`**; en futuras iteraciones basta con exponer `tiempos_pulso` en el contrato de ejecución para eliminar el residuo lineal intracompás.

---

## 3. Detalle de `K5-2`, `K5-3` (`E2-1`) y `K5-4`

- **`K5-2` (Gobernanza `PDMX × Lakh` y *EU AI Act*):** `extraer_pdmx.py --protegido` detectó tanto por clúster invariante (`12/12`) como por subcadena GIM (`12/12`) todos los arreglos transpuestos y escalados en tempo ingeridos desde `.musicxml`, `.mxl` y `.mid`, conservando el `100 %` (`120/120`) de las piezas limpias y emitiendo `resumen_eu_ai_act.json` con `fuga_clusters_train_val_test = 0`.
- **`K5-3` (`E2-1` en GPU `NVIDIA L40S`):** Confirma experimentalmente la superioridad anti-memorización de `RFC-FUGA-3`, pero queda clasificado como **`NO PASA`** por el tope estricto en validación limpia sobre `24` piezas:
  - `sin_defensa` (`k=0`) memoriza severamente (`DER(16) = 0.8125`, `DER(24) = 0.8125`, `λ_media = 33.812`, `val = 9.6734`).
  - `goldfish_crudo` (`k=4, modo="crudo"`) sigue filtrando memorización masiva a través de las transposiciones (`DER(16) = 0.6875`, `DER(24) = 0.5625`, `λ_media = 26.312`, `λ_max = 55`, `val = 9.7397`).
  - `goldfish_invariante` (`k=4, modo="invariante"`, `11.54 %` de tokens objetivo enmascarados) recorta `DER(16)` a **`0.1875`** (**−76.92 %** vs `sin_defensa`, **−72.73 %** vs `crudo`), `DER(24)` a **`0.0625`** y `λ_media` a **`10.625`** (**−59.62 %** vs `crudo`, **−68.58 %** vs `sin_defensa`), cumpliendo holgadamente `3/3` subcriterios de defensa (`control_memoriza`, `crudo_falla_suficiencia`, `invariante_supera_a_y_b`).
  - Sin embargo, sobre el corpus miniatura (`160` piezas de entrenamiento / `24` de validación a `450` pasos ≈ `50` épocas con `dropout=0.0`, en CUDA no determinista), la fluctuación de sobreajuste tardío en `24` piezas situó `val_bpn(C) = 9.9737` frente a `val_bpn(B) = 9.7397` (`ΔC−B = +0.234 > 0.15`, mientras `ΔC−A = +0.3003 <= 0.50` sí cumple). Sin ajustar umbrales ni repetir corridas *post hoc*, `K5-3` queda registrado como **`NO PASA`**.
- **`K5-4` (Compuerta automática `ECH/D7 + GIM`):** Sobre `runs/eco_rel/modelo.pt` (`10 MB` subido al dataset privado para la ejecución remota), la compuerta aprueba (`λ_max = 6 <= 129`, `anomalia_med = 1.1839`), rechaza explícitamente lotes con bucles `D7` (`4/4`) y lotes copiados de `train` (`λ_max = 322`), y bloquea cualquier exportación/publicación HF no autorizada cuando la compuerta falla (`--exigir_compuerta`). La corrida de extremo a extremo de `scripts/cadena_final.py --prueba --instrumentos --modulaciones --goldfish_k 4 --exigir_compuerta` completó en `~1 min` sobre GPU con carga bit a bit verificada del export `safetensors`.
