# Informe del ensayo CPU pre-registrado RFC-FUGA-3 (`E3-0` y `E2-0`)

Fecha de ejecución: 2026-12-08  
Pre-registro sellado: [`ensayo/prerregistro_rfc3.md`](prerregistro_rfc3.md) (`sha256: c39ae90573ab97aec586a2dd25a91d5417eab658854bb7703e16cb2bb4414053`)  
Artefacto de resultados: [`ensayo/rfc3_resultados.json`](rfc3_resultados.json)  
Duración total en CPU: **173.41 s** (`E3-0`: 155.23 s; `E2-0`: 18.18 s)

---

## 1. Resumen ejecutivo de criterios pre-registrados

Todos los umbrales fueron fijados antes de ejecutar [`scripts/ensayo_rfc3.py`](../scripts/ensayo_rfc3.py) y no se ajustaron *post hoc*.

| Criterio | Hipótesis / comprobación | Resultado observado | Veredicto |
|---|---|---|---|
| **KE1** | ECH supera al baseline global `C64/C0` en `D4` y `D5` con `AUC >= 0.80` | ECH `D4=0.445`, `D5=0.456` vs `C64/C0` `D4=0.608`, `D5=0.508` (`ECH` gana en `D2` con `ΔAUC=+0.171`, IC95 `[+0.142, +0.197]`) | **NO PASA** (se retira superioridad no estratificada de ECH sobre `C64/C0` en mezcla de géneros) |
| **KE2** | ECH detecta el bucle periódico degenerado `D7` (`AUC >= 0.85`) frente a métrica direccional por auto-similitud | ECH `AUC=0.998`, `FPR@q95=1.000`, `MMD²=0.721` (`p=0.005`) vs `SSM_direccional` `AUC=0.143` (sube similitud de `0.466` a `0.663`) | **PASA** |
| **KE3** | Invariancia bajo `T1..T6` (`FPR@q95 <= 0.08` en `T1,T2,T3,T5`, `<= 0.10` en `T4,T6`; `AUC < 0.60`) | `T1..T4, T6` cumplen estrictamente (`AUC=0.497..0.500`, `FPR=0.044..0.056`); `T5` obtiene `AUC=0.578 < 0.60` y `FPR=0.098` (0.018 sobre 0.08; `C64/C0` cae a `0.246`) | **NO PASA** (desviación de `+0.018` en `T5` respecto al tope `0.08`) |
| **KE4** | Monotonía estricta $C(L_1) \ge C(L_2)$ en 100% de piezas reales (`500 × 3` vistas) | **0** violaciones de monotonía en `R_eval` | **PASA** |
| **KG1** | Control positivo transpuesto+tempo (`inv=100%`, `crudo=0%`) y mayor detección invariante de duplicados | Invariante recupera **16/16 (`100%`)** (`λ ∈ [26, 123]`) vs crudo **3/16 (`18.75%`)**; en `train` halla `757` pares / `597` clústeres vs `526` / `427` crudos (`+43.9%` pares, `205` clústeres solo invariantes) | **NO PASA** (solo por `crudo > 0`: existen variantes ya transpuestas en `train`) |
| **KG2** | Calibración del nulo humano (`test`, $N=478$) y auditoría de muestras generadas (`N=36` MIDI) | Nulo humano `p50=8`, `p95=58`, `p99=128.6`, `máx=179` (`h*=16`); 36 muestras generadas tienen `λ_max <= 8` (`0` alertas, `ERR(16)=0.0`) | **PASA** |

---

## 2. Detalle del experimento `E3-0` — Escalera metamórfica (`D1..D7`, `T1..T6`)

Muestras: $R_{\text{ref}} = 500$ piezas de `train` ($\ge 16$ compases, semilla `20261208`) y $R_{\text{eval}} = 500$ piezas de `val ∪ test` ($\ge 16$ compases, semilla `20261209`). En `R_eval` limpio, el error de referencia al percentil 95 de `R_ref` (`q95`) fue `0.046` (`ECH`), `0.082` (`C64/C0`) y `0.042` (`SSM-lag`).

### 2.1 Respuesta ante destructores (`D1..D7`)

| Destructor | ECH `AUC_knn` | ECH `AUC_rbf` | ECH `MMD²` | `C64/C0` `AUC_knn` | `ΔAUC (ECH − C64)` [IC95] | `SSM-lag` `AUC_knn` | `SSM_direccional` AUC |
|---|---:|---:|---:|---:|---|---:|---:|
| `D1` (barajado notas) | 0.719 | 0.741 | 0.234 | **0.902** | −0.183 `[−0.207, −0.159]` | 0.390 | 0.555 |
| `D2` (colapso rítmico) | **0.901** | 0.741 | 0.232 | 0.731 | **+0.171 `[+0.142, +0.197]`** | 0.694 | 0.376 |
| `D3` (ruido tonal ±2..5) | 0.886 | 0.817 | 0.362 | **0.956** | −0.070 `[−0.085, −0.056]` | 0.541 | 0.806 |
| `D4` (permuta compases) | 0.445 | 0.509 | 0.048 | 0.608 | −0.163 `[−0.200, −0.122]` | 0.421 | 0.576 |
| `D5` (permuta blq. 4) | 0.456 | 0.473 | 0.006 | 0.508 | −0.052 `[−0.097, −0.010]` | 0.470 | 0.559 |
| `D6` (collage cruzado) | 0.583 | 0.523 | 0.048 | 0.595 | −0.012 `[−0.047, +0.026]` | 0.492 | 0.597 |
| `D7` (bucle 4 compases) | **0.998** | 0.947 | 0.721 | 0.998 | +0.001 `[−0.001, +0.003]` | 0.976 | **0.143** |

**Lectura técnica de `KE1` y `KE2`:**
1. En un corpus heterogéneo no estratificado como `corpus_pd` (`music21 core`, donde conviven corales de Bach breves con baja repetición inter-compás y movimientos clásicos repetitivos), destruir coherencia de 1 a 4 compases (`D4`, `D5`) mueve las piezas repetitivas hacia la región de densidad alta de piezas no repetitivas, de modo que la distancia k-NN global de `24` dimensiones pierde separación frente a las `3` dimensiones globales `C64/C0` (confirmando el riesgo `R4` de mezcla de géneros ya anticipado en `innovador_B.md`). En cambio, el espectro multiescala sí supera de forma nítida a `C64/C0` en `D2` (`ΔAUC = +0.171`).
2. `D7` cumple exactamente el objetivo de la enmienda X2: la métrica direccional clásica de auto-similitud (`SSM_direccional`, tipo RFC-FUGA-1) sube artificialmente su puntuación de `0.466` a `0.663` (`AUC = 0.143`), premiando el bucle degenerado como "más estructurado", mientras la detección bilateral (`ECH`, `C64/C0` y `SSM-lag` con referencia `k-NN`) lo separa casi perfectamente (`AUC >= 0.976`, `100%` detectado en `ECH` y `C64/C0`).

### 2.2 Invariancia bajo transformaciones preservadoras de forma (`T1..T6`)

| Transformación | ECH `AUC_knn` | ECH `FPR@q95` | `C64/C0` `AUC_knn` | `C64/C0` `FPR@q95` | `SSM-lag` `FPR@q95` |
|---|---:|---:|---:|---:|---:|
| `T1` (transposición) | 0.500 | **0.046** | 0.500 | 0.082 | 0.042 |
| `T2` (tempo ×0.70..1.35) | 0.500 | **0.044** | 0.500 | 0.084 | 0.042 |
| `T3` (corte/silencio inicial) | 0.500 | **0.046** | 0.499 | 0.078 | 0.042 |
| `T4` (truncamiento cola) | 0.497 | **0.056** | 0.483 | 0.098 | 0.044 |
| `T5` (microtiempo ±10 ms) | 0.578 | **0.098** | 0.638 | **0.246** | 0.040 |
| `T6` (resolución `tpq×2`) | 0.500 | **0.046** | 0.500 | 0.082 | 0.042 |

Bajo `T1, T2, T3, T6` la invariancia es exacta (`AUC = 0.500`, `MMD² p = 1.0`). Bajo microtiempo continuo `T5`, `ECH` multiplica la estabilidad frente a `C64/C0` (`FPR 0.098` frente a `0.246`, aunque supera en `0.018` el límite pre-registrado de `0.08`).

---

## 3. Detalle del experimento `E2-0` — Auditoría GIM y deduplicación

### 3.1 Control positivo y deduplicación en `train` ($N = 14{,}102$)

- **Control positivo (`N = 16`, `+5 st` y `tempo × 1.25`):** `secuencia_invariante` (`φ_A`) recuperó **16/16 (`100%`)** con longitudes continuas `λ ∈ [26, 123]`. La búsqueda cruda de 8-gramas coincidió en **3/16 (`18.75%`)** debido a que `corpus_pd` ya contiene arreglos/variantes previas en otras tonalidades dentro de `essenFolksong`, fallando únicamente el criterio literal `crudo == 0.0` de `KG1`.
- **Deduplicación (`h = 8`, Jaccard $\ge 0.50$):**
  - Modo **invariante (`φ_A`)**: `597` clústeres multi-pieza (`1,263` piezas implicadas, `757` pares duplicados, `13,436` clústeres totales).
  - Modo **crudo**: `427` clústeres multi-pieza (`894` piezas implicadas, `526` pares duplicados, `13,635` clústeres totales).
  - Ganancia neta: **+43.9% pares duplicados**, **+41.3% piezas agrupadas** y **205 clústeres estrictamente invariantes** invisibles a la huella cruda.

### 3.2 Nulo humano (`test`, $N = 478$) y auditoría de 36 muestras generadas

Las carpetas examinadas (`muestras/final_publicado` y `muestras/fuga_s_rel_3h/romantico12`) contienen **36 archivos MIDI** (incluyendo pares base y `_romantico.mid` pasados por FUGA-I):

- **Nulo humano (`test` contra `train`):** media `16.79`, mediana `8.0`, `p95 = 58.0`, `p99 = 128.61`, máximo `179`. Tasas empíricas $\ge h$: `h=6: 95.2%`, `h=8: 58.6%`, `h=10: 42.7%`, `h=12: 32.4%`, `h=16: 24.7%`. La cola larga se explica porque `corpus_pd` no está deduplicado por melodía/tema entre particiones (variantes de `essenFolksong`, `oneills1850` y arreglos cercanos cruzan `train` y `test`).
- **Muestras generadas (`N = 36`):** rango completo `λ ∈ [0, 8]` (`λ_max = 8`, en tres muestras con patrones cortos `df_origen = 3, 161, 168`).
  - `tasa_gen`: `h=6: 41.7%`, `h=8: 8.3%`, `h=10: 0.0%`, `h=12: 0.0%`, `h=16: 0.0%`.
  - `ERR` ($\text{tasa}_{\text{gen}} / \text{tasa}_{\text{humano}}$): `ERR(6) = 0.438`, `ERR(8) = 0.142`, **`ERR(10) = ERR(12) = ERR(16) = 0.0`**.
  - **Alertas sobre umbral `h* = 16`:** **0 de 36**. Además, los renders `_romantico.mid` reducen sistemáticamente la coincidencia exacta frente a su contraparte plana al variar el fraseo temporal.

---

## 4. Conclusiones para RFC-FUGA-3

1. **Queda probado (`KE2`, `KE4`):** `D7` cierra el punto ciego de las métricas de auto-similitud tipo RFC-FUGA-1 y `costes_horizontes` garantiza monotonía exacta sin coste GPU.
2. **Se retira sin ambages (`KE1`, `KE3`):** sobre un corpus mixto sin estratificar, el vector completo de 24 dimensiones de `ECH` no supera al baseline invariante global `C64/C0` en `D4/D5` (sí en `D2`), y su invariancia bajo microtiempo `T5` alcanza `FPR = 0.098` (superior a `0.08`, aunque mucho mejor que `C64/C0` con `0.246`). Para comparar sistemas en el futuro se exige estratificación previa por género/longitud (`R4`).
3. **Deduplicación invariante obligatoria (`E2-0`):** la auditoría GIM detectó que el corpus actual `corpus_pd` comparte duplicados transpuestos y filtraciones entre `train` y `test` que elevan el nulo humano (`24.7%` a `λ >= 16`), por lo que la deduplicación invariante por `φ_A` pasa a ser requisito obligatorio previo al entrenamiento y particionado de nuevos corpus (Lakh/PDMX).
