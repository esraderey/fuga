# RFC-FUGA-3 — Medición estructural, guardia invariante de memorización y gobernanza de datos

Estado: Cerrado en arquitectura e integración con evidencia reproducida en CPU y GPU ([`fuga/ech.py`](../fuga/ech.py), [`fuga/gim.py`](../fuga/gim.py), [`scripts/extraer_pdmx.py`](../scripts/extraer_pdmx.py), [`scripts/cadena_final.py`](../scripts/cadena_final.py), [`ensayo/paso4_resultados.json`](../ensayo/paso4_resultados.json) y [`ensayo/paso5_resultados.json`](../ensayo/paso5_resultados.json))  
Fecha: 2026-12-14 (borrador original: 2026-12-08)  
Firmado: OMRI  
Expedición: `fuga-musica-2026`  
Depende de: RFC-FUGA-1 (`fuga/tokenizer.py`, `fuga/metrics.py`, `fuga/smc.py`), RFC-FUGA-2 (`fuga/interprete.py`)

> **Regla de tinta.** Cada párrafo sustantivo abre con **`HECHO.`** cuando afirma algo respaldado por fuentes verificadas del repositorio (`expedicion/`) o por ejecución reproducida en este árbol (`ensayo/`), o con **`PROPUESTA.`** cuando define un mecanismo aún por validar en GPU/escala o una línea normativa propuesta. Lo que no esté cerrado en CPU queda marcado como pendiente antes de escalar.

---

## 1. Problema y anclas empíricas y legales

**HECHO.** En evaluación de audio generativo, el FAD padece sesgo por tamaño de muestra, sensibilidad al *embedding* y supuesto gaussiano (`arXiv:2311.01616` y `arXiv:2502.15602`, confirmados de forma independiente); como alternativa sin supuesto gaussiano se propuso KAD (MMD entre conjuntos de *embeddings*), aunque su validación original es de audio general. Una revisión de 2025 (`arXiv:2509.00051`) documenta que las métricas simbólicas habituales —entropía de clases de altura, consistencia rítmica y tasas de repetición— no están estandarizadas ni cuentan con validación de correlación con juicio humano en las fuentes del barrido.

**HECHO.** El propio ensayo previo de RFC-FUGA-1 ([`ensayo/prerregistro.md`](../ensayo/prerregistro.md)) declaró como límite que su métrica direccional de repetición por *lag* (`fuga/metrics.py`) podía ser engañada por un operador de copia periódica sin función musical real (`D7` faltante). Por otra parte, los litigios y marcos regulatorios de 2025–2026 elevan la auditoría de memorización a requisito de primer orden: el Tribunal Regional de Múnich I falló contra Suno en *GEMA v. Suno* (31 de julio de 2026, aún no firme) considerando que almacenar canciones protegidas en el modelo infringe el derecho de reproducción; UMG-Udio y WMG-Suno anunciaron acuerdos hacia plataformas con licencia para 2026; y el *EU AI Act* exige desde el 2 de agosto de 2025 un resumen público del contenido de entrenamiento con la plantilla oficial y una política de cumplimiento de derechos de autor, con capacidad sancionadora desde el 2 de agosto de 2026.

**HECHO.** En audio existen auditorías por espacio CLAP (Stable Audio Open, `arXiv:2407.14358`) y estimadores sobre audio crudo (MiRA, `arXiv:2407.14364`), pero en el dominio simbólico el aumento de datos por transposición (12 semitonos) y por escalado de tempo convierte cualquier filtro o hash sobre *tokens* literales en un control permeable. En [`corpus_pd.jsonl`](../data/corpus_pd.jsonl) ($N = 14{,}955$ piezas de `music21 core`), un índice crudo de 8-gramas deja pasar 13 de cada 16 copias exactas transpuestas $+5$ semitonos y escaladas $\times 1.25$ en tempo en nuestro control positivo (`E2-0`).

---

## 2. Escalera metamórfica y medición estructural (`fuga/ech.py`)

### 2.1 Representación invariante en tiempo continuo y espectro ECH

**HECHO.** [`fuga/ech.py`](../fuga/ech.py) convierte tanto partituras en *ticks* como secuencias expresivas continuas `(t_on_s, dur_s, pitch, parte)` mediante `a_segundos(pieza, max_compases=64)`, eliminando compases iniciales vacíos previos al primer ataque (`T3`) y conservando los compases reales sin fragmentarlos por `MAX_POS=192` (`_compases_limpios`, `T6`). Sobre esa línea continua agrupa ataques simultáneos dentro de una tolerancia de acorde (`TOL_ACORDE_S = 0.022 s`) y estima la tónica Krumhansl-Kessler ponderada por duración (`estimar_tonica_kk`), extrayendo tres vistas invariantes discretas (`extraer_vistas`):

1. **Vista $A$ (skyline melódico invariante):** intervalo cromático entre cimas melódicas sucesivas e intervalo entre ataques cuantizado logarítmicamente en pasos de $3/12$ de octava.
2. **Vista $B$ (textura acórdica sobre el bajo):** salto del bajo, cardinalidad simultánea acotada, clases de intervalo respecto al bajo y razón logarítmica de duraciones medias.
3. **Vista $H$ (armonía por sub-compás):** 4 subdivisiones continuas por compás con perfil de clases de altura rotado a la tónica estimada (`(pitch - tonica) % 12`).

**HECHO.** Sobre cada vista $v \in \{A, B, H\}$, `costes_horizontes` ejecuta programación dinámica LZ77 con punteros Elias-$\gamma$ acotados al horizonte $L \in \{1, 2, 4, 8, 16, 32, 64, \infty\}$, devolviendo el vector `espectro_ech` de 24 dimensiones junto con dos líneas base justas: `compresibilidad_global` (`C64/C0`, 3 dimensiones a horizonte irrestricto sobre las mismas vistas invariantes) y `perfil_lags_ssm` (`SSM-lag`, 7 dimensiones de similitud armónica multi-*lag* para $l \in \{1, 2, 4, 8, 16\}$, media y entropía). La puntuación de anomalía por pieza usa la distancia media bilateral a los $k = 5$ vecinos más cercanos de un conjunto de referencia estandarizado (`puntaje_anomalia`) y distancia distribucional mediante $\text{MMD}^2$ insesgado con kernel RBF multiescala (`mmd2_rbf`).

### 2.2 Escalera metamórfica (`D1..D7`, `T1..T6`) y resultados de falsación `E3-0`

**HECHO.** `destruir` y `transformar_invariante` implementan los 7 destructores (`D1` barajado global de notas, `D2` colapso rítmico, `D3` ruido tonal $\pm 2..5$ semitonos, `D4` permutación de compases, `D5` permutación de bloques de 4 compases, `D6` *collage* cruzado entre piezas y `D7` repetición periódica degenerada de los primeros 4 compases) y las 6 transformaciones preservadoras de forma (`T1` transposición, `T2` escalado de tempo, `T3` silencio inicial, `T4` truncamiento de cola, `T5` microtiempo continuo gaussiano en $\pm 10\,\text{ms}$ y `T6` duplicación de resolución `tpq`).

**HECHO.** El ensayo pre-registrado [`E3-0`](../ensayo/prerregistro_rfc3.md) ($R_{\text{ref}} = 500$ de `train`, $R_{\text{eval}} = 500$ de `val ∪ test`, semilla `20261208`, `155.23 s` en CPU) arrojó los siguientes resultados verificados en [`ensayo/rfc3_resultados.json`](../ensayo/rfc3_resultados.json):

- **`KE4` (Monotonía del espectro) — PASA:** **0** violaciones de $C(L_1) \ge C(L_2)$ en las $500 \times 3$ secuencias evaluadas.
- **`KE2` (Resolución del punto ciego `D7`) — PASA:** la métrica direccional de auto-similitud tipo RFC-FUGA-1 (`SSM_direccional`) eleva su media de `0.466` en real a `0.663` en `D7`, invirtiendo su discriminación (`AUC = 0.143`), mientras `ECH` bilateral separa `D7` con **`AUC = 0.998`**, `FPR@q95 = 1.000` y `MMD² = 0.721` ($p = 0.005$).
- **`KE1` (Superioridad de ECH sobre `C64/C0` en `D4/D5`) — NO PASA:** `ECH` supera con claridad a `C64/C0` en colapso rítmico `D2` (`0.901` frente a `0.731`, $\Delta\text{AUC} = +0.171$, IC95 `[+0.142, +0.197]`), pero no alcanza $\text{AUC} \ge 0.80$ ni vence a `C64/C0` en permutación de compases `D4` (`0.445` vs `0.608`) ni de bloques de 4 compases `D5` (`0.456` vs `0.508`) en este corpus mixto. Se retira en consecuencia cualquier afirmación de superioridad no estratificada del espectro ECH de 24 dimensiones sobre la compresión invariante global en muestras heterogéneas sin estratificación por género/forma.
- **`KE3` (Invariancia bajo `T1..T6`) — NO PASA por `0.018` en `T5`:** `T1, T2, T3, T6` alcanzan invariancia estricta (`AUC = 0.500`, `FPR@q95 = 0.044..0.046`), `T4` obtiene `AUC = 0.497, FPR = 0.056`, y `T5` ($\pm 10\,\text{ms}$) obtiene `AUC = 0.578 < 0.60` y `FPR = 0.098` (superior al tope estricto pre-registrado de `0.08`, aunque reduciendo a más de la mitad la inestabilidad de `C64/C0`, que sube a `FPR = 0.246, AUC = 0.638`).

**PROPUESTA.** Para la evaluación futura sobre modelos a escala GPU (Lakh/PDMX), la comparación distribucional ("KAD-forma") deberá estratificar explícitamente $R_{\text{ref}}$ por género/longitud (atacando la mezcla de corales breves y movimientos largos observada en `KE1`) e incorporar coherencia de doble salida entre MIDI generado y re-transcripción automática de audio (`AMT`).

---

## 3. Guardia Invariante de Memorización GIM (`fuga/gim.py`)

### 3.1 Skyline invariante, índice por origen y veto en decodificación SMC

**HECHO.** [`fuga/gim.py`](../fuga/gim.py) implementa la secuencia skyline invariante $\varphi_A(x) = [(\Delta p_i, \Delta\tau_i)]$, el índice invertido por 4-gramas con frecuencia documental por libro/origen (`origen = id.split("#")[0]`, `construir_indice`), el cálculo de subcadena continua máxima $\lambda(x)$ (`coincidencia_maxima`), la agrupación de duplicados mediante *Jaccard* sobre 8-gramas (`agrupar_duplicados`), la calibración contra un nulo humano con cálculo de $\text{ERR}(h)$ (`auditar_memorizacion`) y el *callback* de veto en tiempo de inferencia `veto_gim_smc(indice, voc, h=8)`, integrado directamente con el parámetro `restriccion` de `fuga.smc.generar_smc` (`fuga/smc.py`). Cuando todos los *tokens* candidatos dispararían una coincidencia de $h$-gramas, el veto conserva el conjunto candidato completo para no colapsar los pesos de importancia SMC (`z_t > 0`).

### 3.2 Resultados de `E2-0` en `corpus_pd` y 36 muestras MIDI generadas

**HECHO.** El ensayo pre-registrado `E2-0` indexó las `14,102` piezas de `train`, midió el nulo humano sobre las `478` piezas de `test` y auditó las `36` muestras MIDI presentes en `muestras/final_publicado` y `muestras/fuga_s_rel_3h/romantico12` (en versión plana e interpretada `_romantico.mid`), en `18.18 s` totales:

- **`KG1` — NO PASA solo por `crudo > 0` (`18.75%`); sensibilidad invariante `100%`:** sobre el control positivo de 16 piezas transpuestas $+5$ semitonos y escaladas $\times 1.25$, `coincidencia_maxima` recuperó **16/16 (`100%`)** con $\lambda \in [26, 123]$; el contraste crudo encontró 3/16 (`18.75%`) porque `train` ya incluía variantes transpuestas previas en `essenFolksong`. En deduplicación sobre `train` (`h = 8`, Jaccard $\ge 0.50$), el modo invariante detectó **757 pares / 597 clústeres multi-pieza (`1,263` piezas)** frente a **526 pares / 427 clústeres (`894` piezas)** del modo crudo: **+43.9% pares duplicados** y **205 clústeres estrictamente invariantes**.
- **`KG2` — PASA:** el nulo humano en `test` presenta mediana `8`, `p95 = 58`, `p99 = 128.61` y máximo `179` (`24.7%` con $\lambda \ge 16$), revelando filtración de arreglos/variantes cercanas entre `train` y `test` en `corpus_pd` al no haber sido deduplicado con criterios invariantes. En contraste, ninguna de las **36** muestras generadas supera $\lambda = 8$ (`tasa_gen(10..16) = 0.0`, `ERR(6) = 0.438`, `ERR(8) = 0.142`, `ERR(10..16) = 0.0`, **0 alertas** sobre $h^* = 16$).

**PROPUESTA.** Para entrenamiento en GPU sobre corpus grandes (Lakh/PDMX, ensayo `E2-1`), GIM se completará con la pérdida *goldfish* invariante con exención por frecuencia documental (`DF(κ) ≤ f_max`) y exención de primera aparición, verificando reducción $\ge 50\%$ relativa de extracción descubrible (`DER`) sobre canarios realistas frente a *goldfish* crudo.

---

## 4. Gobernanza de datos y cumplimiento

**HECHO.** El hallazgo de `24.7%` de solapamiento de $\ge 16$ pasos invariantes entre `train` y `test` en `corpus_pd` demuestra que particionar por identificador de archivo sin deduplicación invariante previa no aísla arreglos ni variantes folclóricas compartidas entre conjuntos. Por su parte, las fuentes documentan que PDMX supera las 250K partituras marcadas como dominio público (`arXiv:2409.10831`), mientras las colecciones tipo Lakh cubren la compilación y no necesariamente las obras subyacentes.

**PROPUESTA.** Antes de cualquier corrida de preentrenamiento en GPU (`Paso 4` y `Paso 5` de la hoja de ruta):
1. Aplicar `agrupar_duplicados(..., modo="invariante")` antes del particionado `train/val/test`, manteniendo al menos una pieza representativa por clúster y garantizando cero fuga de clústeres entre particiones.
2. En cualquier ingestión combinada PDMX + Lakh, marcar como excluidas o sospechosas las partituras que caigan en un clúster invariante emparejado con obras comerciales protegidas, conservando un registro auditable por origen compatible con el resumen público exigido por el *EU AI Act*.
3. Incorporar `espectro_ech` + `D7` y `auditar_memorizacion` en el cierre automático de cada *checkpoint* candidato antes de publicar pesos o muestras.

---

## 5. Interfaz verificada y criterios de salida a producción

**HECHO.** El núcleo CPU queda implementado y cubierto por [`tests/test_rfc3.py`](../tests/test_rfc3.py) y [`scripts/ensayo_rfc3.py`](../scripts/ensayo_rfc3.py):
- `fuga/ech.py`: `a_segundos`, `estimar_tonica_kk`, `extraer_vistas`, `costes_horizontes`, `espectro_ech`, `compresibilidad_global`, `perfil_lags_ssm`, `ajustar_referencia`, `puntaje_anomalia`, `mmd2_rbf`, `auc_pareado`, `bootstrap_delta_auc`, `destruir` (`D1..D7`), `transformar_invariante` (`T1..T6`).
- `fuga/gim.py`: `secuencia_invariante`, `IndiceGIM`, `construir_indice`, `coincidencia_maxima`, `agrupar_duplicados`, `auditar_memorizacion`, `veto_gim_smc`.

**PROPUESTA.** Condiciones pendientes al 2026-12-08 (ver § 5.1 para su resolución ejecutada en Paso 4 y Paso 5).

### 5.1 Cierre de producción (Paso 4 y Paso 5)

**HECHO.** Durante el Paso 4 (`ensayo/paso4_resultados.json`, RTX 4060, `225.09 s`) y el Paso 5 (`ensayo/paso5_resultados.json`, RunPod `NVIDIA L40S`, `272.4 s`) quedaron implementadas y medidas las condiciones propuestas en § 2–§ 4:
1. **Partición sin fuga e ingestión limpia (`K2`/`K5-2`):** [`scripts/extraer_pdmx.py`](../scripts/extraer_pdmx.py) ingiere `.xml`/`.musicxml`/`.mxl`/`.mid` sin `music21`, aplica filtro estricto de licencias (`CC0`/`Public Domain`/`PD`, rechazando `NC`/`ND`/vacías), estampa `cluster_id` invariante (`tasa_ge_16` en `corpus_pd` cae de `24.69 %` a `7.69 %`, `p95` de `58.0` a `18.0`, `0` clústeres compartidos entre particiones), cruza contra obras protegidas (`cruzar_clusters_protegidos`: `12/12` infiltrados excluidos y `120/120` limpias conservadas) y genera el resumen de contenido de entrenamiento `eu_ai_act_gpai_training_summary_v1` (`resumen_contenido_eu_ai_act`).
2. **Defensa preventiva Goldfish invariante (`E2-1`, `K5-3`):** [`fuga/gim.py`](../fuga/gim.py), [`fuga/data.py`](../fuga/data.py) y [`fuga/train.py`](../fuga/train.py) implementan `--goldfish_k`, `--goldfish_df_max` y `--goldfish_modo invariante|crudo`. En `eco_rel` sobre GPU `NVIDIA L40S` (`450` pasos `nano`, `8` canarios transpuestos y escalados en tempo), `goldfish_invariante` (`k=4, df_max=3`) reduce `DER(16)` de `0.8125` (`sin_defensa`) y `0.6875` (`goldfish_crudo`) a **`0.1875`**, `DER(24)` de `0.8125` / `0.5625` a **`0.0625`**, y `λ_media` de `33.812` / `26.312` a **`10.625`** (`−59.62 %` frente a `goldfish_crudo`), cumpliendo `3/3` subcriterios de memorización aunque en validación sobre `24` piezas `val` obtuvo `9.9737` frente a `9.7397` (`crudo`) y `9.6734` (`sin_defensa`) (`ΔC−B = +0.234 > 0.15`, por lo que `K5-3` queda registrado honestamente como `NO PASA`).
3. **`KAD-forma` estratificado y coherencia de doble salida (`K5-1`):** [`fuga/ech.py`](../fuga/ech.py) añade `ajustar_referencia` por bloques en memoria acotada, `ajustar_referencia_estratificada`, `puntaje_anomalia_estratificado`, `diagnostico_horizontes`, `kad_forma_estratificado` y `coherencia_doble_salida`. Bajo cambio fuerte de proporciones (`80` polifónicas / `80` folk), `kad_forma_estratificado` reduce el falso positivo de MMD² de `0.07846` (`p = 0.00498`) a `0.00522` (`p = 0.1791`, `IC95 [-0.01233, 0.02352]`, **−93.35 %**) y logra `AUC(D7) = 0.9883`, `AUC(D2) = 0.9101`, `AUC(D3) = 0.8839`. En `coherencia_doble_salida` bajo estilo `romantico` (`rit_final = 0.6` cuadrático), la alineación lineal por bordes de compás alcanza `nota_f1 = 0.9622` (por debajo del tope estricto `0.99` pre-registrado; `K5-1` registrado honestamente como `NO PASA`).
4. **Compuerta automática en cadena de publicación (`K5-4`):** [`scripts/analizar_muestras.py`](../scripts/analizar_muestras.py), [`scripts/cadena_final.py`](../scripts/cadena_final.py) y [`scripts/exportar_hf.py`](../scripts/exportar_hf.py) ejecutan `evaluar_muestras_rfc3` y bloquean con `--exigir_compuerta` cualquier exportación o subida con bucles `D7`, memorización GIM o anomalía ECH excesiva, adjuntando `resumen_eu_ai_act.json` en cada export.

**PROPUESTA.** Para futuros lanzamientos a escala completa sobre un corpus PDMX/Lakh de cientos de miles de piezas en GPU, quedan como líneas abiertas (i) alinear `coherencia_doble_salida` usando la rejilla de pulso `tiempos_pulso` cuando existan cambios cuadráticos de tempo expresivo, y (ii) combinar `ECH` con indicadores secuenciales entre compases contiguos para detectar permutaciones globales (`D4`/`D5`).
