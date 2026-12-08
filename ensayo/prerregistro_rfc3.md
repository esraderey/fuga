# Pre-registro del ensayo RFC-FUGA-3 (CPU) — fijado antes de ejecutar los experimentos

Fecha de fijación: 2026-12-08  
Semilla maestra: `20261208`  
Corpus: `data/corpus_pd.jsonl` (14,955 piezas de dominio público; partición determinista por archivo vía `fuga.data.particion`: `train` 14,102 / `val` 375 / `test` 478).  
Muestras generadas disponibles en disco: `muestras/final_publicado/muestra_??.mid` (6 piezas) y `muestras/fuga_s_rel_3h/romantico12/muestra_??.mid` (12 piezas).

---

## 1. Experimento E3-0 — Escalera metamórfica de medición (ECH vs baselines)

### 1.1 Muestras fijas
- Elegibilidad: piezas con $\ge 16$ compases (recortadas a un máximo de 64 compases en el cálculo de espectros para mantener costo lineal acotado en CPU).
- $R_{\text{ref}}$: 500 piezas muestreadas uniformemente sin reemplazo con semilla `20261208` desde `train` ($\ge 16$ compases; 8,053 elegibles).
- $R_{\text{eval}}$: 500 piezas muestreadas uniformemente sin reemplazo con semilla `20261209` desde `val ∪ test` ($\ge 16$ compases; 588 elegibles).

### 1.2 Métricas comparadas
1. **ECH (24 dimensiones)**: espectro LZ77 por horizontes $L \in \{1, 2, 4, 8, 16, 32, 64, \infty\}$ sobre 3 vistas invariantes $(A, B, H)$:
   - $A$: skyline melódico invariante (intervalo cromático del evento más agudo en ventana simultánea + log-ratio de IOI cuantizado a 1/12 de octava).
   - $B$: textura acórdica invariante (cardinalidad simultánea acotada + conjunto de intervalos sobre el bajo + log-ratio de duración media).
   - $H$: secuencia armónica cuantizada por compás con perfil de clases de altura normalizado por rotación respecto a tónica Krumhansl–Kessler estimada por pieza.
2. **Baseline `C64/C0` (3 dimensiones)**: compresibilidad global a largo horizonte ($L = \infty$, es decir, $L = 64$ / longitud total sobre la misma concatenación de vistas $(A, B, H)$) sin espectro multiescala. Es el control justo para aislar si el espectro por horizontes aporta sobre compresión invariante global.
3. **Baseline `SSM-lag` (7 dimensiones)**: perfil de auto-similitud armónica de la vista $H$ para lags $l \in \{1, 2, 4, 8, 16\}$ compases, media y entropía del perfil. Representa la familia de métricas estructurales por repetición de RFC-FUGA-1.

Para cada métrica se estandarizan sus dimensiones con media y desviación estándar de $R_{\text{ref}}$ ($\varepsilon = 10^{-6}$) y se puntúa cada pieza $x$ mediante distancia media a sus $k = 5$ vecinos más cercanos en $R_{\text{ref}}$ (`puntaje_anomalia`, detección bilateral en el espacio espectral). Para diferencias distribucionales se reporta además $\text{MMD}^2$ con kernel RBF multiescala sobre las medianas de distancias de $R_{\text{ref}}$.

### 1.3 Destructores ($D_1..D_7$) y transformaciones invariantes ($T_1..T_6$)
Aplicados deterministamente por pieza sobre $R_{\text{eval}}$:
- `D1`: barajado global de tiempos y compases (rompe melodía, armonía y forma).
- `D2`: colapso rítmico manteniendo clases de altura pero reasignando duraciones uniformes/permutadas.
- `D3`: perturbación tonal local ($\pm 2..5$ semitonos aleatorios por nota; rompe armonía local).
- `D4`: permutación de compases completos (preserva estructura $\le 1$ compás; rompe forma $\ge 2$ compases).
- `D5`: permutación de bloques de 4 compases (preserva estructura $\le 4$ compases; rompe forma $\ge 8$ compases).
- `D6`: collage cruzado entre pares distintos de $R_{\text{eval}}$ (primera mitad de $x_i$ + segunda mitad de $x_j$).
- `D7`: repetición periódica degenerada de los primeros 4 compases repetidos hasta cubrir toda la pieza (control adversarial frente a métricas por auto-similitud).
- `T1`: transposición uniforme $+k$ semitonos ($k \in \{1..11\}$).
- `T2`: escalado uniforme de tempo $\times \alpha$ ($\alpha \in \{0.70, 1.35\}$) preservando proporciones temporales.
- `T3`: recorte de silencio inicial antes del primer ataque.
- `T4`: truncamiento de cola manteniendo los primeros $N \ge 16$ compases.
- `T5`: microtiming continuo gaussiano $\mathcal{N}(0, 0.005\,\text{s})$ acotado en $\pm 0.010\,\text{s}$ en tiempo continuo.
- `T6`: re-segmentación / desplazamiento métrico manteniendo intervalos e IOI relativos.

### 1.4 Criterios de falsación para E3-0

| Id | Hipótesis | Criterio pre-registrado | Consecuencia si falla |
|---|---|---|---|
| KE1 | El espectro ECH separa destructores de forma mejor que el baseline global `C64/C0` | $\text{AUC}(\text{ECH}, D_4) \ge 0.80$, $\text{AUC}(\text{ECH}, D_5) \ge 0.80$, y $\Delta\text{AUC}(\text{ECH} - \text{C64/C0})$ con IC95 pareado (1,000 réplicas bootstrap) $> 0$ en al menos uno de $D_4$ o $D_5$ sin caer en el otro | Se retira la superioridad del espectro multiescala sobre compresión invariante global |
| KE2 | ECH resuelve el punto ciego de repetición degenerada `D7` | $\text{AUC}(\text{ECH}, D_7) \ge 0.85$ y $\text{AUC}(\text{ECH}, D_7) > \text{AUC}(\text{SSM-lag}, D_7)$ (o `SSM-lag` cae por debajo de $0.75$ mientras ECH supera $0.85$) | El protocolo ECH no cierra el fallo de `D7` |
| KE3 | Invariancia bajo `T1..T6` | Para cada $T_k \in \{T_1..T_6\}$, tasa de falsos positivos al umbral del 5% de $R_{\text{ref}}$ $\le 0.10$ ($\le 0.08$ en $T_1, T_2, T_3, T_5$) y $\text{AUC}(R_{\text{eval}}, T_k) < 0.60$ | Revisión de invariancias antes de normar el RFC |
| KE4 | Monotonía y no-degeneración del espectro | 100% de piezas en $R_{\text{eval}}$ cumplen $C(L_1) \ge C(L_2)$ para $L_1 < L_2$ dentro de $10^{-12}$ | Defecto en el estimador de coste por horizonte |

---

## 2. Experimento E2-0 — Auditoría de memorización invariante (GIM) y deduplicación

### 2.1 Corpus, representación e índice
- Secuencia skyline invariante $\varphi_A(x) = [(\Delta p_i, \Delta\tau^{\text{bin}}_i)]$: intervalos cromáticos del evento más agudo + log-ratio de IOI en 12 bins por octava.
- Índice invertido de 4-gramas sobre todas las piezas de `train` ($N = 14,102$), con frecuencia documental por origen (`pieza["id"].split("#")[0]`) y cálculo de coincidencia continua máxima $\lambda(x)$ por pieza evaluada.
- Nulo humano: 478 piezas de `test` evaluadas contra `train` para fijar el umbral $h^*$ donde la tasa humana de falsas alarmas ($\lambda(x) \ge h^*$) sea $\le 5\%$ (entre $h \in \{6, 8, 10, 12, 16\}$).

### 2.2 Deduplicación y muestras evaluadas
- Comparación en `train` de clusters duplicados (`umbral_jaccard = 0.50` sobre 8-gramas) usando tuplas crudas de notas frente a secuencia invariante $\varphi_A$.
- Control positivo sintético: 16 piezas de `train` sometidas a transposición $+5$ st y tempo $\times 1.25$ (deben recuperarse con $\lambda \ge 12$).
- Auditoría sobre las 18 muestras MIDI generadas (`6` de `muestras/final_publicado/` + `12` de `muestras/fuga_s_rel_3h/romantico12/`), reportando $\lambda(x)$, ERR ($\text{tasa}_{\text{gen}}(h) / \text{tasa}_{\text{humano}}(h)$) y cualquier coincidencia por encima de $h^*$.

### 2.3 Criterios de falsación para E2-0

| Id | Hipótesis | Criterio pre-registrado | Consecuencia si falla |
|---|---|---|---|
| KG1 | La representación invariante detecta copias transpuestas/escaladas y duplicados que la huella cruda omite | 100% de las 16 copias transpuestas/escaladas recuperadas con $\lambda \ge 12$ (vs 0% por huella cruda) y mayor o estrictamente distinto conjunto de duplicados en `train` respecto a la huella cruda | Defecto en $\varphi_A$ o en la cuantización temporal |
| KG2 | Calibración del nulo humano y diagnóstico cuantitativo sobre muestras generadas | Distribución empírica de $\lambda$ completa en `test` humano ($N=478$), umbral $h^*$ calibrado a tasa humana $\le 5\%$, y reporte íntegro de ERR y coincidencias en las 18 muestras generadas | Auditoría incompleta para RFC-FUGA-3 |

---

## 3. Regla de inmutabilidad

Este archivo se sella criptográficamente con `forja_estado.py sellar` antes de ejecutar `scripts/ensayo_rfc3.py`. No se reajustarán umbrales ni se editará este prerregistro tras observar resultados.
