# FUGA — compositor musical de 150–400M con operadores ECO e intérprete FUGA-I

Implementación de referencia de la serie RFC-FUGA (firmada OMRI). Repositorio: https://github.com/esraderey/fuga ·
Licencia MIT.

- **RFC-FUGA-1** — compositor FUGA-C: representación por compás y parte, operadores ECO/ECOR con fantasmas opcionales,
  gramática, marco tonal relativo, núcleo FUGA-S (151,6M) y FUGA-M (386,7M). El texto del RFC no está en este árbol;
  la propuesta está en `expedicion/propuesta_D1.md` y su falsación en `ensayo/`.
- **RFC-FUGA-2** — intérprete FUGA-I: capa determinista de ejecución expresiva (implementada en `fuga/interprete.py`)
  y refinador PxT propuesto. Texto: [`rfc/RFC-FUGA-2.md`](rfc/RFC-FUGA-2.md).
- **RFC-FUGA-3** — medición y salvaguardas: escalera metamórfica (`D1..D7` y `T1..T6`), espectro por horizonte (`ECH`),
  baselines justos (`C64/C0`, `SSM-lag`) y guardia invariante de memorización (`GIM`: deduplicación, auditoría
  contra nulo humano y veto SMC `veto_gim_smc`) implementados en [`fuga/ech.py`](fuga/ech.py) y [`fuga/gim.py`](fuga/gim.py).
  Texto: [`rfc/RFC-FUGA-3.md`](rfc/RFC-FUGA-3.md); ensayo CPU pre-registrado: [`ensayo/rfc3_informe.md`](ensayo/rfc3_informe.md).

## Instalación y pruebas

```bash
pip install -e ".[corpus,dev]"   # corpus = music21 (extracción y juez tonal); dev = pytest y ruff
pytest -q                        # 110 tests (en Windows: python -m pytest -p no:dash -q); dos solo corren con CUDA
```

Requisitos: Python ≥ 3.10, torch ≥ 2.4 (usa `F.rms_norm`), numpy, mido. El paquete, los tests y los scripts corren en
Windows, Linux y macOS; CUDA es opcional y se detecta sola. La extracción del corpus se corrigió para rutas de Windows,
pero en esta máquina no se ha ejecutado (falta `music21`).

## Uso rápido

```bash
# corpus de dominio público (music21) → JSONL de notas cuantizadas (12 ticks por negra), orden determinista
python scripts/extraer_corpus.py --out data/corpus_pd.jsonl --procs 2

# ingestión PDMX / MusicXML (.xml, .musicxml, .mxl) / MIDI (.mid) sin music21, con filtro de licencias, cruce protegido PDMX×Lakh y resumen EU AI Act
python scripts/extraer_pdmx.py --entrada data/pdmx --catalogo data/pdmx/PDMX.csv --protegido data/lakh_comercial.jsonl --deduplicar --resumen_eu_json data/eu_ai_act.json --out data/pdmx.jsonl

# entrenar un brazo: base | eco | fant | base_rel | eco_rel | fant_rel  (eco_rel es el recomendado, ver ensayo/informe.md)
#   --device auto usa CUDA con bf16 si existe; --precision fp32 lo desactiva; --ckpt ahorra memoria de activaciones
#   --instrumentos y --modulaciones habilitan el tokenizador v2 (opt-in: PROG_* y KEY_* seccional)
#   --compile activa torch.compile sobre cubetas fijas (con fallback limpio a eager si falta Triton); --sin_cubetas lo desactiva
#   --goldfish_k 4 --goldfish_df_max 3 --goldfish_modo invariante activa la pérdida Goldfish invariante de RFC-FUGA-3 (crudo para ablación)
#   los brazos de runs/ se entrenaron en CPU: para reproducirlos bit a bit fija --device cpu (la GPU mueve el 3.er decimal)
python -m fuga.train --datos data/corpus_pd.jsonl --modo eco_rel --preset nano --ctx 512 --pasos 360 \
  --dropout 0.0 --cache cache/eco_rel.pkl --out runs/eco_rel

# generar MIDI + WAV; --sesgo_eco sube o baja la repetición; --interpretar añade la ejecución expresiva
python -m fuga.sample --ckpt runs/eco_rel/modelo.pt --n 4 --compases 16 --sesgo_eco 1.5 --wav --interpretar neutro --out muestras/

# renderizar WAV con FluidSynth y un SoundFont permisivo (opcional; por defecto usa síntesis aditiva)
python -m fuga.sample --ckpt runs/eco_rel/modelo.pt --n 4 --compases 16 --wav --interpretar romantico \
  --soundfont data/fma_e1/tools/soundfont/MuseScore_General.sf3 --out muestras/

# generación con control formal por compás (SMC sincronizado en BAR, p. ej. forma AABA en 16 compases)
python -m fuga.smc --ckpt runs/eco_rel/modelo.pt --plan AABA --compases_seccion 4 --particulas 8 --cadencia_final --wav --out muestras/

# interpretar una pieza del corpus (plano y con estilo) para comparar
python -m fuga.interprete --datos data/corpus_pd.jsonl --indice 100 --estilo romantico --wav --out muestras/

# prueba de escala de FUGA-S y FUGA-M (CPU o GPU)
python scripts/escala.py --device cuda --precision bf16 --out ensayo/escala_cuda.json

# evaluación pre-registrada (ensayo/prerregistro.md) → ensayo/resultados.json
python scripts/ensayo.py --datos data/corpus_pd.jsonl --runs runs/base runs/eco runs/fant runs/eco_rel \
  --out ensayo/resultados.json --audio_dir ensayo/audio

# escalera metamórfica ECH (E3-0) y auditoría invariante GIM (E2-0) → ensayo/rfc3_resultados.json
python scripts/ensayo_rfc3.py --datos data/corpus_pd.jsonl --out ensayo/rfc3_resultados.json

# ensayo pre-registrado Paso 4 (tokenizador v2, partición por clúster, Goldfish invariante y cubetas) → ensayo/paso4_resultados.json
python scripts/ensayo_paso4.py --datos data/corpus_pd.jsonl --out ensayo/paso4_resultados.json

# ensayo pre-registrado Paso 5 (KAD-forma estratificado, PDMX×Lakh + EU AI Act, E2-1 3 brazos, compuerta RFC-FUGA-3) → ensayo/paso5_resultados.json
python scripts/ensayo_paso5.py --datos data/corpus_pd.jsonl --out ensayo/paso5_resultados.json
# también ejecutable en RunPod GPU vigilado:
python scripts/runpod/lanzar.py crear --plan ensayo_paso5 --gpu l40s --precio_max 1.50 --confirmar
```

## Representación

Cabecera `<bos> STY_* KEY_t_m TEMPO_*`; luego por compás `BAR [BL_n]` y por parte `PART_p` seguido de:

| Forma | Tokens | Significado |
| --- | --- | --- |
| literal | `(POS_x) PITCH_m DUR_d …` | notas |
| ECO | `ECO DIST_d FROM_q TRC_k\|TRD_k` | copia de la parte q, d compases atrás, transpuesta k semitonos o k grados |
| ECOR | `ECOR DIST_d FROM_q PITCH×n` | ritmo de la fuente, alturas nuevas |

Con `fantasma=True` el contenido referido se inserta como tokens literales con pérdida 0. En los modos `*_rel` las
alturas van relativas a la tónica declarada en `KEY`. `Decodificador.permitidos()` da la gramática: toda salida
generada se decodifica. Una pieza cuyo primer compás no empieza en 0 recibe un compás parcial inicial (anacrusa).

## Intérprete FUGA-I (capa determinista)

`fuga.interprete.interpretar(notas, inicios, largos, tempo_bpm, estilo, semilla)` convierte la partitura cuantizada en
eventos `(t0_s, dur_s, pitch, vel, parte)` aplicando reglas de la familia KTH parametrizadas por `Estilo`: acento
métrico, arco de frase en dinámica y tempo, high-loud, ritardando final, articulación por voz, adelanto de la voz
principal y microtiempo con semilla. Estilos incluidos: `plano` (reproduce la partitura tal cual), `neutro`,
`romantico`, `mecanico`.

Invariantes verificados por tests: no añade ni quita notas distintas (los duplicados de misma voz, ataque y altura se
fusionan); una altura no se solapa consigo misma en el MIDI; cada ataque queda a ≤ 50 ms de su posición en el mapa de
tempo; el orden de ataques dentro de cada voz se conserva; misma semilla, misma salida. La salida va a MIDI con
dinámica (`render.a_midi_eventos`, 960 ticks por negra) y a WAV por síntesis aditiva con dinámica y reverberación
corta (`render.a_audio_eventos`). El refinador neuronal de timbre (PxT) se propone en RFC-FUGA-2 y no está implementado.

## Estado

- **Ensayo en CPU cerrado** (`ensayo/informe.md`): K1 compresión, K4 marco relativo, K5 gramática y K6 perilla pasan;
  K2 estructura y K3 fantasmas no. La adherencia tonal exacta sube del 6 % (literal) al 56 % (`eco_rel`).
- **Verificado en GPU** (RTX 4060, 8,6 GB, torch 2.6 + CUDA 12.4): entrenamiento nano en bf16 con y sin
  checkpointing; paso completo de FUGA-S y FUGA-M a 512 tokens con picos de 1,6 y 3,6 GB (`ensayo/escala_cuda.json`).
  El entrenamiento real de FUGA-S a ctx 4096 queda pendiente (estimación con checkpointing: 3,6 GB para lote 8).
- **Ensayo MZTrain** (`ensayo/mztrain_informe.md`): FUGA-M factorizado (MZTrain 1.5.0, rango 512) gana 0,036 bits por
  nota por pieza a FUGA-S denso a igual número de tokens, pero reserva 8,8 GB y tarda siete veces más en esta GPU; FUGA-S
  denso sigue siendo la referencia local. Script: `scripts/train_mztrain.py`.
- **FUGA-S 3 h en GPU** (`ensayo/fuga_s_3h.md`): FUGA-S eco_rel entrenado 180 min en la RTX 4060 llega a 3,53 bits por
  nota en validación con el checkpoint del paso 3 250 (`--guardar_mejor`); más allá de ~5 épocas memoriza el corpus.
  Modelo de referencia local para generar: `runs/fuga_s_rel_3h/modelo_mejor.pt`.
- **Modelo publicado** (`ensayo/fuga_s_final.md`): https://huggingface.co/esraderey/fuga-s-eco-rel, FUGA-S eco_rel
  entrenado en una L40S de RunPod; 3,362 bits por nota en validación y 3,645 en test. Se descarga y genera con
  `python -m fuga.sample --ckpt <carpeta descargada>`.
- **Paso 4 (datos sin fugas, tokenizador v2 y cubetas/Goldfish)** (`ensayo/paso4_informe.md`): ingestión PDMX/MusicXML/MIDI sin `music21` (`scripts/extraer_pdmx.py`), particionado por `cluster_id` invariante (`tasa_ge_16`: `24,7 % → 7,7 %`, `p95`: `58 → 18`), tokenizador v2 *opt-in* (`--instrumentos`, `--modulaciones`), acolchado por cubetas (`-67,2 %` padding, `3,21×` tok/s en RTX 4060) y pérdida Goldfish invariante (`--goldfish_k`, `--goldfish_df_max`). En el ensayo pre-registrado pasan `KP1`, `KP2` y `KP4`; `KP3` no pasa en `modo="eco"` (altura absoluta sin transferencia inter-tonal a `450` pasos), mientras que el diagnóstico *post hoc* en `eco_rel` muestra una reducción de `λ_media` de `27,8 → 4,9` (`−82,5 %`) y `DER(h=24)` al `0 %`.
- **Paso 5 (cierre RFC-FUGA-3 y Cadena Final v2)** (`ensayo/paso5_informe.md`): `KAD-forma` estratificado (`−93,35 %` de falso positivo por sesgo de género `R4`, `IC95 [-0,0123, 0,0235]`), cruce protegido `PDMX × Lakh` + resumen *EU AI Act* (`100 %` detección / `100 %` especificidad), ensayo GPU `E2-1` en RunPod `NVIDIA L40S` (`goldfish_invariante` frente a `crudo`: `DER(16)` `0,1875` vs `0,6875`, `DER(24)` `0,0625` vs `0,5625`, `λ_media` `10,63` vs `26,31`), y compuerta automática `ECH/D7 + GIM` (`--exigir_compuerta` en `analizar_muestras`, `cadena_final` y `exportar_hf`). Pasan `K5-2` y `K5-4`; `K5-1` no pasa únicamente en coherencia estricta `≥ 0,99` (`0,9622` por *ritardando* cuadrático bajo alineación lineal por compás) y `K5-3` cumple `3/3` criterios de memorización pero no pasa el tope estrecho `Δval(C−B) ≤ 0,15` (`+0,234` sobre `24` piezas `val`, con `Δval(C−A) = +0,300 ≤ 0,50`).
- **Pendiente**: corrida de preentrenamiento GPU a escala completa sobre PDMX + Lakh limpio con `eco_rel` + v2 + Goldfish invariante y el refinador PxT de RFC-FUGA-2.

## Documentos

| Carpeta | Contenido |
| --- | --- |
| `rfc/` | RFC-FUGA-2 (intérprete) y RFC-FUGA-3 (medición y salvaguardas) |
| `expedicion/` | `MAPA.md` (mapa del territorio, con la ampliación del intérprete), reportes S1–S6, propuestas, críticas cruzadas, verificaciones y la revisión adversarial G4 |
| `ensayo/` | pre-registro, resultados crudos, informe de cierre, pruebas de escala y audio de muestra |
| `runs/` | los cuatro checkpoints nano del ensayo (10 MB cada uno) |

## Notas de portabilidad

- `scripts/escala.py` mide el pico de memoria con psapi en Windows y `getrusage` en POSIX.
- `mido` es dependencia obligatoria (MIDI); `music21` solo hace falta para extraer el corpus y para el juez tonal del
  ensayo.
- El entrenamiento por `--pasos` es reproducible; `--minutos` depende de la carga de la máquina.
- `.gitignore` excluye datos, cachés, pesos y WAV regenerables.

## Checkpoints periódicos (Z-Space) y publicación en Hugging Face

```bash
# cada 500 pasos guarda una versión bf16 sin pérdida en un almacén Z-Space (deltas XOR+zstd; requiere z-space-core)
# añade --zspace_mejor para guardar también en Z-Space cada nuevo modelo_mejor.pt fuera de múltiplos
python -m fuga.train ... --guardar_mejor --guardar_cada 500 --zspace_mejor --out runs/x
python -m fuga.zcheckpoints --raiz runs/x/zspace                 # lista versiones y tamaño frente a torch.save
python -m fuga.zcheckpoints --raiz runs/x/zspace --exportar 3000 # .pt normal de FUGA con los pesos de ese paso
python -m fuga.train ... --inicial runs/x/zspace/paso_3000.pt    # arranque en caliente (el optimizador empieza de cero)

# carpeta lista para Hugging Face: model.safetensors, config.json, ficha generada desde los registros, fuga/ y muestras
python scripts/exportar_hf.py --ckpt runs/x/modelo_mejor.pt --run runs/x --out hf/fuga-s-eco-rel --muestras muestras/x/*.wav
python scripts/subir_hf.py --dir hf/fuga-s-eco-rel --repo usuario/fuga-s-eco-rel            # ensayo en seco
python scripts/subir_hf.py --dir hf/fuga-s-eco-rel --repo usuario/fuga-s-eco-rel --confirmar
```

`fuga.sample --ckpt` acepta tanto el `.pt` como la carpeta exportada. Extras de `pip install -e .`: `zspace`, `hf`.
Licencia del código y de los pesos: MIT (`LICENSE`). Fallos encontrados en z-space-core 0.1.0 y sus rodeos:
`ensayo/reporte_zspace/` (issue esraderey/z-space-core#1).
