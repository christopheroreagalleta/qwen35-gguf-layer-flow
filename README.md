# Qwen 3.5 9B — Auditoría Multivariante Capa por Capa desde `.gguf`

Lectura directa de los pesos cuantizados (`Q4_K`, `Q6_K`, `BF16`, `F32`) de **`Qwen 3.5 9B`** vía `mmap` (sin pasar por Ollama como caja negra), para medir cómo evoluciona el vector residual (`d_model = 4,096`) y las activaciones del MLP SwiGLU (`12,288` neuronas/capa) a lo largo de sus **32 capas híbridas** (`24` bloques Gated-DeltaNet SSM + `8` bloques Full Attention GQA).

![Flujo horizontal y curvas reales de las 32 capas](datos/capturas_post/1_L24_diagrama_y_curvas.png)

![Métricas de la Capa 24 y neuronas representativas](datos/capturas_post/2_L24_metricas_y_neuronas.png)

---

## Hallazgos principales (36 frases · 3 dominios)

El vector residual **nunca encoge** (siempre `4,096` dimensiones). Lo que cambia a través de las 32 capas es la **concentración efectiva** y la **separación geométrica**:

| Régimen | Capas | Energía Top-1% MLP (`123 / 12,288`) | Separabilidad Fisher | PC1 | Persistencia angular (`cos`) | Qué ocurre |
|---|---|---:|---:|---:|---:|---|
| **Mezcla densa** | `L1 → L8` | `63.4% → 35.2%` | `0.66 → 0.29` | `25.1% → 10.3%` | `0.94` *(en L8)* | Superposición densa: código, español y matemáticas se enciman. |
| **Concentración *sparse*** | `L16 → L24` | `40.4% → 84.9%` | `0.34 → 0.96` | `11.1% → 26.1%` | `0.87` *(en L24)* | Pocas neuronas toman el mando (ej. `#3007` selectiva de código; `#8530` compartida entre español y matemáticas). |
| **Rotación a salida** | `L28 → L32` | `86.0% → 88.0%` | `0.82 → 1.28` | `23.4% → 29.5%` | `0.87 → 0.63` | Giro geométrico brusco para proyectar contra `output.weight` (`248,320` tokens). |

> **Validación de ingeniería inversa (*ground-truth check*):** `"The capital of France is"` proyectado desde el `.gguf` des-cuantizado predice Top-1 **`' Paris'` (`logit = 17.54`)**.

---

## Qué incluye este repo

| Archivo | Descripción |
|---|---|
| `docs/presentacion_ia_por_dentro.html` | Presentación interactiva de 10 diapositivas (*«Destripé una IA y esto fue lo que encontré»*) pensada para público no técnico (`←`/`→`, `Espacio`, `F`). |
| `docs/explorador_interactivo_gguf.html` | Visualizador interactivo horizontal (`L1 → L32`) con datos embebidos. Ábrelo directo en cualquier navegador (`?layer=8` o `?layer=24` soportados). |
| `docs/REPORTE_ANALISIS_MULTIVARIANTE.md` | Reporte completo con las fórmulas reales en Python y las 5 fases del análisis. |
| `src/gguf_reader.py` | Parser binario GGUF v3 con `mmap` y des-cuantizadores vectorizados en NumPy (`F32`, `F16`, `BF16`, `Q4_K`, `Q6_K`). |
| `src/analisis_multivariante.py` | *Forward pass* de las 32 capas sobre `36` frases (`12` código Python, `12` diálogo español, `12` matemáticas) + auditoría estadística (`OLS`, `GroupKFold`, `VIF`, Friedman/Wilcoxon, Welch/Mann-Whitney, Kruskal-Wallis). |
| `src/extract_explorer_data.py` | Extrae neuronas representativas por capa, proyecciones de deltas entre checkpoints y escaneo de `output.weight` para el explorador HTML. |
| `src/visualizar_e_phi_gguf.py` | Proyección geométrica determinista `(e + φ)` y auditoría de circuitos en Capa 24. |
| `src/generar_diagrama_simple.py` | Genera el diagrama resumen `datos/diagrama_simple_gguf.png`. |
| `datos/` | CSVs, JSONs de resultados y capturas PNG (el caché `gguf_qwen35_internal_states.npz` se ignora en git por tamaño y se regenera al correr `src/analisis_multivariante.py`). |

### Transparencia metodológica (nota importante)
- `src/extract_explorer_data.py` calcula las activaciones mostradas en el HTML usando `states[layer_number - 1]` (antes del sub-bloque de Atención de esa capa) porque `src/analisis_multivariante.py` solo cachea el residual de salida por bloque (`states`). Las curvas principales de `datos/gguf_qwen35_layer_summary.csv` sí salen del *forward pass* exacto completo.

---

## Cómo reproducir

Requisitos: Python `3.11+`, las dependencias en `requirements.txt` y **`qwen3.5:9b`** descargado en Ollama (`ollama pull qwen3.5:9b`).

```bash
pip install -r requirements.txt
python src/analisis_multivariante.py
python src/extract_explorer_data.py
python src/visualizar_e_phi_gguf.py
python src/generar_diagrama_simple.py
```

Para solo explorar los resultados sin volver a correr el modelo, abre `docs/explorador_interactivo_gguf.html` en tu navegador.

---

## Proyecto hermano (suite multi-modelo y benchmarks públicos)

- **[`local-decision-probe`](https://github.com/christopheroreagalleta/local-decision-probe)** — suite reproducible (`n` arquitecturas × `m` benchmarks públicos e internos) en **RTX 5050 (PyTorch CUDA)**. Ver el **[Leaderboard completo (`6` tareas × `2` arquitecturas)](https://github.com/christopheroreagalleta/local-decision-probe/blob/main/results/comparison/LEADERBOARD.md)**.
- **Resultados destacados en `Qwen 3.5 9B` (`32L`) vs `Gemma 4 E4B` (`42L`):**
  - `deepset/prompt-injections`: Qwen **`L20` `98.3%`** (`L32`: `95.7%`) · Gemma **`L24` `95.7%`** (`L42`: `80.2%`, **`-15.5 pts`**)
  - `sst2` (sentimiento): Qwen **`L16` `89.5%`** (`L32`: `85.0%`) · Gemma **`L24` `87.0%`** (`L42`: `56.5%`, **`-30.5 pts`**)
  - `ag_news` (4 temas — *contraejemplo*): Qwen **`L32` `87.5%`** *(no cae)* · Gemma `L6` `66.8%` (`L42`: `56.8%`)
  - `routing` (4 clases): Qwen **`L20` `95.8%`** (`L32`: `75.1%`) · Gemma **`L24` `91.6%`** (`L42`: `75.1%`)
- **Modelos publicados en Hugging Face:**
  - `Qwen 3.5 9B` (`L20`/`L16`): **[`GalletaFeliz/qwen35-9b-decision-heads-l20`](https://huggingface.co/GalletaFeliz/qwen35-9b-decision-heads-l20)**
  - `Gemma 4 E4B` (`L24`): **[`GalletaFeliz/gemma4-e4b-decision-heads-l24`](https://huggingface.co/GalletaFeliz/gemma4-e4b-decision-heads-l24)**
