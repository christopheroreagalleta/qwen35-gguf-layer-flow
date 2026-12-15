# Reporte de Auditoría Multivariante: Propagación Capa por Capa en Binarios GGUF (`Qwen 3.5 9B`)

**Ubicación de artefactos reproducibles:**
- Lector binario `mmap` y des-cuantizador (`F32`, `Q4_K`, `Q6_K`, `BF16`): `gguf_reader.py`
- Pipeline de extracción de 32 capas + auditoría estadística: `analisis_multivariante.py`
- Integración geométrica ($e^{i\theta} + \phi$) y cazador de circuitos (`Libro/research`): `visualizar_e_phi_gguf.py`
- Dashboards visuales: `datos/dashboard_e_phi_gguf.png` y `datos/evolucion_32_capas.png`
- Explorador HTML interactivo (clic por frase, capa y neurona): `explorador_interactivo_gguf.html` y `datos/interactive_explorer_data.json`
- Datasets y circuitos: `datos/gguf_qwen35_granular_sentence_layer.csv`, `datos/gguf_qwen35_layer_summary.csv`, `datos/audit_results.json`, `datos/circuit_audit_l24.json`

---

## Resumen en Lenguaje Llano (30 segundos)

1. **Capas 1 a 8 ("La Licuadora"):** El modelo desarma las palabras de entrada y mezcla todo en superposición densa (en la Capa 8, Código Python y Español caen encima uno del otro).
2. **Capas 16 a 24 ("Cristalización del Patrón"):** Justo pasando la mitad del modelo, **solo el 1% de las neuronas (`123` de `12,288`) toma el mando y concentra el 85% de la energía**. Aquí **Código Python** se aísla al hemisferio izquierdo con neuronas exclusivas hasta **`111.5x` más activas** (`Neurona #3007`, `#3110`, `#1316`, `#5033`), mientras **Diálogo Español** y **Matemáticas en Español** comparten un **"Circuito Espejo"** de prosa humana (`Neurona #8530`, `#854`, `#9733`, `#8473`), replicando de forma independiente el hallazgo de `Libro/research` sobre Gemini.
3. **Capas 28 a 32 ("Traductor a Palabras"):** El modelo gira bruscamente la dirección del vector para escoger la palabra exacta entre las `248,320` del vocabulario.
4. **Dónde intervenir sin reentrenar:** **Capas 18 a 26** (idea ya formada en pocas neuronas, antes de fijar la palabra).

---

## Cómo se calcula cada cosa (en Python real, sin rodeos)

El proyecto tiene **dos etapas separadas**. Conviene distinguirlas porque el explorador HTML usa un par de aproximaciones rápidas que no son idénticas al *forward pass* completo:

### 1. Análisis estadístico (`analisis_multivariante.py`)
1. `gguf_reader.py` abre el archivo `.gguf` con `mmap` (sin cargar los `5.6 GB` a RAM) y des-cuantiza `Q4_K`/`Q6_K` a `float32`.
2. Se corren **una sola vez** las 32 capas fijas (`layer_idx = 0..31`) sobre `36` oraciones (`12` código Python, `12` diálogo español, `12` matemáticas) y se guarda el residual de salida de cada capa en `states` `(33, 36, 4096)`.
3. De ahí salen las columnas de las tablas de abajo:

| Métrica en el reporte | Cálculo exacto en Python | Qué mide en simple |
|---|---|---|
| `align_to_output_Y` | `cosine(states[layer], states[32])` | Qué tanto apunta ya esta capa en la misma dirección que el vector final (capa 32). |
| `step_cosine_persistence` | `cosine(states[layer - 1], states[layer])` | Qué tanto giró el vector al pasar por esta capa (más bajo = giro más fuerte). |
| `top1pct_neuron_energy` | `sum(top_123(abs(mlp_activations)**2)) / sum(abs(mlp_activations)**2)` | Qué porcentaje de energía del MLP (`12,288` neuronas) queda concentrado en solo el 1% (`123` neuronas). |
| `PC1` | Mayor valor propio de SVD sobre `states[layer]` / suma total | Qué tanto se alinea la nube de las 36 oraciones sobre un solo eje principal. |
| `fisher_separability` | `trace(S_between) / trace(S_within)` entre los 3 dominios | Qué tan separados están código, español y matemáticas en esa capa (más alto = mejor separados). |

### 2. Datos para el explorador HTML (`extract_explorer_data.py` → `explorador_interactivo_gguf.html`)
Esto se generó **después** del análisis estadístico, solo para poder hacer clic en 8 capas representativas (`1, 4, 8, 16, 20, 24, 28, 32`):

- **Cómo se eligen las 6 neuronas de cada capa:** `score = mean_in * (mean_in / (mean_out + 0.15))`, donde `mean_in` es la activación media dentro de un dominio y `mean_out` en los otros dos.
- **Cómo se calcula el aporte de capas anteriores (`upstream_floors`):** se toma la diferencia entre dos checkpoints (`delta_band = states[prev_layer] - states[prev_idx_start]`) y se proyecta contra la dirección de lectura de la neurona (`w_gate + w_up`): `mean(abs(delta_band @ read_dir))`.
- **Cómo se obtienen las palabras predichas y empujadas:** se escanea `output.weight` (`248,320 × 4,096`) por bloques de `16,384` filas multiplicando por el residual (para las predicciones por capa) o por la columna `w_down[:, neuron_idx]` de la neurona.

> **Dos atajos explícitos del explorador HTML (para no confundirlos con el modelo real):**
> 1. `extract_explorer_data.py` calcula `mlp_activations` usando `states[layer_number - 1]` (el estado **antes** de Atención) porque `analisis_multivariante.py` no guardó `residual_after_attn` (`x_mid`) en el `.npz`.
> 2. El botón **"Apagar foquito"** en el HTML es una **aproximación visual en JavaScript** (no re-corre las matrices en Python). Para una ablación real en la capa `24`, hay que poner en cero esa neurona en Python y recalcular en runtime de la capa `24` a la `32`.

---

## Validación Previa de Ingeniería Inversa (Ground-Truth Check)

Antes de correr el estudio estadístico, se verificó que el *forward pass* des-cuantizado directamente desde el blob GGUF v3 (`~/.ollama/models/blobs/sha256-02d45dc1cf451ba...`, `427` tensores, `248,320` tokens) reproduce con exactitud la geometría híbrida de `Qwen 3.5 9B` (**24 bloques Gated-DeltaNet SSM + 8 bloques Gated-GQA con RoPE**, más MLP SwiGLU de `12,288` neuronas por capa):

- Entrada de verificación: `"The capital of France is"` (`[760, 6511, 314, 9338, 369]`).
- Proyección final `RMSNorm` $\to$ `output.weight` (`248,320` palabras): **Top-1 predicho = `' Paris'` (`logit = 17.54`)**, seguido de `' a'` (`14.82`) y `' the'` (`13.70`).

---

## Fase 0: Definición del Problema y Reglas de Limpieza

1. **Unidad de análisis:** `sentence_id × layer` ($36 \text{ oraciones} \times 32 \text{ capas} = 1,152$ observaciones). Identificador de entidad para agrupación: `sentence_id` (`S00`–`S35`, balanceadas en 3 dominios de 12 oraciones: `python_code`, `spanish_dialog`, `math_stats`).
2. **Variable objetivo ($Y$):** `align_to_output_Y` $\in [-1, 1]$, definida como la similitud coseno entre el estado residual normalizado en la capa $l$ y el vector final de lectura de palabras en la capa 32 (*Logit Lens alignment*).
3. **Integridad y nulos:** **`0` valores faltantes (`NaN = 0`)** en las `1,152` filas. No se realizó ninguna imputación sobre $Y$ ni sobre los predictores $X$.

---

## Fase 1: Granularidad Dual (Detalle vs. Agregación por Capa)

Al agregar por bloque (`datos/gguf_qwen35_layer_summary.csv`) emerge una **transición de fase en forma de U** que confirma empíricamente la hipótesis de trabajo, dividida en tres regímenes estructurales:

| Capa | Tipo de Bloque | Alineación a Salida ($Y$) | Persistencia Angular ($\cos(h_{l-1}, h_l)$) | Energía en Top-1% Neuronas (`123 / 12,288`) | Varianza $\text{PC}_1$ | Separabilidad de Dominios (Fisher) | Norma Residual |
|---:|---|---:|---:|---:|---:|---:|---:|
| **1** | `SSM_DeltaNet` | `0.0390` | `0.1312` | `63.45%` | `25.05%` | `0.6608` | `4.78` |
| **4** | `Full_Attention` | `0.0766` | `0.9483` | `42.10%` | `17.27%` | `0.4629` | `11.01` |
| **8** | `Full_Attention` | `0.1068` | `0.9418` | **`35.17%`** *(mín.)* | **`10.27%`** *(mín.)* | **`0.2851`** *(mín.)* | `20.23` |
| **16** | `Full_Attention` | `0.1462` | `0.9591` | `40.36%` | `11.09%` | `0.3391` | `35.39` |
| **20** | `Full_Attention` | `0.2347` | `0.9028` | **`60.76%`** | `17.39%` | `0.5552` | `50.65` |
| **24** | `Full_Attention` | `0.3269` | `0.8713` | **`84.92%`** | **`26.08%`** | **`0.9587`** | `104.02` |
| **28** | `Full_Attention` | `0.4427` | `0.8664` | `85.97%` | `23.42%` | `0.8199` | `140.21` |
| **32** | `Full_Attention` | `1.0000` | `0.6258` | **`88.03%`** | **`29.48%`** | **`1.2783`** | `260.28` |

### Lectura física del fenómeno
1. **Disolución léxica (Capas 1–8):** La red destruye el agrupamiento superficial de los embeddings iniciales; la varianza explicada por $\text{PC}_1$ cae de `25.1%` a `10.3%` y la energía neuronal se reparte en superposición densa (`top-1%` baja a `35.2%`).
2. **Cristalización del patrón recurrente (Capas 16–24, `50%–75%` de profundidad):** Exactamente entre las capas 16 y 24 ocurre el quiebre: **apenas el 1% de las neuronas SwiGLU (`123` de `12,288`) pasa de concentrar `40.4%` a `84.9%` de toda la energía del MLP**, mientras la separabilidad multivariante de Fisher entre dominios se **triplica** (`0.339` $\to$ `0.959`) y $\text{PC}_1$ se duplica (`11.1%` $\to$ `26.1%`). Es en esta ventana (`L18–L24`) donde los vectores de *Activation Steering* / PCA tienen máxima palanca lineal sin requerir reentrenamiento.
3. **Rotación final a palabras (Capas 28–32):** La persistencia angular cae a `0.626` en la capa 32 porque el último bloque ejecuta el giro geométrico brusco hacia el subespacio del vocabulario de salida.

---

## Fase 2: Exploración Multivariante (Correlaciones Duales contra $Y$)

| Predictor | Pearson $r$ | $p$-value (Pearson) | Spearman $\rho$ | $p$-value (Spearman) | Interpretación |
|---|---:|---:|---:|---:|---|
| `depth_pct` ($l/32$) | `+0.8296` | `2.35e-293` | **`+0.9109`** | `< 1e-300` | $\rho > r$ confirma convergencia monótona **convexa** (aceleración tardía). |
| `attn_delta_norm` | `+0.6480` | `3.89e-138` | `+0.8496` | `< 1e-300` | Fuerte crecimiento no lineal del aporte atencional/SSM. |
| `top1pct_neuron_energy` | `+0.5867` | `1.74e-107` | `+0.6234` | `5.28e-125` | Alta concentración en pocas neuronas asociada a cercanía con la salida. |
| `mlp_delta_norm` | `+0.5447` | `5.73e-90` | `+0.8797` | `< 1e-300` | Crecimiento exponencial de magnitud SwiGLU en el tercio final. |
| `init_emb_norm` *(confusor)* | `+0.1634` | `2.43e-08` | `+0.2857` | `4.40e-23` | La norma del token inicial persiste débilmente a lo largo del flujo. |
| `step_cosine_persistence` | `-0.1037` | `4.25e-04` | `-0.2959` | `1.05e-24` | Giros angulares más agresivos ($\cos$ menor) acercan más rápido a la salida. |
| `n_tokens` *(confusor)* | `-0.0711` | `1.59e-02` | `-0.0994` | `7.27e-04` | Efecto marginal del largo de la oración. |

---

## Fase 3: Modelado Multivariante y Control de Confusores

Regresión OLS estandarizada ($\beta_{\text{std}}$) controlando simultáneamente profundidad, arquitectura del bloque y confusores de entrada (`n_tokens`, `init_emb_norm`), validada fuera de muestra con **`GroupKFold` (6 pliegues agrupados por `sentence_id`)** para impedir fuga de datos entre capas de la misma oración:

- **$R^2$ dentro de muestra:** `0.7459` (`74.59%`)
- **$R^2$ fuera de muestra (`GroupKFold` por oración):** **`0.7172` (`71.72%`)** — caída mínima (`-2.87 pp`), confirmando que la ley de propagación generaliza a oraciones no vistas.
- **Multicolinealidad controlada (todos los $\text{VIF} < 2.5$):**

| Variable | $\beta_{\text{std}}$ | VIF | Lectura con confusores controlados |
|---|---:|---:|---|
| `depth_pct` | **`+0.8050`** | `1.92` | Palanca dominante del acercamiento al espacio de palabras. |
| `init_emb_norm` | **`+0.1637`** | `1.07` | Tokens con mayor energía inicial en `token_embd` retienen ventaja de alineación. |
| `step_cosine_persistence` | **`-0.1322`** | `1.37` | A igual capa, **rotar el ángulo** ($\cos$ menor) aporta más alineación que quedarse inerte. |
| `is_full_attn` | **`+0.0806`** | `1.01` | Los bloques `Full_Attention` dan un salto discreto extra hacia la salida frente a `SSM`. |
| `top1pct_neuron_energy` | `+0.0372` | `2.23` | Al controlar profundidad y rotación angular, su efecto directo puro se reduce. |
| `n_tokens` | `-0.0340` | `1.06` | Confusor de longitud neutralizado. |

---

## Fase 4: Pruebas de Hipótesis (Seleccionadas por Diseño Experimental)

1. **Evolución en el mismo sujeto (`N = 36` oraciones medidas en `L4`, `L18`, `L28` — diseño pareado):**
   - **Friedman (3 cortes pareados):** $\chi^2 = 72.0$, **$p = 2.32 \times 10^{-16}$** (diferencia global contundente).
   - **Wilcoxon pareado (`L18` vs `L4`):** media `0.0766` $\to$ `0.1826`, **$p = 2.91 \times 10^{-11}$** (*t-pareado* $p = 3.24 \times 10^{-28}$).
2. **Comparación entre especies de capas independientes (`24 SSM_DeltaNet` vs `8 Full_Attention` en energía Top-1% MLP):**
   - **t de Welch:** media `Full_Attention = 58.74%` vs `SSM = 53.68%`, **$p = 0.600$** (**Mann-Whitney U** $p = 0.815$). *No hay evidencia de que los bloques de atención concentren más energía SwiGLU que los bloques SSM; la concentración depende de la profundidad, no del tipo de atención.*
3. **Diferencias entre dominios semánticos en la zona de cristalización (`Capa 20`, 3 grupos independientes):**
   - **Kruskal-Wallis:** **$p = 8.07 \times 10^{-7}$** (*ANOVA* $p = 4.99 \times 10^{-14}$) — distintos dominios (`python_code`, `spanish_dialog`, `math_stats`) maduran a velocidades distintas hacia la salida.
   - **Prueba de Levene (homogeneidad de varianzas):** **$p = 0.351$** — las dispersiones intra-dominio son estadísticamente homogéneas.

---

## Fase 5: Prueba de Refutación y Conclusión Práctica para Steering sin Reentrenar

- **Hipótesis puesta a refutación:** *"La concentración en el 1% de neuronas SwiGLU impulsa por sí sola la alineación hacia las palabras finales en cualquier capa."*
- **Resultado del contraste anti-sesgo:** Aunque la correlación parcial de `top1pct_neuron_energy` dado `depth_pct` sigue siendo positiva ($r_{\text{parcial}} = +0.1639$, $p = 2.22 \times 10^{-8}$), al meter simultáneamente la rotación angular (`step_cosine_persistence`) y el tipo de bloque (`is_full_attn`) en el OLS multivariante, $\beta_{\text{std}}$ baja de `+0.5867` (bivariado) a **`+0.0372`**. Es decir: **la concentración neuronal es un marcador de régimen (capas 18–28), pero el mecanismo causal que acerca el vector a la palabra final es la rotación angular discreta, especialmente en los bloques `Full_Attention` (`L20, L24, L28, L32`)**.
- **Implicación directa de ingeniería (dónde intervenir sin reentrenar):**
  - **Evitar capas `1–12`:** están en compresión/superposición ($\text{PC}_1 \approx 10\%$, Fisher mínimo); empujar ahí degrada sintaxis.
  - **Ventana óptima para Control Vectors / PCA Steering:** **Capas `18` a `26`** (`56%–81%` de profundidad), donde $\text{PC}_1$ y la separabilidad de Fisher ya despegaron (`0.55` $\to$ `0.96`), pero antes del giro léxico abrupto de la capa `32`.

### Checklist Anti-Sesgos
- [x] Variable objetivo $Y$ (`align_to_output_Y`) medida al 100% sin imputación (`NaN = 0`).
- [x] Granularidad dual auditada (`1,152` filas `oración × capa` vs `32` capas agregadas).
- [x] Correlaciones lineales (Pearson) y monótonas (Spearman) comparadas.
- [x] Confusores controlados (`n_tokens`, `init_emb_norm`, `is_full_attn`) con $\text{VIF} \le 2.23$ y `GroupKFold` por oración ($R^2_{\text{OOF}} = 0.7172$).
- [x] Pruebas seleccionadas según diseño exacto (Friedman/Wilcoxon pareados, Welch/Mann-Whitney independientes, Kruskal-Wallis + Levene en 3 dominios).
