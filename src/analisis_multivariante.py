"""Caso de Estudio: Auditoría Multivariante del Flujo Residual en Binarios GGUF (Qwen 3.5 9B).

Aplica la metodología estándar de 5 fases (`analisis-multivariante`) directamente sobre
los tensores cuantizados (`F32`, `Q4_K`, `Q6_K`) vía `mmap` de `~/.ollama/models/blobs`,
propagando 36 oraciones (3 dominios × 12 ejemplos) desde `token_embd.weight` (capa 0)
a través de los 32 bloques híbridos (24 Gated-DeltaNet SSM + 8 Gated-GQA + SwiGLU 12,288 neuronas)
hasta la proyección de lectura `output_norm` -> `output.weight`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from gguf_reader import GGUFModel, resolve_ollama_gguf


def standardize(X: np.ndarray) -> np.ndarray:
    sd = X.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (X - X.mean(axis=0, keepdims=True)) / sd


def pca_explained_ratios(X_std: np.ndarray, k: int = 5) -> np.ndarray:
    Xc = X_std - X_std.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(Xc, full_matrices=False)
    eig = s**2
    ratios = eig / max(float(np.sum(eig)), 1e-12)
    return ratios[:k]


def ols_fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_eval: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Xb_tr = np.column_stack([np.ones(X_train.shape[0]), X_train])
    Xb_ev = np.column_stack([np.ones(X_eval.shape[0]), X_eval])
    beta, *_ = np.linalg.lstsq(Xb_tr, y_train, rcond=None)
    return beta[1:], Xb_ev @ beta


def r2_metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "datos"
DATA_DIR.mkdir(parents=True, exist_ok=True)

CORPUS: list[tuple[str, str]] = [
    # Dominio 1: python_code (12)
    ("python_code", "def forward(self, x): return self.linear(x)"),
    ("python_code", "import torch\nx = torch.randn(4, 16, device='cuda')"),
    ("python_code", "scores = matmul(q, transpose(k)) / math.sqrt(d_k)"),
    ("python_code", "for epoch in range(num_epochs): optimizer.step()"),
    ("python_code", "with torch.no_grad(): logits = model(input_ids)"),
    ("python_code", "loss = F.cross_entropy(preds.view(-1, vocab), targets)"),
    ("python_code", "class ResidualBlock(nn.Module): def __init__(self, d): super().__init__()"),
    ("python_code", "mask = torch.triu(torch.ones(T, T), diagonal=1).bool()"),
    ("python_code", "probs = torch.softmax(logits - logits.max(dim=-1, keepdim=True).values, dim=-1)"),
    ("python_code", "assert tensor.shape == (batch_size, seq_len, hidden_dim)"),
    ("python_code", "grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)"),
    ("python_code", "kv_cache = tuple(layer.past_key_value for layer in outputs)"),
    # Dominio 2: spanish_dialog (12)
    ("spanish_dialog", "Hola amigo, ¿cómo va todo hoy en el proyecto?"),
    ("spanish_dialog", "Necesito hacer una pausa para tomar café y descansar un rato."),
    ("spanish_dialog", "Me gustó mucho cómo quedó el diseño oscuro de la interfaz."),
    ("spanish_dialog", "Explícame con palabras sencillas qué cambió en la última versión."),
    ("spanish_dialog", "Buenas tardes, revisemos juntos la lista de pendientes del equipo."),
    ("spanish_dialog", "Gracias por la ayuda, ahora todo corre mucho más rápido."),
    ("spanish_dialog", "¿Prefieres que avancemos paso a paso o vemos primero el resumen?"),
    ("spanish_dialog", "La reunión de mañana empieza temprano, no olvides llevar las notas."),
    ("spanish_dialog", "Qué buen detalle ponerle rueditas animadas al pequeño robot."),
    ("spanish_dialog", "Todavía tengo dudas sobre qué opción conviene elegir para empezar."),
    ("spanish_dialog", "Vamos a comer algo tranquilo antes de seguir trabajando en la tarde."),
    ("spanish_dialog", "Todo quedó guardado en orden dentro de la carpeta principal."),
    # Dominio 3: math_stats (12)
    ("math_stats", "La primera componente principal maximiza la varianza proyectada de la matriz."),
    ("math_stats", "Si el valor p es menor al umbral alfa rechazamos la hipótesis nula."),
    ("math_stats", "El factor de inflación de varianza mide multicolinealidad entre regresores."),
    ("math_stats", "La descomposición en valores singulares factoriza cualquier matriz rectangular."),
    ("math_stats", "En diseños pareados aplicamos la prueba de rangos con signo de Wilcoxon."),
    ("math_stats", "La covarianza muestral requiere centrar cada variable respecto a su media."),
    ("math_stats", "El teorema del límite central garantiza convergencia asintótica a la normal."),
    ("math_stats", "Los errores estándar agrupados corrigen la autocorrelación dentro de cada sujeto."),
    ("math_stats", "La entropía de Shannon cuantifica la incertidumbre promedio de una distribución."),
    ("math_stats", "El estimador de mínimos cuadrados ordinarios es insesgado bajo exogeneidad."),
    ("math_stats", "La distancia de Mahalanobis pondera las diferencias por la matriz de precisión."),
    ("math_stats", "La validación cruzada por grupos evita fuga de información entre observaciones."),
]


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * w


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def softplus(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -40.0, 20.0))))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def rope_neox(x: np.ndarray, rope_dim: int = 64, base: float = 10_000_000.0) -> np.ndarray:
    # x: (T, H, D)
    t_len = x.shape[0]
    half = rope_dim // 2
    freqs = 1.0 / (base ** (np.arange(0, rope_dim, 2, dtype=np.float32) / rope_dim))
    ang = np.arange(t_len, dtype=np.float32)[:, None] * freqs[None, :]
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    out = x.copy()
    x1, x2 = x[:, :, :half], x[:, :, half:rope_dim]
    out[:, :, :half] = x1 * c - x2 * s
    out[:, :, half:rope_dim] = x2 * c + x1 * s
    return out


def greedy_gguf_tokenize(text: str, tok2id: dict[str, int]) -> list[int]:
    """Greedy longest-match BPE lookup using GPT-2 byte-level space prefix `Ġ`."""
    gpt2_str = text.replace(" ", "Ġ").replace("\n", "Ċ")
    ids: list[int] = []
    i = 0
    n = len(gpt2_str)
    while i < n:
        matched = False
        for end in range(min(n, i + 18), i, -1):
            sub = gpt2_str[i:end]
            tid = tok2id.get(sub)
            if tid is not None:
                ids.append(tid)
                i = end
                matched = True
                break
        if not matched:
            ch = gpt2_str[i]
            ids.append(tok2id.get(ch, 0))
            i += 1
    return ids or [0]


def fisher_discriminant_ratio(X: np.ndarray, labels: np.ndarray) -> float:
    """Multivariate trace(S_B) / trace(S_W) across semantic categories."""
    grand = X.mean(axis=0, keepdims=True)
    sb = 0.0
    sw = 0.0
    for cat in np.unique(labels):
        Xc = X[labels == cat]
        mu = Xc.mean(axis=0, keepdims=True)
        sb += Xc.shape[0] * float(np.sum((mu - grand) ** 2))
        sw += float(np.sum((Xc - mu) ** 2))
    return sb / max(sw, 1e-9)


def run_extraction_and_audit() -> dict:
    t_start = time.perf_counter()
    gguf_path = resolve_ollama_gguf("qwen3.5", "9b")

    with GGUFModel(gguf_path, load_vocab=True) as model:
        tok2id = {t: idx for idx, t in enumerate(model.vocab)}
        tokenized = [greedy_gguf_tokenize(txt, tok2id) for _, txt in CORPUS]
        categories = np.array([cat for cat, _ in CORPUS])
        n_sent = len(CORPUS)

        # Layer 0: extract exact token embeddings for each sentence
        seqs: list[np.ndarray] = [model.get_rows("token_embd.weight", tids) for tids in tokenized]
        # Store last-token residual vector per sentence across 33 states (layer 0 .. 32)
        states = np.zeros((33, n_sent, 4096), dtype=np.float32)
        for s_idx, seq in enumerate(seqs):
            states[0, s_idx] = seq[-1]

        layer_neuron_stats: list[list[dict]] = [[] for _ in range(32)]
        block_types: list[str] = []

        # Single pass over the 32 GGUF blocks (each quantized weight tensor dequantized ONCE)
        for layer_idx in range(32):
            w_attn_norm = model.get_tensor(f"blk.{layer_idx}.attn_norm.weight")
            is_ssm = f"blk.{layer_idx}.ssm_out.weight" in model.tensors
            block_type = "SSM_DeltaNet" if is_ssm else "Full_Attention"
            block_types.append(block_type)

            if is_ssm:
                w_qkv = model.get_tensor(f"blk.{layer_idx}.attn_qkv.weight")
                w_conv = model.get_tensor(f"blk.{layer_idx}.ssm_conv1d.weight")
                w_alpha = model.get_tensor(f"blk.{layer_idx}.ssm_alpha.weight")
                w_beta = model.get_tensor(f"blk.{layer_idx}.ssm_beta.weight")
                w_decay_a = model.get_tensor(f"blk.{layer_idx}.ssm_a")
                w_dt_bias = model.get_tensor(f"blk.{layer_idx}.ssm_dt.bias")
                w_attn_gate = model.get_tensor(f"blk.{layer_idx}.attn_gate.weight")
                w_ssm_norm = model.get_tensor(f"blk.{layer_idx}.ssm_norm.weight")
                w_ssm_out = model.get_tensor(f"blk.{layer_idx}.ssm_out.weight")
            else:
                w_query = model.get_tensor(f"blk.{layer_idx}.attn_q.weight")
                w_key = model.get_tensor(f"blk.{layer_idx}.attn_k.weight")
                w_value = model.get_tensor(f"blk.{layer_idx}.attn_v.weight")
                w_q_norm = model.get_tensor(f"blk.{layer_idx}.attn_q_norm.weight")
                w_k_norm = model.get_tensor(f"blk.{layer_idx}.attn_k_norm.weight")
                w_attn_out = model.get_tensor(f"blk.{layer_idx}.attn_output.weight")

            w_post_attn_norm = model.get_tensor(f"blk.{layer_idx}.post_attention_norm.weight")
            w_up = model.get_tensor(f"blk.{layer_idx}.ffn_up.weight")
            w_gate = model.get_tensor(f"blk.{layer_idx}.ffn_gate.weight")
            w_down = model.get_tensor(f"blk.{layer_idx}.ffn_down.weight")

            for sent_idx in range(n_sent):
                residual_in = seqs[sent_idx]
                seq_len = residual_in.shape[0]
                norm_before_attn = rms_norm(residual_in, w_attn_norm)
                if is_ssm:
                    qkv = norm_before_attn @ w_qkv.T
                    padded = np.vstack([np.zeros((3, 8192), dtype=np.float32), qkv])
                    conv_out = np.zeros_like(qkv)
                    for kernel_idx in range(4):
                        conv_out += padded[kernel_idx : kernel_idx + seq_len] * w_conv[:, kernel_idx]
                    conv_out = silu(conv_out)
                    q = conv_out[:, :2048].reshape(seq_len, 16, 128)
                    k = conv_out[:, 2048:4096].reshape(seq_len, 16, 128)
                    v = conv_out[:, 4096:].reshape(seq_len, 32, 128)
                    q = np.tile(q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-6) * (128**-0.5), (1, 2, 1))
                    k = np.tile(k / (np.linalg.norm(k, axis=-1, keepdims=True) + 1e-6), (1, 2, 1))
                    alpha = norm_before_attn @ w_alpha.T
                    beta = sigmoid(norm_before_attn @ w_beta.T)
                    decay_gate = np.exp(w_decay_a[None, :] * softplus(alpha + w_dt_bias[None, :]))
                    ssm_state = np.zeros((32, 128, 128), dtype=np.float32)
                    ssm_out = np.zeros((seq_len, 32, 128), dtype=np.float32)
                    for t in range(seq_len):
                        ssm_state = decay_gate[t, :, None, None] * ssm_state
                        kv_mem = np.einsum("hd,hde->he", k[t], ssm_state)
                        delta = beta[t, :, None] * (v[t] - kv_mem)
                        ssm_state = ssm_state + np.einsum("hd,he->hde", k[t], delta)
                        ssm_out[t] = np.einsum("hd,hde->he", q[t], ssm_state)
                    attn_gate = silu(norm_before_attn @ w_attn_gate.T).reshape(seq_len, 32, 128)
                    ssm_normed = rms_norm(ssm_out, w_ssm_norm) * attn_gate
                    attn_delta = ssm_normed.reshape(seq_len, 4096) @ w_ssm_out.T
                else:
                    qg = (norm_before_attn @ w_query.T).reshape(seq_len, 16, 512)
                    q, gate = qg[:, :, :256], qg[:, :, 256:]
                    k = (norm_before_attn @ w_key.T).reshape(seq_len, 4, 256)
                    v = (norm_before_attn @ w_value.T).reshape(seq_len, 4, 256)
                    q = rope_neox(rms_norm(q, w_q_norm))
                    k = rope_neox(rms_norm(k, w_k_norm))
                    k = np.repeat(k, 4, axis=1)
                    v = np.repeat(v, 4, axis=1)
                    attn_scores = np.einsum("thd,shd->hts", q, k) * (256**-0.5)
                    attn_scores += np.triu(np.full((seq_len, seq_len), -1e9, dtype=np.float32), k=1)[None]
                    attn_scores -= attn_scores.max(axis=-1, keepdims=True)
                    attn_probs = np.exp(attn_scores)
                    attn_probs /= attn_probs.sum(axis=-1, keepdims=True)
                    attn_out = np.einsum("hts,shd->thd", attn_probs, v) * sigmoid(gate)
                    attn_delta = attn_out.reshape(seq_len, 4096) @ w_attn_out.T

                residual_after_attn = residual_in + attn_delta
                norm_before_mlp = rms_norm(residual_after_attn, w_post_attn_norm)
                # Internal 12,288 SwiGLU neurons on the sequence
                mlp_activations = silu(norm_before_mlp @ w_gate.T) * (norm_before_mlp @ w_up.T)  # (seq_len, 12288)
                mlp_delta = mlp_activations @ w_down.T
                residual_out = residual_after_attn + mlp_delta
                seqs[sent_idx] = residual_out
                states[layer_idx + 1, sent_idx] = residual_out[-1]

                # Neuron excitation metrics on last token (12,288 SwiGLU units)
                abs_last_activations = np.abs(mlp_activations[-1])
                energy_per_neuron = abs_last_activations**2
                total_energy = float(np.sum(energy_per_neuron)) + 1e-12
                top1pct_energy = float(np.sum(np.partition(energy_per_neuron, -123)[-123:])) / total_energy
                sparsity = float(np.mean(abs_last_activations < (0.1 * abs_last_activations.std())))
                kurtosis_val = float(stats.kurtosis(mlp_activations[-1], fisher=True))
                layer_neuron_stats[layer_idx].append(
                    {
                        "top1pct_neuron_energy": top1pct_energy,
                        "neuron_sparsity": sparsity,
                        "neuron_kurtosis": kurtosis_val,
                        "attn_delta_norm": float(np.linalg.norm(attn_delta[-1])),
                        "mlp_delta_norm": float(np.linalg.norm(mlp_delta[-1])),
                    }
                )

        w_out_norm = model.get_tensor("output_norm.weight")
        final_normed = rms_norm(states[32], w_out_norm)  # (N, 4096)
        final_unit = final_normed / (np.linalg.norm(final_normed, axis=-1, keepdims=True) + 1e-9)

    # Build granular dataset: `sentence_id x layer` (36 x 32 = 1,152 active block observations)
    rows: list[dict] = []
    layer_summary_rows: list[dict] = []

    for l in range(1, 33):
        h_prev = states[l - 1]
        h_curr = states[l]
        h_normed = rms_norm(h_curr, w_out_norm)
        h_unit = h_normed / (np.linalg.norm(h_normed, axis=-1, keepdims=True) + 1e-9)

        # Layer-level multivariate geometry across the 36 sentences
        X_std = standardize(h_unit)
        ratios = pca_explained_ratios(X_std, k=5)
        pc1_var = float(ratios[0])
        pc12_var = float(np.sum(ratios[:2]))
        fdr = fisher_discriminant_ratio(h_unit, categories)

        cos_to_final_all = np.sum(h_unit * final_unit, axis=-1)  # Y target!
        h_prev_u = h_prev / (np.linalg.norm(h_prev, axis=-1, keepdims=True) + 1e-9)
        h_curr_raw_u = h_curr / (np.linalg.norm(h_curr, axis=-1, keepdims=True) + 1e-9)
        step_ang_cos = np.sum(h_prev_u * h_curr_raw_u, axis=-1)

        btype = block_types[l - 1]
        for s_idx in range(n_sent):
            ns = layer_neuron_stats[l - 1][s_idx]
            rows.append(
                {
                    "sentence_id": f"S{s_idx:02d}",
                    "category": categories[s_idx],
                    "n_tokens": len(tokenized[s_idx]),
                    "init_emb_norm": float(np.linalg.norm(states[0, s_idx])),
                    "layer": l,
                    "depth_pct": round(l / 32.0, 4),
                    "block_type": btype,
                    "is_full_attn": int(btype == "Full_Attention"),
                    "residual_norm": float(np.linalg.norm(h_curr[s_idx])),
                    "step_cosine_persistence": float(step_ang_cos[s_idx]),
                    "top1pct_neuron_energy": ns["top1pct_neuron_energy"],
                    "neuron_sparsity": ns["neuron_sparsity"],
                    "neuron_kurtosis": ns["neuron_kurtosis"],
                    "attn_delta_norm": ns["attn_delta_norm"],
                    "mlp_delta_norm": ns["mlp_delta_norm"],
                    "layer_pc1_var": pc1_var,
                    "layer_fisher_ratio": fdr,
                    # Objective variable Y (never imputed, observed on 100% of rows):
                    "align_to_output_Y": float(cos_to_final_all[s_idx]),
                }
            )

        layer_summary_rows.append(
            {
                "layer": l,
                "block_type": btype,
                "mean_align_Y": float(np.mean(cos_to_final_all)),
                "mean_step_persistence": float(np.mean(step_ang_cos)),
                "mean_top1pct_energy": float(np.mean([d["top1pct_neuron_energy"] for d in layer_neuron_stats[l - 1]])),
                "pc1_var": pc1_var,
                "pc12_var": pc12_var,
                "fisher_separability": fdr,
                "mean_residual_norm": float(np.mean(np.linalg.norm(h_curr, axis=-1))),
            }
        )

    df = pd.DataFrame(rows)
    df_layers = pd.DataFrame(layer_summary_rows)
    df.to_csv(DATA_DIR / "gguf_qwen35_granular_sentence_layer.csv", index=False)
    df_layers.to_csv(DATA_DIR / "gguf_qwen35_layer_summary.csv", index=False)

    # --- FASE 2: Dual Correlations (Pearson + Spearman) against Y = align_to_output_Y ---
    predictors = [
        "depth_pct",
        "top1pct_neuron_energy",
        "step_cosine_persistence",
        "mlp_delta_norm",
        "attn_delta_norm",
        "n_tokens",
        "init_emb_norm",
    ]
    corr_table = []
    for col in predictors:
        pr, pp = stats.pearsonr(df[col], df["align_to_output_Y"])
        sr, sp = stats.spearmanr(df[col], df["align_to_output_Y"])
        corr_table.append({"variable": col, "pearson_r": round(pr, 4), "pearson_p": float(pp), "spearman_rho": round(sr, 4), "spearman_p": float(sp)})

    # --- FASE 3: Multivariate OLS with Standardized Betas, VIF, and GroupKFold by sentence_id ---
    X_cols = ["depth_pct", "top1pct_neuron_energy", "step_cosine_persistence", "is_full_attn", "n_tokens", "init_emb_norm"]
    X_raw = df[X_cols].to_numpy(dtype=np.float64)
    y_raw = df["align_to_output_Y"].to_numpy(dtype=np.float64)
    X_std_m = standardize(X_raw)
    y_std_m = (y_raw - y_raw.mean()) / y_raw.std()

    betas_std, y_hat_in = ols_fit_predict(X_std_m, y_std_m, X_std_m)
    r2_in = r2_metric(y_std_m, y_hat_in)

    # VIF calculation
    vifs = {}
    for idx, col in enumerate(X_cols):
        others = np.delete(X_std_m, idx, axis=1)
        _, xj_hat = ols_fit_predict(others, X_std_m[:, idx], others)
        r2_j = r2_metric(X_std_m[:, idx], xj_hat)
        vifs[col] = round(1.0 / max(1.0 - r2_j, 1e-6), 2)

    # 6-fold GroupKFold out-of-sample R^2 grouped by sentence_id (6 sentences per fold)
    unique_sents = sorted(df["sentence_id"].unique())
    oof_r2s = []
    for fold in range(6):
        holdout = set(unique_sents[fold * 6 : (fold + 1) * 6])
        te_mask = df["sentence_id"].isin(holdout).to_numpy()
        tr_mask = ~te_mask
        _, y_oof = ols_fit_predict(X_std_m[tr_mask], y_raw[tr_mask], X_std_m[te_mask])
        oof_r2s.append(r2_metric(y_raw[te_mask], y_oof))

    # --- FASE 4: Exact Hypothesis Tests matching Data Design ---
    # 1. Paired design (same 36 sentences across Early L4 vs Mid L18 vs Late L28): Friedman + Wilcoxon
    y_l4 = df[df["layer"] == 4].sort_values("sentence_id")["align_to_output_Y"].to_numpy()
    y_l18 = df[df["layer"] == 18].sort_values("sentence_id")["align_to_output_Y"].to_numpy()
    y_l28 = df[df["layer"] == 28].sort_values("sentence_id")["align_to_output_Y"].to_numpy()
    fried_stat, fried_p = stats.friedmanchisquare(y_l4, y_l18, y_l28)
    wilc_18_4 = stats.wilcoxon(y_l18, y_l4)
    ttest_18_4 = stats.ttest_rel(y_l18, y_l4)

    # 2. Independent layer species (24 SSM_DeltaNet blocks vs 8 Full_Attention blocks on Fisher separability gain)
    df_layers["delta_fisher"] = df_layers["fisher_separability"].diff().fillna(0.0)
    ssm_df = df_layers[df_layers["block_type"] == "SSM_DeltaNet"]["top1pct_energy" if "top1pct_energy" in df_layers else "mean_top1pct_energy"]
    att_df = df_layers[df_layers["block_type"] == "Full_Attention"]["mean_top1pct_energy"]
    welch_blk = stats.ttest_ind(att_df, ssm_df, equal_var=False)
    mwu_blk = stats.mannwhitneyu(att_df, ssm_df, alternative="two-sided")

    # 3. Across 3 independent semantic domains at Mid-Network (Layer 20): Kruskal-Wallis + Levene dispersion
    l20 = df[df["layer"] == 20]
    g_code = l20[l20["category"] == "python_code"]["align_to_output_Y"].to_numpy()
    g_esp = l20[l20["category"] == "spanish_dialog"]["align_to_output_Y"].to_numpy()
    g_math = l20[l20["category"] == "math_stats"]["align_to_output_Y"].to_numpy()
    kw_dom = stats.kruskal(g_code, g_esp, g_math)
    anova_dom = stats.f_oneway(g_code, g_esp, g_math)
    levene_dom = stats.levene(g_code, g_esp, g_math)

    # --- FASE 5: Refutation Check (Emergent Phase Transition vs Trivial Linear Drift) ---
    # Fit piecewise knee / inflection: where does d(align_Y)/d(layer) peak, and does partial correlation of
    # neuron concentration hold AFTER controlling for layer depth?
    depth_mat = df[["depth_pct"]].to_numpy(dtype=np.float64)
    _, y_from_d = ols_fit_predict(depth_mat, y_std_m, depth_mat)
    _, e_from_d = ols_fit_predict(depth_mat, X_std_m[:, 1], depth_mat)
    res_y = y_std_m - y_from_d
    res_e = X_std_m[:, 1] - e_from_d
    partial_r, partial_p = stats.pearsonr(res_e, res_y)

    summary = {
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "n_obs_granular": len(df),
        "n_nan": int(df.isna().sum().sum()),
        "correlations": corr_table,
        "ols_std_betas": {c: round(float(b), 4) for c, b in zip(X_cols, betas_std)},
        "ols_r2_in": round(r2_in, 4),
        "group_kfold_r2_mean": round(float(np.mean(oof_r2s)), 4),
        "vifs": vifs,
        "paired_friedman": {"stat": round(float(fried_stat), 4), "p": float(fried_p)},
        "paired_l18_vs_l4": {
            "mean_l4": round(float(y_l4.mean()), 4),
            "mean_l18": round(float(y_l18.mean()), 4),
            "mean_l28": round(float(y_l28.mean()), 4),
            "ttest_p": float(ttest_18_4.pvalue),
            "wilcoxon_p": float(wilc_18_4.pvalue),
        },
        "block_species_test": {
            "full_attn_mean_top1pct": round(float(att_df.mean()), 4),
            "ssm_mean_top1pct": round(float(ssm_df.mean()), 4),
            "welch_p": float(welch_blk.pvalue),
            "mannwhitney_p": float(mwu_blk.pvalue),
        },
        "domain_l20_tests": {
            "anova_p": float(anova_dom.pvalue),
            "kruskal_p": float(kw_dom.pvalue),
            "levene_p": float(levene_dom.pvalue),
        },
        "refutation_partial_corr_energy_given_depth": {
            "partial_r": round(float(partial_r), 4),
            "partial_p": float(partial_p),
        },
        "key_layers": df_layers.iloc[[0, 3, 7, 15, 19, 23, 27, 31]].to_dict(orient="records"),
    }
    (DATA_DIR / "audit_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    run_extraction_and_audit()
