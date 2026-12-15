"""Integración de la Proyección Geométrica Determinista (e + Phi) y Cazador de Circuitos
(`Libro/research/validation_code/audit.py`) sobre las 32 Capas Internas del Binario GGUF (`Qwen 3.5 9B`).

Mejoras clave:
1. Multiplicación matricial apilada (`X_all` concatenando todos los tokens de las 36 oraciones):
   des-cuantiza y multiplica cada matriz GGUF UNA sola vez por capa (~8x más rápido).
2. Normalización L2 por capa (`h_hat = h / ||h||_2` * sqrt(d) escalada) antes de aplicar
   frecuencias áureas `omega_j = (PHI * j) mod 2*pi` y rotación de Euler `(cos, sin)`,
   eliminando el aliasing angular causado por el crecimiento de norma (4.8 -> 260.3).
3. Auditoría exacta de IDs de Neuronas SwiGLU (`1..12,288` en Capa 24) y Dimensiones
   Residuales (`1..4,096`) por categoría + detección de Neuronas Espejo vs Circuito Aislado.
4. Generación de 2 dashboards PNG de alta resolución + actualización de datos auditables.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from analisis_multivariante import (
    CORPUS,
    fisher_discriminant_ratio,
    greedy_gguf_tokenize,
    rms_norm,
    rope_neox,
    sigmoid,
    silu,
    softplus,
)
from gguf_reader import GGUFModel, resolve_ollama_gguf

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "datos"
DATA_DIR.mkdir(parents=True, exist_ok=True)

PHI = (1.0 + np.sqrt(5.0)) / 2.0

CAT_META = {
    "python_code": {"label": "Código Python/PyTorch", "color": "#D9483B", "short": "Py"},
    "spanish_dialog": {"label": "Diálogo Español", "color": "#2E5CE6", "short": "Es"},
    "math_stats": {"label": "Matemáticas/Estadística", "color": "#218358", "short": "Ma"},
}

SHORT_LABELS = [
    # python_code (12)
    "def forward", "torch.randn", "matmul/sqrt", "for epoch",
    "no_grad()", "cross_entropy", "nn.Module", "torch.triu",
    "softmax_max", "assert shape", "clip_grad", "kv_cache",
    # spanish_dialog (12)
    "hola proyecto", "pausa café", "diseño oscuro", "explica simple",
    "revisar equipo", "corre rápido", "paso a paso", "reunión notas",
    "robot ruedas", "dudas opción", "comer tranquilo", "carpeta orden",
    # math_stats (12)
    "PCA varianza", "p-valor alfa", "VIF colineal", "SVD matriz",
    "Wilcoxon par", "covarianza", "límite central", "cluster SE",
    "Shannon entrop", "OLS insesgado", "Mahalanobis", "GroupKFold",
]


def euler_phi_projection(H: np.ndarray, amp_scale: float = 18.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic (e + Phi) projection from `Libro/research/validation_code/audit.py`,
    stabilized across deep GGUF layers via unit-L2 normalization + fixed RMS amplitude.

    H: (N, D) hidden states at a given layer.
    Returns: (x_centered_x1000, y_centered_x1000, sin_forces_matrix (N, D))
    """
    n_samples, d_dim = H.shape
    # Unit-L2 normalize each vector, then scale so typical coordinate ~ O(0.3) rad (no 2*pi wrapping!)
    norms = np.linalg.norm(H, axis=-1, keepdims=True) + 1e-9
    H_norm = (H / norms) * amp_scale

    freqs = np.mod(PHI * np.arange(1, d_dim + 1, dtype=np.float32), 2.0 * np.pi)  # (D,)
    angles = H_norm * freqs[None, :]  # (N, D)

    cos_mat = np.cos(angles)
    sin_mat = np.sin(angles)

    cx = cos_mat.mean(axis=-1)
    cy = sin_mat.mean(axis=-1)

    # Center swarm at (0, 0) as in audit.py
    x_c = (cx - cx.mean()) * 1000.0
    y_c = (cy - cy.mean()) * 1000.0
    # Subtract cross-swarm mean per dimension so `sin_forces` measures pure category pull!
    sin_centered = sin_mat - sin_mat.mean(axis=0, keepdims=True)
    return x_c, y_c, sin_centered


def run_batched_extraction() -> dict:
    t0 = time.perf_counter()
    gguf_path = resolve_ollama_gguf("qwen3.5", "9b")

    with GGUFModel(gguf_path, load_vocab=True) as model:
        tok2id = {t: idx for idx, t in enumerate(model.vocab)}
        tokenized = [greedy_gguf_tokenize(txt, tok2id) for _, txt in CORPUS]
        categories = np.array([cat for cat, _ in CORPUS])
        n_sent = len(CORPUS)

        # Build slice offsets so all 36 sentences share ONE stacked matrix `(Total_T, 4096)`!
        offsets: list[tuple[int, int]] = []
        cur = 0
        all_tids: list[int] = []
        for tids in tokenized:
            offsets.append((cur, cur + len(tids)))
            all_tids.extend(tids)
            cur += len(tids)

        X_all = model.get_rows("token_embd.weight", all_tids)  # (Total_T, 4096)
        last_indices = np.array([e - 1 for _, e in offsets], dtype=np.int64)

        states = np.zeros((33, n_sent, 4096), dtype=np.float32)
        states[0] = X_all[last_indices]

        neurons_l8 = np.zeros((n_sent, 12288), dtype=np.float32)
        neurons_l24 = np.zeros((n_sent, 12288), dtype=np.float32)

        for l in range(32):
            w_an = model.get_tensor(f"blk.{l}.attn_norm.weight")
            XN = rms_norm(X_all, w_an)
            is_ssm = f"blk.{l}.ssm_out.weight" in model.tensors

            if is_ssm:
                # 3 big batched GEMMs for ALL 36 sentences at once!
                QKV_all = XN @ model.get_tensor(f"blk.{l}.attn_qkv.weight").T
                ALPHA_all = XN @ model.get_tensor(f"blk.{l}.ssm_alpha.weight").T
                BETA_all = sigmoid(XN @ model.get_tensor(f"blk.{l}.ssm_beta.weight").T)
                Z_all = silu(XN @ model.get_tensor(f"blk.{l}.attn_gate.weight").T)
                w_conv = model.get_tensor(f"blk.{l}.ssm_conv1d.weight")
                w_a = model.get_tensor(f"blk.{l}.ssm_a")
                w_dt = model.get_tensor(f"blk.{l}.ssm_dt.bias")
                w_sn = model.get_tensor(f"blk.{l}.ssm_norm.weight")
                w_so = model.get_tensor(f"blk.{l}.ssm_out.weight")

                Y_gated_all = np.zeros_like(X_all)
                for s_idx, (s0, s1) in enumerate(offsets):
                    T = s1 - s0
                    qkv = QKV_all[s0:s1]
                    padded = np.vstack([np.zeros((3, 8192), dtype=np.float32), qkv])
                    conv_out = np.zeros_like(qkv)
                    for ki in range(4):
                        conv_out += padded[ki : ki + T] * w_conv[:, ki]
                    conv_out = silu(conv_out)
                    q = conv_out[:, :2048].reshape(T, 16, 128)
                    k = conv_out[:, 2048:4096].reshape(T, 16, 128)
                    v = conv_out[:, 4096:].reshape(T, 32, 128)
                    q = np.tile(q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-6) * (128**-0.5), (1, 2, 1))
                    k = np.tile(k / (np.linalg.norm(k, axis=-1, keepdims=True) + 1e-6), (1, 2, 1))
                    g = np.exp(w_a[None, :] * softplus(ALPHA_all[s0:s1] + w_dt[None, :]))
                    beta = BETA_all[s0:s1]
                    S = np.zeros((32, 128, 128), dtype=np.float32)
                    y = np.zeros((T, 32, 128), dtype=np.float32)
                    for t in range(T):
                        S = g[t, :, None, None] * S
                        kv_mem = np.einsum("hd,hde->he", k[t], S)
                        delta = beta[t, :, None] * (v[t] - kv_mem)
                        S = S + np.einsum("hd,he->hde", k[t], delta)
                        y[t] = np.einsum("hd,hde->he", q[t], S)
                    yn = rms_norm(y, w_sn) * Z_all[s0:s1].reshape(T, 32, 128)
                    Y_gated_all[s0:s1] = yn.reshape(T, 4096)

                attn_delta_all = Y_gated_all @ w_so.T
            else:
                QG_all = XN @ model.get_tensor(f"blk.{l}.attn_q.weight").T
                K_all = XN @ model.get_tensor(f"blk.{l}.attn_k.weight").T
                V_all = XN @ model.get_tensor(f"blk.{l}.attn_v.weight").T
                w_qn = model.get_tensor(f"blk.{l}.attn_q_norm.weight")
                w_kn = model.get_tensor(f"blk.{l}.attn_k_norm.weight")
                w_ao = model.get_tensor(f"blk.{l}.attn_output.weight")

                AO_cat = np.zeros_like(X_all)
                for s0, s1 in offsets:
                    T = s1 - s0
                    qg = QG_all[s0:s1].reshape(T, 16, 512)
                    q, gate = qg[:, :, :256], qg[:, :, 256:]
                    k = K_all[s0:s1].reshape(T, 4, 256)
                    v = V_all[s0:s1].reshape(T, 4, 256)
                    q = rope_neox(rms_norm(q, w_qn))
                    k = rope_neox(rms_norm(k, w_kn))
                    k = np.repeat(k, 4, axis=1)
                    v = np.repeat(v, 4, axis=1)
                    sc = np.einsum("thd,shd->hts", q, k) * (256**-0.5)
                    sc += np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)[None]
                    sc -= sc.max(axis=-1, keepdims=True)
                    pr = np.exp(sc)
                    pr /= pr.sum(axis=-1, keepdims=True)
                    ao = np.einsum("hts,shd->thd", pr, v) * sigmoid(gate)
                    AO_cat[s0:s1] = ao.reshape(T, 4096)

                attn_delta_all = AO_cat @ w_ao.T

            X_mid = X_all + attn_delta_all
            HN = rms_norm(X_mid, model.get_tensor(f"blk.{l}.post_attention_norm.weight"))
            MLP_act = silu(HN @ model.get_tensor(f"blk.{l}.ffn_gate.weight").T) * (
                HN @ model.get_tensor(f"blk.{l}.ffn_up.weight").T
            )
            if l + 1 == 8:
                neurons_l8 = MLP_act[last_indices].copy()
            elif l + 1 == 24:
                neurons_l24 = MLP_act[last_indices].copy()

            X_all = X_mid + MLP_act @ model.get_tensor(f"blk.{l}.ffn_down.weight").T
            states[l + 1] = X_all[last_indices]

        w_out_norm = model.get_tensor("output_norm.weight")

    print(f"Batched 32-layer extraction finished in {time.perf_counter() - t0:.2f}s")
    np.savez_compressed(
        DATA_DIR / "gguf_qwen35_internal_states.npz",
        states=states,
        neurons_l8=neurons_l8,
        neurons_l24=neurons_l24,
        w_out_norm=w_out_norm,
        categories=categories,
    )
    return {
        "states": states,
        "neurons_l8": neurons_l8,
        "neurons_l24": neurons_l24,
        "w_out_norm": w_out_norm,
        "categories": categories,
    }


def build_dashboards(bundle: dict) -> dict:
    states = bundle["states"]          # (33, 36, 4096)
    neurons_l24 = bundle["neurons_l24"]  # (36, 12288)
    categories = bundle["categories"]

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "axes.edgecolor": "#D5D0C3",
            "axes.facecolor": "#FAF8F3",
            "figure.facecolor": "#F4F1EA",
        }
    )

    # =========================================================================
    # DASHBOARD 1: Proyección (e + Phi) en 3 Etapas + Circuitos Neuronales L24
    # =========================================================================
    fig = plt.figure(figsize=(16, 10.5), dpi=160)
    fig.suptitle(
        "Dentro del GGUF de Qwen 3.5 9B — Geometría Determinista ($e^{i\\theta} + \\phi$) y Circuitos Neuronales",
        fontsize=15,
        fontweight="bold",
        color="#1C1B17",
        y=0.975,
    )

    stage_specs = [
        (0, "1. Capa 0 — Embedding Crudo\n(Entrada léxica sin contexto)"),
        (8, "2. Capa 8 — 'La Licuadora' (Superposición)\nTop-1% Neuronas = 35%  |  Fisher = 0.29"),
        (24, "3. Capa 24 — Cristalización del Patrón\nTop-1% Neuronas = 85%  |  Fisher = 0.96"),
    ]

    sin_forces_l24 = None
    for col_idx, (layer_idx, title) in enumerate(stage_specs):
        ax = plt.subplot2grid((2, 3), (0, col_idx))
        H_layer = states[layer_idx]
        xs, ys, sin_f = euler_phi_projection(H_layer, amp_scale=18.0)
        if layer_idx == 24:
            sin_forces_l24 = sin_f

        for cat_key, meta in CAT_META.items():
            mask = categories == cat_key
            cx, cy = xs[mask], ys[mask]
            # Cluster centroid + soft spokes
            mx, my = float(cx.mean()), float(cy.mean())
            for px, py in zip(cx, cy):
                ax.plot([mx, px], [my, py], color=meta["color"], alpha=0.22, lw=1.0, zorder=2)
            ax.scatter(
                cx,
                cy,
                color=meta["color"],
                s=78,
                edgecolors="#1C1B17",
                linewidths=0.7,
                alpha=0.88,
                zorder=4,
            )
            # Plot bold centroid star/ring
            ax.scatter(
                [mx],
                [my],
                color=meta["color"],
                s=230,
                marker="D",
                edgecolors="#FFFFFF",
                linewidths=1.6,
                zorder=6,
            )

        # Annotate representative phrases with deterministic collision repulsion (from embedding.py)
        rep_indices = [0, 2, 12, 20, 24, 28]
        placed: list[tuple[float, float]] = []
        x_span = max(float(xs.max() - xs.min()), 1.0)
        y_span = max(float(ys.max() - ys.min()), 1.0)
        candidate_offsets = [(6, 6), (-52, 8), (6, -12), (-54, -12), (8, 15), (-48, 16)]
        for k_ord, r_i in enumerate(rep_indices):
            c_hex = CAT_META[categories[r_i]]["color"]
            px, py = float(xs[r_i]), float(ys[r_i])
            collisions = sum(
                1 for ox, oy in placed if abs(px - ox) < 0.08 * x_span and abs(py - oy) < 0.08 * y_span
            )
            dx, dy = candidate_offsets[(collisions + (k_ord % 2) * 2) % len(candidate_offsets)]
            placed.append((px, py))
            ax.annotate(
                SHORT_LABELS[r_i],
                (px, py),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.8,
                fontweight="bold",
                color=c_hex,
                arrowprops=dict(arrowstyle="-", color=c_hex, lw=0.5, alpha=0.45) if collisions > 0 else None,
                zorder=7,
            )

        ax.axhline(0, color="#1C1B17", lw=0.7, alpha=0.25)
        ax.axvline(0, color="#1C1B17", lw=0.7, alpha=0.25)
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#1C1B17", pad=8)
        ax.set_xlabel("Eje Real $\\cos(\\omega_j \\hat{h}_j) \\times 10^3$", fontsize=8.5)
        if col_idx == 0:
            ax.set_ylabel("Eje Imaginario $\\sin(\\omega_j \\hat{h}_j) \\times 10^3$", fontsize=8.5)

    legend_els = [
        Line2D([0], [0], marker="o", color="w", label=m["label"], markerfacecolor=m["color"], markersize=8.5)
        for m in CAT_META.values()
    ] + [
        Line2D([0], [0], marker="D", color="w", label="Centroide del Dominio", markerfacecolor="#555", markersize=8.5)
    ]
    fig.legend(handles=legend_els, loc="upper center", ncol=4, frameon=True, fontsize=9, bbox_to_anchor=(0.5, 0.935))

    # Bottom row: Exact SwiGLU Neuron Hunter (12,288 neurons at Layer 24) + Euler Dimension Audit
    abs_neurons = np.abs(neurons_l24)  # (36, 12288)
    global_mean_n = abs_neurons.mean(axis=0) + 1e-6

    circuit_audit: dict[str, dict] = {}
    top_sets: dict[str, set[int]] = {}

    for col_idx, (cat_key, meta) in enumerate(CAT_META.items()):
        ax_b = plt.subplot2grid((2, 3), (1, col_idx))
        mask = categories == cat_key
        other_mask = ~mask

        cat_act = abs_neurons[mask].mean(axis=0)
        other_act = abs_neurons[other_mask].mean(axis=0) + 1e-6
        # Differential excitation ratio & net energy pull
        selectivity = cat_act - other_act
        top6_neurons = np.argsort(selectivity)[-6:][::-1]
        top_sets[cat_key] = set(int(i) for i in np.argsort(cat_act)[-40:])

        # Also top Euler (e + Phi) residual dimensions from audit.py logic!
        cat_sin_force = sin_forces_l24[mask].mean(axis=0)
        top4_euler_dims = np.argsort(np.abs(cat_sin_force))[-4:][::-1]

        labels_b = [f"Neurona #{idx + 1}" for idx in top6_neurons]
        vals_b = selectivity[top6_neurons]
        ratios_b = cat_act[top6_neurons] / other_act[top6_neurons]

        y_pos = np.arange(len(labels_b))
        bars = ax_b.barh(y_pos, vals_b, color=meta["color"], edgecolor="#1C1B17", linewidth=0.7, alpha=0.82)
        ax_b.set_yticks(y_pos)
        ax_b.set_yticklabels(labels_b, fontsize=8.8, fontweight="bold")
        ax_b.invert_yaxis()
        ax_b.grid(True, linestyle=":", axis="x", alpha=0.55)
        ax_b.set_title(
            f"Circuito Exclusivo — {meta['label']}\n(Capa 24: de 12,288 neuronas SwiGLU)",
            fontsize=10,
            fontweight="bold",
            color=meta["color"],
        )
        ax_b.set_xlabel("Excitación Diferencial sobre otros dominios ($\\Delta |z|$)", fontsize=8.3)

        for bar, rat in zip(bars, ratios_b):
            ax_b.text(
                bar.get_width() * 0.97,
                bar.get_y() + bar.get_height() / 2,
                f"{rat:.1f}x",
                va="center",
                ha="right",
                color="white",
                fontweight="bold",
                fontsize=8,
            )

        circuit_audit[cat_key] = {
            "top_selective_swiglu_neurons_1based": [
                {
                    "neuron_id": int(idx + 1),
                    "mean_abs_activation": round(float(cat_act[idx]), 4),
                    "selectivity_delta": round(float(selectivity[idx]), 4),
                    "fold_over_others": round(float(cat_act[idx] / other_act[idx]), 2),
                }
                for idx in top6_neurons
            ],
            "top_euler_phi_residual_dims_1based": [
                {
                    "dim_id": int(d + 1),
                    "signed_sin_force": round(float(cat_sin_force[d]), 4),
                }
                for d in top4_euler_dims
            ],
        }

    # Find "Neuronas Espejo" (shared backbone hubs across all 3 categories in Layer 24!)
    shared_hubs = sorted(top_sets["python_code"] & top_sets["spanish_dialog"] & top_sets["math_stats"])
    es_math_mirror = sorted(
        (top_sets["spanish_dialog"] & top_sets["math_stats"]) - top_sets["python_code"]
    )
    circuit_audit["shared_backbone_neurons_1based"] = [int(i + 1) for i in shared_hubs[:10]]
    circuit_audit["human_prose_mirror_neurons_es_vs_math_1based"] = [int(i + 1) for i in es_math_mirror[:10]]

    plt.tight_layout(rect=[0, 0, 1, 0.91])
    fig1_path = DATA_DIR / "dashboard_e_phi_gguf.png"
    fig.savefig(fig1_path, dpi=160)
    plt.close(fig)

    # =========================================================================
    # DASHBOARD 2: Radiografía Completa de las 32 Capas (Por qué intervenir en L18-L26)
    # =========================================================================
    df_l = pd.read_csv(DATA_DIR / "gguf_qwen35_layer_summary.csv")
    fig2, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=160)
    fig2.suptitle(
        "Radiografía de las 32 Capas de Qwen 3.5 9B — De la 'Licuadora' (L8) a la Cristalización (L18–L26)",
        fontsize=13.5,
        fontweight="bold",
        color="#1C1B17",
        y=0.99,
    )

    panels = [
        ("mean_top1pct_energy", "Concentración en Top-1% Neuronas (123 / 12,288)", "#D9483B", True),
        ("fisher_separability", "Separabilidad entre Dominios (Índice de Fisher)", "#218358", False),
        ("mean_align_Y", "Alineación con la Palabra Final ($Y$ Logit Lens)", "#2E5CE6", False),
    ]

    full_attn_layers = df_l[df_l["block_type"] == "Full_Attention"]["layer"].tolist()

    for ax, (col, ttl, color, as_pct) in zip(axes, panels):
        y_vals = df_l[col].to_numpy() * (100.0 if as_pct else 1.0)
        layers = df_l["layer"].to_numpy()

        # Highlight optimal steering window L18..L26
        ax.axvspan(18, 26, color="#4FB386", alpha=0.16, label="Ventana Óptima Steering (L18–L26)")
        for fa in full_attn_layers:
            ax.axvline(fa, color="#8C8678", linestyle="--", lw=0.7, alpha=0.45)

        ax.plot(layers, y_vals, color=color, lw=2.4, zorder=4)
        # Mark Full-Attention blocks distinctly from SSM blocks
        fa_mask = df_l["block_type"] == "Full_Attention"
        ax.scatter(
            layers[fa_mask],
            y_vals[fa_mask],
            color=color,
            s=52,
            marker="D",
            edgecolors="#1C1B17",
            linewidths=0.8,
            zorder=5,
            label="Bloque Full-Attention (cada 4)",
        )
        ax.scatter(
            layers[~fa_mask],
            y_vals[~fa_mask],
            color="#FFFFFF",
            s=26,
            edgecolors=color,
            linewidths=1.3,
            zorder=5,
            label="Bloque SSM DeltaNet",
        )
        ax.set_title(ttl, fontsize=10, fontweight="bold", color="#1C1B17")
        ax.set_xlabel("Capa del Modelo (1 a 32)", fontsize=9)
        if as_pct:
            ax.set_ylabel("% de Energía Total SwiGLU", fontsize=9)
        ax.grid(True, linestyle=":", alpha=0.55)

    axes[0].legend(loc="lower right", fontsize=7.8, frameon=True)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig2_path = DATA_DIR / "evolucion_32_capas.png"
    fig2.savefig(fig2_path, dpi=160)
    plt.close(fig2)

    (DATA_DIR / "circuit_audit_l24.json").write_text(
        json.dumps(circuit_audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(circuit_audit, indent=2, ensure_ascii=False))
    return circuit_audit


if __name__ == "__main__":
    npz_path = DATA_DIR / "gguf_qwen35_internal_states.npz"
    if npz_path.exists():
        loaded = np.load(npz_path, allow_pickle=True)
        bundle = {k: loaded[k] for k in loaded.files}
    else:
        bundle = run_batched_extraction()
    build_dashboards(bundle)
