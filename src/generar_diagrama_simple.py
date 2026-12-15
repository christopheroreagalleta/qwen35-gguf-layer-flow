"""Genera una versiÃ³n limpia, simÃ©trica y fÃ¡cil de leer del hallazgo interno del GGUF."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

from visualizar_e_phi_gguf import euler_phi_projection

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "datos"


def main(extra_out: Path | None = None) -> None:
    b = np.load(DATA_DIR / "gguf_qwen35_internal_states.npz", allow_pickle=True)
    states = b["states"]
    cats = b["categories"]

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "figure.facecolor": "#FAF8F3",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#DFDBD0",
        }
    )

    fig = plt.figure(figsize=(12.5, 8.2), dpi=160)
    fig.suptitle(
        "CÃ³mo ordena las ideas tu modelo por dentro (edificio de 32 pisos)",
        fontsize=16,
        fontweight="bold",
        color="#1C1B17",
        y=0.965,
    )

    colors = {"python_code": "#D9483B", "spanish_dialog": "#2E5CE6", "math_stats": "#218358"}
    names = {
        "python_code": "CÃ³digo de programaciÃ³n",
        "spanish_dialog": "PlÃ¡tica normal",
        "math_stats": "MatemÃ¡ticas",
    }

    gs_top = GridSpec(1, 2, figure=fig, left=0.05, right=0.95, top=0.86, bottom=0.45, wspace=0.10)
    stages = [
        (8, "1. Antes â€” Piso 8: Todo revuelto", "Los 3 temas caen encimados en la misma zona"),
        (24, "2. DespuÃ©s â€” Piso 24: Ideas ya separadas", "CÃ³digo se va solo a la izquierda; PlÃ¡tica y Mate a la derecha"),
    ]

    for idx, (layer, title, subtitle) in enumerate(stages):
        ax = fig.add_subplot(gs_top[0, idx])
        xs, ys, _ = euler_phi_projection(states[layer], amp_scale=18.0)
        for k in ("python_code", "spanish_dialog", "math_stats"):
            m = cats == k
            ax.scatter(
                xs[m],
                ys[m],
                color=colors[k],
                s=120,
                alpha=0.88,
                edgecolors="white",
                linewidths=1.2,
                label=names[k],
                zorder=3,
            )
            mx, my = float(xs[m].mean()), float(ys[m].mean())
            ax.scatter([mx], [my], color=colors[k], s=480, marker="o", alpha=0.18, zorder=2)

        ax.axhline(0, color="#ECE7DC", lw=1)
        ax.axvline(0, color="#ECE7DC", lw=1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{title}\n", fontsize=12.8, fontweight="bold", color="#1C1B17", loc="left")
        ax.text(0.0, 1.02, subtitle, transform=ax.transAxes, fontsize=9.8, color="#6E695C")
        if idx == 0:
            ax.legend(loc="lower left", frameon=True, fontsize=9.5)

    gs_bot = GridSpec(1, 1, figure=fig, left=0.285, right=0.95, top=0.35, bottom=0.05)
    ax_b = fig.add_subplot(gs_bot[0, 0])
    items = [
        ("Neurona #3007  (Solo CÃ³digo)", 111.5, "#D9483B", "111x mÃ¡s fuerte cuando lee cÃ³digo"),
        ("Neurona #3110  (Solo CÃ³digo)", 108.8, "#D9483B", "109x mÃ¡s fuerte cuando lee cÃ³digo"),
        ("Neurona #1316  (Solo CÃ³digo)", 71.4, "#D9483B", "71x mÃ¡s fuerte cuando lee cÃ³digo"),
        ("Neurona #4568  (Solo PlÃ¡tica)", 26.3, "#2E5CE6", "26x mÃ¡s fuerte en plÃ¡tica normal"),
        ("Neurona #11728 (Solo Mate)", 8.0, "#218358", "8x mÃ¡s fuerte en matemÃ¡ticas"),
        ("Neurona #8530  (Espejo EspaÃ±ol+Mate)", 16.0, "#7A6FF0", "Compartida por plÃ¡tica y mate"),
    ]
    y_pos = np.arange(len(items))
    vals = [it[1] for it in items]
    cols = [it[2] for it in items]
    lbls = [it[0] for it in items]
    notes = [it[3] for it in items]

    bars = ax_b.barh(y_pos, vals, color=cols, height=0.58, alpha=0.9)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(lbls, fontsize=10.2, fontweight="bold", color="#1C1B17")
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 178)
    ax_b.set_xticks([])
    for sp in ("top", "right", "bottom"):
        ax_b.spines[sp].set_visible(False)
    ax_b.set_title(
        "3. Los 'foquitos' exactos (de los 12,288 del Piso 24) que separan cada tema",
        fontsize=12.8,
        fontweight="bold",
        color="#1C1B17",
        loc="left",
        pad=10,
    )

    for bar, note in zip(bars, notes):
        ax_b.text(
            bar.get_width() + 2.5,
            bar.get_y() + bar.get_height() / 2,
            note,
            va="center",
            fontsize=9.8,
            color="#3D3A33",
            fontweight="bold",
        )

    out_p = DATA_DIR / "diagrama_simple_gguf.png"
    fig.savefig(out_p, dpi=160)
    if extra_out is not None:
        fig.savefig(extra_out, dpi=160)
    plt.close(fig)
    print("OK:", out_p)


if __name__ == "__main__":
    main()

