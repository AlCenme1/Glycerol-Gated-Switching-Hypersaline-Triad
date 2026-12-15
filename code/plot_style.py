# =============================================================================
# plot_style.py — estilo de figuras para publicación (JTB)
#
# Paleta validada (dataviz validator, modo claro, todos los pares):
#   organismos  Du #00b894 · Sb #f47230 · Hw #6a4ce2   (CVD ΔE >= 12.6)
#   metabolitos Gly #d28e05 · DHA #e24d8b · xM #008a17 (xM además con línea
#               discontinua: su par con Gly cae en la banda 6-8 de CVD)
#   polaridad   azul #2370cd (positivo, sintrofía) <-> gris #efefef <-> rojo
#               #c8332f (negativo, competencia)
#   secuencial  rampa azul de un solo tono (#eaf3fe -> #0e3d7e)
# =============================================================================
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

COLOR = dict(
    nD="#00b894", nS="#f47230", nH="#6a4ce2",
    xG="#d28e05", xD="#e24d8b", xM="#008a17",
    pos="#2370cd", neg="#c8332f", mid="#efefef",
    pos_tint="#cfe2fb", neg_tint="#f8d3d0", neutral_tint="#ebebeb",
    bloom="#f3f3f3", ink="#191919", ink2="#666666", grid="#e6e6e6",
    ref="#191919",
)

DIVERGING = LinearSegmentedColormap.from_list(
    "neg_mid_pos", ["#8f1f1c", COLOR["neg"], "#f1b2ac", COLOR["mid"],
                    "#a9c9f2", COLOR["pos"], "#0e3d7e"])
DIVERGING_SOFT = LinearSegmentedColormap.from_list(
    "neg_mid_pos_soft", ["#d9534f", "#f1b2ac", COLOR["mid"], "#a9c9f2", "#3f86d9"])
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#eaf3fe", "#b6d5f8", "#6aabf1", "#2370cd", "#0e3d7e"])
SEQ_RED = LinearSegmentedColormap.from_list(
    "seq_red", ["#fdf0ef", "#f8c9c4", "#ec8b82", "#c8332f", "#7a1a17"])
ORDINAL_BLUE = ["#84b9f3", "#257de0", "#0f4a96"]       # 3 pasos ordinales

SP = dict(D=r"$\mathit{Dunaliella}$", S=r"$\mathit{S.\ ruber}$",
          H=r"$\mathit{H.\ walsbyi}$")

MM = 1 / 25.4
WIDTH_2COL = 190 * MM     # doble columna Elsevier
WIDTH_15COL = 140 * MM
WIDTH_1COL = 90 * MM


def set_style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Inter", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.titleweight": "normal", "axes.titlelocation": "left",
        "axes.edgecolor": COLOR["ink2"], "axes.labelcolor": COLOR["ink"],
        "xtick.color": COLOR["ink2"], "ytick.color": COLOR["ink2"],
        "text.color": COLOR["ink"],
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": COLOR["grid"], "grid.linewidth": 0.5, "grid.linestyle": "-",
        "axes.axisbelow": True,
        "lines.linewidth": 1.4, "lines.solid_capstyle": "round",
        "legend.frameon": False, "legend.handlelength": 1.6,
        "figure.dpi": 150, "savefig.dpi": 600, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def panel_label(ax, letter, dx=-30, dy=4):
    """'(A)' fuera del área de datos, esquina superior izquierda."""
    ax.annotate(f"({letter})", xy=(0, 1), xycoords="axes fraction",
                xytext=(dx, dy), textcoords="offset points",
                fontsize=9, fontweight="bold", ha="left", va="bottom",
                color=COLOR["ink"])


def end_label(ax, x, y, text, dx=3, color=None, **kw):
    """Etiqueta directa al final de una serie (texto en tinta, no en color)."""
    ax.annotate(text, xy=(x, y), xytext=(dx, 0), textcoords="offset points",
                va="center", ha="left", fontsize=7,
                color=color or COLOR["ink"], **kw)


def fill_signed(ax, t, y, alpha=0.85):
    """Área positiva en azul, negativa en rojo; línea en tinta."""
    ax.fill_between(t, 0, y, where=y >= 0, color=COLOR["pos_tint"], lw=0,
                    interpolate=True)
    ax.fill_between(t, 0, y, where=y < 0, color=COLOR["neg_tint"], lw=0,
                    interpolate=True)
    ax.plot(t, y, color=COLOR["ink"], lw=0.9)
    ax.axhline(0, color=COLOR["ink2"], lw=0.6)


def regime_ribbon(ax, t, phases, labels=True):
    """Cinta de régimen: lista de (t0, t1, tipo) con tipo en
    {'syn','comp','neutral'}."""
    col = {"syn": COLOR["pos_tint"], "comp": COLOR["neg_tint"],
           "neutral": COLOR["neutral_tint"]}
    txt = {"syn": "Syntrophy", "comp": "Competition", "neutral": "Near-neutral"}
    for a, b, k in phases:
        ax.axvspan(a, b, color=col[k], lw=0)
        if labels and (b - a) > 0.08 * (t[-1] - t[0]):
            ax.text((a + b) / 2, 0.5, txt[k], ha="center", va="center",
                    fontsize=7, color=COLOR["ink"], transform=ax.get_xaxis_transform())
    ax.set_ylim(0, 1); ax.set_yticks([]); ax.grid(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="x", length=0, labelbottom=False)


def hairline(ax, x, **kw):
    ax.axvline(x, color=COLOR["ink2"], lw=0.6, ls=(0, (1, 1.5)), **kw)


def cell_text_color(rgba):
    r, g, b = rgba[:3]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "white" if lum < 0.5 else COLOR["ink"]
