# %% [markdown]
# # Tríada *Dunaliella*–*S. ruber*–*H. walsbyi* · análisis y figuras (v7)
# Cada celda calcula un experimento, dibuja su figura (etiquetas en inglés,
# formato doble columna Elsevier) y guarda en `resultados.json` las cifras
# que cita el manuscrito.
#
# | Archivo | Figura del manuscrito |
# |---|---|
# | fig1_dinamica_temporal | Fig. 3, dinámica de referencia |
# | fig9_ablaciones | Fig. 4, ablaciones |
# | fig3_mapa_regimen | Fig. 5, mapa de régimen |
# | fig6_mapa_bloom | Fig. 6, espacio del bloom |
# | fig5_mortalidad_vs_crecimiento | Fig. 7, dominancia |
# | fig8_prcc | Fig. 8, sensibilidad global |
# | fig12_campo_transicion | Fig. 9, calibración de campo |
# | fig13_diagrama_transicion | Fig. 10, diagrama de transición |
# | fig4, fig2, fig7, fig11, fig10 | Figs. S1–S5 |

# %%
import copy, json, os, time, itertools
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm, Normalize, BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy.stats import qmc, rankdata
from scipy.optimize import linprog

import sys
sys.path.insert(0, os.getcwd())   # model files live next to this notebook
import triada_model as tm
from triada_model import BASE_PARAMS, X0_DEFAULT, simulate, net_effect_S_on_H
from plot_style import (set_style, COLOR, SP, DIVERGING, DIVERGING_SOFT, SEQ_BLUE, SEQ_RED,
                        ORDINAL_BLUE, WIDTH_2COL, WIDTH_15COL, WIDTH_1COL,
                        panel_label, end_label, fill_signed, regime_ribbon,
                        hairline, cell_text_color)

set_style()
OUT = "CBsalidas"
os.makedirs(OUT, exist_ok=True)
RES = {}

def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(f"{OUT}/{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

def fmt_w(ws):
    return [(round(float(a), 1), round(float(b), 1)) for a, b in ws]

p0 = copy.deepcopy(BASE_PARAMS)
Y_S, Y_H = tm.yields(p0)
RES["Y_S"], RES["Y_H"], RES["D_dagger"] = Y_S, Y_H, tm.D_dagger(p0)
print(f"Y_S={Y_S:.3f}, Y_H={Y_H:.3f}")

# %% [markdown]
# ## Simulación de referencia y verificaciones

# %%
T = 350.0
t, X, QD, eta, Xk = net_effect_S_on_H(p0, T=T, dt=0.05)
reg = tm.regime(QD, X, p0)
s = tm.summary(t, X, QD, p0)
_, X2, _ = simulate(p0, T=T, dt=0.05, rtol=1e-10, atol=1e-13)
RES["conv_max_abs_diff"] = float(np.abs(X - X2).max())
RES["min_state"] = float(X.min())
RES["base"] = dict(
    comp_windows=fmt_w(s["comp_windows"]), frac_comp=s["frac_comp"],
    peak_nS=s["peak_nS"], day_peak_nS=s["day_peak_nS"],
    dominance_day=s["dominance_day"],
    crossings_nH_nS=[round(float(c), 1) for c in tm.crossings(t, X[:, 2], X[:, 1])],
    eta_neg_windows=fmt_w(tm.windows(t, eta < 0)),
    frac_eta_neg=float(np.mean(eta < 0)),
    agree_Q_eta=float(np.mean(np.sign(QD) == np.sign(eta))),
    max_xD=float(X[:, 4].max()), xG_final=float(X[-1, 3]),
    first_regime=s["first_regime"], t_first_comp=s["t_first_comp"],
    xG_at_first_comp=s["xG_at_first_comp"],
    sint_windows=fmt_w(tm.windows(t, reg == 1)),
)
c0, c1 = s["comp_windows"][0]
phases_t = [(0, c0), (c0, c1 + 5), (c1 + 5, T)]
RES["agree_by_phase"] = []
for a_, b_ in phases_t:
    m_ = (t >= a_) & (t < b_)
    RES["agree_by_phase"].append(dict(
        t0=round(float(a_), 1), t1=round(float(b_), 1),
        agree=float(np.mean(np.sign(QD[m_]) == np.sign(eta[m_]))),
        eta_mean=float(eta[m_].mean())))
print(json.dumps(RES["base"], indent=1)); print(RES["agree_by_phase"])

# %% [markdown]
# ## Figura de dinámica de referencia
# Cinta superior: régimen. (A) biomasas con cruces de dominancia.
# (B) metabolitos y umbral $G_c(x_D(t))$: la competencia empieza cuando
# $x_G$ cae bajo $G_c$. (C) flujo neto de DHA. (D) efecto neto realizado.

# %%
TV = 200.0
mv = t <= TV
tv, Xv = t[mv], X[mv]
nD, nS, nH, xG, xD, xM, N = Xv.T
Gc_t = tm.Gc(xD, p0)
onset = s["t_first_comp"]
phases = [(0, c0, "syn"), (c0, c1, "comp"), (c1, TV, "neutral")]

fig = plt.figure(figsize=(WIDTH_15COL, 7.0))
gs = fig.add_gridspec(5, 1, height_ratios=[0.16, 1, 1, 0.62, 0.62], hspace=0.32)
axR = fig.add_subplot(gs[0])
axA = fig.add_subplot(gs[1], sharex=axR)
axB = fig.add_subplot(gs[2], sharex=axR)
axC = fig.add_subplot(gs[3], sharex=axR)
axD = fig.add_subplot(gs[4], sharex=axR)
regime_ribbon(axR, tv, phases)
axR.set_xlim(0, TV)

for ax in (axA, axB, axC, axD):
    ax.axvspan(0, p0["t_bloom"], color=COLOR["bloom"], lw=0, zorder=0)
    hairline(ax, onset)
axD.text(p0["t_bloom"] / 2, 0.04, "nutrient\npulse", transform=axD.get_xaxis_transform(),
         ha="center", va="bottom", fontsize=6, color=COLOR["ink2"])

# (A)
for k, lab in [("nD", SP["D"] + " (r.u.)"), ("nS", SP["S"]), ("nH", SP["H"])]:
    j = dict(nD=0, nS=1, nH=2)[k]
    axA.plot(tv, Xv[:, j], color=COLOR[k], label=lab)
axA.set_yscale("log"); axA.set_ylim(1e-2, 2e2)
axA.set_ylabel("Density\n($10^9$ cells mL$^{-1}$)")
for c in tm.crossings(t, X[:, 2], X[:, 1]):
    if c <= TV:
        yc = np.interp(c, t, X[:, 1])
        axA.plot(c, yc, "o", ms=4, mfc="white", mec=COLOR["ink"], mew=0.8, zorder=5)
axA.annotate(f"{SP['S']} overtakes\n(day {RES['base']['crossings_nH_nS'][0]:.0f})",
             xy=(RES['base']['crossings_nH_nS'][0], np.interp(RES['base']['crossings_nH_nS'][0], t, X[:, 1])),
             xytext=(18, -22), textcoords="offset points", fontsize=6.5,
             arrowprops=dict(arrowstyle="-", lw=0.5, color=COLOR["ink2"]))
cx = RES["base"]["crossings_nH_nS"][1]
axA.annotate(f"{SP['H']} dominant\n(day {cx:.0f})", xy=(cx, np.interp(cx, t, X[:, 1])),
             xytext=(-70, 22), textcoords="offset points", fontsize=6.5,
             arrowprops=dict(arrowstyle="-", lw=0.5, color=COLOR["ink2"]))
axA.legend(loc="upper left", ncol=3, bbox_to_anchor=(0.08, 1.02))
panel_label(axA, "A")

# (B)
axB.plot(tv, xG, color=COLOR["xG"], label=r"Glycerol $x_G$")
axB.plot(tv, xD, color=COLOR["xD"], label=r"DHA $x_D$")
axB.plot(tv, xM, color=COLOR["xM"], ls=(0, (4, 1.5)), label=r"$x_M$")
axB.plot(tv, np.where(np.isfinite(Gc_t), Gc_t, np.nan), color=COLOR["ink"],
         lw=0.9, ls=(0, (2, 1.2)), label=r"Threshold $G_c(x_D)$")
axB.plot(onset, s["xG_at_first_comp"], "s", ms=4, mfc="white", mec=COLOR["ink"], mew=0.8, zorder=5)
axB.annotate(fr"$x_G$ falls below $G_c$" + f"\n(day {onset:.0f}, {s['xG_at_first_comp']:.1f} mM)",
             xy=(onset, s["xG_at_first_comp"]), xytext=(14, 10), textcoords="offset points",
             fontsize=6.5, arrowprops=dict(arrowstyle="-", lw=0.5, color=COLOR["ink2"]))
axB.set_yscale("log"); axB.set_ylim(1e-4, 2e3)
axB.set_ylabel("Concentration (mM)")
axB.legend(loc="upper right", ncol=2)
panel_label(axB, "B")

# (C)
fill_signed(axC, tv, QD[mv])
axC.set_yscale("symlog", linthresh=1e-3)
axC.set_ylabel(r"$Q_{\mathrm{DHA}}$" + "\n(mM d$^{-1}$)")
axC.text(0.995, 0.92, "net DHA producer", transform=axC.transAxes, ha="right",
         va="top", fontsize=6.5, color=COLOR["pos"])
axC.text(0.995, 0.06, "net DHA consumer", transform=axC.transAxes, ha="right",
         va="bottom", fontsize=6.5, color=COLOR["neg"])
panel_label(axC, "C")

# (D)
fill_signed(axD, tv, eta[mv])
axD.set_ylim(eta[mv].min() * 1.1, abs(eta[mv].min()) * 0.45)
axD.set_ylabel(r"$\eta_{S\to H}$" + "\n(d$^{-1}$)")
axD.text(0.995, 0.97, f"{SP['S']} benefits {SP['H']}", transform=axD.transAxes,
         ha="right", va="top", fontsize=6.5, color=COLOR["pos"])
axD.text(0.995, 0.06, f"{SP['S']} harms {SP['H']}", transform=axD.transAxes,
         ha="right", va="bottom", fontsize=6.5, color=COLOR["neg"])
axD.set_xlabel("Time (days)")
panel_label(axD, "D")
for ax in (axA, axB, axC):
    plt.setp(ax.get_xticklabels(), visible=False)
save(fig, "fig1_dinamica_temporal")

# %% [markdown]
# ## Figura de dominancia tardía (S1)

# %%
TL = 600.0
tL, XL, QL = simulate(p0, T=TL, dt=0.1)
dom = tm.late_dominance_day(tL, XL)
RES["dominance_day_600"] = float(dom)
fig, axes = plt.subplots(1, 2, figsize=(WIDTH_2COL, 2.4))
ax = axes[0]
ax.plot(tL, XL[:, 1], color=COLOR["nS"], label=SP["S"])
ax.plot(tL, XL[:, 2], color=COLOR["nH"], label=SP["H"])
for c in tm.crossings(tL, XL[:, 2], XL[:, 1]):
    hairline(ax, c)
    ax.text(c, 1.0, f" day {c:.0f}", transform=ax.get_xaxis_transform(),
            fontsize=6.5, va="top", color=COLOR["ink2"])
ax.set_yscale("log"); ax.set_xlabel("Time (days)")
ax.set_ylabel("Density ($10^9$ cells mL$^{-1}$)"); ax.legend(loc="lower left")
panel_label(ax, "A")
ax = axes[1]
ax.plot(tL, XL[:, 3], color=COLOR["xG"])
ax.axvspan(0, p0["t_bloom"], color=COLOR["bloom"], lw=0, zorder=0)
ax.set_yscale("log"); ax.set_xlabel("Time (days)"); ax.set_ylabel("Glycerol (mM)")
panel_label(ax, "B")
fig.tight_layout(w_pad=3)
save(fig, "fig2_dominancia_tardia")

# %% [markdown]
# ## Figura de mapa de régimen
# Color: flujo neto de DHA per cápita $q$ (escala symlog divergente).
# (A) $\rho=0$, (B) $\rho=0.3$ con región irreversible, (C) trayectoria.

# %%
gG = np.geomspace(1e-3, 20, 420); gD = np.linspace(0, 2.0, 420)
GG, DD = np.meshgrid(gG, gD)
norm_q = SymLogNorm(linthresh=1e-3, vmin=-0.6, vmax=0.6, base=10)

def draw_map(ax, p, show_lin=True):
    qv = tm.q_net_S(GG, DD, p)
    im = ax.pcolormesh(GG, DD, qv, cmap=DIVERGING_SOFT, norm=norm_q, shading="auto",
                       rasterized=True)
    gc = tm.Gc(gD, p)
    ax.plot(np.where(np.isfinite(gc), gc, np.nan), gD, color=COLOR["ink"], lw=1.3)
    if show_lin:
        gl = tm.Gc(gD, p, linear=True)
        ax.plot(gl, gD, color=COLOR["ink"], lw=0.9, ls=(0, (3, 1.5)))
    ax.set_xscale("log"); ax.set_xlim(1e-3, 20); ax.set_ylim(0, 2.05)
    ax.grid(False)
    return im

fig, axes = plt.subplots(1, 3, figsize=(WIDTH_2COL, 2.55), sharey=True)
im = draw_map(axes[0], p0)
axes[0].set_title(r"Complete repression, $\rho=0$")
axes[0].text(2e-3, 1.82, "competition", fontsize=7, color=COLOR["ink"], fontweight="bold")
axes[0].text(5.5, 0.12, "syntrophy", fontsize=7, color=COLOR["ink"], fontweight="bold", ha="center")
p_r = copy.deepcopy(p0); p_r["rho"] = 0.3
draw_map(axes[1], p_r)
xd = tm.D_dagger(p_r)
axes[1].axhline(xd, color=COLOR["ink"], lw=0.8, ls=(0, (1, 1.2)))
axes[1].fill_between([1e-3, 20], xd, 2.0, facecolor="none", hatch="////",
                     edgecolor=(0.35, 0.1, 0.1, 0.35), lw=0)
axes[1].text(2e-3, xd + 0.06, r"$x_D \geq x_D^{\dagger}$" + f" = {xd:.2f} mM: glycerol cannot\nrestore syntrophy",
             fontsize=6.5, color=COLOR["ink"], va="bottom",
             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
axes[1].set_title(r"Partial repression, $\rho=0.3$")
ax = axes[2]
draw_map(ax, p0, show_lin=False)
from matplotlib.collections import LineCollection
pts = np.column_stack([np.maximum(X[:, 3], 1e-3), X[:, 4]])
segs = np.stack([pts[:-1], pts[1:]], axis=1)
ax.plot(pts[:, 0], pts[:, 1], color=COLOR["ink"], lw=1.1)
for tt_a in (8, 24, 40, 60):
    ia = np.argmin(np.abs(t - tt_a))
    ax.annotate("", xy=pts[ia + 3], xytext=pts[ia], arrowprops=dict(arrowstyle="-|>", color=COLOR["ink"], lw=0.8, mutation_scale=8))
i_on = np.argmin(np.abs(t - onset)); i_b = np.argmin(np.abs(t - p0["t_bloom"]))
for i_, mk, lab in [(0, "o", "day 0"), (i_b, "^", "end of pulse"), (i_on, "s", "onset of\ncompetition")]:
    ax.plot(pts[i_, 0], pts[i_, 1], mk, ms=4.5, mfc="white", mec=COLOR["ink"], mew=0.9, zorder=6)
ax.annotate("day 0", xy=pts[0], xytext=(-30, -2), textcoords="offset points", fontsize=6.5)
ax.annotate("end of pulse", xy=pts[i_b], xytext=(-48, -16), textcoords="offset points", fontsize=6.5,
            arrowprops=dict(arrowstyle="-", lw=0.5, color=COLOR["ink2"]))
ax.annotate(f"onset of competition\n(day {onset:.0f})", xy=pts[i_on], xytext=(-100, -2),
            textcoords="offset points", fontsize=6.5,
            arrowprops=dict(arrowstyle="-", lw=0.5, color=COLOR["ink2"]))
ax.set_title("Reference trajectory")
for a_, l_ in zip(axes, "ABC"):
    a_.set_xlabel(r"Glycerol $x_G$ (mM)"); panel_label(a_, l_)
axes[0].set_ylabel(r"DHA $x_D$ (mM)")
cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.015)
cb.set_label("Per-capita net DHA flux $q$\n(mM d$^{-1}$ per $10^9$ cells mL$^{-1}$)", fontsize=7)
cb.outline.set_linewidth(0.4)
axes[0].legend(handles=[Line2D([], [], color=COLOR["ink"], lw=1.3, label=r"$G_c$ (saturating)"),
                        Line2D([], [], color=COLOR["ink"], lw=0.9, ls=(0, (3, 1.5)), label=r"$G_c^{\mathrm{lin}}$ (linear)")],
               loc="center left", fontsize=6.5)
save(fig, "fig3_mapa_regimen")
RES["D_dagger_rho03"] = tm.D_dagger(p_r)
RES["rho_min_for_Ddagger"] = p0["alpha_S"] * p0["qG_S"] / p0["qD_S"]

# %% [markdown]
# ## Elasticidades de $G_c$ (S2)

# %%
el_par = ["alpha_S", "qG_S", "qD_S", "K_DS", "K_GS", "K_I"]
el_lab = {"alpha_S": r"$\alpha_S$", "qG_S": r"$q_{G,S}$", "K_GS": r"$K_{G,S}$",
          "qD_S": r"$q_{D,S}$", "K_DS": r"$K_{D,S}$", "K_I": r"$K_I$"}
def elast(theta, xD_, p, h=1e-4):
    pu, pd = copy.deepcopy(p), copy.deepcopy(p)
    pu[theta] *= np.exp(h); pd[theta] *= np.exp(-h)
    return (np.log(tm.Gc(xD_, pu)) - np.log(tm.Gc(xD_, pd))) / (2 * h)
levels = [0.02, 0.1, 0.3]
E = np.array([[elast(th, d, p0) for th in el_par] for d in levels])
fig, ax = plt.subplots(figsize=(WIDTH_1COL * 1.25, 2.4))
y = np.arange(len(el_par))
for k, d in enumerate(levels):
    ax.plot(E[k], y + (k - 1) * 0.22, "o", ms=4.5, color=ORDINAL_BLUE[k],
            label=fr"$x_D$ = {d:g} mM", mec="white", mew=0.6)
for j in range(len(el_par)):
    ax.plot([E[:, j].min(), E[:, j].max()], [j, j], color=COLOR["grid"], lw=2.5, zorder=0)
ax.axvline(0, color=COLOR["ink2"], lw=0.6)
ax.set_yticks(y); ax.set_yticklabels([el_lab[x] for x in el_par])
ax.set_xlim(-1.15, 1.15); ax.invert_yaxis(); ax.grid(axis="x")
ax.set_xlabel(r"Elasticity $\partial\ln G_c/\partial\ln\theta$")
ax.legend(loc="center", fontsize=6.5)
save(fig, "fig4_elasticidades_Gc")
RES["elasticities_Gc"] = {f"xD={d}": dict(zip(el_par, np.round(E[k], 3).tolist())) for k, d in enumerate(levels)}

# %% [markdown]
# ## Dominancia: pérdidas celulares vs. crecimiento

# %%
r_mu = np.array([1.0, 2.0, 3.35, 5.0, 8.0])
r_m = np.array([0.7, 1.0, 1.4, 2.0, 3.0, 4.5, 6.7])
dom_map = np.full((len(r_m), len(r_mu)), np.nan)
for i, rm in enumerate(r_m):
    for j, ru in enumerate(r_mu):
        p = copy.deepcopy(p0); p["mu_max_S"] = ru * p0["mu_max_H"]; p["k_r14"] = rm * p0["k_r15"]
        tt, XX, _ = simulate(p, T=TL, dt=0.2)
        dom_map[i, j] = tm.late_dominance_day(tt, XX)
rr = np.linspace(0.8, 7, 32); dd = []
for r in rr:
    p = copy.deepcopy(p0); p["k_r14"] = r * p0["k_r15"]
    tt, XX, _ = simulate(p, T=TL, dt=0.2); dd.append(tm.late_dominance_day(tt, XX))
dd = np.array(dd)

fig, axes = plt.subplots(1, 2, figsize=(WIDTH_2COL, 2.7), gridspec_kw=dict(width_ratios=[1.1, 1]))
ax = axes[0]
normd = Normalize(0, TL)
for i in range(len(r_m)):
    for j in range(len(r_mu)):
        v = dom_map[i, j]
        if np.isnan(v):
            ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor="#f6f6f6", edgecolor="#d0d0d0",
                                   hatch="////", lw=0))
            ax.text(j, i, "never", ha="center", va="center", fontsize=6, color=COLOR["ink2"])
        else:
            rgba = SEQ_BLUE(normd(v))
            ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor=rgba, edgecolor="white", lw=1.0))
            ax.text(j, i, "always" if v == 0 else f"{v:.0f}", ha="center", va="center",
                    fontsize=6.5, color=cell_text_color(rgba))
jr = list(r_mu).index(3.35); ir = list(r_m).index(4.5)
ax.add_patch(Rectangle((jr - .5, ir - .5), 1, 1, fill=False, edgecolor=COLOR["ink"], lw=1.4))
ax.set_xlim(-.5, len(r_mu) - .5); ax.set_ylim(-.5, len(r_m) - .5); ax.grid(False)
ax.set_xticks(range(len(r_mu))); ax.set_xticklabels([f"{v:g}" for v in r_mu])
ax.set_yticks(range(len(r_m))); ax.set_yticklabels([f"{v:g}" for v in r_m])
ax.set_xlabel(r"Growth advantage of $\mathit{S.\ ruber}$, $\mu_{\max,S}/\mu_{\max,H}$")
ax.set_ylabel(r"Cell-loss ratio $k_{r_{14}}/k_{r_{15}}$")
sm = plt.cm.ScalarMappable(norm=normd, cmap=SEQ_BLUE)
cb = fig.colorbar(sm, ax=ax, fraction=0.05, pad=0.02); cb.outline.set_linewidth(0.4)
cb.set_label(f"Day from which {SP['H']} dominates", fontsize=7)
panel_label(ax, "A")
ax = axes[1]
thr = rr[np.isfinite(dd)].min()
ax.axvspan(rr.min(), thr, color=COLOR["neutral_tint"], lw=0)
ax.text((rr.min() + thr) / 2, 0.5, "never\ndominates", transform=ax.get_xaxis_transform(),
        ha="center", va="center", fontsize=6.3, color=COLOR["ink2"])
ax.plot(rr, dd, color=COLOR["nH"], lw=1.4)
ref = p0["k_r14"] / p0["k_r15"]
ax.plot(ref, np.interp(ref, rr, dd), "o", ms=5, mfc="white", mec=COLOR["ink"], mew=0.9, zorder=5)
ax.annotate(f"reference\n(day {RES['dominance_day_600']:.0f})", xy=(ref, np.interp(ref, rr, dd)),
            xytext=(8, 14), textcoords="offset points", fontsize=6.5)
ax.annotate(f"threshold ≈ {thr:.2f}", xy=(thr, np.nanmax(dd)), xytext=(6, 0),
            textcoords="offset points", fontsize=6.5, va="center")
ax.set_xlim(rr.min(), rr.max()); ax.set_ylim(0, 620)
ax.set_xlabel(r"Cell-loss ratio $k_{r_{14}}/k_{r_{15}}$")
ax.set_ylabel(f"Day of {SP['H']} dominance")
panel_label(ax, "B")
fig.tight_layout(w_pad=3)
save(fig, "fig5_mortalidad_vs_crecimiento")
RES["mortality_ratio_min_for_dominance"] = float(thr)
RES["dom_map"] = dict(r_m=r_m.tolist(), r_mu=r_mu.tolist(),
                      day=[[None if np.isnan(v) else round(float(v), 1) for v in row] for row in dom_map])
print(thr, RES["dom_map"]["day"])

# %% [markdown]
# ## Espacio del bloom

# %%
tb_grid = np.array([5, 10, 15, 20, 30, 45]); k1_grid = np.array([0.05, 0.10, 0.20, 0.40])
F_Q = np.zeros((len(k1_grid), len(tb_grid))); F_eta = np.zeros_like(F_Q)
for i, k1 in enumerate(k1_grid):
    for j, tb in enumerate(tb_grid):
        p = copy.deepcopy(p0); p["k_r1"] = k1; p["t_bloom"] = float(tb)
        tt, XX, QQ, ee, _ = net_effect_S_on_H(p, T=T, dt=0.1)
        F_Q[i, j] = 100 * np.mean(tm.regime(QQ, XX, p) == -1)
        F_eta[i, j] = 100 * np.mean(ee < 0)
fig, axes = plt.subplots(1, 2, figsize=(WIDTH_2COL, 2.5), sharey=True)
normp = Normalize(0, 100)
for ax, F, ttl, lab in [(axes[0], F_Q, r"Competition for DHA ($Q_{\mathrm{DHA}}<0$)", "A"),
                        (axes[1], F_eta, r"Net harm to $\mathit{H.\ walsbyi}$ ($\eta_{S\to H}<0$)", "B")]:
    for i in range(len(k1_grid)):
        for j in range(len(tb_grid)):
            rgba = SEQ_RED(normp(F[i, j]))
            ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor=rgba, edgecolor="white", lw=1.0))
            ax.text(j, i, f"{F[i, j]:.0f}", ha="center", va="center", fontsize=6.5, color=cell_text_color(rgba))
    ax.add_patch(Rectangle((list(tb_grid).index(15) - .5, list(k1_grid).index(0.10) - .5), 1, 1,
                           fill=False, edgecolor=COLOR["ink"], lw=1.4))
    ax.set_xlim(-.5, len(tb_grid) - .5); ax.set_ylim(-.5, len(k1_grid) - .5); ax.grid(False)
    ax.set_xticks(range(len(tb_grid))); ax.set_xticklabels(tb_grid)
    ax.set_xlabel(r"Bloom duration $t_{\mathrm{bloom}}$ (days)"); ax.set_title(ttl)
    panel_label(ax, lab)
axes[0].set_yticks(range(len(k1_grid))); axes[0].set_yticklabels(k1_grid)
axes[0].set_ylabel(r"Bloom intensity $k_{r_1}$")
sm = plt.cm.ScalarMappable(norm=normp, cmap=SEQ_RED)
cb = fig.colorbar(sm, ax=axes, fraction=0.03, pad=0.02); cb.outline.set_linewidth(0.4)
cb.set_label("% of the 350-day horizon", fontsize=7)
save(fig, "fig6_mapa_bloom")
RES["bloom_map"] = dict(t_bloom=tb_grid.tolist(), k_r1=k1_grid.tolist(),
                        pct_Q_comp=F_Q.round(1).tolist(), pct_eta_neg=F_eta.round(1).tolist())

# %% [markdown]
# ## Blooms recurrentes estocásticos (S3)

# %%
def random_schedule(rng, T, mean_bloom=15.0, mean_rest=25.0, cv=0.4):
    sig = np.sqrt(np.log(1 + cv**2)); sch, tc = [], 0.0
    while tc < T:
        b = rng.lognormal(np.log(mean_bloom) - sig**2 / 2, sig)
        r = rng.lognormal(np.log(mean_rest) - sig**2 / 2, sig)
        sch.append((tc, tc + b)); tc += b + r
    return sch
NREAL, TS = 100, 350.0
rng = np.random.default_rng(2026)
allS, allH, fcomp, domd = [], [], [], []
for k in range(NREAL):
    p = copy.deepcopy(p0); p["bloom_schedule"] = random_schedule(rng, TS)
    tt, XX, QQ = simulate(p, T=TS, dt=0.1)
    allS.append(XX[:, 1]); allH.append(XX[:, 2])
    fcomp.append(np.mean(tm.regime(QQ, XX, p) == -1)); domd.append(tm.late_dominance_day(tt, XX))
allS, allH, domd = np.array(allS), np.array(allH), np.array(domd)
fig, ax = plt.subplots(figsize=(WIDTH_15COL, 2.6))
for arr, k, lab in [(allS, "nS", SP["S"]), (allH, "nH", SP["H"])]:
    q05, q50, q95 = np.quantile(arr, [0.05, 0.5, 0.95], axis=0)
    ax.fill_between(tt, q05, q95, color=COLOR[k], alpha=0.18, lw=0)
    ax.plot(tt, q50, color=COLOR[k], label=lab + " (median, 5–95%)")
ax.set_yscale("log"); ax.set_xlabel("Time (days)"); ax.set_ylabel("Density ($10^9$ cells mL$^{-1}$)")
ax.legend(loc="lower right")
save(fig, "fig7_blooms_estocasticos")
RES["stochastic"] = dict(n=NREAL, frac_comp_median=float(np.median(fcomp)),
    frac_comp_range=[float(np.min(fcomp)), float(np.max(fcomp))],
    n_with_late_dominance=int(np.isfinite(domd).sum()))

# %% [markdown]
# ## Sensibilidad global (LHS + PRCC)

# %%
groups = [("Alga & bloom", ["k_r1", "t_bloom", "k_r3", "k_r4", "k_r16"]),
          (r"$\mathit{S.\ ruber}$", ["alpha_S", "K_GS", "K_DS", "K_I", "rho", "k_r14"]),
          (r"$\mathit{H.\ walsbyi}$", ["qG_H", "beta_H", "k_r15"]),
          ("Facilitation", ["k_r8"])]
uncertain = [u for _, g in groups for u in g]
NS = 400
U = qmc.LatinHypercube(d=len(uncertain), seed=11).random(NS)
F = 2.0 ** (2 * U - 1); j_rho = uncertain.index("rho")
outs = dict(frac_comp=[], t_first_comp=[], dominance_day=[], peak_nS=[])
t0 = time.time()
for k in range(NS):
    p = copy.deepcopy(p0)
    for j, (n_, f) in enumerate(zip(uncertain, F[k])):
        p[n_] = 0.4 * U[k, j] if n_ == "rho" else p0[n_] * f
    tt, XX, QQ = simulate(p, T=T, dt=0.1)
    rr_ = tm.regime(QQ, XX, p)
    outs["frac_comp"].append(np.mean(rr_ == -1))
    outs["t_first_comp"].append(tt[rr_ == -1][0] if np.any(rr_ == -1) else T + 50)
    d = tm.late_dominance_day(tt, XX); outs["dominance_day"].append(T + 50 if np.isnan(d) else d)
    outs["peak_nS"].append(XX[:, 1].max())
print(f"{NS} muestras en {time.time()-t0:.0f} s")

def prcc(Xs, y):
    R = np.column_stack([rankdata(c) for c in Xs.T]); ry = rankdata(y); res = []
    for j in range(R.shape[1]):
        A = np.column_stack([np.ones(len(ry)), np.delete(R, j, 1)])
        ex = R[:, j] - A @ np.linalg.lstsq(A, R[:, j], rcond=None)[0]
        ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
        res.append(np.corrcoef(ex, ey)[0, 1])
    return np.array(res)
logF = np.log(F); logF[:, j_rho] = U[:, j_rho]
P = {k: prcc(logF, np.array(v)) for k, v in outs.items()}
labels = {"k_r1": r"$k_{r_1}$ intensity", "t_bloom": r"$t_{\mathrm{bloom}}$ duration",
          "k_r3": r"$k_{r_3}$ glycerol release", "k_r4": r"$k_{r_4}$ DHA release",
          "k_r16": r"$k_{r_{16}}$ algal loss", "alpha_S": r"$\alpha_S$ excreted fraction",
          "K_GS": r"$K_{G,S}$", "K_DS": r"$K_{D,S}$", "K_I": r"$K_I$ repression",
          "rho": r"$\rho$ residual reuptake", "k_r14": r"$k_{r_{14}}$ cell loss",
          "qG_H": r"$q_{G,H}$ glycerol uptake", "beta_H": r"$\beta_H$", "k_r15": r"$k_{r_{15}}$ cell loss",
          "k_r8": r"$k_{r_8}$"}
cols = ["t_first_comp", "frac_comp", "dominance_day", "peak_nS"]
coltit = ["Onset of\ncompetition", "Time in\ncompetition", "Day of Hw\ndominance", r"Peak of $n_S$"]
Mx = np.array([P[c] for c in cols]).T
fig, ax = plt.subplots(figsize=(WIDTH_1COL * 1.45, 4.3))
normr = Normalize(-1, 1)
for i in range(len(uncertain)):
    for j in range(len(cols)):
        v = Mx[i, j]; rgba = DIVERGING(normr(v))
        ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor=rgba, edgecolor="white", lw=1.2))
        if abs(v) > 0.2:
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6.3, color=cell_text_color(rgba))
y0 = 0
for gname, g in groups:
    if y0 > 0:
        ax.axhline(y0 - .5, color=COLOR["ink"], lw=0.8)
    ax.plot([len(cols) - 0.4, len(cols) - 0.4], [y0 - .4, y0 + len(g) - .6], color=COLOR["ink2"], lw=0.8, clip_on=False)
    ax.text(len(cols) - 0.3, y0 + (len(g) - 1) / 2, gname, rotation=270 if len(g) > 1 else 0, ha="left", va="center",
            fontsize=6.8, transform=ax.transData, clip_on=False)
    y0 += len(g)
ax.set_xlim(-.5, len(cols) - .5); ax.set_ylim(len(uncertain) - .5, -.5); ax.grid(False)
ax.set_xticks(range(len(cols))); ax.set_xticklabels(coltit, fontsize=6.8)
ax.xaxis.tick_top(); ax.tick_params(length=0)
ax.set_yticks(range(len(uncertain))); ax.set_yticklabels([labels[u] for u in uncertain], fontsize=6.8)
ax.tick_params(axis="y", pad=2)
for sp_ in ax.spines.values(): sp_.set_visible(False)
ax.yaxis.set_label_position("right")
sm = plt.cm.ScalarMappable(norm=normr, cmap=DIVERGING)
cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.035, pad=0.03)
cb.set_label("PRCC (values shown where |PRCC| > 0.2)", fontsize=7); cb.outline.set_linewidth(0.4)
save(fig, "fig8_prcc")
RES["prcc"] = {k: dict(zip(uncertain, np.round(v, 3).tolist())) for k, v in P.items()}
RES["global_outputs"] = {k: dict(median=float(np.median(v)), q05=float(np.quantile(v, .05)),
                                 q95=float(np.quantile(v, .95))) for k, v in outs.items()}

# %% [markdown]
# ## Ablaciones estructurales

# %%
scen = {"Reference": {},
        r"No repression ($\rho=1$)": dict(rho=1.0),
        r"Partial repression ($\rho=0.3$)": dict(rho=0.3),
        r"No algal DHA ($k_{r_4}=0$)": dict(k_r4=0.0),
        r"High excretion ($\alpha_S=0.20$)": dict(alpha_S=0.20),
        r"Hw co-consumption ($k_{r_9}=0.05$)": dict(k_r9=0.05),
        r"No $x_M$ loop": dict(k_r8=0.0, beta_H=0.0),
        "Linearized uptake": "linear"}
abl = {}
for name, mod in scen.items():
    p = copy.deepcopy(p0); lin = mod == "linear"
    if not lin: p.update(mod)
    tt, XX, QQ, ee, _ = net_effect_S_on_H(p, T=T, dt=0.1, linear=lin)
    rg = tm.regime(QQ, XX, p, lin)
    abl[name] = dict(frac_comp=100 * np.mean(rg == -1),
                     t_first_comp=float(tt[rg == -1][0]) if np.any(rg == -1) else np.nan,
                     first_regime=float(rg[rg != 0][0]),
                     frac_eta_neg=100 * np.mean(ee < 0),
                     agree=100 * np.mean(np.sign(QQ) == np.sign(ee)),
                     dominance=tm.late_dominance_day(tt, XX))
names = list(abl)
fig, axes = plt.subplots(1, 3, figsize=(WIDTH_2COL, 2.6), sharey=True)
for ax, key, ttl, lab, unit in [(axes[0], "t_first_comp", "Onset of competition", "A", "day"),
                                (axes[1], "frac_comp", "Time in competition", "B", "%"),
                                (axes[2], "dominance", f"{SP['H']} dominance", "C", "day")]:
    ref = abl["Reference"][key]
    ax.axvline(ref, color=COLOR["ink2"], lw=0.8)
    for i_, n_ in enumerate(names):
        v = abl[n_][key]
        if n_ == "Reference":
            ax.plot(v, i_, "D", ms=5, color=COLOR["ink"], zorder=5)
        elif v is None or np.isnan(v):
            ax.text(ref, i_, "  does not occur", va="center", fontsize=6.5, color=COLOR["ink2"])
            continue
        else:
            ax.plot([ref, v], [i_, i_], color="#9c9c9c", lw=1.2, zorder=2)
            ax.plot(v, i_, "o", ms=5, color=COLOR["pos"] if v > ref else COLOR["neg"],
                    mec="white", mew=0.6, zorder=5)
        ax.annotate(f"{v:.0f}" if unit == "day" else f"{v:.1f}", xy=(v, i_), xytext=(0, 5),
                    textcoords="offset points", ha="center", fontsize=6, color=COLOR["ink"])
    ax.set_title(ttl, loc="center", pad=10); ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    ax.set_xlabel("days" if unit == "day" else "% of horizon")
    ax.margins(x=0.15); panel_label(ax, lab, dx=-8, dy=10)
axes[0].set_yticks(range(len(names))); axes[0].set_yticklabels(names); axes[0].invert_yaxis()
axes[0].set_ylim(len(names) - .4, -.7)
fig.tight_layout(w_pad=1.5)
save(fig, "fig9_ablaciones")
RES["ablations"] = {n: {k: (None if (isinstance(v, float) and np.isnan(v)) else round(float(v), 1))
                        for k, v in d.items()} for n, d in abl.items()}
print(json.dumps(RES["ablations"], indent=1))

# %% [markdown]
# ## Destino del sustrato (S4)

# %%
dtc = t[1] - t[0]
V = [tm.rates(x, p0, False, tt_) for x, tt_ in zip(X, t)]
fl = {f"Assimilated by {SP['S']}": np.array([v["v5"] + v["v6"] + v["v8"] for v in V]),
      f"Assimilated by {SP['H']}": np.array([2 * v["v9"] + v["v10"] + v["v11"] for v in V]),
      "Washed out": np.array([v["v17"] + v["v18"] + v["v19"] for v in V])}
cum = {k: np.cumsum(v) * dtc for k, v in fl.items()}; tot = sum(cum.values())
cols_f = [COLOR["nS"], COLOR["nH"], "#b5b5b5"]
fig, axes = plt.subplots(1, 2, figsize=(WIDTH_2COL, 2.4))
m2 = t <= 200
axes[0].stackplot(t[m2], *[v[m2] for v in fl.values()], colors=cols_f, labels=list(fl),
                  edgecolor="white", linewidth=0.4)
axes[0].set_xlabel("Time (days)"); axes[0].set_ylabel("Flux (mM C$_3$ d$^{-1}$)")
axes[0].legend(loc="upper right"); panel_label(axes[0], "A")
for (k, v), c in zip(cum.items(), cols_f):
    sh = 100 * v / np.maximum(tot, 1e-12)
    axes[1].plot(t, sh, color=c)
    end_label(axes[1], t[-1], sh[-1], f"{sh[-1]:.1f}%")
axes[1].set_xlabel("Time (days)"); axes[1].set_ylabel("Cumulative share (%)")
axes[1].set_xlim(0, T * 1.08); panel_label(axes[1], "B")
fig.tight_layout(w_pad=3)
save(fig, "fig10_destino_sustrato")
RES["substrate_fate_final_pct"] = {k.replace(SP["S"], "S. ruber").replace(SP["H"], "H. walsbyi"):
                                   round(float(100 * v[-1] / tot[-1]), 1) for k, v in cum.items()}
RES["biomass_auc"] = dict(S=float(np.trapezoid(X[:, 1], t)), H=float(np.trapezoid(X[:, 2], t)))

# %% [markdown]
# ## Pulso de mortalidad (S5)

# %%
tb_, Xb_, _ = simulate(p0, T=TL, dt=0.1)
res_p = {"No pulse": float(tm.late_dominance_day(tb_, Xb_))}
fig, axes = plt.subplots(1, 2, figsize=(WIDTH_2COL, 2.4), sharey=True)
for ax, (key, idx, lab) in zip(axes, [("Pulse on S. ruber", 1, "A"), ("Pulse on H. walsbyi", 2, "B")]):
    tp, Xp, _ = simulate(p0, T=TL, dt=0.1, pulses=[(40.0, idx, 0.9)])
    res_p[key] = float(tm.late_dominance_day(tp, Xp))
    for X_, ls in [(Xb_, "-"), (Xp, (0, (3, 1.5)))]:
        ax.plot(tb_, X_[:, 1], color=COLOR["nS"], ls=ls, lw=1.2)
        ax.plot(tb_, X_[:, 2], color=COLOR["nH"], ls=ls, lw=1.2)
    hairline(ax, 40)
    for d_, lsx in [(res_p["No pulse"], "-"), (res_p[key], (0, (3, 1.5)))]:
        ax.plot(d_, np.interp(d_, tb_, (Xb_ if lsx == "-" else Xp)[:, 2]), "o", ms=4,
                mfc="white", mec=COLOR["ink"], mew=0.8, zorder=5)
    shift = res_p[key] - res_p["No pulse"]
    ax.set_title(f"90% loss of {SP['S'] if idx == 1 else SP['H']} on day 40: dominance {shift:+.0f} days")
    ax.set_yscale("log"); ax.set_xlabel("Time (days)"); panel_label(ax, lab)
axes[0].set_ylabel("Density ($10^9$ cells mL$^{-1}$)")
axes[1].legend(handles=[Line2D([], [], color=COLOR["nS"], label=SP["S"]),
                        Line2D([], [], color=COLOR["nH"], label=SP["H"]),
                        Line2D([], [], color=COLOR["ink2"], label="no pulse"),
                        Line2D([], [], color=COLOR["ink2"], ls=(0, (3, 1.5)), label="with pulse")],
               loc="lower left", ncol=2)
fig.tight_layout(w_pad=2)
save(fig, "fig11_pulso")
RES["pulse_dominance_day"] = res_p
print(res_p)

# %% [markdown]
# ## Retículo de organizaciones eco-metabólicas

# %%
SPECIES = ["N", "nD", "nS", "nH", "xG", "xD", "xM"]
def network(p, bloom=True, drop=()):
    rx = {"r1": ({}, {"N": 1}), "r2": ({"nD": 1, "N": 1}, {"nD": 2}),
          "r3": ({"nD": 1}, {"nD": 1, "xG": 1}), "r4": ({"nD": 1}, {"nD": 1, "xD": 1}),
          "r5": ({"nS": 1, "xG": 1}, {"nS": 1 + Y_S}), "r6": ({"nS": 1, "xD": 1}, {"nS": 1 + Y_S}),
          "r7": ({"nS": 1, "xG": 1}, {"nS": 1, "xD": 1}), "r8": ({"nS": 1, "xM": 1}, {"nS": 1 + Y_S}),
          "r9": ({"nH": 1, "xG": 1, "xD": 1}, {"nH": 1 + 2 * Y_H}),
          "r10": ({"nH": 1, "xG": 1}, {"nH": 1 + Y_H}), "r11": ({"nH": 1, "xD": 1}, {"nH": 1 + Y_H}),
          "r12": ({"nH": 1, "xD": 1}, {"nH": 1, "xM": 1}), "r13": ({"nH": 1, "xG": 1}, {"nH": 1, "xM": 1}),
          "r14": ({"nS": 1}, {}), "r15": ({"nH": 1}, {}), "r16": ({"nD": 1}, {}),
          "r17": ({"xG": 1}, {}), "r18": ({"xD": 1}, {}), "r19": ({"xM": 1}, {})}
    active = {"r1": p["k_r1"] if bloom else 0, "r4": p["k_r4"], "r8": p["k_r8"], "r9": p["k_r9"],
              "r10": p["qG_H"] * (1 - p["beta_H"]), "r12": p["beta_H"], "r13": p["beta_H"] * p["qG_H"]}
    return {k: v for k, v in rx.items() if active.get(k, 1) > 0 and k not in drop}
def is_closed(A, rx):
    return all(set(b) <= A for a, b in rx.values() if set(a) <= A)
def is_self_maintaining(A, rx):
    sup = [(a, b) for a, b in rx.values() if set(a) <= A]
    if not sup: return True
    sp = sorted(A)
    S_A = np.array([[b.get(x, 0) - a.get(x, 0) for a, b in sup] for x in sp])
    lp = linprog(np.zeros(len(sup)), A_ub=-S_A, b_ub=np.zeros(len(sp)),
                 bounds=[(1, None)] * len(sup), method="highs")
    return lp.status == 0
def organizations(rx):
    return [[x for x in SPECIES if x in set(c)] for k in range(len(SPECIES) + 1)
            for c in itertools.combinations(SPECIES, k)
            if is_closed(set(c), rx) and is_self_maintaining(set(c), rx)]
RES["organizations"] = {
    "bloom_reference": organizations(network(p0, True)),
    "bloom_no_r4_no_Hw_glycerol": organizations(network(p0, True, drop=("r4", "r10", "r13"))),
    "post_bloom": organizations(network(p0, False))}
for k, v in RES["organizations"].items():
    print(k, v)


# %% [markdown]
# ## Escenario de campo (µM) y criterio de transición
# Calibración de campo (`tm.field_scenario`): concentraciones y constantes de
# semisaturación ×1/400 (Oren 1993), aporte algal ajustado a densidades de
# 10^7–10^8 cél/mL (Oren 2016). Se compara la referencia de campo con un caso
# de mayor liberación algal de DHA (k_r4 ×10), y se valida el índice
# Π = x̄/X_c como condición necesaria de la transición.

# %%
pF, xF = tm.field_scenario()
pT = copy.deepcopy(pF); pT["k_r4"] *= 10
TF = 120.0
def field_run(p, x0):
    t_, X_, Q_ = simulate(p, T=TF, dt=0.02, x0=x0)
    r_ = tm.regime(Q_, X_, p)
    return t_, X_, Q_, r_, tm.dha_threshold(X_[:, 3], p), tm.dha_ceiling(X_, p), tm.transition_index(X_, p)
runsF = {"ref": field_run(pF, xF), "trans": field_run(pT, xF)}
def fstats(k, p):
    t_, X_, Q_, r_, xc, xb, Pi = runsF[k]
    on = float(t_[r_ == -1][0]) if np.any(r_ == -1) else None
    tP = float(t_[Pi >= 1][0]) if np.any(Pi >= 1) else None
    return dict(peak_nS_cells_mL=float(X_[:, 1].max() * 1e9), peak_nH_cells_mL=float(X_[:, 2].max() * 1e9),
                xG_max_uM=float(1e3 * X_[:, 3].max()), xD_max_uM=float(1e3 * X_[:, 4].max()),
                max_Pi=float(np.nanmax(np.where(np.isfinite(Pi), Pi, np.nan))) if np.any(np.isfinite(Pi)) else None,
                max_Lambda=float(np.nanmax(tm.dha_supply_ratio(X_, p))),
                first_Pi_ge_1=tP, onset=on,
                xG_at_onset_uM=float(1e3 * X_[r_ == -1][0, 3]) if on is not None else None,
                comp_windows=fmt_w(tm.windows(t_, r_ == -1)))
RES["field"] = dict(scale=tm.FIELD_SCALE, supply=tm.FIELD_SUPPLY,
                    K_GS_uM=1e3 * pF["K_GS"], K_I_uM=1e3 * pF["K_I"], K_DH_uM=1e3 * pF["K_DH"],
                    xG0_uM=1e3 * xF[3], reference=fstats("ref", pF), high_algal_DHA=fstats("trans", pT))
print(json.dumps(RES["field"], indent=1))

# Shows: fig12_campo_transicion.png: Field scenario, two columns (reference; algal DHA x10), rows densities, metabolites with DHA threshold and ceiling, transition index; reference never reaches Pi=1, x10 case crosses it before competition.
# Methods: fig12_campo_transicion.png
# 1. Field calibration: concentrations and half-saturation constants x1/400 (mM to µM), algal supply x10 after rescaling.
# 2. Two runs of 120 d: reference, and algal DHA release k_r4 x10.
# 3. Regime from the sign of Q_DHA with a 2% neutral band; DHA threshold X_c from the closed form; ceiling from Lambda.
# 4. Transition index Pi = ceiling / threshold, log scale; line at Pi = 1.
fig, axes = plt.subplots(3, 2, figsize=(WIDTH_2COL, 6.2), sharex=True,
                         gridspec_kw=dict(height_ratios=[1, 1, 0.8], hspace=0.22, wspace=0.28))
for j, (k, ttl) in enumerate([("ref", "Field reference"), ("trans", r"Algal DHA release $\times$10")]):
    t_, X_, Q_, r_, xc, xb, Pi = runsF[k]
    for i_ in range(3):
        ax = axes[i_, j]
        ax.axvspan(0, pF["t_bloom"], color=COLOR["bloom"], lw=0, zorder=0)
        for a_, b_ in tm.windows(t_, r_ == -1):
            ax.axvspan(a_, b_, color=COLOR["neg_tint"], lw=0, zorder=0)
    ax = axes[0, j]
    ax.plot(t_, X_[:, 1] * 1e9, color=COLOR["nS"], label=SP["S"])
    ax.plot(t_, X_[:, 2] * 1e9, color=COLOR["nH"], label=SP["H"])
    ax.set_yscale("log"); ax.set_ylim(5e6, 1e9); ax.set_title(ttl)
    if j == 0: ax.set_ylabel("Density (cells mL$^{-1}$)"); ax.legend(loc="upper left", ncol=2)
    ax = axes[1, j]
    ax.plot(t_, 1e3 * X_[:, 3], color=COLOR["xG"], label=r"Glycerol $x_G$")
    ax.plot(t_, 1e3 * X_[:, 4], color=COLOR["xD"], label=r"DHA $x_D$")
    ax.plot(t_, 1e3 * np.where(np.isfinite(xc), xc, np.nan), color=COLOR["ink"], lw=0.9, ls=(0, (3, 1.5)),
            label=r"Threshold $X_c(x_G)$")
    ax.plot(t_, 1e3 * np.where(np.isfinite(xb), xb, np.nan), color=COLOR["ink2"], lw=0.9, ls=(0, (1, 1.2)),
            label=r"Ceiling $\bar x_D$")
    ax.set_yscale("log"); ax.set_ylim(1e-2, 1e3)
    if j == 0: ax.set_ylabel(r"Concentration ($\mu$M)"); ax.legend(loc="upper right", ncol=2, fontsize=6.5)
    ax = axes[2, j]
    Piv = np.where(np.isfinite(Pi), Pi, 1e3)
    ax.plot(t_, Piv, color=COLOR["ink"], lw=1.1)
    ax.axhline(1, color=COLOR["neg"], lw=0.8)
    ax.set_yscale("log"); ax.set_ylim(1e-3, 1e3); ax.set_xlabel("Time (days)")
    if j == 0: ax.set_ylabel(r"Transition index $\Pi$")
    tP = RES["field"]["reference" if k == "ref" else "high_algal_DHA"]["first_Pi_ge_1"]
    on = RES["field"]["reference" if k == "ref" else "high_algal_DHA"]["onset"]
    txt = (r"$\Pi<1$ throughout: syntrophy persists" if tP is None else
           fr"$\Pi\geq1$ on day {tP:.1f}; competition from day {on:.1f}")
    ax.text(0.98, 0.92, txt, transform=ax.transAxes, ha="right", va="top", fontsize=6.5)
for a_, l_ in zip(axes.T.flatten(), "ABCDEF"):
    panel_label(a_, l_)
fig.align_ylabels(axes[:, 0])
save(fig, "fig12_campo_transicion")

# %%
# Diagrama de regímenes de campo: k_r4 x q_DH
f4g = np.geomspace(0.5, 20, 11); fqg = np.geomspace(0.05, 2, 11)
ON = np.full((len(fqg), len(f4g)), np.nan); PImax = np.zeros_like(ON)
pairs = []
for i_, fq in enumerate(fqg):
    for j_, f4 in enumerate(f4g):
        p = copy.deepcopy(pF); p["k_r4"] *= f4; p["qD_H"] *= fq
        t_, X_, Q_ = simulate(p, T=TF, dt=0.05, x0=xF); r_ = tm.regime(Q_, X_, p)
        Pi = tm.transition_index(X_, p)
        PImax[i_, j_] = np.nanmax(np.where(np.isfinite(Pi), Pi, 1e6))
        if np.any(r_ == -1):
            ON[i_, j_] = t_[r_ == -1][0]
        tP = t_[Pi >= 1][0] if np.any(Pi >= 1) else np.nan
        pairs.append((tP, ON[i_, j_]))
pairs = np.array(pairs)
nec = bool(np.all(np.isnan(pairs[:, 1]) | (~np.isnan(pairs[:, 0]) & (pairs[:, 0] <= pairs[:, 1] + 0.05))))
withon = ~np.isnan(pairs[:, 1])
RES["field_grid"] = dict(n=int(len(pairs)), n_transition=int(withon.sum()),
    n_Pi_without_transition=int(np.sum(np.isnan(pairs[:, 1]) & ~np.isnan(pairs[:, 0]))),
    necessity_holds=nec,
    lag_median=float(np.median(pairs[withon, 1] - pairs[withon, 0])),
    lag_max=float(np.max(pairs[withon, 1] - pairs[withon, 0])))
print(RES["field_grid"])

# Shows: fig13_diagrama_transicion.png: Field regime diagram, algal DHA release across, H. walsbyi DHA uptake capacity up, onset day or no transition; transitions lie where max Pi exceeds 1.
# Methods: fig13_diagrama_transicion.png
# 1. Field calibration; 11 x 11 grid of multipliers on k_r4 (0.5-20) and q_D,H (0.05-2), log spaced, 120-d runs.
# 2. Onset = first day with Q_DHA < 0 beyond the 2% neutral band; blank = no transition.
# 3. Contour: maximum over time of Pi = 1.
# 4. Right panel: first day with Pi >= 1 against onset for every run with a transition; dashed line 1:1.
fig, axes = plt.subplots(1, 2, figsize=(WIDTH_2COL, 2.9), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.35))
ax = axes[0]
Xg, Yg = np.meshgrid(f4g, fqg)
onm = np.ma.masked_invalid(ON)
pc = ax.pcolormesh(Xg, Yg, onm, cmap=SEQ_RED.reversed(), shading="nearest", vmin=0, vmax=40)
ax.pcolormesh(Xg, Yg, np.ma.masked_where(~np.isnan(ON), np.ones_like(ON)), cmap=plt.matplotlib.colors.ListedColormap([COLOR["pos_tint"]]), shading="nearest")
cs = ax.contour(Xg, Yg, PImax, levels=[1], colors=COLOR["ink"], linewidths=1.2)
ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(False)
ax.plot(1, 1, "o", ms=5, mfc="white", mec=COLOR["ink"], mew=0.9, zorder=6)
ax.plot(10, 1, "s", ms=5, mfc="white", mec=COLOR["ink"], mew=0.9, zorder=6)
ax.text(0.6, 1.4, "persistent\nsyntrophy", fontsize=7, color=COLOR["pos"], va="bottom")
ax.text(9, 0.065, "syntrophy\n→ competition", fontsize=7, color=COLOR["ink"], ha="center")
ax.set_xlabel(r"Algal DHA release (× $k_{r_4}$)")
ax.set_ylabel(r"$\mathit{H.\ walsbyi}$ DHA uptake capacity (× $q_{D,H}$)")
cb = fig.colorbar(pc, ax=ax, fraction=0.05, pad=0.02); cb.outline.set_linewidth(0.4)
cb.set_label("Onset of competition (day)", fontsize=7)
panel_label(ax, "A")
ax = axes[1]
ax.plot(pairs[withon, 0], pairs[withon, 1], "o", ms=4, color=COLOR["neg"], mec="white", mew=0.5)
lim = [0, max(5, np.nanmax(pairs[withon, 1]) * 1.05)]
ax.plot(lim, lim, color=COLOR["ink2"], lw=0.8, ls=(0, (3, 1.5)))
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel(r"First day with $\Pi\geq1$"); ax.set_ylabel("Onset of competition (day)")
ax.text(0.04, 0.96, f"{int(withon.sum())} transitions in {len(pairs)} runs;\nnone before $\\Pi\\geq1$",
        transform=ax.transAxes, va="top", fontsize=6.5)
panel_label(ax, "B")
save(fig, "fig13_diagrama_transicion")

# %%
# El mismo criterio en el escenario de cocultivo (mM)
PiL = tm.transition_index(X, p0)
LamL = tm.dha_supply_ratio(X, p0)
iL = int(np.argmax(reg == -1))
RES["lab_criterion"] = dict(Lambda_at_onset=float(LamL[iL]), Pi_at_onset=float(PiL[iL]) if np.isfinite(PiL[iL]) else "inf",
                            frac_time_Lambda_ge_1_before_onset=float(np.mean(LamL[:iL] >= 1)))
print(RES["lab_criterion"])

# %% [markdown]
# ## Contraste de parámetros con datos de campo
# (i) Producción de glicerol de la calibración de campo frente a la capacidad de
# captación comunitaria medida en Eilat (193–303 nmol L⁻¹ h⁻¹ = 4.6–7.3 µM d⁻¹;
# Oren 1993) y glicerol medio frente a K_t+S_n = 0.76–1.4 µM.
# (ii) Pérdidas celulares en el intervalo de lisis viral comunitaria
# 0.006–0.02 d⁻¹ (Guixa-Boixareu et al. 1996).

# %%
pf, x0f = tm.field_scenario()
tf_, Xf_, _ = simulate(pf, T=120, dt=0.05, x0=x0f)
prod = pf["k_r3"] * Xf_[:, 0] * 1000          # µM d⁻¹
RES["field_glycerol_check"] = dict(
    production_day0_uM_d=float(prod[0]), production_mean_uM_d=float(prod.mean()),
    production_max_uM_d=float(prod.max()), xG_mean_uM=float(Xf_[:, 3].mean() * 1000),
    xG_median_uM=float(np.median(Xf_[:, 3]) * 1000))
lb = {}
for k14, k15 in [(0.045, 0.010), (0.020, 0.010), (0.020, 0.006)]:
    for lab in ("coculture", "field"):
        pp = copy.deepcopy(p0); pp["k_r14"], pp["k_r15"] = k14, k15
        xx0 = None
        if lab == "field":
            pp, xx0 = tm.field_scenario(pp)
        tt, XX, QQ = simulate(pp, T=400, dt=0.05, x0=xx0)
        ss = tm.summary(tt, XX, QQ, pp)
        lb[f"{lab}_k14={k14}_k15={k15}"] = dict(
            comp_windows=fmt_w(ss["comp_windows"]),
            dominance_day=None if not np.isfinite(ss["dominance_day"]) else float(ss["dominance_day"]))
RES["loss_bounds"] = lb
print(json.dumps(RES["field_glycerol_check"], indent=1)); print(json.dumps(lb, indent=1))

# %%
with open(f"{OUT}/resultados.json", "w") as fh:
    json.dump(RES, fh, indent=1, default=float)
print("Listo:", OUT)
