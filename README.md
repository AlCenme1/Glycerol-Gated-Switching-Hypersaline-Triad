# Glycerol-gated switching between syntrophy and competition in a hypersaline microbial triad

Code and results for the manuscript

> Centeno-Mejía, A. A. and Baldera-Moreno, Y. *Glycerol-gated switching between syntrophy and competition in a hypersaline microbial triad: a mechanistic model.* Submitted to *Journal of Theoretical Biology*.

The model describes the carbon chain of saltern crystallizer ponds. The alga *Dunaliella* releases glycerol, the bacterium *Salinibacter ruber* takes it up and excretes dihydroxyacetone (DHA), and the archaeon *Haloquadratum walsbyi* consumes the DHA. When glycerol becomes scarce, *S. ruber* takes DHA back up and competes with *H. walsbyi*. The model is a system of seven ordinary differential equations derived from an explicit reaction network (19 reactions), analysed under a millimolar co-culture calibration and a micromolar field calibration.

## Contents

| Path | Content |
|---|---|
| `code/triada_model.py` | Model: parameters, kinetics, right-hand side, integration (LSODA), regime classification, switching surface $G_c$, DHA threshold $X_c$, supply ratio $\Lambda$, DHA ceiling $\bar x_D$, transition index $\Pi$, field calibration (`field_scenario`) |
| `code/plot_style.py` | Figure style (palette, sizes, panel labels) |
| `code/analisis_triada.ipynb` | Notebook that runs every experiment, draws every figure and writes every number cited in the manuscript |
| `code/analisis_triada.py` | The same notebook as a plain-text (jupytext percent) source |
| `code/CBsalidas/` | Figures (PDF and PNG) and `resultados.json`, as produced by the notebook |

## Figures

| Manuscript | File in `code/CBsalidas/` |
|---|---|
| Fig. 3, reference dynamics (co-culture) | `fig1_dinamica_temporal` |
| Fig. 4, ablations | `fig9_ablaciones` |
| Fig. 5, regime map and irreversible region | `fig3_mapa_regimen` |
| Fig. 6, bloom intensity and duration | `fig6_mapa_bloom` |
| Fig. 7, dominance versus cell loss and growth | `fig5_mortalidad_vs_crecimiento` |
| Fig. 8, global sensitivity (PRCC) | `fig8_prcc` |
| Fig. 9, field calibration and transition index | `fig12_campo_transicion` |
| Fig. 10, regime diagram of the field calibration | `fig13_diagrama_transicion` |
| Fig. S1, elasticities of $G_c$ | `fig4_elasticidades_Gc` |
| Fig. S2, late dominance | `fig2_dominancia_tardia` |
| Fig. S3, stochastic blooms | `fig7_blooms_estocasticos` |
| Fig. S4, mortality pulse | `fig11_pulso` |
| Fig. S5, substrate fate | `fig10_destino_sustrato` |

Figures 1 (reaction network) and 2 (organization lattice) are drawn in TikZ in the manuscript; the lattice itself is computed in the notebook (linear programming, section "Retículo de organizaciones eco-metabólicas").

## Running

Requirements: Python 3.10 or later and the packages in `requirements.txt`.

```bash
pip install -r requirements.txt
```

Open `code/analisis_triada.ipynb` in Jupyter (the notebook must be run from the `code/` folder, where it finds the model files) and run all cells. A full run takes about one minute on a laptop and rewrites `code/CBsalidas/`.

Minimal use of the model from a notebook cell:

```python
import triada_model as tm

p = tm.BASE_PARAMS                       # co-culture calibration (mM)
t, X, QD = tm.simulate(p, T=350)         # X columns: nD, nS, nH, xG, xD, xM, N
print(tm.summary(t, X, QD, p)["comp_windows"])

pf, x0f = tm.field_scenario()            # field calibration (µM scale)
t, X, QD = tm.simulate(pf, T=120, x0=x0f)
print(tm.transition_index(X, pf).max())
```

## Units

Densities of *S. ruber* and *H. walsbyi* in $10^9$ cells mL$^{-1}$; glycerol, DHA and the archaeal metabolite in mM; *Dunaliella* and nutrient in relative units; time in days. The field calibration multiplies concentrations and half-saturation constants by $c = 1/400$ and the algal release constants by $c\,m$ with $m = 10$ (see the manuscript, Section 4, "Two calibrations").

## Parameters

`BASE_PARAMS` in `code/triada_model.py` holds the co-culture calibration. Table 1 of the manuscript gives the source and basis of every value (measured, derived, analogue, field-checked, inferred, hypothetical, scenario or unconstrained).

## License

Code under the MIT License (see `LICENSE`).

## Citation

See `CITATION.cff`. Please cite the article once published.

## Funding

A. A. Centeno-Mejía was supported by ANID BECAS/DOCTORADO NACIONAL No. 21240906 (2024), Chile.
