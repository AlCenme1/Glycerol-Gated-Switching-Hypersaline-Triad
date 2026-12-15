# =============================================================================
# triada_model.py — Modelo mecanicista de la tríada Dunaliella–S. ruber–H. walsbyi
# Versión 3 (escenarios de cocultivo y campo; criterio de transición)
#
# Cambios respecto de la versión 1:
#   1. Todas las conversiones catalizadas por un organismo son PER CÁPITA
#      (v7 ∝ nS, v12 y v13 ∝ nH). En la v1, v7, v12 y v13 no dependían de la
#      biomasa que las cataliza.
#   2. Crecimiento tipo Monod con RENDIMIENTOS explícitos (Y_S, Y_H), derivados
#      de mu_max y de la captación máxima específica. Se elimina el techo
#      min(·, mu_max n), que era no diferenciable y dejaba consumo sin
#      conversión en biomasa.
#   3. La excreción de DHA por S. ruber es una fracción alpha_S de su captación
#      de glicerol (Supuesto 2.2), y la producción de x_M por H. walsbyi es una
#      fracción beta_H de su captación (Supuesto 2.4). Ambas se descuentan del
#      crecimiento.
#   4. v13 (glicerol -> x_M por Hw) ya no comparte Vmax con v7.
#   5. Integración con LSODA por tramos (discontinuidades del bloom) sin
#      truncamiento a no negatividad. La positividad está garantizada por la
#      estructura del campo vectorial (Lema de positividad).
#   6. Represión por glicerol de la recaptación de DHA por S. ruber
#      (Supuesto 2.2b): factor rho + (1-rho) K_I/(K_I + xG). Con abundancia de
#      glicerol Sb excreta DHA (sintrofía); al escasear, la recaptura y compite.
#   7. Preferencia de H. walsbyi por DHA (Supuesto 2.3): usa glicerol solo
#      cuando escasea la DHA, factor K_P/(K_P + xD).
#   8. Signo de interacción realizado (efecto neto de S sobre H) por
#      comparación con la trayectoria sin S. ruber, además de Q_DHA.
#
# Unidades: nS, nH en 1e9 cél/mL; xG, xD, xM en mM; nD en u.r.; N en u.a.;
# tiempo en días. Las tasas específicas q (mM/día por 1e9 cél/mL) equivalen a
# umol·(1e9 cél)^-1·día^-1, la unidad de Elevi Bardavid & Oren (2008).
# =============================================================================
import copy
import numpy as np
from scipy.integrate import solve_ivp

STATE = ["nD", "nS", "nH", "xG", "xD", "xM", "N"]
iD, iS, iH, iG, iDHA, iM, iN = range(7)

BASE_PARAMS = dict(
    # --- Dunaliella y nutriente (provisionales) ---
    k_r1=0.10,          # u.a./día, aporte de nutriente durante el bloom
    k_r2=0.20,          # (u.a.·día)^-1, replicación de Du
    k_r3=0.50,          # mM·u.r.^-1·día^-1, exudación de glicerol
    k_r4=0.05,          # mM·u.r.^-1·día^-1, liberación basal de DHA por Du
    k_r16=0.02,         # día^-1, mortalidad de Du
    t_bloom=15.0,       # días
    T_cycle=None,       # None = bloom único
    bloom_schedule=None,  # lista [(inicio, fin), ...] para blooms irregulares
    # --- S. ruber ---
    qG_S=1.3,           # captación máx. de glicerol [Elevi 2008: 0.54–1.3]
    K_GS=1.2,           # mM [proxy: Kd glicerol-cinasa H. volcanii, Sánchez 2025]
    alpha_S=0.07,       # fracción excretada como DHA [Elevi 2008: 0.03–0.11]
    qD_S=0.6,           # captación máx. de DHA
    K_DS=1.0,           # mM; pendiente inicial qD_S/K_DS = 0.6 = k_r6 (Elevi Fig. 3a)
    K_I=1.0,            # mM de glicerol que reduce a la mitad la recaptación [PROVISIONAL]
    rho=0.0,            # recaptación residual con glicerol saturante [PROVISIONAL]
    k_r8=0.10,          # mM^-1·día^-1 per cápita, captación de x_M [PROVISIONAL]
    mu_max_S=0.231,     # día^-1, ln2/3 [Antón 2002]
    k_r14=0.045,        # día^-1, pérdida celular de Sb [PROVISIONAL]
    # --- H. walsbyi ---
    qD_H=0.48,          # captación máx. de DHA
    K_DH=0.08,          # mM; pendiente inicial 6.0 = k_r11 (Elevi Fig. 3b)
    qG_H=0.05,          # captación máx. de glicerol por Hw, ~10% de qD_H [PROVISIONAL;
                        # Hw no produce DHA ni crece apreciablemente en glicerol, Elevi 2008]
    K_GH=1.2,           # mM (igual a K_GS, sin dato propio)
    K_P=0.08,           # mM de DHA que reprime el uso de glicerol por Hw (= K_DH)
    k_r9=0.0,           # co-consumo Gly+DHA por Hw; 0 por defecto (Hw no usa glicerol,
                        # Elevi 2008; Burns 2007). Escenario alternativo: 0.05
    beta_H=0.10,        # fracción de la captación de Hw liberada como x_M [PROVISIONAL]
    mu_max_H=0.069,     # día^-1, ln2/10 [Dyall-Smith 2011]
    k_r15=0.010,        # día^-1, pérdida celular de Hw [PROVISIONAL]
    # --- dilución de metabolitos ---
    k_r17=0.03, k_r18=0.03, k_r19=0.03,   # día^-1 [Javor 2012]
    # --- operacional ---
    eps_rel=0.02,       # banda de neutralidad relativa (Def. de regímenes)
)

# Condición inicial: (nD, nS, nH, xG, xD, xM, N)
X0_DEFAULT = np.array([0.50, 0.013, 0.045, 12.0, 0.05, 0.0, 1.0])


# -----------------------------------------------------------------------------
# Parámetros derivados
# -----------------------------------------------------------------------------
def yields(p):
    """Rendimientos (1e9 cél por umol de sustrato C3) anclados a mu_max:
    con sustrato saturante, el crecimiento específico es exactamente mu_max."""
    Y_S = p["mu_max_S"] / ((1 - p["alpha_S"]) * p["qG_S"])
    Y_H = p["mu_max_H"] / ((1 - p["beta_H"]) * p["qD_H"])
    return Y_S, Y_H


def _mm(x, qmax, K, linear):
    return (qmax / K) * x if linear else qmax * x / (K + x)


def repression(G, p):
    """Fracción activa de la recaptación de DHA por Sb dada la glicerol."""
    return p["rho"] + (1 - p["rho"]) * p["K_I"] / (p["K_I"] + G)


def qDS_eff(D, G, p, linear=False):
    """Captación específica efectiva de DHA por Sb (saturable y reprimida)."""
    return _mm(D, p["qD_S"], p["K_DS"], linear) * repression(G, p)


def q_net_S(G, D, p, linear=False):
    """Flujo neto de DHA per cápita de Sb: Q_DHA / n_S."""
    return p["alpha_S"] * _mm(G, p["qG_S"], p["K_GS"], linear) - qDS_eff(D, G, p, linear)


def D_dagger(p, linear=False):
    """Umbral de DHA por encima del cual ningún nivel de glicerol hace a Sb
    productor neto (Prop. 2). Existe solo si rho * qD_S > alpha_S * qG_S en el
    modelo saturable; en el lineal la excreción crece sin cota y no existe."""
    a = p["alpha_S"] * p["qG_S"]
    if linear or p["rho"] * p["qD_S"] <= a:
        return np.inf
    return p["K_DS"] * a / (p["rho"] * p["qD_S"] - a)


def Gc(xD, p, linear=False):
    """Glicerol crítico sobre la superficie Q_DHA = 0 (Prop. 1).
    Saturable: Q=0 equivale a A G^2 + B G + C = 0 con
      A = a - rho u,  B = K_I (a - u) - rho u K_G,  C = -u K_I K_G,
    con a = alpha_S qG_S y u = qD_S xD/(K_DS + xD). Si A > 0 hay una única
    raíz positiva (C < 0). Si A <= 0, Q < 0 para glicerol grande y se
    devuelve la menor raíz positiva si existe (ventana acotada) o inf.
    Lineal: a G / K_G = u_lin (rho + (1-rho) K_I/(K_I+G)), también cuadrática."""
    xD = np.atleast_1d(np.asarray(xD, dtype=float))
    a0, KG, KI, r = p["alpha_S"] * p["qG_S"], p["K_GS"], p["K_I"], p["rho"]
    out = np.full(xD.shape, np.inf)
    for i, d in enumerate(xD):
        u = _mm(d, p["qD_S"], p["K_DS"], linear)
        if u <= 0:
            out[i] = 0.0; continue
        if linear:        # (a/KG) G (KI+G) = u (KI + r G)
            A, B, C = a0 / KG, a0 * KI / KG - u * r, -u * KI
        else:
            A, B, C = a0 - r * u, KI * (a0 - u) - r * u * KG, -u * KI * KG
        if abs(A) < 1e-14:
            g = -C / B if B > 0 else np.inf
        else:
            disc = B * B - 4 * A * C
            if disc < 0:
                g = np.inf
            else:
                roots = sorted([(-B - np.sqrt(disc)) / (2 * A), (-B + np.sqrt(disc)) / (2 * A)])
                pos = [x for x in roots if x > 0]
                g = pos[0] if pos else np.inf
        out[i] = g
    return out if out.size > 1 else float(out[0])


# -----------------------------------------------------------------------------
# Bloom
# -----------------------------------------------------------------------------
def bloom_on(t, p):
    sch = p.get("bloom_schedule")
    if sch is not None:
        return any(a <= t < b for a, b in sch)
    tb, Tc = p["t_bloom"], p["T_cycle"]
    if tb is None:
        return True
    if Tc is None:
        return t < tb
    return (t % Tc) < tb


def bloom_breaks(p, T):
    """Instantes en que v1 cambia de valor (para integrar por tramos)."""
    sch = p.get("bloom_schedule")
    if sch is not None:
        return sorted(set(s for ab in sch for s in ab if 0 < s < T))
    tb, Tc = p["t_bloom"], p["T_cycle"]
    if tb is None:
        return []
    if Tc is None:
        return [tb] if tb < T else []
    br, k = [], 0
    while k * Tc < T:
        for s in (k * Tc, k * Tc + tb):
            if 0 < s < T:
                br.append(s)
        k += 1
    return sorted(set(br))


# -----------------------------------------------------------------------------
# Velocidades de reacción
# -----------------------------------------------------------------------------
def rates(x, p, linear=False, t=0.0, v1=None):
    """Devuelve el diccionario de velocidades v1..v19 y las tasas de
    crecimiento específico mu_S, mu_H. linear=True reemplaza cada término
    saturable por su pendiente inicial (límite lineal, Prop. 3)."""
    nD, nS, nH, G, D, M, N = x
    Y_S, Y_H = yields(p)
    qGS = _mm(G, p["qG_S"], p["K_GS"], linear)     # captación esp. glicerol, Sb
    qDS = qDS_eff(D, G, p, linear)                 # captación esp. DHA, Sb (reprimida)
    qDH = _mm(D, p["qD_H"], p["K_DH"], linear)     # captación esp. DHA, Hw
    qGH = _mm(G, p["qG_H"], p["K_GH"], linear) * p["K_P"] / (p["K_P"] + D)  # glicerol, Hw
    a, b = p["alpha_S"], p["beta_H"]
    v = {}
    v["v1"] = (p["k_r1"] if bloom_on(t, p) else 0.0) if v1 is None else v1
    v["v2"] = p["k_r2"] * N * nD
    v["v3"] = p["k_r3"] * nD
    v["v4"] = p["k_r4"] * nD
    v["v5"] = (1 - a) * qGS * nS          # glicerol asimilado por Sb
    v["v6"] = qDS * nS                    # DHA recaptada por Sb
    v["v7"] = a * qGS * nS                # glicerol -> DHA excretada por Sb
    v["v8"] = p["k_r8"] * M * nS          # x_M asimilado por Sb
    v["v9"] = p["k_r9"] * G * D * nH      # co-consumo Hw (1 Gly + 1 DHA)
    v["v10"] = (1 - b) * qGH * nH
    v["v11"] = (1 - b) * qDH * nH
    v["v12"] = b * qDH * nH               # DHA -> x_M por Hw
    v["v13"] = b * qGH * nH               # glicerol -> x_M por Hw
    v["v14"] = p["k_r14"] * nS
    v["v15"] = p["k_r15"] * nH
    v["v16"] = p["k_r16"] * nD
    v["v17"] = p["k_r17"] * G
    v["v18"] = p["k_r18"] * D
    v["v19"] = p["k_r19"] * M
    # crecimiento: rendimiento × sustrato asimilado (v9 aporta 2 C3)
    v["growth_S"] = Y_S * (v["v5"] + v["v6"] + v["v8"])
    v["growth_H"] = Y_H * (2 * v["v9"] + v["v10"] + v["v11"])
    v["mu_S"] = Y_S * ((1 - a) * qGS + qDS + p["k_r8"] * M)
    v["mu_H"] = Y_H * (2 * p["k_r9"] * G * D + (1 - b) * (qGH + qDH))
    return v


def rhs(t, x, p, linear=False):
    v = rates(x, p, linear, t)
    return np.array([
        v["v2"] - v["v16"],                                             # nD
        v["growth_S"] - v["v14"],                                       # nS
        v["growth_H"] - v["v15"],                                       # nH
        v["v3"] - v["v5"] - v["v7"] - v["v9"] - v["v10"] - v["v13"] - v["v17"],  # xG
        v["v4"] - v["v6"] + v["v7"] - v["v9"] - v["v11"] - v["v12"] - v["v18"],  # xD
        -v["v8"] + v["v12"] + v["v13"] - v["v19"],                      # xM
        v["v1"] - v["v2"],                                              # N
    ])


# -----------------------------------------------------------------------------
# Integración
# -----------------------------------------------------------------------------
def simulate(p, T=350.0, dt=0.05, linear=False, x0=None, pulses=None,
             rtol=1e-8, atol=1e-11):
    """Integra con LSODA por tramos entre discontinuidades (bloom y pulsos).
    pulses: lista de (día, índice de estado, fracción removida).
    Devuelve t, X (n×7) y QD (n,)."""
    x = np.array(X0_DEFAULT if x0 is None else x0, dtype=float)
    pulses = sorted(pulses or [])
    pulse_days = [d for d, _, _ in pulses]
    breaks = sorted(set([0.0, T] + bloom_breaks(p, T) + [d for d in pulse_days if 0 < d < T]))
    t_out = np.linspace(0, T, int(round(T / dt)) + 1)
    X = np.empty((len(t_out), 7))
    for a, b in zip(breaks[:-1], breaks[1:]):
        for d, idx, frac in pulses:
            if np.isclose(d, a):
                x[idx] *= (1 - frac)
        mid = 0.5 * (a + b)
        on = bloom_on(mid, p)
        pp = dict(p, t_bloom=None, bloom_schedule=None,
                  k_r1=p["k_r1"] if on else 0.0)
        sel = (t_out >= a) & (t_out <= b)
        sol = solve_ivp(rhs, (a, b), x, args=(pp, linear), method="LSODA",
                        t_eval=t_out[sel], rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(sol.message)
        X[sel] = sol.y.T
        x = sol.y[:, -1].copy()
    QD = Q_DHA(X, p, linear)
    return t_out, X, QD


def Q_DHA(X, p, linear=False):
    """Flujo neto de DHA generado por Sb (Def. 1): v7 - v6, per cápita × nS."""
    X = np.atleast_2d(X)
    G, D, nS = X[:, iG], X[:, iDHA], X[:, iS]
    return nS * q_net_S(G, D, p, linear)


def regime(QD, X, p, linear=False):
    """+1 sintrofía, -1 competencia, 0 neutro. La banda de neutralidad es
    relativa a la escala de los flujos brutos (v6 + v7), de modo que no
    depende de unidades ni de la abundancia de Sb."""
    X = np.atleast_2d(X)
    G, D, nS = X[:, iG], X[:, iDHA], X[:, iS]
    scale = nS * (p["alpha_S"] * _mm(G, p["qG_S"], p["K_GS"], linear)
                  + qDS_eff(D, G, p, linear))
    eps = p["eps_rel"] * scale
    return np.where(np.abs(QD) <= eps, 0, np.where(QD > 0, 1, -1))


def net_effect_S_on_H(p, T=350.0, dt=0.05, x0=None, linear=False):
    """Efecto neto realizado de S. ruber sobre H. walsbyi:
    eta(t) = mu_H^{con S}(t) - mu_H^{sin S}(t), comparando la trayectoria
    completa con la que parte de nS(0)=0. eta>0: S beneficia a H."""
    x0 = np.array(X0_DEFAULT if x0 is None else x0, dtype=float)
    t, X, QD = simulate(p, T, dt, linear, x0)
    x0k = x0.copy(); x0k[iS] = 0.0
    _, Xk, _ = simulate(p, T, dt, linear, x0k)
    muH = np.array([rates(xx, p, linear)["mu_H"] for xx in X])
    muHk = np.array([rates(xx, p, linear)["mu_H"] for xx in Xk])
    return t, X, QD, muH - muHk, Xk


# -----------------------------------------------------------------------------
# Métricas de resumen
# -----------------------------------------------------------------------------
def crossings(t, a, b):
    """Días en que a - b cambia de signo (interpolación lineal)."""
    d = a - b
    idx = np.where(np.sign(d[:-1]) * np.sign(d[1:]) < 0)[0]
    return np.array([t[i] - d[i] * (t[i + 1] - t[i]) / (d[i + 1] - d[i]) for i in idx])


def late_dominance_day(t, X):
    """Día desde el cual nH > nS se mantiene hasta el final del horizonte.
    0 si Hw domina siempre; nan si al final domina Sb."""
    c = crossings(t, X[:, iH], X[:, iS])
    if len(c) == 0:
        return 0.0 if X[-1, iH] > X[-1, iS] else np.nan
    last = c[-1]
    return last if X[-1, iH] > X[-1, iS] else np.nan


def windows(t, mask):
    """Intervalos [inicio, fin] donde mask es True."""
    m = mask.astype(int)
    edges = np.diff(np.concatenate([[0], m, [0]]))
    s, e = np.where(edges == 1)[0], np.where(edges == -1)[0] - 1
    return [(t[i], t[j]) for i, j in zip(s, e)]


def summary(t, X, QD, p, linear=False):
    reg = regime(QD, X, p, linear)
    return dict(
        frac_comp=float(np.mean(reg == -1)),
        frac_sint=float(np.mean(reg == 1)),
        comp_windows=windows(t, reg == -1),
        peak_nS=float(X[:, iS].max()), day_peak_nS=float(t[X[:, iS].argmax()]),
        dominance_day=float(late_dominance_day(t, X)),
        min_state=float(X.min()),
        max_xD=float(X[:, iDHA].max()),
        first_regime=int(reg[reg != 0][0]) if np.any(reg != 0) else 0,
        t_first_comp=float(t[reg == -1][0]) if np.any(reg == -1) else np.nan,
        xG_at_first_comp=float(X[reg == -1][0, iG]) if np.any(reg == -1) else np.nan,
    )


# -----------------------------------------------------------------------------
# Escenarios: cocultivo (mM, referencia) y campo (µM)
# -----------------------------------------------------------------------------
FIELD_SCALE = 1 / 400      # concentraciones y constantes de semisaturación
FIELD_SUPPLY = 10          # multiplicador del aporte algal tras el reescalado

def field_scenario(p=None, x0=None, c=FIELD_SCALE, m=FIELD_SUPPLY):
    """Calibración de campo. Todas las concentraciones iniciales y constantes
    de semisaturación se multiplican por c (mM -> µM; Oren 1993: glicerol
    aparente 20-36 µM, K_t+S_n 0.76-1.4 µM). Las constantes de segundo orden
    per cápita (k_r8, k_r9) se dividen por c para conservar las tasas por
    célula, y el aporte algal (k_r3, k_r4) se multiplica por c*m, con m
    elegido para que el pico de S. ruber quede en ~1e8 cél/mL (Oren 2016).
    Las densidades iniciales no se reescalan (conteos de campo)."""
    p = copy.deepcopy(BASE_PARAMS if p is None else p)
    x0 = np.array(X0_DEFAULT if x0 is None else x0, dtype=float).copy()
    for k in ["K_GS", "K_DS", "K_I", "K_DH", "K_GH", "K_P"]:
        p[k] *= c
    p["k_r3"] *= c * m; p["k_r4"] *= c * m
    p["k_r8"] /= c; p["k_r9"] /= c
    x0[iG] *= c; x0[iDHA] *= c
    return p, x0


# -----------------------------------------------------------------------------
# Criterio de transición (Prop. "DHA ceiling" y Corolario)
# -----------------------------------------------------------------------------
def dha_threshold(xG, p):
    """X_c(x_G): DHA mínima para que S. ruber sea consumidor neto a la
    glicerol dada (inversa de G_c). inf si ninguna DHA la alcanza."""
    xG = np.asarray(xG, dtype=float)
    w = p["alpha_S"] * _mm(xG, p["qG_S"], p["K_GS"], False) / repression(xG, p)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = p["K_DS"] * w / (p["qD_S"] - w)
    return np.where(w < p["qD_S"], x, np.inf)


def dha_supply_ratio(X, p):
    """Lambda(t): producción de DHA (algal + excreción de S. ruber) sobre la
    capacidad máxima de captación de H. walsbyi."""
    X = np.atleast_2d(X)
    P = p["k_r4"] * X[:, iD] + p["alpha_S"] * _mm(X[:, iG], p["qG_S"], p["K_GS"], False) * X[:, iS]
    with np.errstate(divide="ignore", invalid="ignore"):
        return P / (p["qD_H"] * X[:, iH])


def dha_ceiling(X, p):
    """x_bar(Lambda) = K_DH * Lambda / (1 - Lambda) para Lambda < 1; inf si no."""
    L = dha_supply_ratio(X, p)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(L < 1, p["K_DH"] * L / (1 - L), np.inf)


def transition_index(X, p):
    """Pi(t) = x_bar / X_c. Pi >= 1 es necesario para entrar en competencia."""
    X = np.atleast_2d(X)
    with np.errstate(divide="ignore", invalid="ignore"):
        return dha_ceiling(X, p) / dha_threshold(X[:, iG], p)
