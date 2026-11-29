"""
Steady-state temperature profile of a layered planetary interior  (V6)

Inputs
------
  * T_surf, T_core        : surface temperature and inner-core-boundary (ICB) temperature [K]
  * thickness             : thickness of each layer [m], from the centre outwards
  * T_ref, P_ref, rho_ref : per-layer reference temperature, pressure, density.
                            These are ONLY used to compute density from the local
                            pressure and temperature (see "Equation of state" below).
  * K, K_prime            : isothermal bulk modulus and its pressure derivative AT the
                            reference state (P_ref, T_ref). K_prime defaults to 4.0 per layer.

Method (iterated until the temperature profile stops changing)
--------------------------------------------------------------
  1. Density(P, T) -> mass -> gravity -> hydrostatic pressure (inner fixed-point loop based on T).
  2. For each layer: viscosity (Arrhenius, with pressure term) evaluated at the layer's
     INTERIOR temperature, Rayleigh number
         Ra = alpha rho g dT_super d^3 / (kappa eta)
     dT_super is the temperature drop across the layer minus the adiabatic drop.
     Ra > Ra_crit -> convective, otherwise conductive.
  3. Conductive layers : conduction through a spherical shell, T(r) = T_in - Q/(4 pi k) (1/r_in - 1/r)
     Convective layers : adiabat in the interior, with a thin conductive boundary layer at the
                         top and/or bottom. Thickness from a Nusselt scaling
                             Nu = C Ra^beta,   delta = d / Nu
                         (C = Ra_crit^(-1/3), beta = 1/3 reproduces delta = d (Ra_crit/Ra)^(1/3)).
                         No boundary layer is put between two convective layers that are
                         connected by `interflow` - for convection between upper and lower mantle.
                         -> this is neccesary for Earth but has no effect for Mercury
  4. The heat flow Q [W] through the shells is found by bisection so that the
     profile, started at T_core, ends exactly at T_surf.
  5. Repeat with the updated T profile (under-relaxed) until converged.

Equation of state (3rd-order Birch-Murnaghan)
---------------------------------------------
Replaces the linear  rho = rho_ref (1 - alpha dT + dP/K)  of V6.  With x = rho / rho_0(T):

    P - P_ref = 3K/2 (x^(7/3) - x^(5/3)) [ 1 + 3/4 (K' - 4)(x^(2/3) - 1) ]
    rho_0(T)  = rho_ref (1 - alpha (T - T_ref))

i.e. a BM3 finite-strain expansion about the reference state (P_ref, T_ref), the same form as
BurnMan's `BM3` with `P_0 = P_ref`.  Temperature enters through the zero-compression density
rho_0(T) (K and K' are held at their reference-state values).  Given (P, T) the equation is solved
for x by Newton iteration.  K' = 4 gives the 2nd-order BM EoS.  For |P - P_ref| << K this reduces to
the V6 linear law.  Pass eos="linear" to recover V6 behaviour.

Inner core (core_mode)
----------------------
T_core is always the temperature at the ICB (top of layer 0).
  * core_mode="isothermal" : the inner core is uniform at T_core.
  * core_mode="conductive" : the inner core conducts the heat Q_ic that is generated INSIDE it
                             (secular cooling + radiogenic). Solving k (1/r^2) d/dr (r^2 dT/dr) = -H
                             with H = Q_ic / V_ic gives
                                 T(r) = T_core + Q_ic (r_ic^2 - r^2) / (8 pi k r_ic^3)
                             so the centre is hotter than the ICB by Q_ic / (8 pi k r_ic).
                             Latent heat of freezing is released AT the ICB (into the outer core),
                             so it does not belong in Q_ic.

Changes from V6 (this file)
---------------------------
  - Density from the 3rd-order Birch-Murnaghan EoS (new input K_prime, option eos="bm3"/"linear").

Changes from V5
---------------
  - Viscosity for the Ra test is evaluated at the layer interior temperature (mid-layer on the
    adiabat) instead of the mean of the current profile. The mean of a cold conductive profile
    froze the upper mantle in a self-reinforcing conductive state (Ra ~ 1e-4).
  - Explicit conductive lithosphere layer; lithosphere and crust have eta_ref = 0 (never convect). Without a stagnant lid,
    a hot crust/mantle convected and Q ran away to ~1e16 W.
  - Inner-core heat Q_ic is a separate input (was the whole-planet Q -> Delta T ~ 7000 K).
  - Convective boundary-layer logic collapsed into one branch (old "both neighbours convective"
    branch was unreachable and dropped both boundary layers in the case that needs them).
  - `interflow` is a parameter of length nl-1 (interflow[i]: flow between layer i and i+1).
  - Nusselt scaling (C, beta) explicit; RA_CRIT lowered to 1e3.
  - Hysteresis on the convective/conductive switch to stop limit cycles.
  - Adiabatic drop integrated exactly between r_in and r_out, starting below the bottom BL.
  - Dissipation number D = alpha g d / Cp reported per layer (lower mantle D ~ 0.3).
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import glob

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
G = 6.6743e-11            # [m3 kg-1 s-2]
R_GAS = 8.314462618       # [J mol-1 K-1]
# [Pa s] infinite viscosity for solid, non-convecting layers
ETA_SOLID = 1e100
ETA_MIN, ETA_MAX = 1e-3, 1e30
RA_CRIT = 1e3
NU_C = RA_CRIT ** (-1 / 3)  # Nusselt prefactor  (Nu = C Ra^beta)
NU_BETA = 1 / 3             # Nusselt exponent
HYST = 2.0                # switch on at Ra > HYST*Ra_crit, off at Ra < Ra_crit/HYST
T_FLOOR = 1.0             # [K] numerical floor for temperature


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def cumtrapz(y, x):
    """Cumulative trapezoidal integral of y(x), starting from 0."""
    out = np.zeros_like(y, dtype=float)
    out[1:] = np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))
    return out


def bm3_compression(dP, K, Kp, n_iter=50, tol=1e-12):
    """Invert the 3rd-order Birch-Murnaghan EoS about a reference state.

    Solves  dP = 3K/2 (x^7/3 - x^5/3) [1 + 3/4 (Kp - 4)(x^2/3 - 1)]  for x = rho/rho_0
    (vectorised Newton iteration; dP = P - P_ref, K and Kp at the reference state).
    """
    dP, K, Kp = np.broadcast_arrays(np.asarray(dP, float), np.asarray(K, float),
                                    np.asarray(Kp, float))
    x = np.clip(1.0 + dP / K, 0.5, 3.0)           # linear-EoS starting guess
    c = 0.75 * (Kp - 4.0)
    for _ in range(n_iter):
        x13 = np.cbrt(x)
        x23 = x13 * x13
        A = x ** (7 / 3) - x ** (5 / 3)
        B = 1.0 + c * (x23 - 1.0)
        f = 1.5 * K * A * B - dP
        dA = 7 / 3 * x ** (4 / 3) - 5 / 3 * x23
        dB = 2 / 3 * c / x13
        fp = 1.5 * K * (dA * B + A * dB)
        dx = f / fp
        x = np.clip(x - dx, 0.3, 5.0)
        if np.max(np.abs(dx)) < tol:
            break
    return x


def eta_arrhenius(p, T, E, V, T_r, eta_r, p_r=0.0):
    """Arrhenius viscosity with pressure dependence. p [Pa], T [K]."""
    if eta_r == 0.0:
        return ETA_SOLID
    expo = (E + p * V) / (R_GAS * T) - (E + p_r * V) / (R_GAS * T_r)
    val = eta_r * np.exp(np.clip(expo, -200, 200))
    return float(np.clip(val, ETA_MIN, ETA_MAX))


# ----------------------------------------------------------------------------
# Main model
# ----------------------------------------------------------------------------
def compute_temperature_profile(
    T_surf, T_core,
    thickness, T_ref, P_ref, rho_ref,
    alpha, K, k_th, Cp,
    E_act, V_act, T_visc_ref, eta_ref,
    interflow=None, Q_ic=1e12, K_prime=None, eos="bm3",
    Ra_crit=RA_CRIT, Nu_C=NU_C, Nu_beta=NU_BETA,
    n=3000, max_iter=300, tol=0.05, relax=0.5, verbose=True,
    core_mode="conductive",
):
    if core_mode not in ("isothermal", "conductive"):
        raise ValueError("core_mode must be 'isothermal' or 'conductive'")
    if eos not in ("bm3", "linear"):
        raise ValueError("eos must be 'bm3' or 'linear'")
    thickness = np.asarray(thickness, float)
    nl = len(thickness)
    if interflow is None:
        interflow = [False] * (nl - 1)
    # pad: nothing above the top layer
    interflow = list(interflow) + [False]
    if len(interflow) != nl:
        raise ValueError("interflow must have length len(thickness) - 1")
    rb = np.concatenate([[0.0], np.cumsum(thickness)])  # layer boundary radii
    R = rb[-1]

    T_ref, P_ref, rho_ref = map(np.asarray, (T_ref, P_ref, rho_ref))
    alpha, K, k_th, Cp = map(np.asarray, (alpha, K, k_th, Cp))
    K_prime = np.full(nl, 4.0) if K_prime is None else np.asarray(K_prime, float)
    if K_prime.shape != (nl,):
        raise ValueError("K_prime must have one value per layer")

    # --- grid and layer ids --------------------------------------------------
    r = np.linspace(0.0, R, n)
    lid = np.clip(np.searchsorted(rb, r, side="left") - 1, 0, nl - 1)

    def density(P, T):
        if eos == "linear":
            rho = rho_ref[lid] * (1 - alpha[lid] *
                                  (T - T_ref[lid]) + (P - P_ref[lid]) / K[lid])
        else:  # 3rd-order Birch-Murnaghan about (P_ref, T_ref), thermal expansion on rho_0
            rho0 = rho_ref[lid] * (1 - alpha[lid] * (T - T_ref[lid]))
            rho = rho0 * bm3_compression(P - P_ref[lid], K[lid], K_prime[lid])
        return np.maximum(rho, 0.1 * rho_ref[lid])

    def hydrostatic(T): ## Due to size of data arrays, its faster to redefine functions every loop than pass values
        """Self-consistent rho, g, P, M for a given temperature profile."""
        # M and G dependant on rho, rho dependant on P, P dependant on g and rho
        # Hence iteration is required
        rho = rho_ref[lid].astype(float)
        for _ in range(100):
            M = cumtrapz(4 * np.pi * r**2 * rho, r)
            g = np.divide(G * M, r**2, out=np.zeros_like(r), where=r > 0)
            gint = cumtrapz(rho * g, r)
            P = gint[-1] - gint  # P(R) = 0 at the surface
            rho_new = density(P, T)
            done = np.max(np.abs(rho_new - rho) / rho) < 1e-9
            rho = 0.5 * rho + 0.5 * rho_new
            if done:
                break
        return rho, g, P, M

    # --- initial guess: linear T between core boundary and surface -----------
    T = T_core + (T_surf - T_core) * np.clip((r - rb[1]) / (R - rb[1]), 0, 1)
    delta = np.zeros(nl) # conductive boundary layer thicknesses
    convective = np.zeros(nl, bool)
    Ra = np.zeros(nl) # Rayleigh number
    Dnum = np.zeros(nl) # Diffusion coefficient
    eta_L = np.zeros(nl) # Viscosity
    Q = 0.0 # Heat flux

    converged = False
    for it in range(max_iter):
        rho, g, P, M = hydrostatic(T) # interior properties calced from current temp profile
        I_cum = [cumtrapz(alpha[l] * g / Cp[l], r) for l in range(nl)] ## adaibat

        # --- layer properties, Rayleigh number, convective or not -----------
        prev = convective.copy()
        convective[:] = False
        delta[:] = 0.0
        Ra[:] = 0.0
        eta_L[:] = 0.0
        for l in range(1, nl):  # layer 0 (inner core) never convects
            m = lid == l # mask for points within layer
            r_in, r_out = rb[l], rb[l + 1]
            d = thickness[l]
            T_in, T_out = np.interp([r_in, r_out], r, T)
            P_mid = np.interp(0.5 * (r_in + r_out), r, P)
            rho_L, g_L = rho[m].mean(), g[m].mean() # representative values 
            Dnum[l] = alpha[l] * g_L * d / Cp[l]

            dI = np.interp(r_out, r, I_cum[l]) - np.interp(r_in, r, I_cum[l])
            # adiabatic drop across layer
            # neccesary to use superadiabat when diffusion const > 0.1 
            dT_ad = T_in * (1 - np.exp(-dI))
            dT_super = (T_in - T_out) - dT_ad
            # interior temperature: half the super-adiabatic drop sits below the interior,
            # plus the adiabatic drop to mid-layer
            T_int = max(T_in - 0.5 * max(dT_super, 0.0) - 0.5 * dT_ad, T_FLOOR)

            eta_L[l] = eta_arrhenius(
                P_mid, T_int, E_act[l], V_act[l],
                T_visc_ref[l], eta_ref[l], P_ref[l]) ## This introduces the greatest error in the model, due to the large range
                                                     ## of temperature and pressure within each layer
                                                     ## Potential fix -> create sub layers within each layer using interflow
            
            if eta_L[l] >= ETA_SOLID or dT_super <= 0:
                ## hopes over the convective calc -> remains False
                continue  # solid layer, or sub-adiabatic: conduction only

            kappa = k_th[l] / (rho_L * Cp[l])
            Ra[l] = alpha[l] * rho_L * g_L * \
                dT_super * d**3 / (kappa * eta_L[l])
            thresh = Ra_crit / HYST if prev[l] else Ra_crit * HYST
            if Ra[l] > thresh:
                convective[l] = True
                delta[l] = min(d / (Nu_C * Ra[l] ** Nu_beta),
                               0.45 * d)  # Nusselt BL thickness

        # --- build profile for a given heat flow Q --------------------------
        def build(Q):
            Tn = np.empty(n)
            T_in = T_core # start at r=0
            for l in range(nl):
                r_in, r_out = rb[l], rb[l + 1]
                m = (r > r_in) & (r <= r_out)  # grid points within layer
                if l == 0:  # inner core
                    m |= r == 0
                    if core_mode == "isothermal":
                        Tn[m] = T_core
                    else:  # uniformly heated conducting sphere, heat Q_ic
                        Tn[m] = T_core + Q_ic / \
                            (8 * np.pi * k_th[0] * r_out **
                             3) * (r_out**2 - r[m]**2)
                    T_in = T_core # temp at inner core boundary 
                    continue

                c = Q / (4 * np.pi * k_th[l])

                def cond(rr, T_start, r_start):
                    return np.maximum(T_start - c * (1 / r_start - 1 / rr), T_FLOOR)

                if not convective[l]:
                    Tn[m] = cond(r[m], T_in, r_in)
                    T_in = cond(r_out, T_in, r_in) # set tin for the next layers
                    continue ## hops over convective profile

                # convective: boundary layer unless the neighbour convects AND is connected
                bl_bot = not (interflow[l - 1] and convective[l - 1])
                bl_top = not (interflow[l] and l <
                              nl - 1 and convective[l + 1])
                # r1 and r2 are limits of convective adiabat
                r1 = r_in + (delta[l] if bl_bot else 0.0)
                r2 = r_out - (delta[l] if bl_top else 0.0)
                def Ifun(rr): return np.interp(rr, r, I_cum[l])
                # = T_in if no bottom BL
                T1 = cond(r1, T_in, r_in)
                # adiabat to top of interior
                T2 = T1 * np.exp(-(Ifun(r2) - Ifun(r1)))
                m1 = m & (r <= r1)
                m2 = m & (r > r1) & (r <= r2)
                m3 = m & (r > r2)
                Tn[m1] = cond(r[m1], T_in, r_in)
                Tn[m2] = T1 * np.exp(-(Ifun(r[m2]) - Ifun(r1)))
                Tn[m3] = cond(r[m3], T2, r2)
                # = T2 if no top BL
                T_in = cond(r_out, T2, r2)
            return Tn, T_in  # profile, temperature at surface

        # --- find Q so that the profile ends at T_surf ----------------------
        def f(Q): return build(Q)[1] - T_surf
        Q_lo, Q_hi = 0.0, 1e10
        if f(Q_lo) <= 0:
            Q = 0.0  # adiabats alone already cool too much
        else:
            for _ in range(100): # max Q 
                if f(Q_hi) < 0:
                    break
                Q_hi *= 2
            for _ in range(200): # min Q
                Q_mid = 0.5 * (Q_lo + Q_hi)
                if f(Q_mid) > 0:
                    Q_lo = Q_mid
                else:
                    Q_hi = Q_mid
                if Q_hi - Q_lo < 1e-12 * Q_hi: # agreed
                    break
            Q = 0.5 * (Q_lo + Q_hi) # updated Q - used to find new temp profile

        T_new, _ = build(Q)
        err = np.max(np.abs(T_new - T))
        T = (1 - relax) * T + relax * T_new # underrelaxation to avoid oscillations when swapping from conductive o convective
        if verbose and (it % 10 == 0 or err < tol):
            print(f"iter {it:3d}  max|dT| = {err:9.3f} K   Q = {Q:.3e} W  "
                  f"modes = {''.join('C' if c else '-' for c in convective[1:])}")
        if err < tol:
            converged = True
            break

    rho, g, P, M = hydrostatic(T)
    # Mass moment of inertia I = (8 pi / 3) * integral(rho r^4 dr)
    I_mom = 8 * np.pi / 3 * cumtrapz(rho * r**4, r)[-1]
    result = dict(I=I_mom, I_norm=I_mom / (M[-1] * R**2), r=r, T=T, rho=rho, g=g, P=P, M=M, Q=Q, rb=rb,
                  convective=convective.copy(), Ra=Ra.copy(), delta=delta.copy(), D=Dnum.copy(),
                  eta=eta_L.copy(), converged=converged, iterations=it + 1, lid=lid,
                  core_mode=core_mode, Q_ic=Q_ic)
    return result


# ----------------------------------------------------------------------------
# Reporting / plotting
# ----------------------------------------------------------------------------
def report(res, names):
    r, rb = res["r"], res["rb"]
    print("\n=== Result ===")
    print(f"converged: {res['converged']}  ({res['iterations']} iterations)")
    print(f"planet radius   : {rb[-1] / 1e3:8.1f} km")
    print(f"planet mass     : {res['M'][-1]:.3e} kg")
    print(f"surface gravity : {res['g'][-1]:8.2f} m/s2")
    print(f"central pressure: {res['P'][0] / 1e9:8.1f} GPa")
    print(f"central temp.   : {
          res['T'][0]:8.0f} K   (core_mode = {res['core_mode']})")
    print(f"moment of inertia: {
          res['I']:.4e} kg m2   (C/MR^2 = {res['I_norm']:.4f})")
    print(f"total heat flow : {res['Q']:.3e} W   (surface flux {
          res['Q'] / (4 * np.pi * rb[-1]**2) * 1e3:.1f} mW/m2)")
    print(f"\n{'layer':<14}{'T bottom [K]':>14}{'T top [K]':>12}{'mode':>14}{'Ra':>12}"
          f"{'eta [Pa s]':>12}{'D':>7}{'delta [km]':>12}")
    Tb = np.interp(rb, r, res["T"])
    for l, name in enumerate(names):
        mode = res["core_mode"] if l == 0 else (
            "convective" if res["convective"][l] else "conductive")
        eta = res["eta"][l]
        eta_s = "solid" if eta >= ETA_SOLID or l == 0 else f"{eta:.2e}"
        print(f"{name:<14}{Tb[l]:>14.0f}{Tb[l + 1]:>12.0f}{mode:>14}"
              f"{res['Ra'][l]:>12.2e}{eta_s:>12}{res['D'][l]:>7.2f}{res['delta'][l] / 1e3:>12.2f}")


def plot(results, names, fname="interior_profile.png", include_T=False, show=True):
    """Overlay (T), rho, P and g profiles of every run (one labelled line per T_core).
    Set include_T=True to add the temperature panel."""
    if isinstance(results, dict):
        results = [results]
    fig, ax = plt.subplots(
        1, 3 + include_T, figsize=(9 + 3 * include_T, 3.75), sharey=True)
    colors = plt.cm.plasma(np.linspace(0.05, 0.9, len(results)))
    keys = [("Temperature [K]", "T", 1.0), ("Density [kg/m$^3$]", "rho", 1.0),
            ("Pressure [GPa]", "P", 1e-9), ("Gravity [m/s$^2$]", "g", 1.0)]
    if not include_T:
        keys = keys[1:]  # drop the temperature panel
    for res, c in zip(results, colors):
        lab = f"T_core = {res['T_core']:.0f} K" if "T_core" in res else None
        for a, (xlabel, key, fac) in zip(ax, keys):
            a.plot(res[key] * fac, res["r"] / 1e3, color=c, label=lab)
    rb = results[0]["rb"]
    for a, (xlabel, _, _) in zip(ax, keys):
        a.set_xlabel(xlabel)
        a.grid(alpha=0.3)
        for b in rb[1:]:
            a.axhline(b / 1e3, color="grey", lw=0.6, ls="--")
    ax[0].set_ylabel("Radius [km]")

    # layer labels and legend go on the density panel
    ax_rho = ax[1] if include_T else ax[0]
    for l, name in enumerate(names):
        ax_rho.text(0.01, 0.5 * (rb[l] + rb[l + 1]) / 1e3, name, ha="left", va="center",
                    fontsize=8, color="dimgrey", transform=ax_rho.get_yaxis_transform())
    ax[1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    print(f"saved {fname}")
    if show:
        plt.show()
    plt.close(fig)


def export_latex_table(results, filename="Results_table.txt"):
    def sci_tex(val, prec=4):
        mant, exp = f"{val:.{prec}e}".split("e")
        return f"${mant} \\times 10^{{{int(exp)}}}$"

    mode = results[0].get("core_mode", "isothermal")
    output = [r"\begin{table}[htbp]",
              r"  \centering",
              r"  \resizebox{\textwidth}{!}{%",
              r"    \begin{tabular}{ccccccc}",
              r"      \toprule",
              r"      $T_{\text{core}}$ & Mass & MMI ($C/MR^2$) & Radius & Central Pressure & Surface Gravity & Heat flow \\",
              r"      {[K]} & [kg] & [$\text{kg m}^2$] & [km] & [GPa] & [$\text{m/s}^2$] & [TW] \\",
              r"      \midrule"]
    for res in results:
        tc = f"{res['T_core']:.0f}"
        mass = sci_tex(res['M'][-1], 4)
        mmi = f"{sci_tex(res['I'], 4)} ({res['I_norm']:.4f})"
        rad = f"{res['rb'][-1] / 1e3:.1f}"
        p_c = f"{res['P'][0] / 1e9:.2f}"  # centre
        g_s = f"{res['g'][-1]:.2f}"
        q = f"{res['Q'] / 1e12:.1f}"
        output.append(f"      {tc} & {mass} & {mmi} & {
                      rad} & {p_c} & {g_s} & {q} \\\\")
    output += [r"      \bottomrule",
               r"    \end{tabular}%",
               r"  }",
               f"  \\caption{{Planetary interior properties across core temperatures (\\texttt{{core\\_mode = {
                   mode}}}).}}",
               f"  \\label{{tab:planetary_results_{mode}}}",
               r"\end{table}"]
    with open(filename, "w") as f:
        f.writelines(line + "\n" for line in output)
    print(f"saved {filename}")


# ----------------------------------------------------------------------------
# Run for a range of core temperatures
# ----------------------------------------------------------------------------
def run_range(T_core_values, T_surf, params, core_mode="conductive", verbose=False):
    """Run the model once per T_core value; returns a list of result dicts."""
    results = []
    for Tc in T_core_values:
        res = compute_temperature_profile(
            T_surf, Tc, core_mode=core_mode, verbose=verbose, **params)
        res["T_core"] = Tc
        results.append(res)
        status = "ok " if res["converged"] else "NOT CONVERGED"
        modes = "".join("C" if c else "-" for c in res["convective"][1:])
        print(f"T_core = {Tc:7.0f} K  C/MR^2 = {res['I_norm']:.4f}  centre = {res['T'][0]:7.0f} K  "
              f"Q = {res['Q']:.3e} W  convective(layers 1..)= {modes}  {status}")
    return results


import os
import glob
import numpy as np
import matplotlib.pyplot as plt


def plot_range(results, names, T_surf, fname="interior_profiles_range.png",
               compareWithBurnman=True, burnman_dir=".", 
               burnman_pattern="Burnman_t_prof_*.npz", show=True):
    """T(r) for every T_core (one labelled line each) + heat flow vs T_core."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(
        13, 5.5), gridspec_kw=dict(width_ratios=[2, 1]))
    colors = plt.cm.plasma(np.linspace(0.05, 0.9, len(results)))
    
    for res, c in zip(results, colors):
        a1.plot(res["T"], res["r"] / 1e3, color=c,
                label=f"T_core = {res['T_core']:.0f} K")

    if compareWithBurnman:
        search_path = os.path.join(burnman_dir, burnman_pattern)
        burnman_files = sorted(glob.glob(search_path))
        
        if burnman_files:
            bm_colors = plt.cm.Greys(np.linspace(0.45, 0.9, len(burnman_files)))
            for bfile, bc in zip(burnman_files, bm_colors):
                # Extract suffix (e.g., "1350K") from "Burnman_t_prof_1350K.npz"
                tag = os.path.splitext(os.path.basename(bfile))[0].replace("Burnman_t_prof_", "")
                
                with np.load(bfile) as burn:
                    # Support both original keys and descriptive keys
                    r_km = burn["first_array"] if "first_array" in burn else burn["radii_km"]
                    temp_k = burn["second_array"] if "second_array" in burn else burn["temperature_K"]
                    
                    a1.plot(temp_k, r_km, linestyle="--", color=bc, lw=1.2,
                            label=f"BurnMan ({tag})")
        else:
            print(f"Warning: No BurnMan files found matching '{search_path}'")

    rb = results[0]["rb"]
    for l, name in enumerate(names):
        if 0 < l:
            a1.axhline(rb[l] / 1e3, color="grey", lw=0.6, ls="--")
        a1.text(0.99, 0.5 * (rb[l] + rb[l + 1]) / 1e3, name, ha="right", va="center", fontsize=8,
                transform=a1.get_yaxis_transform(), color="dimgrey")
                
    a1.axvline(T_surf, color="k", lw=0.5, ls=":")
    a1.set_xlabel("Temperature [K]")
    a1.set_ylabel("Radius [km]")
    a1.set_title(f"Interior temperature profiles (core_mode = {results[0]['core_mode']})")
    a1.legend(loc="lower left", fontsize=8, ncol=2 if compareWithBurnman else 1)
    a1.grid(alpha=0.3)

    Tc = [r["T_core"] for r in results]
    flux = [r["Q"] / (4 * np.pi * r["rb"][-1] ** 2) * 1e3 for r in results]
    a2.plot(Tc, flux, "o-", color="tab:red")
    a2.set_xlabel("T_core at ICB [K]")
    a2.set_ylabel("Surface heat flux [mW/m$^2$]")
    a2.set_title("Heat flux vs core temperature")
    a2.grid(alpha=0.3)
    
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    print(f"saved {fname}")
    if show:
        plt.show()
    plt.close(fig)


# ----------------------------------------------------------------------------
# Example: Earth-like planet
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    names = ["Inner core", "Outer core", "Lower mantle",
             "Upper mantle", "Lithosphere", "Crust"]

    # ---- boundary conditions ----
    T_surf = 300  # [K]
    # [K] range of core (ICB) temperatures
    T_core_values = np.arange(3640, 7001, 750.0)
    CORE_MODE = "conductive"  # "conductive" or "isothermal"
    # [W] heat generated inside the inner core (conductive mode only)
    Q_IC = 1e12

    # ---- layer geometry (centre -> surface) ----
    # upper mantle split: 620 km convecting + 100 km conductive mantle lithosphere (stagnant lid)
    thickness = np.array([1221, 2259, 2171, 620, 100, 30]) * 1e3  # [m]

    # ---- reference state: ONLY used to compute rho(P, T) ----
    T_ref = np.array([5800.0, 4500.0, 2600.0, 1500.0, 1000.0, 500.0])  # [K]
    P_ref = np.array([347.0, 233.0, 80.0, 12.5, 2.0, 0.5]) * 1e9  # [Pa]
    rho_ref = np.array([12.95, 11.05, 5.0, 3.9, 3.35, 2.7]) * 1e3  # [kg/m3]

    # ---- other material properties ----
    alpha = np.array([0.7, 1.2, 1.75, 3, 3, 3]) * 1e-5  # [1/K]
    K = np.array([1400, 975, 650, 100, 100, 55]) * 1e9  # [Pa]
    k_th = np.array([206.5, 89.5, 9.5, 5, 5, 2.3])  # [W/(m K)]
    Cp = np.array([750, 800, 1225, 1225, 1225, 850], float)  # [J/(kg K)]
    K_prime = np.array([3.0, 4.0, 3.8, 4.5, 4.5, 4.5])  # dK/dP at the reference state [-]

    # ---- viscosity (0 reference viscosity = solid, never convects) ----
    # lithosphere + crust = stagnant lid  # [Pa s]
    eta_ref = np.array([0.0, 1e-2, 1e22, 1e21, 0.0, 0.0])
    E_act = np.array([0.0, 0.0, 3.0e5, 3.0e5, 0.0, 2.5e5])  # [J/mol]
    V_act = np.array([0.0, 0.0, 1.1e-6, 5.0e-6, 0.0, 0.0])  # [m3/mol]
    T_visc_ref = T_ref.copy()  # [K]

    # interflow[i]: material flow possible between layer i and i+1 (no boundary layer between them)
    # lower <-> upper mantle connected
    interflow = [False, False, True, False, False]

    params = dict(thickness=thickness, T_ref=T_ref, P_ref=P_ref, rho_ref=rho_ref,
                  alpha=alpha, K=K, K_prime=K_prime, k_th=k_th, Cp=Cp,
                  E_act=E_act, V_act=V_act, T_visc_ref=T_visc_ref, eta_ref=eta_ref,
                  interflow=interflow, Q_ic=Q_IC)

    results = run_range(T_core_values, T_surf, params, core_mode=CORE_MODE)
    Prints = False
    if Prints:
        for res in results:  # full result block for every core temperature
            print(f"\n################  T_core = {
                  res['T_core']:.0f} K  ################")
            report(res, names)

    Plots = True
    if Plots:
        plot(results, names)                # rho, P, g overlaid for all T_core
        # T(r) + surface heat flux vs T_core
        plot_range(results, names, T_surf)
    export_latex_table(results)
