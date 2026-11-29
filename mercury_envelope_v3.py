"""
Mercury interior envelope built on the V6 steady-state thermal/structure model.

Idea
----
For every candidate interior STRUCTURE (core radius, inner-core fraction, solid FeS layer,
mantle density, thermal state) the light-element content of the liquid outer core is solved
for so that the model reproduces Mercury's observed MASS exactly. The resulting model is then
kept ("accepted") if its normalised polar moment of inertia C/MR^2 and the fraction of it carried
by the solid outer shell, Cm/C, agree with the geodetic observations. The set of accepted models
is the "envelope" of interior structures consistent with mass, radius and moment of inertia.

Layer stack (centre -> surface)
-------------------------------
  0  Inner core   solid Fe            (layer 0 of V6: never convects, core_mode applies)
  1  Outer core   liquid Fe + S (or Si)  -> density set by the light-element fraction x_le
  2  FeS layer    solid FeS           (optional: only if D_FES > 0)
  3  Mantle       convecting silicate (stagnant-lid regime)
  4  Lithosphere  conductive mantle lid (eta_ref = 0)
  5  Crust        conductive

Cm is the moment of inertia of everything above the LIQUID core (FeS layer + mantle + lid + crust),
because that is the shell that librates independently of the fluid core.

Observational constraints (full references in MERCURY_GUIDE.md, section 6)
  R    = 2439.4 km                 Perry et al. 2015 (2439.36 +- 0.02 km)
  M    = 3.3011e23 kg              Margot et al. 2018, from GM of Mazarico et al. 2014
  C/MR^2 = 0.346 +- 0.011          Stark et al. 2015 (Margot et al. 2012: 0.346 +- 0.014)
  Cm/C   = 0.431 +- 0.025          Margot et al. 2012 (Stark et al. 2015: 0.421 +- 0.021)
  Margot et al. 2018 recommend the weighted means C/MR^2 = 0.346 +- 0.009, Cm/C = 0.425 +- 0.016.
  Genova et al. 2019 give C/MR^2 = 0.333 +- 0.005. Swap the numbers below to test either.
Material values: see the sources table in MERCURY_GUIDE.md. Several are the author's estimates
and are marked there; Hauck et al. 2013, Table 1 is the recommended replacement set.

Every material number below is an illustrative first-order value, chosen to be in the right range
for the pressures inside Mercury (0-40 GPa). Replace them with your preferred EOS data.

Run:  python mercury_envelope.py        (needs numpy, matplotlib, scipy; uses all CPU cores)
"""

import csv
import itertools
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from interior_v6 import compute_temperature_profile, cumtrapz  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

# ----------------------------------------------------------------------------
# Observations
# ----------------------------------------------------------------------------
R_MERC = 2439.4e3          # [m]
M_OBS = 3.3011e23          # [kg]
MOI_OBS, MOI_SIG = 0.346, 0.011   # Stark et al. 2015
CMC_OBS, CMC_SIG = 0.431, 0.025   # Margot et al. 2012
N_SIGMA = 1.0              # acceptance window in units of sigma

# ----------------------------------------------------------------------------
# Boundary conditions / numerics
# ----------------------------------------------------------------------------
T_SURF = 440.0             # [K] mean surface temperature (strong latitudinal/longitudinal range)
CORE_MODE = "conductive"
Q_IC = 1e9                 # [W] heat produced inside the (small) inner core
N_GRID = 1500              # radial points (V6 default 3000; 1500 is ~0.1 % on M and C)
TOL = 0.1                  # [K] thermal convergence tolerance

D_CRUST = 35e3             # [m]  Padovan et al. 2015: ~35 +- 18 km
D_LID = 100e3              # [m]  conductive mantle lithosphere (stagnant lid)
MIN_CONV_MANTLE = 20e3     # [m]  skip geometries that leave less convecting mantle than this

# ----------------------------------------------------------------------------
# Sweep axes  (edit these to widen / refine the envelope)
# ----------------------------------------------------------------------------
R_CMB_VALUES = np.arange(1900e3, 2221e3, 10e3)  # [m] top of the metal+sulfide core (= mantle base)
F_IC_VALUES = [0.02, 0.3, 0.5, 0.7]             # inner-core radius / R_liquid-core top (0.02 ~ none)
D_FES_VALUES = [0.0, 40e3, 80e3]                # [m] solid FeS layer at the top of the core
RHO_MANTLE_VALUES = [3000.0, 3150.0, 3300.0, 3450.0]  # [kg/m3] mantle reference density
T_CORE_VALUES = [2000, 2100, 2200.0]                        # [K] ICB temperature (add values to sweep thermal state)
LIGHT_ELEMENT = "Si"                             # "S" or "Si": light element in the liquid core
X_LE_MAX = 0.30                                 # upper bound of the light-element mass fraction


# ----------------------------------------------------------------------------
# Materials
# ----------------------------------------------------------------------------
def liquid_core_ref(x, element=LIGHT_ELEMENT):
    """Reference density and bulk modulus of the liquid Fe-alloy at P_ref = 20 GPa, T_ref = 2000 K.

    x = light-element MASS fraction.
      S : ideal mixing of volumes of liquid Fe (7850 kg/m3, K 210 GPa) and liquid FeS
          (5200 kg/m3, K 100 GPa); mass fraction of FeS = x * M_FeS / M_S = 2.742 x.
      Si: linear density decrease, drho/rho ~ -0.75 per unit mass fraction Si (solid/liquid Fe-Si
          data at moderate pressure), K decreases mildly.
    """
    rho_fe, K_fe = 7850.0, 210e9
    if element == "S":
        w = min(2.742 * x, 1.0)
        rho_fes, K_fes = 5200.0, 100e9
        rho = 1.0 / ((1 - w) / rho_fe + w / rho_fes)
        K = (1 - w) * K_fe + w * K_fes
    elif element == "Si":
        rho = rho_fe * (1 - 0.75 * x)
        K = K_fe * (1 - 0.3 * x)
    else:
        raise ValueError("element must be 'S' or 'Si'")
    return rho, K


# per layer: rho_ref, T_ref, P_ref, alpha, K, Kp, k_th, Cp, eta_ref, E_act, V_act, T_visc_ref
# Density follows a 3rd-order Birch-Murnaghan EoS about (P_ref, T_ref) (see interior_v6.py);
# Kp = dK/dP at the reference state. Kp values are illustrative first-order estimates
# (solid/liquid Fe ~4.5-5, FeS ~4.5, silicates ~4.3) -- replace with your preferred EOS data.
MAT = {
    "Inner core":  dict(rho=8300., T=2200., P=35e9, alpha=4e-5, K=290e9, Kp=4.5, k=40., Cp=800.,
                        eta=0.0, E=0.0, V=0.0),
    "Outer core":  dict(rho=None, T=2000., P=20e9, alpha=5e-5, K=None, Kp=5.0, k=40., Cp=840.,
                        eta=1e-2, E=0.0, V=0.0),
    "FeS layer":   dict(rho=4800., T=1800., P=6e9, alpha=5e-5, K=80e9, Kp=4.5, k=5., Cp=600.,
                        eta=0.0, E=0.0, V=0.0),
    "Mantle":      dict(rho=None, T=1700., P=3e9, alpha=3e-5, K=125e9, Kp=4.3, k=4., Cp=1200.,
                        eta=1e20, E=3.0e5, V=6e-6),
    "Lithosphere": dict(rho=None, T=1000., P=1e9, alpha=3e-5, K=125e9, Kp=4.3, k=4., Cp=1200.,
                        eta=0.0, E=0.0, V=0.0),
    "Crust":       dict(rho=2900., T=700., P=0.2e9, alpha=3e-5, K=70e9, Kp=4.5, k=2.5, Cp=1000.,
                        eta=0.0, E=0.0, V=0.0),
}


def build_params(R_cmb, f_ic, d_fes, rho_m, x_le):
    """Translate one structure into the keyword arguments of compute_temperature_profile."""
    r_liq = R_cmb - d_fes # top of the liquid core
    r_ic = f_ic * r_liq
    d_mantle = R_MERC - R_cmb - D_LID - D_CRUST
    names = ["Inner core", "Outer core"] + (["FeS layer"] if d_fes > 0 else []) + \
            ["Mantle", "Lithosphere", "Crust"]
    thick = [r_ic, r_liq - r_ic] + ([d_fes] if d_fes > 0 else []) + [d_mantle, D_LID, D_CRUST]

    rho_oc, K_oc = liquid_core_ref(x_le)
    cols = {k: [] for k in ("rho", "T", "P", "alpha", "K", "Kp", "k", "Cp", "eta", "E", "V")}
    for nm in names:
        m = dict(MAT[nm])
        if nm == "Outer core":
            m["rho"], m["K"] = rho_oc, K_oc
        if nm in ("Mantle", "Lithosphere"):
            m["rho"] = rho_m
        for k in cols:
            cols[k].append(m[k])
    a = {k: np.array(v, float) for k, v in cols.items()}
    params = dict(thickness=np.array(thick), T_ref=a["T"], P_ref=a["P"], rho_ref=a["rho"],
                  alpha=a["alpha"], K=a["K"], K_prime=a["Kp"], k_th=a["k"], Cp=a["Cp"],
                  E_act=a["E"], V_act=a["V"], T_visc_ref=a["T"].copy(), eta_ref=a["eta"],
                  interflow=[False] * (len(names) - 1), Q_ic=Q_IC)
    return params, names


def run_model(R_cmb, f_ic, d_fes, rho_m, x_le, T_core):
    params, names = build_params(R_cmb, f_ic, d_fes, rho_m, x_le)
    res = compute_temperature_profile(T_SURF, T_core, core_mode=CORE_MODE, n=N_GRID, tol=TOL,
                                      verbose=False, **params)
    # Cm: moment of inertia of the solid shell above the liquid core
    r, rho = res["r"], res["rho"]
    r_liq = R_cmb - d_fes
    shell = r >= r_liq
    Cm = 8 * np.pi / 3 * cumtrapz(rho[shell] * r[shell] ** 4, r[shell])[-1]
    res["Cm_C"] = Cm / res["I"]
    res["names"] = names
    return res


# ----------------------------------------------------------------------------
# One structure: solve x_le for the mass, then evaluate the constraints
# ----------------------------------------------------------------------------
def solve_structure(args):
    R_cmb, f_ic, d_fes, rho_m, T_core = args
    rec = dict(R_cmb_km=R_cmb / 1e3, f_ic=f_ic, d_FeS_km=d_fes / 1e3, rho_mantle=rho_m, T_core=T_core,
               x_le=np.nan, M=np.nan, MoI=np.nan, Cm_C=np.nan, accepted=False, status="")
    if R_MERC - R_cmb - D_LID - D_CRUST < MIN_CONV_MANTLE:
        rec["status"] = "mantle too thin"
        return rec, None

    mass_err = lambda x: run_model(R_cmb, f_ic, d_fes, rho_m, x, T_core)["M"][-1] / M_OBS - 1
    lo, hi = mass_err(0.0), mass_err(X_LE_MAX)
    if lo < 0:
        rec["status"] = "too light even with pure Fe"
        return rec, None
    if hi > 0:
        rec["status"] = f"too heavy even with x={X_LE_MAX}"
        return rec, None
    x = brentq(mass_err, 0.0, X_LE_MAX, xtol=1e-5)
    res = run_model(R_cmb, f_ic, d_fes, rho_m, x, T_core)

    r, rb, rho = res["r"], res["rb"], res["rho"]
    oc = (r > rb[1]) & (r <= rb[2])
    rho_core_mean = 3 * cumtrapz(rho * r**2 * (r <= R_cmb), r)[-1] / R_cmb**3
    rec.update(x_le=x, M=res["M"][-1], MoI=res["I_norm"], Cm_C=res["Cm_C"],
               rho_core_mean=rho_core_mean, rho_oc_mean=rho[oc].mean(),
               P_center_GPa=res["P"][0] / 1e9, P_cmb_GPa=np.interp(R_cmb, r, res["P"]) / 1e9,
               T_center=res["T"][0], T_cmb=np.interp(R_cmb, r, res["T"]),
               q_surf_mW=res["Q"] / (4 * np.pi * R_MERC**2) * 1e3,
               mantle_convects=bool(res["convective"][res["names"].index("Mantle")]),
               converged=res["converged"], status="ok")
    rec["accepted"] = (res["converged"] and
                       abs(rec["MoI"] - MOI_OBS) <= N_SIGMA * MOI_SIG and
                       abs(rec["Cm_C"] - CMC_OBS) <= N_SIGMA * CMC_SIG)
    prof = dict(r=r, rho=rho, P=res["P"], T=res["T"], g=res["g"]) if rec["accepted"] else None
    return rec, prof


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------
def save_csv(records, fname):
    keys = list(dict.fromkeys(k for rec in records for k in rec))
    with open(fname, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(records)
    print(f"saved {fname}")


def plot_envelope(records, profiles, fname):
    ok = [r for r in records if r["status"] == "ok"]
    acc = [r for r in ok if r["accepted"]]
    get = lambda rs, k: np.array([r[k] for r in rs])

    fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))

    # (a) constraint space
    a = ax[0, 0]
    sc = a.scatter(get(ok, "MoI"), get(ok, "Cm_C"), c=get(ok, "R_cmb_km"), s=10, cmap="viridis")
    a.scatter(get(acc, "MoI"), get(acc, "Cm_C"), facecolor="none", edgecolor="r", s=30, lw=0.8,
              label=f"accepted ({len(acc)})")
    for k, ls in ((1, "-"), (2, ":")):
        a.add_patch(plt.Rectangle((MOI_OBS - k * MOI_SIG, CMC_OBS - k * CMC_SIG), 2 * k * MOI_SIG,
                                  2 * k * CMC_SIG, fill=False, ec="k", ls=ls, lw=1.2))
    a.set_xlabel("C/MR$^2$")
    a.set_ylabel("C$_m$/C")
    a.set_title("(a) Mass-matched models vs. observations (1$\\sigma$, 2$\\sigma$)")
    fig.colorbar(sc, ax=a, label="R$_{cmb}$ [km]")
    a.legend(fontsize=8)

    # (b) core radius vs light-element fraction
    a = ax[0, 1]
    sc = a.scatter(get(ok, "R_cmb_km"), 100 * get(ok, "x_le"), c=get(ok, "MoI"), s=12, cmap="coolwarm")
    a.scatter(get(acc, "R_cmb_km"), 100 * get(acc, "x_le"), facecolor="none", edgecolor="k", s=36, lw=0.9)
    a.set_xlabel("R$_{cmb}$ (top of metal + FeS) [km]")
    a.set_ylabel(f"{LIGHT_ELEMENT} in liquid core [wt%]")
    a.set_title("(b) Light element needed to match the mass (circled = accepted)")
    fig.colorbar(sc, ax=a, label="C/MR$^2$")

    # (c) core radius vs mean core density
    a = ax[0, 2]
    for rm, mk in zip(RHO_MANTLE_VALUES, "osD^"):
        s = [r for r in ok if r["rho_mantle"] == rm]
        sa = [r for r in s if r["accepted"]]
        a.scatter(get(s, "R_cmb_km"), get(s, "rho_core_mean"), marker=mk, s=10, color="lightgrey")
        a.scatter(get(sa, "R_cmb_km"), get(sa, "rho_core_mean"), marker=mk, s=22,
                  label=f"$\\rho_m$ = {rm:.0f}")
    a.set_xlabel("R$_{cmb}$ [km]")
    a.set_ylabel("Mean density of core (r < R$_{cmb}$) [kg/m$^3$]")
    a.set_title("(c) Core size - density trade-off (grey = rejected)")
    a.legend(fontsize=8, title="accepted")

    # (d-f) envelope of radial profiles
    for a, key, fac, xl in ((ax[1, 0], "rho", 1, "Density [kg/m$^3$]"),
                            (ax[1, 1], "P", 1e-9, "Pressure [GPa]"),
                            (ax[1, 2], "T", 1, "Temperature [K]")):
        if profiles:
            rr = np.linspace(0, R_MERC, 1000)
            Y = np.array([np.interp(rr, p["r"], p[key]) * fac for p in profiles])
            a.fill_betweenx(rr / 1e3, Y.min(0), Y.max(0), color="tab:orange", alpha=0.35,
                            label="accepted envelope")
            a.plot(np.median(Y, 0), rr / 1e3, color="tab:red", lw=1.5, label="median")
        a.set_xlabel(xl)
        a.set_ylabel("Radius [km]")
        a.grid(alpha=0.3)
        if acc:
            a.axhspan(min(get(acc, "R_cmb_km")), max(get(acc, "R_cmb_km")), color="grey", alpha=0.15,
                      label="R$_{cmb}$ range")
        a.legend(fontsize=8, loc="lower left")
    ax[1, 0].set_title("(d) Density envelope")
    ax[1, 1].set_title("(e) Pressure envelope")
    ax[1, 2].set_title("(f) Temperature envelope")

    fig.suptitle(f"Mercury interior envelope: {len(acc)} of {len(ok)} mass-matched models accepted "
                 f"(C/MR$^2$ = {MOI_OBS}$\\pm${N_SIGMA * MOI_SIG:.3f}, "
                 f"C$_m$/C = {CMC_OBS}$\\pm${N_SIGMA * CMC_SIG:.3f})", fontsize=12)
    fig.tight_layout()
    fig.savefig(fname, dpi=140)
    plt.close(fig)
    print(f"saved {fname}")


def summarise(records, fname):
    acc = [r for r in records if r["accepted"]]
    rows = [("R_cmb_km", "Core radius R$_{cmb}$", "km", "{:.0f}"),
            ("x_le", f"{LIGHT_ELEMENT} in liquid core", "wt\\%", "{:.1f}"),
            ("rho_core_mean", "Mean core density", "kg m$^{-3}$", "{:.0f}"),
            ("rho_mantle", "Mantle density", "kg m$^{-3}$", "{:.0f}"),
            ("d_FeS_km", "Solid FeS layer", "km", "{:.0f}"),
            ("f_ic", "R$_{ic}$/R$_{liq}$", "-", "{:.2f}"),
            ("MoI", "C/MR$^2$", "-", "{:.4f}"),
            ("Cm_C", "C$_m$/C", "-", "{:.3f}"),
            ("P_center_GPa", "Central pressure", "GPa", "{:.1f}"),
            ("P_cmb_GPa", "CMB pressure", "GPa", "{:.2f}"),
            ("T_cmb", "CMB temperature", "K", "{:.0f}"),
            ("q_surf_mW", "Surface heat flux", "mW m$^{-2}$", "{:.1f}")]
    lines = [r"\begin{table}[htbp]", r"  \centering", r"  \begin{tabular}{lccc}", r"    \toprule",
             r"    Quantity & Unit & Min & Max \\", r"    \midrule"]
    print(f"\nAccepted models: {len(acc)}")
    for key, lab, unit, fmt in rows:
        v = np.array([r[key] for r in acc], float) * (100 if key == "x_le" else 1)
        if v.size == 0:
            continue
        lines.append(f"    {lab} & {unit} & {fmt.format(v.min())} & {fmt.format(v.max())} \\\\")
        print(f"  {key:<15} {fmt.format(v.min()):>8} .. {fmt.format(v.max()):<8}")
    lines += [r"    \bottomrule", r"  \end{tabular}",
              r"  \caption{Range of Mercury interior models matching $M$, $R$, $C/MR^2$ and $C_m/C$.}",
              r"  \label{tab:mercury_envelope}", r"\end{table}"]
    with open(fname, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"saved {fname}")


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    grid = list(itertools.product(R_CMB_VALUES, F_IC_VALUES, D_FES_VALUES, RHO_MANTLE_VALUES, T_CORE_VALUES))
    print(f"{len(grid)} structures, light element = {LIGHT_ELEMENT}")
    t0 = time.time()
    with Pool() as pool:
        out = pool.map(solve_structure, grid, chunksize=4)
    print(f"done in {time.time() - t0:.0f} s")
    records = [o[0] for o in out]
    profiles = [o[1] for o in out if o[1] is not None]

    ok = [r for r in records if r["status"] == "ok"]
    print(f"mass-matched: {len(ok)}   accepted: {sum(r['accepted'] for r in records)}   "
          f"not converged: {sum(not r.get('converged', True) for r in ok)}")
    for s in sorted({r['status'] for r in records} - {"ok"}):
        print(f"  rejected before fit ({s}): {sum(r['status'] == s for r in records)}")

    save_csv(records, os.path.join(OUT, "mercury_models.csv"))
    plot_envelope(records, profiles, os.path.join(OUT, "mercury_envelope.png"))
    summarise(records, os.path.join(OUT, "mercury_envelope_table.tex"))
