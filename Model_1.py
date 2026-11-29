"""
Model 1 (M1): multi-layer HOMOGENEOUS Mercury -- every layer has one constant average density.

Layer stack (centre -> surface), identical geometry to the M2 envelope (mercury_envelope_v2.py):
    inner core   solid Fe        rho_ic = 8300  kg/m3   (M2 reference density of solid Fe, 35 GPa / 2200 K)
    outer core   liquid Fe-Si    rho_oc = 7850 (1 - 0.75 x_le)   (M2 liquid-alloy law at 20 GPa / 2000 K)
    FeS layer    solid FeS       rho_fes = 4800 kg/m3   (thickness d_FeS in {0, 40, 80} km; M2 reference value)
    mantle       silicate        rho_m  in [3000, 3450] kg/m3   (conductive lid merged into the mantle: same density)
    crust        silicate        rho_cr = 2900 kg/m3,  35 km (Padovan et al. 2015)
no compression and no temperature dependence: the densities are the M2 reference-state values, so
M1 vs M2 isolates the effect of self-compression + thermal expansion.

Numerics (assignment item 2): M and g are integrated outward, P inward, with the cumulative trapezoid rule on a
grid that is refined per layer (step DR = 1.63 km ~ N = 1500 over R) and has DUPLICATED nodes on every layer
boundary, so the density jump is represented exactly. verify_numerics() reproduces the uniform-sphere
test (analytical g, P, C/MR^2) and the step-size convergence of the Euler and trapezoid schemes.

What the script does
  1. verify_numerics()   Euler vs trapezoid vs analytical uniform sphere, convergence in dr
  2. sensitivity         the least-known parameter R_cmb (and rho_m, f_ic, d_FeS) vs M, C/MR^2, Cm/C
  3. three fitted models (min / mean / max observations): R_cmb and the outer-core density are solved so that
                         M and C/MR^2 reach the min / mean / max values of Table 1; Cm/C is then a prediction
  4. envelope grid       same grid as M2; x_le solved for M = M_obs; accept on C/MR^2 and Cm/C (1 sigma)
Outputs (./output): m1_sensitivity.png, m1_profiles.png, m1_envelope.png, m1_fitted_models.csv,
                    m1_grid.csv, m1_table.tex

Run:  python mercury_m1.py            (numpy, scipy, matplotlib; runs in a few seconds)
"""

import csv
import itertools
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq, fsolve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mercury_envelope_v3 as env  # noqa: E402   observations, grid axes, liquid_core_ref

G = 6.6743e-11
R = env.R_MERC
OUT = env.OUT
DR = 1.63e3 # [m] target step of the numerical profiles

RHO_IC, RHO_FES, RHO_CR = 8300.0, 4800.0, 2900.0
D_CR = env.D_CRUST
# baseline structure used for the sensitivity study and the three fitted models
BASE = dict(f_ic=0.5, d_fes=0.0, rho_m=3300.0)

# Table 1 min / mean / max targets (mass, MoI)
CASES = {"Min": (3.3010e23, 0.335), "Mean": (3.3011e23, 0.346), "Max": (3.3012e23, 0.357)}


# ----------------------------------------------------------------------------
# Structure
# ----------------------------------------------------------------------------
def structure(R_cmb, f_ic, d_fes, rho_oc, rho_m):
    """Layer boundaries [m] and densities [kg/m3]; zero-thickness FeS layer is kept (width 0)."""
    r_liq = R_cmb - d_fes
    r_ic = f_ic * r_liq
    rb = np.array([0.0, r_ic, r_liq, R_cmb, R - D_CR, R])
    rho = np.array([RHO_IC, rho_oc, RHO_FES, rho_m, RHO_CR])
    return rb, rho


def exact_integrals(rb, rho):
    """Closed-form M, C and Cm for piecewise-constant density (reference for the numerical scheme)."""
    M = np.sum(4 * np.pi / 3 * rho * np.diff(rb ** 3))
    I = np.sum(8 * np.pi / 15 * rho * np.diff(rb ** 5))
    Cm = np.sum(8 * np.pi / 15 * rho[2:] * np.diff(rb[2:] ** 5)) # everything above the liquid core
    return M, I, Cm


def scalars(R_cmb, f_ic, d_fes, rho_oc, rho_m):
    rb, rho = structure(R_cmb, f_ic, d_fes, rho_oc, rho_m)
    M, I, Cm = exact_integrals(rb, rho)
    return M, I / (M * R ** 2), Cm / I


def cumtrapz(y, x):
    out = np.zeros_like(y, dtype=float)
    out[1:] = np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))
    return out


def profiles(R_cmb, f_ic, d_fes, rho_oc, rho_m, dr=DR):
    """Numerical r, rho, g, P (and M, C, Cm) with duplicated nodes on the layer boundaries."""
    rb, rho_l = structure(R_cmb, f_ic, d_fes, rho_oc, rho_m)
    r, rho, lid = [], [], []
    for l in range(5):
        th = rb[l + 1] - rb[l]
        if th <= 0:
            continue
        n = max(2, int(np.ceil(th / dr)) + 1)
        r.append(np.linspace(rb[l], rb[l + 1], n))
        rho.append(np.full(n, rho_l[l]))
        lid.append(np.full(n, l))
    r, rho, lid = map(np.concatenate, (r, rho, lid))
    M = cumtrapz(4 * np.pi * r ** 2 * rho, r)
    g = np.zeros_like(r)
    g[1:] = G * M[1:] / r[1:] ** 2
    f = rho * g
    P = cumtrapz(f[::-1], -r[::-1])[::-1] # P(R) = 0, integrated inward
    Icum = cumtrapz(8 * np.pi / 3 * rho * r ** 4, r)
    i_liq = np.argmax(lid >= 2)                          # first node above the liquid core
    I, Cm = Icum[-1], Icum[-1] - Icum[i_liq]
    return dict(r=r, rho=rho, g=g, P=P, M=M[-1], MoI=I / (M[-1] * R ** 2), CmC=Cm / I, rb=rb, rho_l=rho_l)


def rho_core_mean(rb, rho):
    """Mass-weighted mean density of everything below R_cmb (inner + outer core + FeS layer)."""
    m = 4 * np.pi / 3 * rho[:3] * np.diff(rb[:4] ** 3)
    v = 4 * np.pi / 3 * np.diff(rb[:4] ** 3)
    return m.sum() / v.sum()


# ----------------------------------------------------------------------------
# 1. Numerical verification against the uniform sphere
# ----------------------------------------------------------------------------
def verify_numerics(rho0=3000.0):
    print("Uniform sphere, rho0 = %.0f kg/m3: relative error vs analytical solution" % rho0)
    print("   N    dr[km] |  trapezoid: g(R)    P_c     C/MR2  |  forward Euler: g(R)    P_c     C/MR2")
    rows = []
    for N in (100, 200, 400, 750, 1500, 3000):
        r = np.linspace(0, R, N)
        dr = r[1]
        rho = np.full(N, rho0)
        gA = 4 / 3 * np.pi * G * rho0 * R
        PA = 2 / 3 * np.pi * G * rho0 ** 2 * R ** 2
        # trapezoid
        M = cumtrapz(4 * np.pi * r ** 2 * rho, r)
        g = np.zeros(N)
        g[1:] = G * M[1:] / r[1:] ** 2
        P = cumtrapz((rho * g)[::-1], -r[::-1])[::-1]
        I = 8 * np.pi / 3 * np.trapz(rho * r ** 4, r)
        t = (g[-1] / gA - 1, P[0] / PA - 1, I / (M[-1] * R ** 2) / 0.4 - 1)
        # forward Euler (explicit, left-point rule)
        Me = np.concatenate([[0], np.cumsum(4 * np.pi * r[:-1] ** 2 * rho0 * dr)])
        ge = np.zeros(N)
        ge[1:] = G * Me[1:] / r[1:] ** 2
        Pe = np.concatenate([np.cumsum((rho0 * ge[1:] * dr)[::-1])[::-1], [0.0]])
        Ie = np.sum(8 * np.pi / 3 * rho0 * r[:-1] ** 4 * dr)
        e = (ge[-1] / gA - 1, Pe[0] / PA - 1, Ie / (Me[-1] * R ** 2) / 0.4 - 1)
        print(f"{N:5d} {dr / 1e3:8.2f} | " + " ".join(f"{v:+9.1e}" for v in t) + " | " +
              " ".join(f"{v:+9.1e}" for v in e))
        rows.append((N, dr, t, e))
    return rows


# ----------------------------------------------------------------------------
# 2. Sensitivity
# ----------------------------------------------------------------------------
def rho_oc_of(x):
    return env.liquid_core_ref(x)[0]


def sensitivity():
    rho_oc0 = rho_oc_of(0.10)                    # baseline: 10 wt% Si
    Rc = np.arange(1900e3, 2221e3, 10e3)
    out = {"R_cmb": Rc}
    for rm in env.RHO_MANTLE_VALUES:
        out[rm] = np.array([scalars(rc, BASE["f_ic"], BASE["d_fes"], rho_oc0, rm) for rc in Rc])
    # one-at-a-time spans around the baseline  (R_cmb = 2020 km)
    base = scalars(2020e3, BASE["f_ic"], BASE["d_fes"], rho_oc0, BASE["rho_m"])
    spans = {}
    for name, fn in (("R_cmb 1900 -> 2220 km", lambda v: scalars(v, BASE["f_ic"], BASE["d_fes"], rho_oc0, BASE["rho_m"])),
                     ("rho_m 3000 -> 3450", lambda v: scalars(2020e3, BASE["f_ic"], BASE["d_fes"], rho_oc0, v)),
                     ("x_le 0 -> 0.25 (rho_oc)", lambda v: scalars(2020e3, BASE["f_ic"], BASE["d_fes"], rho_oc_of(v), BASE["rho_m"])),
                     ("f_ic 0.02 -> 0.7", lambda v: scalars(2020e3, v, BASE["d_fes"], rho_oc0, BASE["rho_m"])),
                     ("d_FeS 0 -> 80 km", lambda v: scalars(2020e3, BASE["f_ic"], v, rho_oc0, BASE["rho_m"]))):
        lo_hi = {"R_cmb 1900 -> 2220 km": (1900e3, 2220e3), "rho_m 3000 -> 3450": (3000., 3450.),
                 "x_le 0 -> 0.25 (rho_oc)": (0.0, 0.25), "f_ic 0.02 -> 0.7": (0.02, 0.7),
                 "d_FeS 0 -> 80 km": (0.0, 80e3)}[name]
        a, b = fn(lo_hi[0]), fn(lo_hi[1])
        spans[name] = (100 * (b[0] / a[0] - 1), b[1] - a[1], b[2] - a[2])
    return out, rho_oc0, base, spans


def plot_sensitivity(sens, fname):
    Rc = sens["R_cmb"] / 1e3
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    cols = plt.cm.viridis(np.linspace(0, 1, len(env.RHO_MANTLE_VALUES)))
    for rm, c in zip(env.RHO_MANTLE_VALUES, cols):
        d = sens[rm]
        ax[0].plot(Rc, d[:, 0] / env.M_OBS, color=c, label=f"$\\rho_m$ = {rm:.0f}")
        ax[1].plot(Rc, d[:, 1], color=c)
        ax[2].plot(Rc, d[:, 2], color=c)
    ax[0].axhspan(3.3010e23 / env.M_OBS, 3.3012e23 / env.M_OBS, color="grey", alpha=0.3, label="obs")
    ax[1].axhspan(env.MOI_OBS - env.MOI_SIG, env.MOI_OBS + env.MOI_SIG, color="grey", alpha=0.3)
    ax[2].axhspan(env.CMC_OBS - env.CMC_SIG, env.CMC_OBS + env.CMC_SIG, color="grey", alpha=0.3)
    ax[0].set_ylabel("M / M$_{obs}$")
    ax[1].set_ylabel("C/MR$^2$")
    ax[2].set_ylabel("C$_m$/C")
    ax[0].set_yscale("log")
    for a, t in zip(ax, ("(a) mass", "(b) moment of inertia factor", "(c) outer-shell fraction")):
        a.set_xlabel("R$_{cmb}$ [km]")
        a.set_title(t)
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.suptitle("M1 sensitivity to the core radius (f$_{ic}$ = %.1f, no FeS, 10 wt%% Si outer core; grey = observations)" % BASE["f_ic"])
    fig.tight_layout()
    fig.savefig(fname, dpi=140)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 3. Three fitted models
# ----------------------------------------------------------------------------
def fit_case(M_t, moi_t):
    """Solve R_cmb and rho_oc for given M and C/MR^2 (f_ic, d_FeS, rho_m fixed)."""
    def res(p):
        Rc, ro = p[0] * 1e3, p[1] * 1e3
        M, moi, _ = scalars(Rc, BASE["f_ic"], BASE["d_fes"], ro, BASE["rho_m"])
        return [M / M_t - 1, (moi - moi_t) / 0.01]

    best = None
    for g0 in itertools.product((1900, 2000, 2100, 2200), (6.5, 7.2, 7.8)):
        sol, info, ier, _ = fsolve(res, g0, full_output=True)
        if ier == 1 and max(abs(np.array(res(sol)))) < 1e-9 and 1500 < sol[0] < 2400:
            best = sol
            break
    if best is None:
        raise RuntimeError("no solution found")
    return best[0] * 1e3, best[1] * 1e3


def fitted_models():
    rows = []
    for name, (M_t, moi_t) in CASES.items():
        Rc, ro = fit_case(M_t, moi_t)
        pr = profiles(Rc, BASE["f_ic"], BASE["d_fes"], ro, BASE["rho_m"])
        M_e, moi_e, cmc_e = scalars(Rc, BASE["f_ic"], BASE["d_fes"], ro, BASE["rho_m"])
        # x_le that corresponds to rho_oc (Si law: rho = 7850 (1 - 0.75 x))
        x_le = (1 - ro / 7850.0) / 0.75
        rows.append(dict(case=name, R_cmb_km=Rc / 1e3, rho_oc=ro, x_le_wt=100 * x_le,
                         rho_core_mean=rho_core_mean(pr["rb"], pr["rho_l"]), rho_mantle=BASE["rho_m"],
                         M=pr["M"], MoI=pr["MoI"], CmC=pr["CmC"], Pc_GPa=pr["P"][0] / 1e9,
                         gs=pr["g"][-1], dM_num=pr["M"] / M_e - 1, dMoI_num=pr["MoI"] / moi_e - 1,
                         prof=pr))
    return rows


def plot_profiles(rows, fname):
    fig, ax = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for rw, c in zip(rows, ("tab:blue", "tab:green", "tab:red")):
        p = rw["prof"]
        lab = f"{rw['case']}: R$_{{cmb}}$={rw['R_cmb_km']:.0f} km, $\\rho_{{oc}}$={rw['rho_oc']:.0f}"
        ax[0].plot(p["rho"], p["r"] / 1e3, color=c, label=lab)
        ax[1].plot(p["P"] / 1e9, p["r"] / 1e3, color=c)
        ax[2].plot(p["g"], p["r"] / 1e3, color=c)
    for a, xl in zip(ax, ("Density [kg/m$^3$]", "Pressure [GPa]", "Gravity [m/s$^2$]")):
        a.set_xlabel(xl)
        a.grid(alpha=0.3)
    ax[0].set_ylabel("Radius [km]")
    ax[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("M1: three homogeneous-layer models fitting the min / mean / max observations")
    fig.tight_layout()
    fig.savefig(fname, dpi=140)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 4. Envelope grid (same axes as M2)
# ----------------------------------------------------------------------------
def solve_grid_point(Rc, f_ic, d_fes, rho_m):
    def merr(x):
        return scalars(Rc, f_ic, d_fes, rho_oc_of(x), rho_m)[0] / env.M_OBS - 1.0

    rec = dict(R_cmb_km=Rc / 1e3, f_ic=f_ic, d_FeS_km=d_fes / 1e3, rho_mantle=rho_m, x_le=np.nan,
               M=np.nan, MoI=np.nan, Cm_C=np.nan, accepted=False, status="ok")
    lo, hi = merr(0.0), merr(env.X_LE_MAX)
    if lo < 0:
        rec["status"] = "too light even with pure Fe"
        return rec
    if hi > 0:
        rec["status"] = "too heavy"
        return rec
    x = brentq(merr, 0.0, env.X_LE_MAX, xtol=1e-6)
    M, moi, cmc = scalars(Rc, f_ic, d_fes, rho_oc_of(x), rho_m)
    rec.update(x_le=x, M=M, MoI=moi, Cm_C=cmc,
               rho_core=rho_core_mean(*structure(Rc, f_ic, d_fes, rho_oc_of(x), rho_m)),
               accepted=bool(abs(moi - env.MOI_OBS) <= env.N_SIGMA * env.MOI_SIG and
                             abs(cmc - env.CMC_OBS) <= env.N_SIGMA * env.CMC_SIG))
    return rec


def run_grid():
    grid = itertools.product(env.R_CMB_VALUES, env.F_IC_VALUES, env.D_FES_VALUES, env.RHO_MANTLE_VALUES)
    return [solve_grid_point(*g) for g in grid]


def plot_envelope(recs, fname):
    ok = [r for r in recs if r["status"] == "ok"]
    acc = [r for r in ok if r["accepted"]]
    g = lambda rs, k: np.array([r[k] for r in rs])
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    sc = ax[0].scatter(g(ok, "MoI"), g(ok, "Cm_C"), c=g(ok, "R_cmb_km"), s=10, cmap="viridis")
    ax[0].scatter(g(acc, "MoI"), g(acc, "Cm_C"), facecolor="none", edgecolor="r", s=30, label=f"accepted ({len(acc)})")
    ax[0].add_patch(plt.Rectangle((env.MOI_OBS - env.MOI_SIG, env.CMC_OBS - env.CMC_SIG), 2 * env.MOI_SIG,
                                  2 * env.CMC_SIG, fill=False, ls="--"))
    ax[0].set_xlabel("C/MR$^2$")
    ax[0].set_ylabel("C$_m$/C")
    ax[0].legend(fontsize=8)
    fig.colorbar(sc, ax=ax[0], label="R$_{cmb}$ [km]")
    ax[0].set_title("(a) mass-matched M1 models vs observations")
    ax[1].scatter(g(ok, "R_cmb_km"), 100 * g(ok, "x_le"), c="lightgrey", s=8, label="mass-matched")
    ax[1].scatter(g(acc, "R_cmb_km"), 100 * g(acc, "x_le"), c="r", s=14, label="accepted")
    ax[1].set_xlabel("R$_{cmb}$ [km]")
    ax[1].set_ylabel("x$_{le}$ (Si) [wt%]")
    ax[1].legend(fontsize=8)
    ax[1].set_title("(b) light element needed to match M")
    if acc:
        ax[2].scatter(g(acc, "R_cmb_km"), g(acc, "rho_core"), c=g(acc, "rho_mantle"), s=16, cmap="plasma")
    ax[2].set_xlabel("R$_{cmb}$ [km]")
    ax[2].set_ylabel("mean core density [kg/m$^3$]")
    ax[2].set_title("(c) accepted models")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fname, dpi=140)
    plt.close(fig)


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)

    print("=" * 78 + "\n1. NUMERICAL VERIFICATION\n" + "=" * 78)
    verify_numerics()

    print("\n" + "=" * 78 + "\n2. SENSITIVITY (baseline f_ic=%.1f, d_FeS=%.0f km, rho_m=%.0f, x_le=10 wt%%, R_cmb=2020 km)\n"
          % (BASE["f_ic"], BASE["d_fes"] / 1e3, BASE["rho_m"]) + "=" * 78)
    sens, rho_oc0, base, spans = sensitivity()
    print("baseline: M = %.4e kg (M/Mobs = %.4f)  C/MR2 = %.4f  Cm/C = %.4f" %
          (base[0], base[0] / env.M_OBS, base[1], base[2]))
    print("%-28s %12s %12s %12s" % ("parameter span", "dM [%]", "dC/MR2", "dCm/C"))
    for k, (dm, dmoi, dcm) in spans.items():
        print("%-28s %+12.2f %+12.4f %+12.4f" % (k, dm, dmoi, dcm))
    plot_sensitivity(sens, os.path.join(OUT, "m1_sensitivity.png"))

    print("\n" + "=" * 78 + "\n3. THREE FITTED MODELS (R_cmb and rho_oc solved; f_ic=%.1f, d_FeS=%.0f, rho_m=%.0f)\n"
          % (BASE["f_ic"], BASE["d_fes"] / 1e3, BASE["rho_m"]) + "=" * 78)
    rows = fitted_models()
    print("%-5s %8s %8s %7s %9s %8s %9s %8s %7s %7s %7s" % ("case", "Rcmb", "rho_oc", "x_le%", "rho_core", "rho_m",
                                                       "M[1e23]", "C/MR2", "Cm/C", "Pc", "dM_num"))
    for r in rows:
        print("%-5s %8.1f %8.0f %7.1f %9.0f %8.0f %9.5f %8.4f %7.4f %7.1f %+7.0e" %
              (r["case"], r["R_cmb_km"], r["rho_oc"], r["x_le_wt"], r["rho_core_mean"], r["rho_mantle"],
               r["M"] / 1e23, r["MoI"], r["CmC"], r["Pc_GPa"], r["dM_num"]))
        if r["rho_oc"] > RHO_IC:
            print("   WARNING: outer core denser than the inner core")
    plot_profiles(rows, os.path.join(OUT, "m1_profiles.png"))
    with open(os.path.join(OUT, "m1_fitted_models.csv"), "w", newline="") as f:
        keys = [k for k in rows[0] if k != "prof"]
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in keys})
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r"Case & $R_{\rm cmb}$ [km] & $\rho_{\rm core}$ [kg\,m$^{-3}$] & $\rho_{\rm mantle}$ [kg\,m$^{-3}$] & $M$ [$10^{23}$~kg] & $C/MR^2$ \\",
             r"\midrule"]
    for r in rows:
        lines.append(f"{r['case']} & {r['R_cmb_km']:.0f} & {r['rho_core_mean']:.0f} & {r['rho_mantle']:.0f} & "
                     f"{r['M'] / 1e23:.4f} & {r['MoI']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "m1_table.tex"), "w").write("\n".join(lines) + "\n")

    print("\n" + "=" * 78 + "\n4. ENVELOPE GRID (same axes as M2)\n" + "=" * 78)
    recs = run_grid()
    ok = [r for r in recs if r["status"] == "ok"]
    acc = [r for r in ok if r["accepted"]]
    print(f"{len(recs)} structures: {len(ok)} mass-matched, {len(acc)} accepted on C/MR2 and Cm/C (1 sigma)")
    for k, lab in (("R_cmb_km", "R_cmb [km]"), ("x_le", "x_le"), ("rho_core", "mean core density"),
                   ("MoI", "C/MR2"), ("Cm_C", "Cm/C")):
        v = np.array([r[k] for r in acc]) if acc else np.array([np.nan])
        print(f"  accepted {lab:<18} {np.nanmin(v):.4g} .. {np.nanmax(v):.4g}")
    v = np.array([r[k] for r in ok for k in ("MoI",)])
    print(f"  all mass-matched C/MR2 range {v.min():.4f} .. {v.max():.4f}")
    with open(os.path.join(OUT, "m1_grid.csv"), "w", newline="") as f:
        keys = list(dict.fromkeys(k for r in recs for k in r))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(recs)
    plot_envelope(recs, os.path.join(OUT, "m1_envelope.png"))
    print("\nsaved figures / csv / tex in", OUT)
