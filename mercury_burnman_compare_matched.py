"""
Re-build the ACCEPTED Mercury envelope models in BurnMan and compare with interior_v6.

For every row with accepted == True in the envelope CSV (output/mercury_models.csv) this script
  1. re-runs the V6 model (same structure + the solved light-element fraction x_le) to get its
     r, rho, P, g, T profiles, mass, C/MR^2 and Cm/C;
  2. builds the identical layer stack in BurnMan (burnman.Layer / burnman.Planet):
       - same layer radii,
       - same equation of state: 3rd-order Birch-Murnaghan about (P_ref, T_ref) with the same
         rho_ref, K, K', alpha  (BurnMan's own BM3 volume solver, P_0 = P_ref; the only addition is
         the thermal-expansion term on V_0, see ThermalBM3 below, because BurnMan's BM3 is isothermal),
       - the V6 steady-state temperature profile imposed as a 'user-defined' temperature
         (BurnMan has no conduction/convection thermal model, so T is an INPUT here, not a result);
     and lets BurnMan solve pressure and gravity self-consistently (Planet.make);
  3. compares mass, C/MR^2, Cm/C, central and CMB pressure, and the density / pressure / gravity
     profiles.

Because both codes use the same EoS and the same T(r), any difference isolates the numerical
treatment (V6: trapezoidal integration on a uniform grid with a damped fixed-point hydrostatic loop;
BurnMan: spline + ODE integration per layer), not the physics.

Outputs (in --out, default ./output):
    burnman_comparison.csv          per-model scalar comparison
    burnman_vs_v6_profiles.png      rho, P, g envelopes (V6 vs BurnMan) and relative differences
    burnman_vs_v6_scalars.png       mass, C/MR^2, Cm/C comparison against the observations
    burnman_vs_v6_example.png       one representative model, layer by layer
    burnman_comparison_table.tex    LaTeX summary of the differences

Run:  python mercury_burnman_compare.py [--csv output/mercury_models.csv] [--max-models 10]
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import csv
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")          # BurnMan "unusual value" / autograd notices
from burnman import Mineral, Layer, Planet  # noqa: E402
from burnman.eos import birch_murnaghan as bmm  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mercury_envelope_v3 as env  # noqa: E402  (structure, materials, observations)

N_COMMON = 1000            # radial points of the common comparison grid
MASK_KM = 3.0              # ignore +-MASK_KM around layer boundaries when differencing profiles
MOLAR_MASS = 0.05          # [kg/mol] arbitrary: BurnMan needs a molar mass; density = M/V is independent of it
PTS_PER_LAYER = (10, 150)  # min / max BurnMan radial points per layer
DR_TARGET = 15e3           # [m] target BurnMan radial spacing
N_WORKERS = max(1, (os.cpu_count() or 2) // 2) # max number of workers

# ----------------------------------------------------------------------------
# BurnMan equation of state: BM3 (BurnMan's own solver) + thermal expansion of V_0
# ----------------------------------------------------------------------------
class ThermalBM3(bmm.BM3):
    """BM3 about (P_0, T_0) with V_0(T) = V_0 / (1 - alpha (T - T_0)).

    This is exactly the density law of interior_v6:  rho = rho_0(T) * x(P),
        rho_0(T) = rho_ref (1 - alpha (T - T_ref)),   P - P_ref = BM3(x; K, K').
    Required params: V_0, K_0, Kprime_0, P_0, T_0, alpha (+ molar_mass, n_atoms).
    """

    @staticmethod
    def _p(T, p):
        q = dict(p)
        q["V_0"] = p["V_0"] / (1.0 - p["alpha"] * (T - p["T_0"]))
        return q

    def volume(self, pressure, temperature, params):
        return bmm.volume(pressure, self._p(temperature, params))

    def pressure(self, temperature, volume, params):
        q = self._p(temperature, params)
        return bmm.birch_murnaghan(q["V_0"] / volume, q)

    def isothermal_bulk_modulus_reuss(self, pressure, temperature, volume, params):
        return bmm.bulk_modulus(volume, self._p(temperature, params))

    def isentropic_bulk_modulus_reuss(self, pressure, temperature, volume, params):
        return bmm.bulk_modulus(volume, self._p(temperature, params))  # no Cp/Cv in this EoS

    def thermal_expansivity(self, pressure, temperature, volume, params):
        return params["alpha"] / (1.0 - params["alpha"] * (temperature - params["T_0"]))


def make_material(name, rho_ref, K, Kp, P_ref, T_ref, alpha):
    return Mineral({"name": name, "equation_of_state": ThermalBM3(),
                    "V_0": MOLAR_MASS / rho_ref, "K_0": K, "Kprime_0": Kp,
                    "P_0": P_ref, "T_0": T_ref, "alpha": alpha,
                    "molar_mass": MOLAR_MASS, "n_atoms": 1})


def build_burnman_planet(params, names, rb, r_v6, T_v6):
    layers = []
    for l, nm in enumerate(names):
        n = int(np.clip((rb[l + 1] - rb[l]) / DR_TARGET, *PTS_PER_LAYER))
        lay = Layer(nm, radii=np.linspace(rb[l], rb[l + 1], n))
        lay.set_material(make_material(nm, params["rho_ref"][l], params["K"][l],
                                       params["K_prime"][l], params["P_ref"][l],
                                       params["T_ref"][l], params["alpha"][l]))
        lay.set_temperature_mode("user-defined", np.interp(lay.radii, r_v6, T_v6))
        layers.append(lay)
    planet = Planet("Mercury", layers, verbose=False)
    planet.set_pressure_mode("self-consistent", pressure_top=0.0, gravity_bottom=0.0,
                             n_max_iterations=100, max_delta=1e-7)
    planet.make()
    return planet, layers


# ----------------------------------------------------------------------------
# One model: V6 vs BurnMan
# ----------------------------------------------------------------------------
def boundary_mask(rr, rb):
    m = np.zeros_like(rr, bool)
    for b in rb[1:-1]:
        m |= np.abs(rr - b) < MASK_KM * 1e3
    return m


def compare_model(row):
    R_cmb, f_ic, d_fes = row["R_cmb_km"] * 1e3, row["f_ic"], row["d_FeS_km"] * 1e3
    rho_m, x_le, T_core = row["rho_mantle"], row["x_le"], row["T_core"]
    out = dict(R_cmb_km=row["R_cmb_km"], f_ic=f_ic, d_FeS_km=row["d_FeS_km"], rho_mantle=rho_m,
               T_core=T_core, x_le=x_le, status="ok")
    try:
        res = env.run_model(R_cmb, f_ic, d_fes, rho_m, x_le, T_core)      # V6
        params, names = env.build_params(R_cmb, f_ic, d_fes, rho_m, x_le)
        rb, r = res["rb"], res["r"]
        planet, layers = build_burnman_planet(params, names, rb, r, res["T"])
    except Exception as exc:  # noqa: BLE001
        out["status"] = f"failed: {type(exc).__name__}: {exc}"[:120]
        return out, None

    # --- scalars -------------------------------------------------------------
    n_core = 2                                           # inner core + outer core (liquid)
    C_bm = planet.moment_of_inertia
    Cm_bm = sum(l.moment_of_inertia for l in layers[n_core:])
    out.update(
        M_v6=res["M"][-1], M_bm=planet.mass,
        MoI_v6=res["I_norm"], MoI_bm=planet.moment_of_inertia_factor,
        CmC_v6=res["Cm_C"], CmC_bm=Cm_bm / C_bm,
        Pc_v6_GPa=res["P"][0] / 1e9, Pc_bm_GPa=planet.pressure[0] / 1e9,
        Pcmb_v6_GPa=np.interp(R_cmb, r, res["P"]) / 1e9,
        Pcmb_bm_GPa=np.interp(R_cmb, planet.radii, planet.pressure) / 1e9,
        gs_v6=res["g"][-1], gs_bm=planet.gravity[-1],
    )
    out["dM_rel"] = out["M_bm"] / out["M_v6"] - 1
    out["dMoI_rel"] = out["MoI_bm"] / out["MoI_v6"] - 1
    out["dCmC_abs"] = out["CmC_bm"] - out["CmC_v6"]
    out["M_bm_over_Mobs"] = out["M_bm"] / env.M_OBS
    out["bm_in_obs"] = bool(abs(out["MoI_bm"] - env.MOI_OBS) <= env.N_SIGMA * env.MOI_SIG and
                            abs(out["CmC_bm"] - env.CMC_OBS) <= env.N_SIGMA * env.CMC_SIG)

    # --- profiles on a common grid (boundary neighbourhoods masked) -----------
    rr = np.linspace(0.0, env.R_MERC, N_COMMON)
    mask = boundary_mask(rr, rb)
    prof = dict(rr=rr, mask=mask, rb=rb, names=names)
    for key, v6, bm in (("rho", res["rho"], planet.density),
                        ("P", res["P"], planet.pressure),
                        ("g", res["g"], planet.gravity)):
        a = np.interp(rr, r, v6)
        b = np.interp(rr, planet.radii, bm)
        prof[key + "_v6"], prof[key + "_bm"] = a, b
        d = np.full_like(rr, np.nan)
        ok = ~mask & (np.abs(a) > 1e-6 * np.nanmax(np.abs(a)))
        d[ok] = b[ok] / a[ok] - 1
        prof[key + "_rel"] = d
    prof["T"] = np.interp(rr, r, res["T"])
    for key in ("rho", "P", "g"):                         # max |diff| over the masked grid
        out[f"max_rel_{key}"] = float(np.nanmax(np.abs(prof[key + "_rel"])))
    return out, prof


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
def band(ax, rr, Y, color1, color2, label, lw=1.6, ls="-", zorder=2):
    ymin, ymax = np.nanmin(Y, 0), np.nanmax(Y, 0)
    if color2!="":
        ax.fill_betweenx(rr / 1e3, ymin, ymax, color=color2, alpha=0.18, zorder=zorder - 1)
    ax.plot(ymin, rr / 1e3, color=color1, lw=0.5, alpha=0.5, zorder=zorder)
    ax.plot(ymax, rr / 1e3, color=color1, lw=0.5, alpha=0.5, zorder=zorder)
    
    ax.plot(np.nanmedian(Y, 0), rr / 1e3, color=color1, lw=lw, ls=ls, label=label, zorder=zorder + 1)


def plot_profiles(profs, fname):
    rr = profs[0]["rr"]
    spec = (("rho", 1.0, "Density [kg/m$^3$]"),
            ("P", 1e-9, "Pressure [GPa]"),
            ("g", 1.0, "Gravity [m/s$^2$]"))
    fig, ax = plt.subplots(2, 3, figsize=(15, 9), sharey=True)

    for j, (key, fac, xl) in enumerate(spec):
        a = ax[0, j]
        # Thick solid V6 underneath, thinner dashed BurnMan on top so both are visible
        #band(a, rr, np.array([p[key + "_v6"] for p in profs]) * fac,
        #     "tab:orange", "tab:red", "V6 (BM3)", lw=2.2, ls="-", zorder=2)
        #band(a, rr, np.array([p[key + "_bm"] for p in profs]) * fac,
        #     "tab:purple", "", "BurnMan (BM3)", lw=1.3, ls="--", zorder=4)

        ## Plot v6
        Y = np.array([p[key + "_v6"] for p in profs]) * fac
        ymin, ymax = np.nanmin(Y, 0), np.nanmax(Y, 0)
        a.fill_betweenx(rr / 1e3, ymin, ymax, color="tab:orange", alpha=0.18, zorder=1)
        a.plot(ymin, rr / 1e3, color="tab:orange", lw=0.5, alpha=0.5, zorder=2)
        a.plot(np.nanmedian(Y, 0), rr / 1e3, color="tab:orange", lw=2.6, label="Model 2 median", zorder=2)
        a.plot(ymax, rr / 1e3, color="tab:orange", lw=0.5, alpha=0.5, label="Model 2 min/max",zorder=2)

        ## Plot Burnman
        Y = np.array([p[key + "_bm"] for p in profs]) * fac
        ymin, ymax = np.nanmin(Y, 0), np.nanmax(Y, 0)
        #ax.fill_betweenx(rr / 1e3, ymin, ymax, color="tab:orange", alpha=0.18, zorder=zorder - 1)
        a.plot(ymax, rr / 1e3, color="tab:blue", lw=0.5, ls="--", zorder=4)
        a.plot(np.nanmedian(Y, 0), rr / 1e3, color="tab:blue", lw=1.3, ls="--", label="BurnMan median", zorder=5)
        a.plot(ymin, rr / 1e3, color="tab:blue", lw=0.5, ls="--", zorder=4, label="BurnMan min/max")
        
        a.set_xlabel(xl)
        a.set_title(f"({'abc'[j]}) {xl.split('[')[0].strip()}: min-max and median of {len(profs)} models")
        a.legend(fontsize=8, loc="best")
        a.grid(alpha=0.3)

        b = ax[1, j]
        Y = np.array([p[key + "_rel"] for p in profs]) * 100

        # Avoid 0/0 blow-up near r = 0 for gravity (where g -> 0)
        if key == "g":
            Y[:, rr < 50e3] = np.nan

        b.fill_betweenx(rr / 1e3, np.nanmin(Y, 0), np.nanmax(Y, 0),
                        color="tab:purple", alpha=0.3, label="min-max over models")
        b.plot(np.nanmedian(Y, 0), rr / 1e3, color="tab:purple", lw=1.4, label="median")
        b.axvline(0, color="k", lw=0.7, ls=":")
        b.set_xlabel("(BurnMan - V6) / V6  [%]")
        sub = f", r > 50 km" if key == "g" else ""
        b.set_title(f"({'def'[j]}) relative difference ($\\pm${MASK_KM:.0f} km boundaries masked{sub})",
                    fontsize=9)
        b.legend(fontsize=8, loc="best")
        b.grid(alpha=0.3)

    for a in ax[:, 0]:
        a.set_ylabel("Radius [km]")
    fig.suptitle("Accepted Mercury models: interior_v6 vs BurnMan, identical BM3 EoS and imposed T(r)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(fname, dpi=180)
    plt.close(fig)
    print(f"saved {fname}")



def plot_scalars(recs, fname):
    g = lambda k: np.array([r[k] for r in recs], float)
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))

    a = ax[0]
    sc = a.scatter(g("R_cmb_km"), 100 * (g("M_bm") / env.M_OBS - 1), c=g("rho_mantle"), cmap="viridis", s=22,
                   label="BurnMan")
    a.scatter(g("R_cmb_km"), 100 * (g("M_v6") / env.M_OBS - 1), marker="x", c="tab:orange", s=18,
              label="V6 (mass-matched by construction)")
    a.axhline(0, color="k", lw=0.6)
    a.set_xlabel("R$_{cmb}$ [km]")
    a.set_ylabel("(M - M$_{obs}$) / M$_{obs}$  [%]")
    a.set_title("(a) Mass of the accepted models")
    fig.colorbar(sc, ax=a, label="mantle $\\rho_{ref}$ [kg/m$^3$]")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)

    for a, (k, obs, sig, lab, ttl) in zip(ax[1:], (("MoI", env.MOI_OBS, env.MOI_SIG, "C/MR$^2$", "(b)"),
                                                   ("CmC", env.CMC_OBS, env.CMC_SIG, "C$_m$/C", "(c)"))):
        x, y = g(f"{k}_v6"), g(f"{k}_bm")
        a.scatter(x, y, s=22, c=g("R_cmb_km"), cmap="plasma")
        lo, hi = min(x.min(), y.min(), obs - 1.2 * sig), max(x.max(), y.max(), obs + 1.2 * sig)
        a.plot([lo, hi], [lo, hi], "k-", lw=0.7, label="1:1")
        a.axvspan(obs - sig, obs + sig, color="grey", alpha=0.18, label=f"obs $\\pm1\\sigma$")
        a.axhspan(obs - sig, obs + sig, color="grey", alpha=0.18)
        a.set_xlabel(f"{lab}  V6")
        a.set_ylabel(f"{lab}  BurnMan")
        a.set_title(f"{ttl} {lab}")
        a.legend(fontsize=8, loc="upper left")
        a.grid(alpha=0.3)
    nin = int(sum(r["bm_in_obs"] for r in recs))
    fig.suptitle(f"V6 vs BurnMan scalars ({len(recs)} accepted models; "
                 f"{nin} still inside the {env.N_SIGMA:g}$\\sigma$ box with BurnMan)", fontsize=12)
    fig.tight_layout()
    fig.savefig(fname, dpi=140)
    plt.close(fig)
    print(f"saved {fname}")


def plot_example(rec, prof, fname):
    rr = prof["rr"] / 1e3
    fig, ax = plt.subplots(1, 4, figsize=(17, 5), sharey=True)
    for a, (key, fac, xl) in zip(ax, (("rho", 1, "Density [kg/m$^3$]"), ("P", 1e-9, "Pressure [GPa]"),
                                      ("g", 1, "Gravity [m/s$^2$]"), ("T", 1, "Temperature [K] (V6, input to BurnMan)"))):
        if key == "T":
            a.plot(prof["T"], rr, color="tab:orange")
        else:
            a.plot(prof[key + "_v6"] * fac, rr, color="tab:orange", lw=2.2, label="V6")
            a.plot(prof[key + "_bm"] * fac, rr, color="tab:blue", lw=1.0, ls="--", label="BurnMan")
            a.legend(fontsize=8)
        for b in prof["rb"][1:-1]:
            a.axhline(b / 1e3, color="grey", lw=0.6, ls=":")
        a.set_xlabel(xl)
        a.grid(alpha=0.3)
    for l, nm in enumerate(prof["names"]):
        ax[0].text(0.99, 0.5 * (prof["rb"][l] + prof["rb"][l + 1]) / 1e3, nm, ha="right", va="center",
                   fontsize=8, color="dimgrey", transform=ax[0].get_yaxis_transform())
    ax[0].set_ylabel("Radius [km]")
    fig.suptitle(f"Example: R_cmb = {rec['R_cmb_km']:.0f} km, f_ic = {rec['f_ic']}, FeS = {rec['d_FeS_km']:.0f} km, "
                 f"$\\rho_m$ = {rec['rho_mantle']:.0f}, x = {100 * rec['x_le']:.1f} wt%   |   "
                 f"C/MR$^2$ V6 {rec['MoI_v6']:.4f} / BurnMan {rec['MoI_bm']:.4f}", fontsize=10)
    fig.tight_layout()
    fig.savefig(fname, dpi=140)
    plt.close(fig)
    print(f"saved {fname}")


def write_table(recs, fname):
    g = lambda k: np.array([r[k] for r in recs], float)
    rows = [("Mass difference", "\\%", 100 * g("dM_rel"), "{:+.3f}"),
            ("C/MR$^2$ difference", "\\%", 100 * g("dMoI_rel"), "{:+.3f}"),
            ("C$_m$/C difference", "--", g("dCmC_abs"), "{:+.4f}"),
            ("Central pressure difference", "\\%", 100 * (g("Pc_bm_GPa") / g("Pc_v6_GPa") - 1), "{:+.3f}"),
            ("CMB pressure difference", "\\%", 100 * (g("Pcmb_bm_GPa") / g("Pcmb_v6_GPa") - 1), "{:+.3f}"),
            ("Max density difference", "\\%", 100 * g("max_rel_rho"), "{:.3f}"),
            ("Max pressure difference", "\\%", 100 * g("max_rel_P"), "{:.3f}"),
            ("Max gravity difference", "\\%", 100 * g("max_rel_g"), "{:.3f}")]
    lines = [r"\begin{table}[htbp]", r"  \centering", r"  \begin{tabular}{lccc}", r"    \toprule",
             r"    Quantity (BurnMan $-$ V6) & Unit & Min & Max \\", r"    \midrule"]
    print(f"\nV6 vs BurnMan, {len(recs)} accepted models")
    for lab, unit, v, fmt in rows:
        lines.append(f"    {lab} & {unit} & {fmt.format(v.min())} & {fmt.format(v.max())} \\\\")
        print(f"  {lab:<30} {fmt.format(v.min()):>9} .. {fmt.format(v.max()):<9}")
    lines += [r"    \bottomrule", r"  \end{tabular}",
              r"  \caption{Difference between the BurnMan and V6 solutions of the accepted Mercury models "
              r"(same BM3 EoS and temperature profile).}", r"  \label{tab:burnman_vs_v6}", r"\end{table}"]
    with open(fname, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"saved {fname}")


# ----------------------------------------------------------------------------
def load_accepted(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("accepted", "").strip().lower() == "true":
                rows.append(dict(R_cmb_km=float(r["R_cmb_km"]), f_ic=float(r["f_ic"]),
                                 d_FeS_km=float(r["d_FeS_km"]), rho_mantle=float(r["rho_mantle"]),
                                 T_core=float(r["T_core"]), x_le=float(r["x_le"])))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=os.path.join(env.OUT, "mercury_models.csv"))
    ap.add_argument("--out", default=env.OUT)
    ap.add_argument("--max-models", type=int, default=0,
                    help="evenly subsample the accepted models (0 = use all)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = load_accepted(args.csv)
    if not rows:
        sys.exit(f"no accepted models in {args.csv}")
    if args.max_models and len(rows) > args.max_models:
        rows = [rows[i] for i in np.linspace(0, len(rows) - 1, args.max_models).astype(int)]
    print(f"{len(rows)} accepted models from {args.csv}")

    t0 = time.time()
    with Pool(processes=N_WORKERS) as pool:
        out = pool.map(compare_model, rows, chunksize=2)
    print(f"done in {time.time() - t0:.0f} s")

    failed = [o[0] for o in out if o[1] is None]
    for r in failed:
        print(f"  FAILED R_cmb={r['R_cmb_km']:.0f} f_ic={r['f_ic']} FeS={r['d_FeS_km']:.0f} "
              f"rho_m={r['rho_mantle']:.0f}: {r['status']}")
    recs = [o[0] for o in out if o[1] is not None]
    profs = [o[1] for o in out if o[1] is not None]
    if not recs:
        sys.exit("all BurnMan runs failed")

    keys = list(dict.fromkeys(k for r in recs + failed for k in r))
    fcsv = os.path.join(args.out, "burnman_comparison.csv")
    with open(fcsv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(recs + failed)
    print(f"saved {fcsv}")

    plot_profiles(profs, os.path.join(args.out, "burnman_vs_v6_profiles.png"))
    plot_scalars(recs, os.path.join(args.out, "burnman_vs_v6_scalars.png"))
    k = int(np.argsort([r["MoI_v6"] for r in recs])[len(recs) // 2])      # median-C/MR^2 model
    plot_example(recs[k], profs[k], os.path.join(args.out, "burnman_vs_v6_example.png"))
    write_table(recs, os.path.join(args.out, "burnman_comparison_table.tex"))
