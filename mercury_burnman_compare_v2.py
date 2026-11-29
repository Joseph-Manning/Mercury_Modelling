"""
Re-build the accepted Mercury envelope models in BurnMan and compare with interior_v6.

For every row with accepted == True in the envelope CSV (output/mercury_models.csv) the script
re-runs the V6 model (same structure + the solved light-element fraction x_le) and builds the same
layer stack in BurnMan (burnman.Layer / burnman.Planet, pressure and gravity solved self-consistently).
Two modes:

--eos matched   (default)
    BurnMan gets exactly the V6 material parameters (rho_ref, K, K', P_ref, T_ref, alpha) through
    BurnMan's own BM3 solver (+ the thermal-expansion term of V6, class ThermalBM3) and the V6
    temperature profile as a fixed input.  Same physics in both codes, so the differences
    (~0.01-1 %) isolate the numerical treatment (trapezoid vs spline/ODE integration).

--eos native - PHYSICAL COMPARISON
    BurnMan uses its own thermodynamic mineral databases instead of numbers used for v6:
        Inner core   solid Fe    SE_2015 hcp_iron | fcc_iron | bcc_iron        (--inner-core)
        Outer core   liquid Fe   SE_2015 liquid_iron | other.Liquid_Fe_Anderson | other.liquid_iron
                                                                              (--outer-core)
        FeS layer    troilite    HP_2011_ds62 tro                              (--fes)
        Mantle       SLB_2011 forsterite | enstatite | forsterite_enstatite (50:50 mol Composite)
                                                                              (--mantle)
        Lithosphere  same as mantle
        Crust        SLB_2011 plagioclase (An50) | anorthite | albite | enstatite | forsterite
                                                                              (--crust)
    Notes:
      * Light element in the liquid core.  No Fe-S/Fe-Si liquid exists in BurnMan.  The Model 2 relation
        between x_le and the fractional density change of the alloy at its reference state
        (mercury_envelope_v2.liquid_core_ref) is applied to the NATIVE liquid-iron density through a
        constant volume offset (the "linear" delta_V modifier, as in the BurnMan Earth demo).
        Compression and thermal expansion of the alloy are then BurnMan's.
      * Pinned layers (--calibrate, default "Mantle,Lithosphere").  A volume offset is added so that the
        layer has exactly the V6 reference density (the swept rho_mantle) at its (P_ref, T_ref);
        everything else (K, K', alpha(P,T), heat capacity) is BurnMan's.  Use --calibrate none
        to let every layer take its native density (forsterite_enstatite is native-only).
        Allowed names: "Inner core", "Outer core", "FeS layer", "Mantle", "Lithosphere", "Crust".
      * Mass.  With --fit-mass (default) the light-element fraction is re-solved in BurnMan so that the
        BurnMan model reproduces M_obs exactly, as the envelope code does for V6; x_le(BurnMan) is
        reported next to x_le(V6).  --no-fit-mass keeps the V6 x_le and reports the mass mismatch.
      * Temperature (--thermal hybrid, default).  BurnMan's own adiabat (SE_2015 / HP Cp, gamma) is used
        in layers that V6 flags as convecting (the liquid outer core, and the mantle if it convects),
        anchored at the V6 temperature at the top of the layer.  Conductive layers (inner core, FeS,
        lithosphere, crust, a non-convecting mantle) keep the V6 profile, because BurnMan has no
        conduction solver.  --thermal v6 imposes the V6 profile everywhere.
    Differences are then PHYSICAL (EoS data + thermal gradient), not only numerical.  Note that the
    envelope acceptance (C/MR^2, Cm/C windows) is re-evaluated with the BurnMan numbers
    ("bm_in_obs").

Outputs (in --out, default ./output; "native_" is inserted for --eos native):
    burnman_[native_]comparison.csv          per-model scalars
    burnman_[native_]vs_v6_profiles.png      rho, P, g (and T in native mode) envelopes + differences
    burnman_[native_]vs_v6_scalars.png       mass / x_le, C/MR^2, Cm/C against the observations
    burnman_[native_]vs_v6_example.png       one representative model
    burnman_[native_]comparison_table.tex    LaTeX summary of the differences

Run:  python mercury_burnman_compare.py [--csv output/mercury_models.csv] [--max-models 50]
      python mercury_burnman_compare.py --eos native --mantle forsterite --crust plagioclase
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
from burnman import Mineral, Layer, Planet, Composite, minerals  # noqa: E402
from burnman.eos import birch_murnaghan as bmm  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mercury_envelope_v3 as env  # noqa: E402  (structure, materials, observations)

N_COMMON = 1000            # radial points of the common comparison grid
MASK_KM = 3.0              # ignore +-MASK_KM around layer boundaries when differencing profiles
MASK_CENTRE_KM = 20.0      # ...and r < this (g -> 0 at the centre, so relative differences blow up)
MOLAR_MASS = 0.05          # [kg/mol] arbitrary: BurnMan needs a molar mass; density = M/V is independent of it
PTS_PER_LAYER = (10, 150)  # min / max BurnMan radial points per layer
DR_TARGET = 15e3           # [m] target BurnMan radial spacing
N_WORKERS = max(1, (os.cpu_count() or 2) // 2) # max number of workers

# ----------------------------------------------------------------------------
# BurnMan equation of state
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
    m = rr < MASK_CENTRE_KM * 1e3
    for b in rb[1:-1]:
        m |= np.abs(rr - b) < MASK_KM * 1e3
    return m


# ----------------------------------------------------------------------------
# Native mode: BurnMan's own minerals
# ----------------------------------------------------------------------------
LAYER_NAMES = ("Inner core", "Outer core", "FeS layer", "Mantle", "Lithosphere", "Crust")


def _forsterite_enstatite():
    return Composite([minerals.SLB_2011.forsterite(), minerals.SLB_2011.enstatite()], [0.5, 0.5])


# name -> factory.
MINERAL_CHOICES = {
    "Inner core": {"hcp_iron": minerals.SE_2015.hcp_iron,
                   "fcc_iron": minerals.SE_2015.fcc_iron,
                   "bcc_iron": minerals.SE_2015.bcc_iron},
    "Outer core": {"liquid_iron": minerals.SE_2015.liquid_iron,
                   "liquid_Fe_Anderson": minerals.other.Liquid_Fe_Anderson,
                   "liquid_iron_other": minerals.other.liquid_iron},
    "FeS layer": {"troilite": minerals.HP_2011_ds62.tro},
    "Mantle": {"forsterite": minerals.SLB_2011.forsterite,
               "enstatite": minerals.SLB_2011.enstatite,
               "forsterite_enstatite": _forsterite_enstatite}, # Composite: native density only
    "Crust": {"plagioclase": lambda: minerals.SLB_2011.plagioclase(molar_fractions=[0.5, 0.5]),
              "anorthite": minerals.SLB_2011.anorthite,
              "albite": minerals.SLB_2011.albite,
              "enstatite": minerals.SLB_2011.enstatite,
              "forsterite": minerals.SLB_2011.forsterite},
}
DEFAULTS = {"Inner core": "hcp_iron", "Outer core": "liquid_iron", "FeS layer": "troilite",
            "Mantle": "forsterite", "Crust": "plagioclase"}
CONFIG = dict(eos="native", thermal="hybrid", fit_mass=True, calibrate=("Mantle", "Lithosphere"),
              choice=dict(DEFAULTS))


def volume_offset(mineral, dV):
    """Return a copy of `mineral` with a constant molar-volume offset dV (BurnMan 'linear' modifier;
    existing modifiers of the mineral are kept)."""
    m = mineral.copy()
    m.property_modifiers = list(m.property_modifiers or []) + [
        ["linear", {"delta_E": 0.0, "delta_S": 0.0, "delta_V": dV}]]
    return m


def pin_density(mineral, P, T, rho_target):
    """Volume offset so that the density at (P, T) equals rho_target."""
    mineral.set_state(P, T)
    dV = mineral.molar_mass / rho_target - mineral.molar_volume
    return volume_offset(mineral, dV)


def native_material(layer, l, params, x_le):
    """BurnMan material of one layer in native mode."""
    key = "Mantle" if layer == "Lithosphere" else layer
    mat = MINERAL_CHOICES[key][CONFIG["choice"][key]]()
    P_ref, T_ref, rho_v6 = params["P_ref"][l], params["T_ref"][l], params["rho_ref"][l]
    pinned = layer in CONFIG["calibrate"]
    if layer == "Outer core" and not pinned:
        # light element: V6's fractional density change of the alloy, applied to the native pure-Fe liquid
        rho_fe_v6 = env.liquid_core_ref(0.0)[0]
        mat.set_state(P_ref, T_ref)
        return pin_density(mat, P_ref, T_ref, mat.density * rho_v6 / rho_fe_v6)
    if pinned:
        if isinstance(mat, Composite):
            raise ValueError(f"{CONFIG['choice'][key]} is a Composite: cannot be pinned to the V6 density "
                             f"(use --calibrate without '{layer}')")
        return pin_density(mat, P_ref, T_ref, rho_v6)
    return mat


def build_native_planet(params, names, rb, res, x_le):
    r_v6, T_v6 = res["r"], res["T"]
    convecting = res["convective"] if "convective" in res else None
    layers = []
    for l, nm in enumerate(names):
        n = int(np.clip((rb[l + 1] - rb[l]) / DR_TARGET, *PTS_PER_LAYER))
        lay = Layer(nm, radii=np.linspace(rb[l], rb[l + 1], n))
        lay.set_material(native_material(nm, l, params, x_le))
        use_adiabat = (CONFIG["thermal"] == "hybrid" and
                       (nm == "Outer core" or (nm == "Mantle" and convecting is not None and convecting[l])))
        if use_adiabat:
            lay.set_temperature_mode("adiabatic", temperature_top=float(np.interp(rb[l + 1], r_v6, T_v6)))
        else:
            lay.set_temperature_mode("user-defined", np.interp(lay.radii, r_v6, T_v6))
        layers.append(lay)
    planet = Planet("Mercury", layers, verbose=False)
    planet.set_pressure_mode("self-consistent", pressure_top=0.0, gravity_bottom=0.0,
                             n_max_iterations=100, max_delta=1e-6)
    planet.make()
    return planet, layers


def solve_native(R_cmb, f_ic, d_fes, rho_m, x_le_v6, res):
    """Native BurnMan planet; with fit_mass the light-element fraction is re-solved to give M_obs."""
    from scipy.optimize import brentq

    def build(x):
        params, names = env.build_params(R_cmb, f_ic, d_fes, rho_m, x)
        planet, layers = build_native_planet(params, names, res["rb"], res, x)
        return params, names, planet, layers

    if not CONFIG["fit_mass"]:
        return (x_le_v6,) + build(x_le_v6)
    cache = {}

    def f(x):
        cache[x] = build(x)
        return cache[x][2].mass / env.M_OBS - 1.0

    lo, hi = max(0.0, x_le_v6 - 0.05), min(env.X_LE_MAX, x_le_v6 + 0.05)   # start near the V6 answer
    f_lo, f_hi = f(lo), f(hi)
    if f_lo * f_hi > 0:                                                    # widen to the full range
        lo, hi = 0.0, env.X_LE_MAX
        f_lo, f_hi = f(lo), f(hi)
        if f_lo < 0:
            raise ValueError("BurnMan model too light even without light element")
        if f_hi > 0:
            raise ValueError(f"BurnMan model too heavy even with x_le = {env.X_LE_MAX}")
    x = brentq(f, lo, hi, xtol=2e-4)                    # 0.02 wt% in x_le
    return (x,) + (cache[x] if x in cache else build(x))


# ----------------------------------------------------------------------------
# One model: V6 vs BurnMan
# ----------------------------------------------------------------------------
def boundary_mask(rr, rb):
    m = rr < MASK_CENTRE_KM * 1e3
    for b in rb[1:-1]:
        m |= np.abs(rr - b) < MASK_KM * 1e3
    return m


def compare_model(row):
    R_cmb, f_ic, d_fes = row["R_cmb_km"] * 1e3, row["f_ic"], row["d_FeS_km"] * 1e3
    rho_m, x_le, T_core = row["rho_mantle"], row["x_le"], row["T_core"]
    out = dict(R_cmb_km=row["R_cmb_km"], f_ic=f_ic, d_FeS_km=row["d_FeS_km"], rho_mantle=rho_m,
               T_core=T_core, x_le=x_le, status="ok")
    native = CONFIG["eos"] == "native"
    try:
        res = env.run_model(R_cmb, f_ic, d_fes, rho_m, x_le, T_core)      # V6
        rb, r = res["rb"], res["r"]
        if native:
            x_bm, params, names, planet, layers = solve_native(R_cmb, f_ic, d_fes, rho_m, x_le, res)
        else:
            params, names = env.build_params(R_cmb, f_ic, d_fes, rho_m, x_le)
            x_bm = x_le
            planet, layers = build_burnman_planet(params, names, rb, r, res["T"])
    except Exception as exc:  # noqa: BLE001
        out["status"] = f"failed: {type(exc).__name__}: {exc}"[:140]
        return out, None

    # --- scalars -------------------------------------------------------------
    n_core = 2                                           # inner core + outer core (liquid)
    C_bm = planet.moment_of_inertia
    Cm_bm = sum(l.moment_of_inertia for l in layers[n_core:])
    out.update(
        x_le_v6=x_le, x_le_bm=x_bm,
        M_v6=res["M"][-1], M_bm=planet.mass,
        MoI_v6=res["I_norm"], MoI_bm=planet.moment_of_inertia_factor,
        CmC_v6=res["Cm_C"], CmC_bm=Cm_bm / C_bm,
        Pc_v6_GPa=res["P"][0] / 1e9, Pc_bm_GPa=planet.pressure[0] / 1e9,
        Pcmb_v6_GPa=np.interp(R_cmb, r, res["P"]) / 1e9,
        Pcmb_bm_GPa=np.interp(R_cmb, planet.radii, planet.pressure) / 1e9,
        gs_v6=res["g"][-1], gs_bm=planet.gravity[-1],
        Tc_v6=res["T"][0], Tc_bm=planet.temperature[0],
        Ticb_v6=float(res["T"][np.searchsorted(r, rb[1])]),
        Ticb_bm=float(layers[1].temperature[0]),
    )
    out["dM_rel"] = out["M_bm"] / out["M_v6"] - 1
    out["dMoI_rel"] = out["MoI_bm"] / out["MoI_v6"] - 1
    out["dCmC_abs"] = out["CmC_bm"] - out["CmC_v6"]
    out["dx_le"] = x_bm - x_le
    out["M_bm_over_Mobs"] = out["M_bm"] / env.M_OBS
    out["bm_in_obs"] = bool(abs(out["MoI_bm"] - env.MOI_OBS) <= env.N_SIGMA * env.MOI_SIG and
                            abs(out["CmC_bm"] - env.CMC_OBS) <= env.N_SIGMA * env.CMC_SIG)

    # --- profiles on a common grid (boundary neighbourhoods masked) -----------
    rr = np.linspace(0.0, env.R_MERC, N_COMMON)
    mask = boundary_mask(rr, rb)
    prof = dict(rr=rr, mask=mask, rb=rb, names=names)
    for key, v6, bm in (("rho", res["rho"], planet.density),
                        ("P", res["P"], planet.pressure),
                        ("g", res["g"], planet.gravity),
                        ("T", res["T"], planet.temperature)):
        a = np.interp(rr, r, v6)
        b = np.interp(rr, planet.radii, bm)
        prof[key + "_v6"], prof[key + "_bm"] = a, b
        d = np.full_like(rr, np.nan)
        ok = ~mask & (np.abs(a) > 1e-6 * np.nanmax(np.abs(a)))
        d[ok] = b[ok] / a[ok] - 1
        prof[key + "_rel"] = d
    prof["T"] = prof["T_v6"]
    for key in ("rho", "P", "g", "T"):                    # max |diff| over the masked grid
        out[f"max_rel_{key}"] = float(np.nanmax(np.abs(prof[key + "_rel"])))
    return out, prof


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
def band(ax, rr, Y, color, label, lw=1.4):
    ax.fill_betweenx(rr / 1e3, np.nanmin(Y, 0), np.nanmax(Y, 0), color=color, alpha=0.30)
    ax.plot(np.nanmedian(Y, 0), rr / 1e3, color=color, lw=lw, label=label)


def plot_profiles(profs, fname):
    native = CONFIG["eos"] == "native"
    rr = profs[0]["rr"]
    spec = [("rho", 1.0, "Density [kg/m$^3$]"), ("P", 1e-9, "Pressure [GPa]"),
            ("g", 1.0, "Gravity [m/s$^2$]")]
    if native:
        spec.append(("T", 1.0, "Temperature [K]"))
    lab_bm = "BurnMan (native minerals)" if native else "BurnMan (BM3)"
    n = len(spec)
    fig, ax = plt.subplots(2, n, figsize=(5 * n, 9), sharey=True)
    for j, (key, fac, xl) in enumerate(spec):
        a = ax[0, j]
        band(a, rr, np.array([p[key + "_v6"] for p in profs]) * fac, "tab:orange", "Model 2 (BM3)")
        band(a, rr, np.array([p[key + "_bm"] for p in profs]) * fac, "tab:blue", lab_bm, lw=1.0)
        a.set_xlabel(xl)
        a.set_title(f"({'abcd'[j]}) {xl.split('[')[0].strip()}: min-max and median of {len(profs)} models",
                    fontsize=9)
        a.legend(fontsize=8, loc="best")
        a.grid(alpha=0.3)
        b = ax[1, j]
        Y = np.array([p[key + "_rel"] for p in profs]) * 100
        b.fill_betweenx(rr / 1e3, np.nanmin(Y, 0), np.nanmax(Y, 0), color="tab:purple", alpha=0.3,
                        label="min-max over models")
        b.plot(np.nanmedian(Y, 0), rr / 1e3, color="tab:purple", lw=1.3, label="median")
        b.axvline(0, color="k", lw=0.6)
        b.set_xlabel("(BurnMan - Model 2) / Model 2  [%]")
        b.set_title(f"({'efgh'[j]}) relative difference ($\\pm${MASK_KM:.0f} km at boundaries, "
                    f"r<{MASK_CENTRE_KM:.0f} km masked)", fontsize=8)
        b.legend(fontsize=8)
        b.grid(alpha=0.3)
    for a in ax[:, 0]:
        a.set_ylabel("Radius [km]")
    sub = ("native BurnMan minerals; mass re-fitted" if native and CONFIG["fit_mass"] else
           "native BurnMan minerals" if native else "identical BM3 EoS and imposed T(r)")
    fig.suptitle(f"Accepted Mercury models: Model 2 vs BurnMan, {sub}", fontsize=12)
    fig.tight_layout()
    fig.savefig(fname, dpi=140)
    plt.close(fig)
    print(f"saved {fname}")


def plot_scalars(recs, fname):
    g = lambda k: np.array([r[k] for r in recs], float)
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))

    a = ax[0]
    if CONFIG["eos"] == "native":
        sc = a.scatter(100 * g("x_le_v6"), 100 * g("x_le_bm"), c=g("rho_mantle"), cmap="viridis", s=22)
        lim = [0, 100 * max(g("x_le_v6").max(), g("x_le_bm").max()) * 1.05]
        a.plot(lim, lim, "k-", lw=0.7, label="1:1")
        a.set_xlabel("light-element x$_{le}$  Model 2 [wt%]")
        a.set_ylabel("light-element x$_{le}$  BurnMan [wt%]")
        a.set_title("(a) light element needed to match M$_{obs}$")
    else:
        sc = a.scatter(g("R_cmb_km"), 100 * (g("M_bm") / env.M_OBS - 1), c=g("rho_mantle"), cmap="viridis", s=22,
                       label="BurnMan")
        a.scatter(g("R_cmb_km"), 100 * (g("M_v6") / env.M_OBS - 1), marker="x", c="tab:orange", s=18,
                  label="Model 2 (mass-matched by construction)")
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
        a.set_xlabel(f"{lab}  Model 2")
        a.set_ylabel(f"{lab}  BurnMan")
        a.set_title(f"{ttl} {lab}")
        a.legend(fontsize=8, loc="upper left")
        a.grid(alpha=0.3)
    nin = int(sum(r["bm_in_obs"] for r in recs))
    fig.suptitle(f"Model 2 vs BurnMan scalars ({len(recs)} accepted models; "
                 f"{nin} still inside the {env.N_SIGMA:g}$\\sigma$ box with BurnMan)", fontsize=12)
    fig.tight_layout()
    fig.savefig(fname, dpi=140)
    plt.close(fig)
    print(f"saved {fname}")


def plot_example(rec, prof, fname):
    rr = prof["rr"] / 1e3
    fig, ax = plt.subplots(1, 4, figsize=(17, 5), sharey=True)
    for a, (key, fac, xl) in zip(ax, (("rho", 1, "Density [kg/m$^3$]"), ("P", 1e-9, "Pressure [GPa]"),
                                      ("g", 1, "Gravity [m/s$^2$]"), ("T", 1, "Temperature [K]"))):
        if key == "T" and CONFIG["eos"] != "native":
            a.plot(prof["T"], rr, color="tab:orange")
        else:
            a.plot(prof[key + "_v6"] * fac, rr, color="tab:orange", lw=2.2, label="Model 2")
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
                 f"C/MR$^2$ Model 2 {rec['MoI_v6']:.4f} / BurnMan {rec['MoI_bm']:.4f}", fontsize=10)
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
            ("Max gravity difference", "\\%", 100 * g("max_rel_g"), "{:.3f}"),
            ("Light-element fraction difference", "wt\\%", 100 * g("dx_le"), "{:+.2f}"),
                        ("Inner-core-boundary temperature difference", "K", g("Ticb_bm") - g("Ticb_v6"), "{:+.0f}")]
    lines = [r"\begin{table}[htbp]", r"  \centering", r"  \begin{tabular}{lccc}", r"    \toprule",
             r"    Quantity (BurnMan $-$ Model_2) & Unit & Min & Max \\", r"    \midrule"]
    print(f"\nModel 2 vs BurnMan, {len(recs)} accepted models")
    for lab, unit, v, fmt in rows:
        lines.append(f"    {lab} & {unit} & {fmt.format(v.min())} & {fmt.format(v.max())} \\\\")
        print(f"  {lab:<30} {fmt.format(v.min()):>9} .. {fmt.format(v.max()):<9}")
    lines += [r"    \bottomrule", r"  \end{tabular}",
              r"  \caption{Difference between the BurnMan and Model 2 solutions of the accepted Mercury models "
              + ("(BurnMan native minerals).}" if CONFIG["eos"] == "native" else "(same BM3 EoS and temperature profile).}"), r"  \label{tab:burnman_vs_Model_2}", r"\end{table}"]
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
    ap.add_argument("--eos", choices=("matched", "native"), default="matched")
    g = ap.add_argument_group("native mode")
    for layer, opt in (("Inner core", "inner-core"), ("Outer core", "outer-core"), ("FeS layer", "fes"),
                       ("Mantle", "mantle"), ("Crust", "crust")):
        g.add_argument(f"--{opt}", choices=list(MINERAL_CHOICES[layer]), default=DEFAULTS[layer],
                       help=f"{layer} mineral (default %(default)s)")
    g.add_argument("--calibrate", default="Mantle,Lithosphere",
                   help="comma list of layers whose reference density is pinned to Model 2, or 'none' "
                        "(default %(default)s)")
    g.add_argument("--thermal", choices=("hybrid", "v6"), default="hybrid",
                   help="hybrid: BurnMan adiabat in convecting layers; Model 2: impose the Model 2 T(r) everywhere")
    g.add_argument("--no-fit-mass", action="store_true",
                   help="keep the Model 2 light-element fraction instead of re-fitting M_obs in BurnMan")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    cal = () if args.calibrate.strip().lower() == "none" else tuple(c.strip() for c in args.calibrate.split(","))
    bad = [c for c in cal if c not in LAYER_NAMES]
    if bad:
        sys.exit(f"unknown layer(s) in --calibrate: {bad}; choose from {LAYER_NAMES}")
    CONFIG.update(eos=args.eos, thermal=args.thermal, fit_mass=not args.no_fit_mass, calibrate=cal,
                  choice={"Inner core": args.inner_core, "Outer core": args.outer_core, "FeS layer": args.fes,
                          "Mantle": args.mantle, "Crust": args.crust})
    tag = "native_" if args.eos == "native" else ""
    if args.eos == "native":
        print("native mode:", CONFIG["choice"], "| pinned to V6 density:", cal or "none",
              "| thermal:", args.thermal, "| mass fit:", CONFIG["fit_mass"])

    rows = load_accepted(args.csv)
    if not rows:
        sys.exit(f"no accepted models in {args.csv}")
    if args.max_models and len(rows) > args.max_models:
        rows = [rows[i] for i in np.linspace(0, len(rows) - 1, args.max_models).astype(int)]
    print(f"{len(rows)} accepted models from {args.csv}")

    t0 = time.time()
    with Pool(processes=N_WORKERS) as pool:                      # workers inherit CONFIG (fork)
        out = pool.map(compare_model, rows, chunksize=1)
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
    fcsv = os.path.join(args.out, f"burnman_{tag}comparison.csv")
    with open(fcsv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(recs + failed)
    print(f"saved {fcsv}")

    plot_profiles(profs, os.path.join(args.out, f"burnman_{tag}vs_Model_2_profiles.png"))
    plot_scalars(recs, os.path.join(args.out, f"burnman_{tag}vs_Model_2_scalars.png"))
    k = int(np.argsort([r["MoI_v6"] for r in recs])[len(recs) // 2])      # median-C/MR^2 model
    plot_example(recs[k], profs[k], os.path.join(args.out, f"burnman_{tag}vs_Model_2_example.png"))
    write_table(recs, os.path.join(args.out, f"burnman_{tag}comparison_table.tex"))
