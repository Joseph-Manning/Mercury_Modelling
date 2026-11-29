import os
import warnings
import numpy as np
import matplotlib.pyplot as plt
import burnman
from burnman import Mineral, PerplexMaterial, Composite, Layer, Planet
from burnman import minerals, Composition, BoundaryLayerPerturbation
from burnman.tools.chemistry import formula_mass

# --- 1. STANDALONE LOWER MANTLE TEST (Unchanged) ---
depths = np.linspace(2890e3, 670e3, 20)
rock = Composite([minerals.SLB_2011.mg_bridgmanite(),
                  minerals.SLB_2011.periclase()],
                 [0.8, 0.2])

lower_mantle = Layer(name='Lower Mantle', radii=6371.e3-depths)
lower_mantle.set_material(rock)    
lower_mantle.set_temperature_mode(temperature_mode='adiabatic',
                                  temperature_top=1900.)
lower_mantle.set_pressure_mode(pressure_mode='self-consistent',
                               pressure_top=23.8e9,
                               gravity_bottom=10.7)
lower_mantle.make()

# --- 2. DEFINE FIXED PLANETARY MATERIALS & GEOMETRY ---
inner_core_composition = Composition({'Fe': 94.4, 'Ni': 5., 'Si': 0.55, 'O': 0.05}, 'weight')
outer_core_composition = Composition({'Fe': 90., 'Ni': 5., 'Si': 2., 'O': 3.}, 'weight')

for c in [inner_core_composition, outer_core_composition]:
    c.renormalize('atomic', 'total', 1.)

inner_core_elemental_composition = dict(inner_core_composition.atomic_composition)
outer_core_elemental_composition = dict(outer_core_composition.atomic_composition)
inner_core_molar_mass = formula_mass(inner_core_elemental_composition)
outer_core_molar_mass = formula_mass(outer_core_elemental_composition)

# Inner core material
icb_radius = 1220.e3
hcp_iron = minerals.SE_2015.hcp_iron()
params_ic = hcp_iron.params
params_ic['name'] = 'modified solid iron'
params_ic['formula'] = inner_core_elemental_composition
params_ic['molar_mass'] = inner_core_molar_mass
inner_core_material = Mineral(params=params_ic,
                              property_modifiers=[['linear', {'delta_E': 0., 'delta_S': 0., 'delta_V': 2.0e-7}]])

# Outer core material
cmb_radius = 3480.e3
liq_iron = minerals.SE_2015.liquid_iron()
params_oc = liq_iron.params
params_oc['name'] = 'modified liquid iron'
params_oc['formula'] = outer_core_elemental_composition
params_oc['molar_mass'] = outer_core_molar_mass
outer_core_material = Mineral(params=params_oc,
                              property_modifiers=[['linear', {'delta_E': 0., 'delta_S': 0., 'delta_V': -2.3e-7}]])

# Mantle & Crust materials
lab_radius = 6171.e3
moho_radius = 6341.e3
planet_radius = 6371.e3

fname = 'data/pyrolite_perplex_table_lo_res.dat'
pyrolite = PerplexMaterial(fname, name='pyrolite')
dunite = minerals.SLB_2011.mg_fe_olivine(molar_fractions=[0.92, 0.08])
andesine = minerals.SLB_2011.plagioclase(molar_fractions=[0.4, 0.6])

# --- 3. SETUP PLOTTING & PREM REFERENCE ---
prem = burnman.seismic.PREM()
premdepth = prem.internal_depth_list()
premradii = 6371.e3 - premdepth
with warnings.catch_warnings(record=True):
    premdensity, prempressure, premgravity, premvs, premvp = prem.evaluate(
        ['density', 'pressure', 'gravity', 'v_s', 'v_p'])

fig = plt.figure(figsize=(10, 6))
ax = [fig.add_subplot(2, 2, i) for i in range(1, 5)]
maxy = [15, 400, 12, 8000]

# Plot PREM baselines
ax[0].plot(premradii / 1.e3, premdensity / 1.e3, linestyle=':', c='black', label='PREM')
ax[1].plot(premradii / 1.e3, prempressure / 1.e9, c='black', linestyle=':')
ax[2].plot(premradii / 1.e3, premgravity, c='black', linestyle=':')

#lab_temp_range = np.arange(1350., 1850., 100.)  # [1350, 1450, 1550, 1650, 1750] K
lab_temp_range = np.array([1200, 1550, 1800])
surface_temperature = 300.
moho_temperature = 620.

for lab_temp in lab_temp_range:
    # Rebuild layers for each iteration so states reset cleanly
    inner_core = Layer('inner core', radii=np.linspace(0., icb_radius, 21))
    inner_core.set_material(inner_core_material)
    inner_core.set_temperature_mode('adiabatic')

    outer_core = Layer('outer core', radii=np.linspace(icb_radius, cmb_radius, 21))
    outer_core.set_material(outer_core_material)
    outer_core.set_temperature_mode('adiabatic')

    convecting_mantle_radii = np.linspace(cmb_radius, lab_radius, 101)
    convecting_mantle = Layer('convecting mantle', radii=convecting_mantle_radii)
    convecting_mantle.set_material(pyrolite)

    tbl_perturbation = BoundaryLayerPerturbation(radius_bottom=cmb_radius,
                                                 radius_top=lab_radius,
                                                 rayleigh_number=1.e7,
                                                 temperature_change=900.,
                                                 boundary_layer_ratio=60./900.)
    dT_superadiabatic = 300. * (convecting_mantle_radii - convecting_mantle_radii[-1]) / (
        convecting_mantle_radii[0] - convecting_mantle_radii[-1])
    convecting_mantle_tbl = tbl_perturbation.temperature(convecting_mantle_radii) + dT_superadiabatic
    convecting_mantle.set_temperature_mode('perturbed-adiabatic', temperatures=convecting_mantle_tbl)

    lithospheric_mantle = Layer('lithospheric mantle', radii=np.linspace(lab_radius, moho_radius, 31))
    lithospheric_mantle.set_material(dunite)
    lithospheric_mantle.set_temperature_mode('user-defined',
                                             np.linspace(lab_temp, moho_temperature, 31))

    crust = Layer('crust', radii=np.linspace(moho_radius, planet_radius, 11))
    crust.set_material(andesine)
    crust.set_temperature_mode('user-defined',
                               np.linspace(moho_temperature, surface_temperature, 11))

    # Assemble and solve planet
    planet_zog = Planet('Planet Zog',
                        [inner_core, outer_core, convecting_mantle, lithospheric_mantle, crust],
                        verbose=False)
    planet_zog.make()

    # Save each temperature profile with _<temp> added to filename
    temp_tag = f"{int(lab_temp)}K"
    output_filename = f"Burnman_t_prof_{temp_tag}.npz"
    np.savez(output_filename,
             radii_km=planet_zog.radii / 1.e3,
             temperature_K=planet_zog.temperature)
    print(f"Saved {output_filename} | Mass: {planet_zog.mass:.3e} kg | MoI: {planet_zog.moment_of_inertia_factor:.4f}")

    # Plot profiles for this temperature step
    ax[0].plot(planet_zog.radii / 1.e3, planet_zog.density / 1.e3, label=f"LAB={temp_tag}")
    ax[1].plot(planet_zog.radii / 1.e3, planet_zog.pressure / 1.e9)
    ax[2].plot(planet_zog.radii / 1.e3, planet_zog.gravity)
    ax[3].plot(planet_zog.radii / 1.e3, planet_zog.temperature, label=f"LAB={temp_tag}")

# --- 5. FINALIZE PLOTS & OVERLAY GEOTHERMS ---
bounds = np.array([[layer.radii[0]/1.e3, layer.radii[-1]/1.e3] for layer in planet_zog.layers])
for bound in bounds:
    for i in range(4):
        ax[i].fill_betweenx([0., maxy[i]], [bound[0], bound[0]], [bound[1], bound[1]], alpha=0.15, color='gray')

ax[3].plot(planet_zog.radii / 1.e3, burnman.geotherm.stacey_continental(planet_zog.depth),
           linestyle='--', color='k', label='S1977')
mask = planet_zog.depth > 269999.
ax[3].plot(planet_zog.radii[mask] / 1.e3, burnman.geotherm.brown_shankland(planet_zog.depth[mask]),
           linestyle=':', color='k', label='BS1981')
ax[3].plot(planet_zog.radii / 1.e3, burnman.geotherm.anderson(planet_zog.depth),
           linestyle='-.', color='k', label='A1982')

ax[0].set_ylabel('Density ($10^3$ kg/m$^3$)')
ax[1].set_ylabel('Pressure (GPa)')
ax[2].set_ylabel('Gravity (m/s$^2$)')
ax[2].set_xlabel('Radius (km)')
ax[3].set_ylabel('Temperature (K)')
ax[3].set_xlabel('Radius (km)')
ax[3].legend(fontsize='small', ncol=2)

for i in range(2):
    ax[i].set_xticklabels([])
for i in range(4):
    ax[i].set_xlim(0., max(planet_zog.radii) / 1.e3)
    ax[i].set_ylim(0., maxy[i])

fig.set_layout_engine('tight')
plt.show()
