"""Harmonic normal modes of FYF (AMBER ff14SB) in GBn2 implicit water.

Why implicit solvent: the zwitterionic tripeptide collapses into a head-to-tail salt
bridge when minimized in vacuum, i.e., the gas-phase minimum is a different conformation
than the one sampled in water. GBn2 keeps the solution conformation, so the harmonic
modes can be compared one-to-one with FRESEAN modes from the explicit-water MD.

Steps
  1. start from the representative MD conformation (data/FYF-water-300K/conformation-1.xyz)
  2. minimize in double precision (OpenMM Reference platform) to a tight force tolerance
  3. Hessian by central finite differences of analytic forces
  4. mass-weight, project out translations/rotations, diagonalize

Outputs (data/harmonic-normal-modes-FYF/):
  min.xyz          minimized structure (Angstrom, atom order of the MD topology)
  eigenfreq.dat    index, frequency (cm^-1)
  eigenvec.npy     (3N, 3N) array, row k = mass-weighted normalized mode k (sorted by frequency;
                   rows 0-5 are translations/rotations)

Run from the repository root:
  python simulations/fyf_harmonic/fyf_harmonic_nma.py
"""
import sys
import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
from scipy.optimize import minimize

PRMTOP = "simulations/fyf_water/build/fyf_gb.prmtop"
START = sys.argv[1] if len(sys.argv) > 1 else "data/FYF-water-300K/conformation-1.xyz"
OUT = "data/harmonic-normal-modes-FYF"

prmtop = app.AmberPrmtopFile(PRMTOP)
system = prmtop.createSystem(nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False,
                             implicitSolvent=app.GBn2, removeCMMotion=False)
ctx = mm.Context(system, mm.VerletIntegrator(1.0 * unit.femtoseconds), mm.Platform.getPlatformByName("Reference"))
nAtoms = system.getNumParticles()
masses = np.array([system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(nAtoms)])
elements = [a.element.symbol for a in prmtop.topology.atoms()]

with open(START) as f:
    lines = f.read().split("\n")
xyz0 = np.array([[float(x) for x in l.split()[1:4]] for l in lines[2:2 + nAtoms]]) / 10.0  # nm


def energy_forces(x):
    ctx.setPositions(x.reshape(-1, 3) * unit.nanometer)
    st = ctx.getState(getEnergy=True, getForces=True)
    e = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    f = st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
    return e, np.asarray(f).flatten()


# 2) minimization: L-BFGS with analytic gradients until max |F| < 1e-4 kJ/mol/nm
res = minimize(lambda x: (lambda e, f: (e, -f))(*energy_forces(x)), xyz0.flatten(), jac=True,
               method="L-BFGS-B", options=dict(maxiter=200000, maxcor=50, gtol=1e-6, ftol=1e-15))
x = res.x
e, f = energy_forces(x)
print(f"minimization: E = {e:.4f} kJ/mol, max|F| = {np.abs(f).max():.2e} kJ/mol/nm, {res.nit} iterations")


def kabsch_rmsd(a, b, w):
    a = a - (w[:, None] * a).sum(0) / w.sum(); b = b - (w[:, None] * b).sum(0) / w.sum()
    u, s, vt = np.linalg.svd((w[:, None] * a).T @ b)
    d = np.sign(np.linalg.det(u @ vt)); u[:, -1] *= d
    return np.sqrt((w[:, None] * (a @ u @ vt - b) ** 2).sum() / w.sum())


heavy = np.array([m > 2 for m in masses], dtype=float)
print(f"heavy-atom RMSD start -> minimum: {10 * kabsch_rmsd(xyz0, x.reshape(-1, 3), heavy):.3f} A")

# 3) Hessian by central differences of forces (h = 1e-5 nm), symmetrized
h = 1e-5
n3 = 3 * nAtoms
H = np.zeros((n3, n3))
for i in range(n3):
    xp = x.copy(); xp[i] += h
    xm = x.copy(); xm[i] -= h
    H[i] = -(energy_forces(xp)[1] - energy_forces(xm)[1]) / (2 * h)
H = 0.5 * (H + H.T)

# 4) mass weighting, projection of translations/rotations, diagonalization
sqm = np.repeat(np.sqrt(masses), 3)
pos = x.reshape(-1, 3)
r = pos - (masses[:, None] * pos).sum(0) / masses.sum()
tr = []
for a in range(3):
    e_a = np.zeros(3); e_a[a] = 1
    tr.append((np.sqrt(masses)[:, None] * np.tile(e_a, (nAtoms, 1))).flatten())
    tr.append((np.sqrt(masses)[:, None] * np.cross(e_a, r)).flatten())
tr, _ = np.linalg.qr(np.array(tr).T)
P = np.eye(n3) - tr @ tr.T
Hmw = P @ (H / np.outer(sqm, sqm)) @ P
lam, vec = np.linalg.eigh(Hmw)
order = np.argsort(lam)
lam, vec = lam[order], vec[:, order]
# replace the 6 (numerically ~0) external modes by the clean translation/rotation basis
vec[:, :6] = tr
# kJ/mol/nm^2/amu = 1/ps^2 ; nu[cm^-1] = sqrt(lam) / (2 pi c), c = 0.0299792458 cm/ps
freqs = np.sign(lam) * np.sqrt(np.abs(lam)) / (2 * np.pi * 0.0299792458)
freqs[:6] = 0.0
print("lowest internal frequencies (cm^-1):", np.round(freqs[6:16], 1))
print("number of imaginary internal modes:", int((freqs[6:] < 0).sum()))

np.save(f"{OUT}/eigenvec.npy", vec.T)
np.savetxt(f"{OUT}/eigenfreq.dat", np.column_stack([np.arange(1, n3 + 1), freqs]), fmt=["%5d", "%12.4f"],
           header="mode  frequency(cm-1)  -- FYF, AMBER ff14SB + GBn2, harmonic; modes 1-6 = translations/rotations")
with open(f"{OUT}/min.xyz", "w") as f:
    f.write(f"{nAtoms}\nFYF ff14SB/GBn2 minimum (Angstrom)\n")
    for el, p in zip(elements, pos * 10):
        f.write(f"{el:2s} {p[0]:12.6f} {p[1]:12.6f} {p[2]:12.6f}\n")
print("written:", OUT)
