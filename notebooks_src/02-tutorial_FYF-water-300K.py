# %% [markdown]
# # FRESEAN mode analysis II: the Phe-Tyr-Phe tripeptide in water (300 K)
#
# We now apply FRESEAN mode analysis to a flexible biomolecule in solution: the zwitterionic tripeptide
# **Phe-Tyr-Phe (FYF)**, simulated with AMBER ff14SB in 2175 flexible TIP3P water molecules at 300 K
# (0.5 fs time step, no constraints, velocities saved every 4 fs).
#
# **Only the peptide atoms contribute to the VDoS in this notebook.** The water molecules are of course part of the
# simulation: they exert forces, form hydrogen bonds, and absorb vibrational energy (damping). But the files in
# `data/FYF-water-300K/` contain only the 64 peptide atoms, and the correlation matrix $\mathbf{C}_{\tilde{\mathrm{v}}}(\omega)$ is
# built from the $3 \times 64 = 192$ peptide degrees of freedom only. Any solvent motion appears only indirectly,
# through its effect on the peptide's dynamics.
#
# The notebook follows `03-tutorial_MD-water-300K.ipynb` of the Heyden-lab tutorial (alanine dipeptide in water).
# Equations (1)-(11) are explained in `01-tutorial_water-box_vs_ORCA.ipynb`.
#
# Steps:
# 1. pre-analysis of peptide conformations and choice of a trajectory segment in a single conformation,
# 2. FRESEAN mode analysis of the peptide: VDoS, zero-frequency and low-frequency modes, clustering,
# 3. where the vibrations are localized (residue/backbone decomposition), including high-frequency bands,
# 4. comparison with harmonic normal modes (ff14SB + GBn2 implicit water),
# 5. visualization.

# %% [markdown]
# ### Import modules
#
# The compiled helpers `unwrap` and `align` are from the Heyden-lab tutorial (compile with `bash ctypes/compile.sh`).
# `align` rotates **velocities** together with positions, which most alignment tools do not do and which FRESEAN needs.

# %%
import os
import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis.dihedrals import Dihedral
from MDAnalysis.analysis.rms import rmsd
from tqdm.auto import tqdm
from scipy.fft import fft, ifft
import matplotlib.pyplot as plt
import unwrap as pbc
import align as fit
import modeviz

os.makedirs("figures", exist_ok=True)
os.makedirs("cache", exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "font.size": 10})

# %% [markdown]
# ### System setup
#
# <details>
#     <summary>Description of user input</summary>
#
# >   - create MDAnalysis Universe (peptide-only topology and trajectory)
# >   - select the atoms for the analysis: the peptide
# >   - number of constraints acting on the selection
# >   - reference coordinates for alignment
# >   - `nCorr`, `dt`, `sigma` as in notebook 01
# </details>
#
# **Constraints.** No bond constraints were used. The linear center-of-mass motion of the *whole* simulation box was removed,
# which takes away 3 DOF from the full system; the peptide's share is proportional to its mass fraction:
# $N_{\mathrm{constr}} = 3\, M_{\mathrm{FYF}} / M_{\mathrm{total}}$ (the reference tutorial uses the same idea).

# %%
u = mda.Universe("data/FYF-water-300K/topol.tpr", "data/FYF-water-300K/traj.trr")
# --- the analysis selection: peptide atoms only ---
sel = u.select_atoms("protein")
assert u.select_atoms("resname SOL HOH WAT").n_atoms == 0, "no water should be present in the analysis files"
print(f"selection: {sel.n_atoms} atoms in residues {[r.resname + str(r.resid) for r in sel.residues]}")
print(f"trajectory: {len(u.trajectory)} frames, dt = {u.trajectory.dt:.3f} ps")

nWaterSim = 2175
massWater = 16.000 + 2 * 1.008   # flexible TIP3P masses in our topology
massFYF = sel.masses.sum()
nConstraints = 3.0 * massFYF / (massFYF + nWaterSim * massWater)
print(f"peptide mass {massFYF:.2f} amu, constraints on the peptide: {nConstraints:.4f} DOF")

nCorr = 500     # 2 ps correlation time
dt = 0.004      # ps
sigma = 10.0    # cm^-1

# %% [markdown]
# ## Pre-analysis of peptide conformations
#
# FRESEAN modes are displacement vectors relative to a reference structure, so the analysis should be done for
# fluctuations around **one conformation**. A tripeptide is flexible: backbone dihedrals ($\psi_1$, $\phi_2$, $\psi_2$, $\phi_3$) and
# side-chain rotamers ($\chi_1$ of each residue) can change on the nanosecond time scale.
# We compute these dihedrals for every 5th frame (20 fs) and assign each frame a discrete state:
#
# - backbone $\psi$: "$\beta$/PPII" ($\psi > 50°$ or $\psi < -120°$) or "$\alpha$" (otherwise); backbone $\phi$: negative or positive,
# - $\chi_1$: $g^+$ (0-120°), $t$ (120-240°), $g^-$ (240-360°).

# %%
r = sel.residues
dihedralDefs = {
    "psi Phe1": r[0].psi_selection(), "phi Tyr2": r[1].phi_selection(),
    "psi Tyr2": r[1].psi_selection(), "phi Phe3": r[2].phi_selection(),
    "chi1 Phe1": r[0].chi1_selection(), "chi1 Tyr2": r[1].chi1_selection(), "chi1 Phe3": r[2].chi1_selection(),
}
stride = 5
dih = Dihedral(list(dihedralDefs.values())).run(step=stride).results.angles   # (frames/stride, 7) in degrees
dihFrames = np.arange(0, len(u.trajectory), stride)

fig, axs = plt.subplots(len(dihedralDefs), 1, figsize=(8, 8), sharex=True)
for k, (name, ax) in enumerate(zip(dihedralDefs, axs)):
    ax.plot(dihFrames * dt / 1000, dih[:, k], ",", color="black")
    ax.set_ylim(-180, 180); ax.set_yticks([-180, 0, 180]); ax.set_ylabel(name, rotation=0, ha="right", fontsize=8)
axs[-1].set_xlabel("time (ns)")
plt.tight_layout(); plt.savefig("figures/FYF-water-300K_dihedrals.png", dpi=300); plt.show()

# %%
def state_of(angles):
    """Discrete conformational state for each frame (rows of `angles`)."""
    psi = lambda x: np.where((x > 50) | (x < -120), "b", "a")
    phi = lambda x: np.where(x < 0, "-", "+")
    chi = lambda x: np.array(["g+", "t", "g-"])[(np.mod(x, 360) // 120).astype(int)]
    cols = [psi(angles[:, 0]), phi(angles[:, 1]), psi(angles[:, 2]), phi(angles[:, 3]),
            chi(angles[:, 4]), chi(angles[:, 5]), chi(angles[:, 6])]
    return np.array(["".join(c) for c in zip(*cols)])

states = state_of(dih)
labels, counts = np.unique(states, return_counts=True)
order = np.argsort(counts)[::-1]
print("most populated states (psi1 phi2 psi2 phi3 | chi1 x3):")
for i in order[:6]:
    print(f"  {labels[i]:14s} {100 * counts[i] / len(states):5.1f} %")

def longest_run(mask):
    """Start and length of the longest consecutive stretch of True values."""
    best, start, cur = (0, 0), 0, 0
    for i, m in enumerate(mask):
        if m:
            if cur == 0:
                start = i
            cur += 1
            if cur > best[1]:
                best = (start, cur)
        else:
            cur = 0
    return best

target = labels[order[0]]                       # the most populated conformation
s0, nRun = longest_run(states == target)
trajIndices = np.arange(dihFrames[s0], dihFrames[s0 + nRun - 1] + 1)
print(f"selected conformation {target}: longest segment {len(trajIndices) * dt:.1f} ps "
      f"(frames {trajIndices[0]}-{trajIndices[-1]}) out of {len(u.trajectory) * dt:.0f} ps")
# limit the analysis to 500 ps (125000 frames) to keep memory use moderate (~2 GB); more data -> less noise
maxFrames = 125000
if len(trajIndices) > maxFrames:
    trajIndices = trajIndices[:maxFrames]
    print(f"using the first {maxFrames * dt:.0f} ps of this segment")
if len(trajIndices) < 2 * nCorr:
    print("Warning: segment shorter than 2 * nCorr frames")

# %% [markdown]
# The backbone stays extended ($\beta$/PPII) for the full 2 ns, but the $\chi_1$ rotamers of Tyr2 and Phe3 jump at 0.4, 0.55 and
# 1.75 ns. Mixing frames from different rotamers would give "modes" that are just the differences between conformations, so we use
# only the longest continuous stretch of the most populated state.

# %% [markdown]
# ### Representative structure of the selected conformation
#
# As in the reference tutorial, we compute a pairwise RMSD matrix (≈ 400 frames evenly spread over the segment) and take the structure
# with the most neighbours within 0.75 Å as representative. We write it to `data/FYF-water-300K/conformation-1.xyz`.
#
# The **alignment reference** is the structure obtained by energy-minimizing this representative structure with the same
# force field in implicit water (GBn2), `data/harmonic-normal-modes-FYF/min.xyz`. It is the structure for which the harmonic
# normal modes were computed (`simulations/fyf_harmonic/fyf_harmonic_nma.py`), so that FRESEAN and harmonic eigenvectors are
# expressed in the same frame and can be compared directly.

# %%
unwrap = pbc.unwrap(u)
rmsdFrames = trajIndices[::max(100, len(trajIndices) // 400)]
coords = []
for f in rmsdFrames:
    u.trajectory[f]
    unwrap.single_frame()
    coords.append(sel.positions.copy())
nR = len(coords)
rmsdMatrix = np.zeros((nR, nR))
for i in tqdm(range(nR)):
    for j in range(i + 1, nR):
        rmsdMatrix[i, j] = rmsdMatrix[j, i] = rmsd(coords[i], coords[j], center=True, superposition=True)
cutoff = 0.75
rowCounts = np.sum(rmsdMatrix < cutoff, axis=1)
rep = np.where(rowCounts == rowCounts.max())[0][-1]
print(f"representative frame {rmsdFrames[rep]}: {rowCounts[rep]} of {nR} structures within {cutoff} A")
with open("data/FYF-water-300K/conformation-1.xyz", "w") as fxyz:
    fxyz.write(f"{sel.n_atoms}\nFYF representative structure, frame {rmsdFrames[rep]}\n")
    for el, p in zip(sel.elements, coords[rep]):
        fxyz.write(f"{el:2s} {p[0]:12.6f} {p[1]:12.6f} {p[2]:12.6f}\n")

plt.figure(figsize=(5, 4))
plt.imshow(rmsdMatrix, cmap="inferno", origin="lower")
plt.colorbar(label="RMSD (Å)"); plt.axhline(rep, color="white", ls="--", lw=0.8); plt.axvline(rep, color="white", ls="--", lw=0.8)
plt.xlabel("structure index"); plt.ylabel("structure index"); plt.title("pairwise RMSD within the segment")
plt.tight_layout(); plt.show()

uRef = mda.Universe("data/harmonic-normal-modes-FYF/min.xyz")
print(f"RMSD representative MD structure vs. GBn2 minimum: "
      f"{rmsd(coords[rep], uRef.atoms.positions, center=True, superposition=True):.2f} A")
align = fit.align(u, sel, rotVel=1, placeCOMInBox=0, altRefPos=uRef.atoms.positions.astype(np.float32))

# %% [markdown]
# ### Loop over the selected trajectory segment
#
# - make the peptide whole (`unwrap`),
# - translational/rotational fit to the reference, **rotating the velocities as well** (`align`, `rotVel=1`),
# - store $\sqrt{m}\,\tilde{\mathrm{v}}(t)$ for the 192 peptide DOF.

# %%
nFrames = len(trajIndices)
nAtoms = sel.n_atoms
nDOF = 3 * nAtoms - nConstraints
sqm = np.repeat(np.sqrt(sel.masses), 3)
velocities = np.zeros((3 * nAtoms, nFrames), dtype=np.float64)
for i, ts in enumerate(tqdm(u.trajectory[trajIndices])):
    unwrap.single_frame()
    align.single_frame()
    velocities[:, i] = sqm * sel.velocities.flatten()

# %% [markdown]
# ## FRESEAN mode analysis, part 1: $\mathbf{C}_{\tilde{\mathrm{v}}}(\omega)$ (Eqs. 1-8)
#
# Identical to notebook 01 (and the reference tutorial). Here the inner loop over the second index $j$ is vectorized,
# which makes the $192 \times 192$ matrix fast to compute. The result is cached in `cache/`, so re-running the notebook is quick.

# %%
wn0 = 1.0 / ((2 * nCorr - 1) * dt) * 33.3564
freqs = np.arange(nCorr) * wn0
winNorm = 1.0 / np.sqrt(2.0 * np.pi * sigma**2)
winFreq = np.zeros(2 * nCorr - 1)
winFreq[0:nCorr] = winNorm * np.exp(-0.5 * freqs**2 / sigma**2)
winFreq[nCorr:] = winFreq[nCorr - 1:0:-1]
winTime = np.real(ifft(winFreq))

cacheFile = f"cache/FYF_corrMatrix_{trajIndices[0]}-{trajIndices[-1]}_nCorr{nCorr}_sigma{sigma:g}.npy"
if os.path.exists(cacheFile):
    corrMatrix = np.load(cacheFile)
    print("loaded", cacheFile)
else:
    vw = fft(velocities, axis=1)                                     # Eq. 2
    corrMatrix = np.empty((nCorr, 3 * nAtoms, 3 * nAtoms))
    for i in tqdm(range(3 * nAtoms)):
        tmp1 = np.real(vw[i] * vw[i:].conj())                        # Eqs. 3-4, all j >= i at once
        tmp2 = np.real(ifft(tmp1, axis=1))                           # Eq. 5
        tmp3 = np.concatenate([tmp2[:, :nCorr], tmp2[:, nCorr - 1:0:-1]], axis=1)  # Eq. 6 + symmetry
        block = np.real(fft(tmp3 * winTime, axis=1)[:, :nCorr])      # Eqs. 7-8
        corrMatrix[:, i, i:] = block.T
        corrMatrix[:, i:, i] = block.T
    corrMatrix /= nFrames
    del vw, tmp1, tmp2, tmp3
    assert np.abs(corrMatrix).max() > 0, "empty correlation matrix: did the trajectory loop run?"
    np.save(cacheFile, corrMatrix)
del velocities

# %% [markdown]
# ## FRESEAN mode analysis, part 2: eigenvalues and eigenvectors (Eqs. 9-10)

# %%
eigenvalues, eigenvectors = [], []
for i in range(nCorr):
    vals, vecs = np.linalg.eigh(corrMatrix[i])
    idx = np.argsort(vals)[::-1]
    eigenvalues.append(vals[idx])
    eigenvectors.append(vecs[:, idx].T)
eigenvalues = np.array(eigenvalues)
eigenvectors = np.array(eigenvectors)

avgTemp = (np.sum(eigenvalues[0]) + 2 * np.sum(eigenvalues[1:])) / (2 * nCorr - 1) / winTime[0] / (8.3145 * 0.1) / nDOF
VDoSnorm = nCorr * winTime[0] * (8.3145 * 0.1 * avgTemp)
eigenvalues /= VDoSnorm
corrMatrix /= VDoSnorm
VDoStot = np.sum(eigenvalues, axis=1)
print(f"peptide temperature from the VDoS: {avgTemp:.1f} K (thermostat acts on the whole box: 300 K)")
print(f"sum over VDoS: {VDoStot.sum():.2f} (peptide DOF: {nDOF:.2f})")

# %% [markdown]
# **Note on the temperature.** The thermostat controls the whole box. The kinetic temperature of the small peptide (192 DOF)
# fluctuates strongly and slowly: in 20 ps blocks we see values between ≈ 260 and 315 K, because its energy exchanges with the solvent
# over tens of picoseconds. The temperature from the VDoS of a trajectory *segment* can therefore differ from 300 K by several
# kelvin. This is physical, not an error. GROMACS (`gmx traj -ot`) gives the same peptide temperatures.
#
# ### The total VDoS of the peptide
#
# Because the selection only contains peptide atoms, this is the vibrational spectrum of FYF *in water*, without any
# contribution from the solvent's own motions.

# %%
bandsFYF = [(0, 250, "low-frequency\n(collective)"), (250, 1400, "fingerprint\n(bends, torsions, ring modes)"),
            (1500, 1900, "amide I / COO$^-$ /\nring C=C"), (2900, 3200, "C-H"), (3300, 3800, "N-H, O-H")]
fig, ax = plt.subplots(figsize=(9, 3.5))
ax.plot(freqs, VDoStot, color="black")
for lo, hi, name in bandsFYF:
    ax.axvspan(lo, hi, color="0.92", zorder=0)
    ax.text(0.5 * (lo + hi), 0.97 * ax.get_ylim()[1], name, ha="center", va="top", fontsize=7)
ax.set_xlim(0, 4170); ax.set_ylim(0, None)
ax.set_xlabel("wavenumber (cm$^{-1}$)"); ax.set_ylabel("VDoS (DOF per bin)")
ax.set_title("FYF in water, 300 K: VDoS of the peptide atoms")
plt.tight_layout(); plt.savefig("figures/FYF-water-300K_totalVDoS_full.png", dpi=300); plt.show()

# peaks in the low-frequency range
peakIndices = np.where((VDoStot[1:-1] > VDoStot[:-2]) & (VDoStot[1:-1] > VDoStot[2:]))[0] + 1
lowFreqPeakIndices = peakIndices[freqs[peakIndices] < 200]
print("low-frequency peaks (cm-1):", np.round(freqs[lowFreqPeakIndices], 1))

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(freqs, VDoStot, "o-", color="black", ms=3)
for p in lowFreqPeakIndices:
    ax.axvline(freqs[p], color="gray", ls="--")
ymaxLow = 1.15 * VDoStot[freqs < 300].max()   # y range of the visible (low-frequency) part
ax.set_xlim(0, 300); ax.set_ylim(0, ymaxLow)
ax.set_xlabel("wavenumber (cm$^{-1}$)"); ax.set_ylabel("VDoS"); ax.set_title("low-frequency VDoS")
plt.tight_layout(); plt.savefig("figures/FYF-water-300K_totalVDoS_low.png", dpi=300); plt.show()

# %% [markdown]
# ### Where in the molecule? Decomposition of the VDoS
#
# The diagonal of $\mathbf{C}_{\tilde{\mathrm{v}}}(\omega)$ is the VDoS of each individual DOF, so we can split the total VDoS into
# contributions of atom groups: here the backbone (including termini) and the three side chains. Stacking them gives back the total.

# %%
bbNames = {"N", "H", "H1", "H2", "H3", "CA", "HA", "C", "O", "OXT"}
groups = {"backbone + termini": [a.index for a in sel if a.name in bbNames]}
for res in sel.residues:
    groups[f"side chain {res.resname}{res.resid}"] = [a.index for a in res.atoms if a.name not in bbNames]
diagVDoS = np.einsum("fii->fi", corrMatrix)
groupVDoS = {g: diagVDoS[:, np.ravel([[3 * i, 3 * i + 1, 3 * i + 2] for i in idx])].sum(1) for g, idx in groups.items()}
fig, axs = plt.subplots(1, 2, figsize=(11, 3.5), gridspec_kw={"width_ratios": [1, 2]})
for ax, xlim in zip(axs, [(0, 300), (300, 4170)]):
    ax.stackplot(freqs, *groupVDoS.values(), labels=groupVDoS.keys(), colors=["0.4", "tab:blue", "tab:orange", "tab:green"], alpha=0.8)
    ax.plot(freqs, VDoStot, color="black", lw=0.8)
    ax.set_xlim(*xlim); ax.set_xlabel("wavenumber (cm$^{-1}$)")
axs[0].set_ylabel("VDoS"); axs[1].legend(fontsize=8, frameon=False, loc="upper center")
plt.tight_layout(); plt.savefig("figures/FYF-water-300K_VDoS_decomposition.png", dpi=300); plt.show()

# %% [markdown]
# ## Analyzing VDoS contributions at zero frequency
#
# The peptide is free to translate and rotate in solution, so the zero-frequency VDoS contains its diffusion
# (3 translations + 3 rotations) plus strongly damped, conformational low-frequency motions. These damped modes are the
# interesting ones for conformational change (Mondal, Sauer, Heyden, *J. Phys. Chem. B* **2024**).

# %%
nModes = 10
zeroFreqModes = eigenvectors[0, :nModes]
zeroFreqModesVDoS = np.einsum("mi,fij,mj->mf", zeroFreqModes, corrMatrix, zeroFreqModes)   # Eq. 11

# overlap with the exact translation/rotation vectors of the reference structure
refPos = uRef.atoms.positions.astype(np.float64)
masses = sel.masses.astype(np.float64)
com = (masses[:, None] * refPos).sum(0) / masses.sum()
TR = []
for a in range(3):
    e = np.zeros(3); e[a] = 1
    TR.append((np.sqrt(masses)[:, None] * np.tile(e, (nAtoms, 1))).flatten())
for a in range(3):
    e = np.zeros(3); e[a] = 1
    TR.append((np.sqrt(masses)[:, None] * np.cross(e, refPos - com)).flatten())
TR, _ = np.linalg.qr(np.array(TR).T)
TR = TR.T                                         # 6 orthonormal rows spanning translations + rotations
trFraction = np.sum((zeroFreqModes @ TR.T) ** 2, axis=1)
print("fraction of each zero-frequency mode in the translation/rotation subspace:")
print(np.round(trFraction, 2))

colors = ["tab:blue"] * 3 + ["tab:cyan"] * 3 + ["tab:red", "tab:orange", "gold", "tab:green"]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
axs[0].plot(freqs, VDoStot, color="black", label="total VDoS")
axs[0].plot(freqs, zeroFreqModesVDoS.sum(0), color="gray", ls="--", label="sum of the 10 modes")
for m in range(nModes):
    axs[1].plot(freqs, zeroFreqModesVDoS[m], color=colors[m], lw=1.2,
                label=f"mode {m+1} ({100 * trFraction[m]:.0f}% trans/rot)")
for ax in axs:
    ax.set_xlim(0, 300); ax.set_xlabel("wavenumber (cm$^{-1}$)"); ax.legend(fontsize=7, frameon=False)
axs[0].set_ylim(0, ymaxLow); axs[1].set_ylim(0, None)
axs[0].set_ylabel("VDoS"); axs[1].set_ylabel("1D-VDoS")
axs[1].set_title("10 modes with the largest VDoS at zero frequency", fontsize=9)
plt.tight_layout(); plt.savefig("figures/FYF-water-300K_zero-frequency-VDoS.png", dpi=300); plt.show()

# %% [markdown]
# ## Analyzing contributions to the low-frequency peaks
#
# For each low-frequency peak we look at the modes with the largest eigenvalues, their 1D-VDoS (Eq. 11), and the eigenvalue
# distribution. In solution the VDoS at a given frequency is shared by more modes than in the gas phase, and each mode has a broad
# spectrum (damping by the solvent).

# %%
nModes = 5
lowFreqVibModes = eigenvectors[lowFreqPeakIndices, :nModes]
lowFreqModesVDoS = np.einsum("pmi,fij,pmj->pmf", lowFreqVibModes, corrMatrix, lowFreqVibModes)
nP = len(lowFreqPeakIndices)
fig, axs = plt.subplots(1, nP + 1, figsize=(3.2 * (nP + 1), 3.2))
for p in range(nP):
    ax = axs[p]
    ax.plot(freqs, VDoStot / 10, color="black", label="total VDoS / 10")
    for m, c in zip(range(nModes), ["tab:red", "tab:orange", "gold", "tab:green", "tab:cyan"]):
        ax.plot(freqs, lowFreqModesVDoS[p, m], color=c, lw=1, label=f"mode {m+1}")
    ax.plot(freqs, lowFreqModesVDoS[p].sum(0), color="gray", ls="--", label="sum")
    ax.axvline(freqs[lowFreqPeakIndices[p]], color="gray", ls=":")
    ax.set_xlim(0, 300); ax.set_ylim(0, None); ax.set_xlabel("cm$^{-1}$")  # modes and total/10 share this scale
    ax.set_title(f"modes at {freqs[lowFreqPeakIndices[p]]:.0f} cm$^{{-1}}$", fontsize=9)
axs[0].legend(fontsize=7, frameon=False)
for p, idx in enumerate([0] + list(lowFreqPeakIndices)):
    axs[-1].plot(range(1, 16), eigenvalues[idx, :15], "o-", ms=3, label=f"{freqs[idx]:.0f} cm$^{{-1}}$")
axs[-1].axhline(0, color="gray", ls=":"); axs[-1].set_xlabel("eigenvalue number"); axs[-1].legend(fontsize=7, frameon=False)
axs[-1].set_title("eigenvalues", fontsize=9)
plt.tight_layout(); plt.savefig("figures/FYF-water-300K_lowFreqPeaks-modes.png", dpi=300); plt.show()

# %% [markdown]
# ## Finding key anharmonic low-frequency vibrations (clustering, Eq. 12)
#
# As in the reference tutorial, we collect the 5 most important eigenvectors at every frequency below 200 cm$^{-1}$,
# **remove their translation/rotation components**, and build the eigenvalue-weighted similarity matrix
#
# $$
# M_{\mathrm{cluster},ij} = \frac{\sqrt{\lambda_i \lambda_j}}{\max(\lambda)} \, |\mathbf{Q}_i^T \mathbf{Q}_j|
# \tag{12}
# $$
#
# A simple greedy clustering (similarity cutoff 0.3) then picks representative vibrations.

# %%
P_internal = np.eye(3 * nAtoms) - TR.T @ TR       # projector removing translations/rotations
freqSel = np.where((freqs > 0) & (freqs < 201))[0]
nPerFreq = 5
vecSel = np.array([eigenvectors[i, m] for i in freqSel for m in range(nPerFreq)]) @ P_internal
valSel = np.array([eigenvalues[i, m] for i in freqSel for m in range(nPerFreq)])
w = np.sqrt(np.clip(valSel, 0, None))
clusterMatrix = np.outer(w, w) / valSel.max() * np.abs(vecSel @ vecSel.T)

plt.figure(figsize=(6, 5))
plt.imshow(clusterMatrix, cmap="inferno", vmin=0, vmax=1, origin="lower")
plt.colorbar(label="weighted mode similarity")
ticks = np.arange(0, len(freqSel) * nPerFreq, 4 * nPerFreq)
plt.xticks(ticks + 2, np.round(freqs[freqSel][::4], 0).astype(int)); plt.yticks(ticks + 2, np.round(freqs[freqSel][::4], 0).astype(int))
plt.xlabel("wavenumber (cm$^{-1}$)"); plt.ylabel("wavenumber (cm$^{-1}$)")
plt.tight_layout(); plt.savefig("figures/FYF-water-300K_clustering-matrix.png", dpi=300); plt.show()

cutoff = 0.3
clusterIndices = []
matrix = clusterMatrix.copy()
while matrix.max() > cutoff:
    rowCounts = np.sum(matrix > cutoff, axis=1)
    center = np.where(rowCounts == rowCounts.max())[0][-1]
    clusterIndices.append(center)
    members = np.where(matrix[center] > cutoff)[0]
    matrix[:, members] = 0
    matrix[members, :] = 0
# clusters are found in order of decreasing size; keep the largest ones for the analysis below
nClusterKeep = 8
print(f"{len(clusterIndices)} clusters found; keeping the {nClusterKeep} largest")
clusterModes = vecSel[clusterIndices[:nClusterKeep]]
clusterModes /= np.linalg.norm(clusterModes, axis=1)[:, None]
VDoScluster = np.einsum("mi,fij,mj->mf", clusterModes, corrMatrix, clusterModes)
order = np.argsort(np.argmax(VDoScluster[:, :30], axis=1))
clusterModes, VDoScluster = clusterModes[order], VDoScluster[order]
nCl = len(clusterModes)
clPeak = freqs[np.argmax(VDoScluster[:, :30], axis=1)]
print(f"1D-VDoS peaks of the {nCl} largest clusters (cm-1):", np.round(clPeak, 0))

clColors = plt.cm.tab10(np.arange(nCl) % 10)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(freqs, VDoStot, color="black", label="total VDoS")
for m in range(nCl):
    ax.plot(freqs, VDoScluster[m], color=clColors[m], label=f"cluster mode {m+1}")
ax.plot(freqs, VDoScluster.sum(0), color="gray", ls="--", label="sum")
ax.set_xlim(0, 300); ax.set_ylim(0, ymaxLow); ax.set_xlabel("wavenumber (cm$^{-1}$)"); ax.set_ylabel("VDoS")
ax.legend(fontsize=7, frameon=False, ncol=2)
plt.tight_layout(); plt.savefig("figures/FYF-water-300K_anharmonic-modes-VDoS.png", dpi=300); plt.show()

# %% [markdown]
# ## Comparison with harmonic normal modes
#
# The harmonic modes were computed for the GBn2-minimized structure (which is also our alignment reference) with exactly the same
# force field parameters and masses. Modes 1-6 are translations/rotations; we compare the internal modes.
#
# ### 1D-VDoS of harmonic modes in the explicit-solvent MD (Eq. 11)
#
# If the harmonic picture were right, each harmonic mode would have a single narrow peak at its harmonic frequency.

# %%
harmonicModes = np.load("data/harmonic-normal-modes-FYF/eigenvec.npy")       # rows = mass-weighted modes
harmonicFreqs = np.loadtxt("data/harmonic-normal-modes-FYF/eigenfreq.dat")[:, 1]
assert harmonicModes.shape == (3 * nAtoms, 3 * nAtoms)
VDoSharm = np.einsum("mi,fij,mj->mf", harmonicModes, corrMatrix, harmonicModes)
print("check: sum of all harmonic 1D-VDoS = total VDoS:", np.allclose(VDoSharm.sum(0), VDoStot))

show = range(6, 13)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(freqs, VDoStot, color="black", label="total VDoS")
for c, m in zip(plt.cm.tab10(range(7)), show):
    ax.plot(freqs, VDoSharm[m], color=c, label=f"harmonic mode {m+1} ({harmonicFreqs[m]:.0f} cm$^{{-1}}$)")
    ax.axvline(harmonicFreqs[m], color=c, ls="--", lw=0.8)
ax.set_xlim(0, 300); ax.set_ylim(0, ymaxLow); ax.set_xlabel("wavenumber (cm$^{-1}$)"); ax.set_ylabel("VDoS")
ax.legend(fontsize=7, frameon=False)
plt.tight_layout(); plt.savefig("figures/FYF-water-300K_harmonic-modes-VDoS.png", dpi=300); plt.show()

# %% [markdown]
# ### All 186 internal modes at once: harmonic frequency vs. where the mode actually vibrates
#
# For every harmonic mode we take the **median** frequency of its 1D-VDoS in the MD (half of the mode's VDoS lies below, half above)
# and the interquartile range (25-75 %) as "error bar". The median is robust against small contributions far away in frequency, which
# would dominate a mean. Points on the diagonal behave harmonically; points off the diagonal and long bars indicate anharmonicity,
# solvent effects, and mode mixing.

# %%
cdf = np.cumsum(np.clip(VDoSharm[6:], 0, None), axis=1)
cdf /= cdf[:, -1:]
q25, q50, q75 = [np.array([np.interp(q, c, freqs) for c in cdf]) for q in (0.25, 0.5, 0.75)]
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for ax, lim in zip(axs, [4000, 400]):
    ax.errorbar(harmonicFreqs[6:], q50, yerr=[q50 - q25, q75 - q50], fmt="o", ms=3, color="tab:blue", ecolor="0.7", lw=0.8)
    ax.plot([0, lim], [0, lim], "k--", lw=0.8)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("harmonic frequency (cm$^{-1}$), ff14SB/GBn2"); ax.set_ylabel("median frequency of 1D-VDoS in MD (cm$^{-1}$)")
axs[1].set_title("zoom: low-frequency modes", fontsize=9)
plt.tight_layout(); plt.savefig("figures/FYF-water-300K_harmonic-vs-MD-frequencies.png", dpi=300); plt.show()

# %% [markdown]
# Above ≈ 400 cm$^{-1}$ almost all modes sit on the diagonal with narrow bars: localized bond stretches and angle bends are nearly
# harmonic, and the GBn2 harmonic analysis describes them well. Below ≈ 200 cm$^{-1}$ the picture changes. The collective modes are
# systematically **blue-shifted** in explicit water (the hydration shell cages the peptide and stiffens its large-amplitude motions,
# which an implicit-solvent Hessian cannot capture), and their 1D-VDoS is very broad. The few points far from the diagonal at higher
# frequency are harmonic modes whose MD spectrum is split over several bands (mode mixing).

# %% [markdown]
# ### Overlap between clustered FRESEAN modes and harmonic modes

# %%
nHarmShow = 14
compare = np.abs(clusterModes @ harmonicModes[6:6 + nHarmShow].T)
plt.figure(figsize=(8, 0.5 * nCl + 1.8))
plt.imshow(compare, cmap="inferno", vmin=0, vmax=1, origin="lower", aspect="auto")
plt.colorbar(label="mode similarity $|\\mathbf{Q}\\cdot\\mathbf{q}|$")
plt.xticks(range(nHarmShow), [f"{m+7}\n{harmonicFreqs[m+6]:.0f}" for m in range(nHarmShow)], fontsize=7)
plt.yticks(range(nCl), [f"cl. {m+1} ({clPeak[m]:.0f})" for m in range(nCl)], fontsize=8)
plt.xlabel("harmonic mode (frequency in cm$^{-1}$)"); plt.ylabel("clustered FRESEAN mode (peak)")
plt.tight_layout(); plt.savefig("figures/FYF-water-300K_harmonic-anharmonic-comparison-matrix.png", dpi=300); plt.show()
best = np.argmax(compare, axis=1)
for m in range(nCl):
    print(f"cluster mode {m+1} (peak {clPeak[m]:5.0f} cm-1): best harmonic match mode {best[m]+7} "
          f"({harmonicFreqs[best[m]+6]:5.0f} cm-1), similarity {compare[m, best[m]]:.2f}")

# %% [markdown]
# ### A high-frequency example: the amide I band
#
# FRESEAN is not limited to low frequencies. The amide I vibration (mostly C=O stretching of the two peptide bonds) is the classic
# IR/Raman marker of peptide structure. We locate it as the frequency between 1500 and 1900 cm$^{-1}$ where the peptide-bond oxygen atoms
# carry the most VDoS, then look at the dominant eigenvector there, check which atoms carry it, and find the most similar harmonic mode.
# (In ff14SB, with harmonic bonds and no polarization, the amide I band lies higher than the experimental ≈ 1650 cm$^{-1}$.)

# %%
amideO = [a.index for a in sel if a.name == "O" and a.resid < 3]            # carbonyl O of the two peptide bonds
amideOVDoS = diagVDoS[:, np.ravel([[3 * i, 3 * i + 1, 3 * i + 2] for i in amideO])].sum(1)
band = np.where((freqs > 1500) & (freqs < 1900))[0]
pk = band[np.argmax(amideOVDoS[band])]
Q1 = eigenvectors[pk, 0]
atomWeight = (Q1.reshape(nAtoms, 3) ** 2).sum(1)
topAtoms = np.argsort(atomWeight)[::-1][:6]
print(f"peak at {freqs[pk]:.0f} cm-1, dominant eigenvalue share {eigenvalues[pk, 0] / VDoStot[pk]:.2f}")
print("atoms carrying most of the mode:", [(sel[i].resname + str(sel[i].resid) + ":" + sel[i].name, round(float(atomWeight[i]), 2)) for i in topAtoms])
ovH = np.abs(harmonicModes @ Q1)
bm = np.argmax(ovH)
print(f"best harmonic match: mode {bm+1} at {harmonicFreqs[bm]:.0f} cm-1 (similarity {ovH[bm]:.2f})")

# %% [markdown]
# ## Vibrational mode visualization
#
# Arrows show $1/\sqrt{m}$-scaled displacements on the reference structure. Each call also writes an `.xyz` animation into
# `figures/` (open with `vmd figures/<file>.xyz`). Change the indices to explore other modes.

# %%
bonds = [(b.atoms[0].index, b.atoms[1].index) for b in sel.bonds]
elements = list(sel.elements)
nShow = min(nCl, 8)
fig = plt.figure(figsize=(16, 4 * ((nShow + 3) // 4)))
for m in range(nShow):
    ax = fig.add_subplot((nShow + 3) // 4, 4, m + 1, projection="3d")
    modeviz.plot_molecule_mode(refPos, elements, bonds, masses, clusterModes[m],
                               title=f"cluster mode {m+1} ({clPeak[m]:.0f} cm$^{{-1}}$)", ax=ax, scale=2.0)
    modeviz.write_mode_xyz(f"figures/FYF_cluster-mode-{m+1}.xyz", elements, refPos,
                           clusterModes[m].reshape(nAtoms, 3) / np.sqrt(masses)[:, None], amplitude=1.0)
plt.tight_layout(); plt.show()

modeviz.plot_molecule_mode(refPos, elements, bonds, masses, Q1, title=f"dominant FRESEAN mode at {freqs[pk]:.0f} cm$^{{-1}}$ (amide I)", scale=3.0)
modeviz.write_mode_xyz(f"figures/FYF_mode-at-{freqs[pk]:.0f}cm-1.xyz", elements, refPos,
                       Q1.reshape(nAtoms, 3) / np.sqrt(masses)[:, None], amplitude=0.3)

# %% [markdown]
# Optional interactive 3D view with `pyvista` (from the reference tutorial; needs a working pyvista/trame setup in Jupyter):
#
# ```python
# import graphics as g
# uVis = mda.Universe("data/FYF-water-300K/topol.tpr", "data/harmonic-normal-modes-FYF/min.xyz")
# g.molecule(uVis.atoms, modeDisp=clusterModes[0].reshape(nAtoms, 3) / np.sqrt(masses)[:, None], modeScale=10)
# ```
#
# ## Summary
#
# - Selecting only the peptide atoms gives the VDoS of the solute in solution; the solvent enters only through the dynamics.
# - The zero-frequency eigenvectors are dominated by translations and rotations of the whole peptide (diffusion). Their 1D-VDoS is
#   nonzero at 0 cm$^{-1}$ but also peaks at 20-40 cm$^{-1}$, because the hydration cage makes the motion partly oscillatory. Beyond
#   the first ~6 modes, damped internal (conformational) motions take over.
# - In 2 ns the tripeptide visits several side-chain rotamer states (the $\chi_1$ jumps), so the analysis is restricted to the longest
#   segment in one state (here 362 ps of b-b-tg-g-). Longer or multiple segments would reduce the noise in $\mathbf{C}(\omega)$.
# - Low-frequency harmonic modes are poor descriptions of the actual vibrations in solution (broad, multi-peaked 1D-VDoS, frequency shifts),
#   while localized high-frequency vibrations remain close to harmonic in shape.
# - Clustering FRESEAN eigenvectors identifies a small set of key anharmonic low-frequency vibrations, which could serve as
#   collective variables for enhanced sampling (Mondal et al. 2024; Sauer et al. 2024).
