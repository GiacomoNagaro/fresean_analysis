# %% [markdown]
# # FRESEAN mode analysis I: liquid water vs. gas-phase CCSD(T) normal modes
#
# **Goal of this notebook.** We introduce the **FRE**quency-**SE**lective **AN**harmonic (FRESEAN)
# mode analysis on the simplest system that still has interesting vibrations: water.
#
# 1. We compute **harmonic normal modes** of a single, gas-phase H$_2$O molecule from an
#    electronic structure calculation (ORCA, CCSD(T)/aug-cc-pVTZ).
# 2. We compute the **mass-weighted velocity correlation matrix** $\mathbf{C}_{\tilde{\mathrm{v}}}(\omega)$
#    of water molecules in a **300 K MD simulation of liquid water** (flexible TIP3P) and diagonalize it
#    at every frequency (FRESEAN mode analysis).
# 3. We **compare the two sets of modes**: their shapes (overlap of eigenvectors) and their spectra
#    (1D vibrational density of states of each harmonic mode in the liquid).
#
# The theory and code follow the FRESEAN tutorial of the Heyden lab
# (<https://github.com/HeydenLabASU-collab/FRESEAN-tutorial>, MIT license), which uses alanine dipeptide.
# Here every water molecule is treated as its own "small molecule" and the correlation matrix is
# averaged over many equivalent molecules.
#
# ### Recommended literature
# - M. A. Sauer & M. Heyden, *J. Chem. Theory Comput.* **2023**, 19, 5481-5490 (FRESEAN mode analysis).
# - S. Mondal, M. A. Sauer, M. Heyden, *J. Phys. Chem. B* **2024**, 128, 7112-7120.
# - M. A. Sauer, S. Mondal, B. Neff, S. Maiti, M. Heyden, arXiv:2411.08154.
#
# Continue with `02-tutorial_FYF-water-300K.ipynb` afterwards.

# %% [markdown]
# ### Import modules
#
# Run this notebook from the repository root (the compiled helpers are loaded from `ctypes/`).
# If you have not done so, compile them once with `bash ctypes/compile.sh`.
# In this notebook we do the per-molecule alignment ourselves with `numpy` (it is short and instructive);
# the `align`/`unwrap` C helpers are used in notebook 02.

# %%
import os
import numpy as np
import MDAnalysis as mda
from tqdm.auto import tqdm
from scipy.fft import fft, ifft
import matplotlib.pyplot as plt
import modeviz  # small matplotlib/XYZ helpers for mode visualization (this repository)

os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "font.size": 10})

# %% [markdown]
# ## Part A: harmonic normal modes of a gas-phase water molecule (ORCA)
#
# The ORCA input is in `simulations/orca_water/water.inp`:
#
# ```
# ! CCSD(T) aug-cc-pVTZ TightOpt VeryTightSCF NumFreq
# ```
#
# The geometry was optimized at the CCSD(T)/aug-cc-pVTZ level and the Hessian (matrix of second
# derivatives of the energy) was computed by finite differences of analytic CCSD(T) gradients.
# ORCA writes the Hessian to `water.hess`. We read the Hessian ourselves and do the normal mode analysis
# step by step, because we need the eigenvectors in **exactly** the same coordinates as the FRESEAN
# eigenvectors later (same atom order, same atomic masses, same molecular frame).
#
# <details>
#     <summary><strong>Open for the harmonic normal mode equations (H1-H3)</strong></summary>
#
# Around a minimum $\mathbf{x}_0$ the potential energy is expanded to second order,
# $U(\mathbf{x}) \approx U(\mathbf{x}_0) + \tfrac{1}{2}\,\Delta\mathbf{x}^T \mathbf{H}\, \Delta\mathbf{x}$,
# with the Hessian $H_{ij} = \partial^2 U / \partial x_i \partial x_j$.
# In mass-weighted coordinates $\tilde{x}_i = \sqrt{m_i}\, \Delta x_i$ the equations of motion decouple
# after diagonalizing the **mass-weighted Hessian**
#
# $$
# \tilde{\mathbf{H}} = \mathbf{M}^{-1/2}\,\mathbf{H}\,\mathbf{M}^{-1/2} = \mathbf{Q}\,\mathrm{diag}(\omega_1^2,\ldots,\omega_{3N}^2)\,\mathbf{Q}^T
# \tag{H1}
# $$
#
# The columns of $\mathbf{Q}$ are orthonormal **normal mode vectors** in mass-weighted coordinates; the
# harmonic frequencies are $\omega_k$. Six eigenvalues (five for linear molecules) correspond to overall
# translation and rotation and should be zero. Numerically they are not exactly zero, so we project them out
# with the projector built from the six mass-weighted translation/rotation vectors $\mathbf{b}_\alpha$:
#
# $$
# \mathbf{P} = \mathbf{1} - \sum_{\alpha=1}^{6} \mathbf{b}_\alpha \mathbf{b}_\alpha^T, \qquad
# \tilde{\mathbf{H}}' = \mathbf{P}\,\tilde{\mathbf{H}}\,\mathbf{P}
# \tag{H2}
# $$
#
# with $\mathbf{b}^{\mathrm{trans}}_{\alpha} \propto \sqrt{m_i}\,\mathbf{e}_\alpha$ and
# $\mathbf{b}^{\mathrm{rot}}_{\alpha} \propto \sqrt{m_i}\,(\mathbf{e}_\alpha \times \mathbf{r}_i)$ (atom $i$, position
# $\mathbf{r}_i$ relative to the center of mass). With the Hessian in Hartree/bohr$^2$ and masses in amu,
#
# $$
# \tilde{\nu}_k\,[\mathrm{cm}^{-1}] = 5140.48\,\sqrt{\lambda_k}
# \tag{H3}
# $$
#
# **Important:** the eigenvectors of $\tilde{\mathbf{H}}$ (and of $\mathbf{C}_{\tilde{\mathrm{v}}}(\omega)$
# below) are *mass-weighted*. To draw displacement arrows we multiply by $1/\sqrt{m_i}$.
# </details>

# %%
def read_orca_hess(filename):
    """Read Hessian (Eh/bohr^2), element symbols, masses (amu), coordinates (bohr) and
    frequencies (cm^-1) from an ORCA .hess file."""
    with open(filename) as f:
        lines = [l.rstrip() for l in f]
    i = lines.index("$hessian")
    n = int(lines[i + 1].split()[0])
    hess = np.zeros((n, n))
    k, done = i + 2, 0
    while done < n:
        cols = [int(c) for c in lines[k].split()]
        k += 1
        for r in range(n):
            parts = lines[k].split()
            k += 1
            hess[int(parts[0]), cols] = [float(x) for x in parts[1:]]
        done += len(cols)
    i = lines.index("$atoms")
    nat = int(lines[i + 1].split()[0])
    sym, mass, xyz = [], [], []
    for l in lines[i + 2:i + 2 + nat]:
        p = l.split()
        sym.append(p[0]); mass.append(float(p[1])); xyz.append([float(x) for x in p[2:5]])
    i = lines.index("$vibrational_frequencies")
    nf = int(lines[i + 1].split()[0])
    freqs = np.array([float(l.split()[1]) for l in lines[i + 2:i + 2 + nf]])
    return hess, sym, np.array(mass), np.array(xyz), freqs

hessian, symbols, massesORCA, xyzBohr, freqsORCA = read_orca_hess("data/orca-water/water.hess")
bohr2ang = 0.529177210903
print("atoms:", symbols)
print("ORCA masses (amu):", massesORCA)
print("ORCA harmonic frequencies (cm-1):", np.round(freqsORCA[6:], 1))

# %% [markdown]
# #### Molecular frame and masses
#
# We use the **masses of the MD force field** (O 16.000, H 1.008 amu), so that the harmonic and the FRESEAN
# eigenvectors live in the same mass-weighted coordinate space. (Changing the masses by this tiny amount
# shifts the CCSD(T) frequencies by < 1 cm$^{-1}$.)
#
# We also put the optimized molecule into a well-defined frame with its center of mass at the origin:
#
# - $z$: the C$_2$ symmetry axis (pointing from the midpoint of the H atoms towards O),
# - $y$: parallel to the H–H vector (in the molecular plane),
# - $x$: perpendicular to the molecular plane.
#
# This frame is also the **reference structure** for aligning the water molecules from the MD simulation.

# %%
massesMD = np.array([16.000, 1.008, 1.008])  # O, H, H as in simulations/forcefield/tip3p_flexible.itp
sqm = np.repeat(np.sqrt(massesMD), 3)

def molecular_frame(xyz, masses):
    """Return rotation matrix (rows = new axes) and COM-centered coordinates for a water molecule
    with atom order O, H, H."""
    com = (masses[:, None] * xyz).sum(0) / masses.sum()
    r = xyz - com
    ez = r[0] - 0.5 * (r[1] + r[2]); ez /= np.linalg.norm(ez)
    ey = r[1] - r[2]; ey -= ez * np.dot(ey, ez); ey /= np.linalg.norm(ey)
    ex = np.cross(ey, ez)
    rot = np.array([ex, ey, ez])
    return rot, r @ rot.T

rotFrame, refBohr = molecular_frame(xyzBohr, massesMD)
refPos = refBohr * bohr2ang  # reference coordinates in Angstrom (MDAnalysis units)
# rotate the Hessian into the same frame (block-wise rotation of each 3x3 atom-atom block)
R9 = np.kron(np.eye(3), rotFrame)
hessianFrame = R9 @ hessian @ R9.T
dOH = np.linalg.norm(refPos[1] - refPos[0]); dOH2 = np.linalg.norm(refPos[2] - refPos[0])
angle = np.degrees(np.arccos(np.dot(refPos[1] - refPos[0], refPos[2] - refPos[0]) / dOH / dOH2))
print("reference geometry (Angstrom):\n", np.round(refPos, 5))
print(f"CCSD(T)/aug-cc-pVTZ: r(OH) = {dOH:.4f} A, angle(HOH) = {angle:.2f} deg")
print("flexible TIP3P equilibrium: r(OH) = 0.9572 A, angle(HOH) = 104.52 deg")

# %% [markdown]
# #### Translation/rotation vectors and projected normal mode analysis (Eqs. H1-H3)

# %%
def trans_rot_vectors(pos, masses):
    """Six orthonormal mass-weighted vectors: 3 translations (x, y, z) and
    3 rotations about the x, y, z axes through the center of mass."""
    n = len(masses)
    com = (masses[:, None] * pos).sum(0) / masses.sum()
    r = pos - com
    vecs = []
    for a in range(3):
        e = np.zeros(3); e[a] = 1.0
        vecs.append((np.sqrt(masses)[:, None] * np.tile(e, (n, 1))).flatten())
    for a in range(3):
        e = np.zeros(3); e[a] = 1.0
        vecs.append((np.sqrt(masses)[:, None] * np.cross(e, r)).flatten())
    vecs = np.array(vecs)
    vecs /= np.linalg.norm(vecs, axis=1)[:, None]
    return vecs  # rows

TR = trans_rot_vectors(refPos, massesMD)
print("overlap matrix of translation/rotation vectors (should be the identity):")
print(np.round(TR @ TR.T, 6))

Hmw = hessianFrame / np.outer(sqm, sqm)       # Eq. H1 (Eh / bohr^2 / amu)
P = np.eye(9) - TR.T @ TR                       # Eq. H2
lam, vec = np.linalg.eigh(P @ Hmw @ P)
vibIdx = np.argsort(lam)[-3:]                   # the 3 largest eigenvalues are the vibrations
vibVecs = vec[:, vibIdx].T                      # rows: bend, symmetric stretch, asymmetric stretch
harmFreqVib = 5140.48 * np.sqrt(lam[vibIdx])    # Eq. H3
# fix the arbitrary sign of each eigenvector (purely cosmetic)
for k in range(3):
    if vibVecs[k][np.argmax(np.abs(vibVecs[k]))] < 0:
        vibVecs[k] *= -1
print("harmonic frequencies, our analysis (cm-1):", np.round(harmFreqVib, 1))
print("harmonic frequencies, ORCA output  (cm-1):", np.round(freqsORCA[6:], 1))

# %% [markdown]
# We now collect a complete, orthonormal basis of 9 **reference modes** of the gas-phase molecule:
#
# | index | mode | harmonic frequency |
# |---|---|---|
# | 0-2 | translations $T_x, T_y, T_z$ | 0 |
# | 3 | rotation about $x$ (axis ⟂ plane) — in-plane **rocking** in the liquid | 0 |
# | 4 | rotation about $y$ (H–H axis) — out-of-plane **wagging** in the liquid | 0 |
# | 5 | rotation about $z$ (C$_2$ axis) — **twisting** in the liquid | 0 |
# | 6 | HOH **bend** | $\approx$ 1650 cm$^{-1}$ |
# | 7 | **symmetric** OH stretch | $\approx$ 3830 cm$^{-1}$ |
# | 8 | **asymmetric** OH stretch | $\approx$ 3940 cm$^{-1}$ |
#
# In the gas phase, translations and rotations are free motions without a restoring force (zero frequency).
# In the liquid, hydrogen bonds turn them into *hindered* translations and rotations (**librations**) with
# finite frequencies. FRESEAN mode analysis will show this directly.

# %%
refModes = np.vstack([TR, vibVecs])
refLabels = ["T$_x$", "T$_y$", "T$_z$", "R$_x$ (rock)", "R$_y$ (wag)", "R$_z$ (twist)",
             "bend", "sym. stretch", "asym. stretch"]
refTags = ["Tx", "Ty", "Tz", "Rx", "Ry", "Rz", "bend", "sym-stretch", "asym-stretch"]   # for file names
refFreqs = np.concatenate([np.zeros(6), harmFreqVib])
print("orthonormality check, max |Q Q^T - 1| =", np.abs(refModes @ refModes.T - np.eye(9)).max())
for k in range(6, 9):
    print(f"{refLabels[k]:>14s}: {refFreqs[k]:7.1f} cm-1, displacement (1/sqrt(m)-scaled) =",
          np.round((refModes[k] / sqm).reshape(3, 3), 3).tolist())

# %%
modeviz.plot_water_modes(refPos, massesMD, refModes[6:], [f"{refLabels[k]}\n{refFreqs[k]:.0f} cm$^{{-1}}$" for k in range(6, 9)],
                         filename="figures/ORCA-water_normal-modes.png")

# %% [markdown]
# ## Part B: FRESEAN mode analysis of liquid water at 300 K
#
# ### System setup
#
# The MD simulation (`simulations/water_box`) contains 1054 flexible TIP3P water molecules at 300 K and 1 bar
# (0.5 fs time step, no constraints, Nose-Hoover thermostat with $\tau$ = 1 ps, Parrinello-Rahman barostat).
# Positions and velocities were saved every 4 fs. To keep the files small, the trajectory in `data/`
# contains only the **first 128 water molecules**, which is plenty: we average over all of them.
#
# <details>
#     <summary>Description of user input</summary>
#
# >   - create MDAnalysis Universe (topology + trajectory with velocities)
# >   - select atoms (here: all water molecules contained in the files)
# >   - number of constraints per molecule (center of mass motion of the whole box is removed: 3 DOF shared by 1054 molecules)
# >   - reference coordinates for the alignment (the CCSD(T) geometry from Part A)
# >   - number of time steps in correlation functions (`nCorr`), time between frames (`dt`), Gaussian window width (`sigma`)
# </details>

# %%
u = mda.Universe("data/water-300K/topol.tpr", "data/water-300K/traj.trr")
sel = u.select_atoms("resname SOL")
nMol = sel.n_residues
nTotalWaterInSim = 1054
# linear COM motion of the whole system is removed -> 3 DOF removed from 1054 identical molecules
nConstraints = 3.0 / nTotalWaterInSim  # per molecule
nDOF = 9 - nConstraints
print(f"{nMol} water molecules, {len(u.trajectory)} frames, atom names {sel.residues[0].atoms.names}")
assert np.allclose(sel.residues[0].atoms.masses, massesMD)

nCorr = 500     # number of time frames in correlation functions (tau_max = 2 ps)
dt = 0.004      # ps between frames
sigma = 10.0    # width of Gaussian window in cm^-1
# use only part of the trajectory to keep the run time short (all frames: nFramesUse = None)
nFramesUse = 25000   # 100 ps
nFrames = len(u.trajectory) if nFramesUse is None else min(nFramesUse, len(u.trajectory))

# %% [markdown]
# ### Loop over the trajectory: unwrap, align, mass-weight
#
# For every frame and every molecule we
#
# 1. make the molecule whole (minimum image of the H atoms relative to O),
# 2. remove its center of mass position and find the rotation $\mathbf{R}$ that best superimposes it on the
#    reference structure (mass-weighted Kabsch algorithm),
# 3. apply **the same rotation to the velocities**, $\mathbf{v}_i \rightarrow \mathbf{R}\,\mathbf{v}_i$,
# 4. store mass-weighted velocities $\tilde{\mathrm{v}}_i = \sqrt{m_i}\,\mathrm{v}_i$.
#
# Step 3 is essential: without it the velocity of, e.g., the bending motion would point in a different
# direction in every frame, and correlations between Cartesian components would average out.
# The center of mass velocity is *not* removed, so translations remain in the analysis.

# %%
vel = np.zeros((nFrames, nMol, 3, 3), dtype=np.float64)
w = massesMD / massesMD.sum()
for f, ts in enumerate(tqdm(u.trajectory[:nFrames])):
    box = ts.dimensions[:3]
    x = sel.positions.reshape(nMol, 3, 3).astype(np.float64)
    v = sel.velocities.reshape(nMol, 3, 3).astype(np.float64)
    # 1) unwrap: minimum image of H relative to O (orthorhombic box)
    d = x[:, 1:] - x[:, :1]
    x[:, 1:] = x[:, :1] + d - box * np.round(d / box)
    # 2) center and find rotation onto the reference (Kabsch, mass-weighted)
    x -= np.einsum("a,nai->ni", w, x)[:, None, :]
    cov = np.einsum("a,nai,aj->nij", massesMD, x, refPos)
    U, S, Vt = np.linalg.svd(cov)
    dsign = np.sign(np.linalg.det(np.einsum("nij,njk->nik", U, Vt)))
    U[:, :, 2] *= dsign[:, None]
    rot = np.einsum("nij,njk->nik", U, Vt).transpose(0, 2, 1)   # R such that R x ~ ref
    # 3) rotate velocities
    vel[f] = np.einsum("nij,naj->nai", rot, v)
# 4) mass weighting; reorder to (molecule, DOF, time)
vel = (vel.reshape(nFrames, nMol, 9) * sqm).transpose(1, 2, 0).copy()
print("mass-weighted velocity array:", vel.shape, f"{vel.nbytes / 1e9:.2f} GB")

# %% [markdown]
# ## FRESEAN mode analysis, part 1: the velocity correlation matrix $\mathbf{C}_{\tilde{\mathrm{v}}}(\omega)$
#
# <details>
#     <summary>Open for equation 1</summary>
#
# We need the elements of the mass-weighted velocity correlation matrix, either in the time or frequency domain:
#
# $$
# C_{\tilde{\mathrm{v}},ij}(\tau) = \langle \tilde{\mathrm{v}}_i(t) \cdot \tilde{\mathrm{v}}_j(t+\tau)\rangle_t \qquad
# C_{\tilde{\mathrm{v}},ij}(\omega) = \int_{-\infty}^{+\infty} \mathrm{exp}\left(\mathrm{i} \omega \tau \right) \, C_{\tilde{\mathrm{v}},ij}(\tau) \, d\tau
# \tag{1}
# $$
#
# $i$ and $j$ label degrees of freedom (DOF), here the 9 Cartesian components of one water molecule, and
# $\langle\ldots\rangle_t$ is the average over time origins. **New here:** because all water molecules are
# equivalent, we additionally average $\mathbf{C}_{\tilde{\mathrm{v}}}$ over the molecules.
# </details>
#
# #### Fast computation of correlation functions via FFT
# <details>
#     <summary>Open for equations 2 and 3</summary>
#
# Computing very many correlation functions in the time domain is slow. With the (Wiener-Khinchin) convolution theorem
# we instead Fourier transform each mass-weighted velocity component,
#
# $$
# \tilde{\mathrm{v}}_i(\omega) = \int_{-\infty}^{+\infty} \mathrm{exp}\left(\mathrm{i} \omega t \right) \,  \tilde{\mathrm{v}}_i(t) \, dt
# \tag{2}
# $$
#
# and obtain the cross-spectra as simple products
#
# $$
# C_{\tilde{\mathrm{v}},ij}(\omega) = \tilde{\mathrm{v}}_i(\omega) \cdot \overline{\tilde{\mathrm{v}}_j(\omega)}
# \tag{3}
# $$
# </details>
#
# #### Enforcing time symmetry
# <details>
#     <summary>Open for equation 4</summary>
#
# For a system in equilibrium there is no preferred direction of time, so $C_{\tilde{\mathrm{v}},ij}(\tau) = C_{\tilde{\mathrm{v}},ij}(-\tau)$
# and the spectrum must be real. From a finite trajectory the cross-spectra have a small imaginary
# (antisymmetric) part, which we discard:
#
# $$
# C_{\tilde{\mathrm{v}},ij}(\omega) \overset{!}{=} \mathrm{Re}\left[C_{\tilde{\mathrm{v}},ij}(\omega)\right]
# \tag{4}
# $$
# </details>
#
# #### Frequency resolution, noise, and the Gaussian window
# <details>
#     <summary>Open for equations 5-8</summary>
#
# Eq. 3 gives a frequency resolution $2\pi/t_{\mathrm{traj}}$, i.e., very fine but very noisy. We transform back
# to the time domain (Eq. 5), keep only correlation times $|\tau| < \tau_{\mathrm{max}}$ (Eq. 6), multiply with a
# Gaussian window $w(\tau)$, which is equivalent to a convolution of the spectrum with a Gaussian of width $\sigma$ (Eq. 7),
# and transform to the frequency domain again (Eq. 8):
#
# $$
# C_{\tilde{\mathrm{v}},ij}(\tau) = \frac{1}{2 \pi} \int_{-\infty}^{+\infty} \mathrm{exp}\left(-\mathrm{i} \omega \tau \right) \, C_{\tilde{\mathrm{v}},ij}(\omega) \, d\omega
# \tag{5}
# $$
# $$
# C_{\tilde{\mathrm{v}},ij}(\omega) = \int_{-\tau_{\mathrm{max}}}^{+\tau_{\mathrm{max}}} \mathrm{exp}\left(\mathrm{i} \omega \tau \right) \, C_{\tilde{\mathrm{v}},ij}(\tau) \, d\tau ,
# \qquad \omega_0 = \frac{2\pi}{2\tau_{\mathrm{max}}}
# \tag{6}
# $$
# $$
# \left[C_{\tilde{\mathrm{v}},ij} * w\right](\omega) = \int_{-\infty}^{+\infty} C_{\tilde{\mathrm{v}},ij}(\omega') \, w(\omega-\omega') \, d\omega' ,
# \qquad w(\omega) = \frac{1}{\sqrt{2 \pi \sigma^2}} \mathrm{exp}\left(-\frac{\omega^2}{2 \sigma^2}\right)
# \tag{7}
# $$
# $$
# C_{\tilde{\mathrm{v}},ij}(\omega) \approx \int_{-\infty}^{+\infty} \mathrm{exp}\left(\mathrm{i} \omega \tau \right) \, C_{\tilde{\mathrm{v}},ij}(\tau) \cdot w(\tau)\, d\tau
# \tag{8}
# $$
#
# The highest frequency is fixed by the time between frames (Nyquist: $1/(2\Delta t)$ = 4170 cm$^{-1}$ for 4 fs),
# the spacing of frequency points by $\tau_{\mathrm{max}}$ = `nCorr` $\cdot\,\Delta t$.
# </details>

# %%
# Gaussian window (identical to the reference tutorial)
wn0 = 1.0 / ((2 * nCorr - 1) * dt) * 33.3564        # frequency resolution in cm^-1
freqs = np.arange(nCorr) * wn0
winNorm = 1.0 / np.sqrt(2.0 * np.pi * sigma**2)
winFreq = np.zeros(2 * nCorr - 1)
winFreq[0:nCorr] = winNorm * np.exp(-0.5 * freqs**2 / sigma**2)
winFreq[nCorr:] = winFreq[nCorr - 1:0:-1]
winTime = np.real(ifft(winFreq))
print(f"frequency spacing {wn0:.2f} cm-1, maximum frequency {freqs[-1]:.0f} cm-1")

# %%
# Eqs. 2-3 (+ average over molecules): cross power spectra, accumulated molecule by molecule
nD = 9
powerSpec = np.zeros((nD, nD, nFrames))
for m in tqdm(range(nMol)):
    vw = fft(vel[m], axis=1)                                   # Eq. 2
    powerSpec += np.real(vw[:, None, :] * vw[None, :, :].conj())  # Eqs. 3 + 4
powerSpec /= nMol
del vel

# Eqs. 5-8: back to time domain, truncate, symmetrize, window, forward FFT
corrMatrix = np.empty((nCorr, nD, nD))
tmp3 = np.zeros(2 * nCorr - 1)
for i in range(nD):
    for j in range(i, nD):
        tmp2 = np.real(ifft(powerSpec[i, j]))                  # Eq. 5
        tmp3[:nCorr] = tmp2[:nCorr]                            # Eq. 6 (truncate)
        tmp3[nCorr:] = tmp2[nCorr - 1:0:-1]                    # time symmetry
        corrMatrix[:, i, j] = np.real(fft(tmp3 * winTime)[:nCorr])  # Eqs. 7-8
        corrMatrix[:, j, i] = corrMatrix[:, i, j]
corrMatrix /= nFrames   # correct for implicit multiplication in power spectrum
del powerSpec

# %% [markdown]
# ## FRESEAN mode analysis, part 2: eigenvectors and eigenvalues at every frequency
#
# <details>
#     <summary>Open for equations 9 and 10</summary>
#
# At every frequency we diagonalize the real, symmetric matrix $\mathbf{C}_{\tilde{\mathrm{v}}}(\omega)$:
#
# $$
# \mathbf{C}_{\tilde{\mathrm{v}}}(\omega) = \mathbf{Q}(\omega) \begin{pmatrix}\lambda_1(\omega) & \dots & 0 \\ \vdots & \ddots & \vdots \\ 0 & \dots & \lambda_{3N}(\omega)\end{pmatrix} \mathbf{Q}^T(\omega)
# \tag{9}
# $$
#
# The eigenvectors (columns of $\mathbf{Q}(\omega)$) are the collective vibrations that are active at $\omega$; the eigenvalue
# says how much each contributes. Because the trace is invariant, the sum of the eigenvalues is the total vibrational
# density of states (VDoS):
#
# $$
# I_{\mathrm{VDoS}}(\omega) = \frac{2}{k_B T} \sum_{i}^{3N} \lambda_i(\omega) = \frac{2}{k_B T}\,\mathrm{Tr}\,\mathbf{C}_{\tilde{\mathrm{v}}}(\omega)
# \tag{10}
# $$
#
# By equipartition, every DOF carries $k_BT/2$ of kinetic energy, so integrating the VDoS gives the number of DOF
# (and the temperature, which we use to check our units). We normalize such that a plain sum over the positive
# frequency points of the VDoS gives the number of DOF.
#
# Unlike harmonic analysis, nothing here assumes a harmonic potential: $\mathbf{C}_{\tilde{\mathrm{v}}}(\omega)$ is computed
# from the actual, anharmonic, thermally excited (and here: hydrogen-bonded, damped) dynamics.
# </details>

# %%
eigenvalues, eigenvectors = [], []
for i in range(nCorr):
    vals, vecs = np.linalg.eigh(corrMatrix[i])
    idx = np.argsort(vals)[::-1]          # descending order
    eigenvalues.append(vals[idx])
    eigenvectors.append(vecs[:, idx].T)   # rows are eigenvectors
eigenvalues = np.array(eigenvalues)
eigenvectors = np.array(eigenvectors)

# temperature from equipartition (accounts for the symmetrized, discretized spectrum)
avgTemp = (np.sum(eigenvalues[0]) + 2 * np.sum(eigenvalues[1:])) / (2 * nCorr - 1) / winTime[0] / (8.3145 * 0.1) / nDOF
VDoSnorm = nCorr * winTime[0] * (8.3145 * 0.1 * avgTemp)
eigenvalues /= VDoSnorm
corrMatrix /= VDoSnorm
VDoStot = np.sum(eigenvalues, axis=1)     # Eq. 10
print(f"average temperature from the VDoS: {avgTemp:.1f} K (thermostat: 300 K)")
print(f"sum over VDoS = {VDoStot.sum():.3f}  (number of DOF per molecule = {nDOF:.3f})")

# %%
bands = {"translations\n(H-bond network)": (0, 350), "librations": (350, 1200),
         "bend": (1400, 1900), "OH stretch": (3000, 4100)}
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.plot(freqs, VDoStot, color="black", lw=1.5, label="total VDoS (FRESEAN, liquid)")
for k in range(6, 9):
    ax.axvline(refFreqs[k], color="tab:red", ls="--", lw=1)
ax.text(refFreqs[6], 0.9 * VDoStot.max(), " CCSD(T)\n harmonic\n (gas)", color="tab:red", fontsize=8, va="top")
for name, (lo, hi) in bands.items():
    ax.text(0.5 * (lo + hi), 1.02 * VDoStot.max(), name, ha="center", va="bottom", fontsize=8)
ax.set_xlim(0, 4170); ax.set_ylim(0, 1.25 * VDoStot.max())
ax.set_xlabel("wavenumber (cm$^{-1}$)"); ax.set_ylabel("VDoS (DOF per frequency bin)")
ax.legend(loc="center right", frameon=False)
plt.tight_layout(); plt.savefig("figures/water-300K_totalVDoS.png", dpi=300); plt.show()

# %% [markdown]
# The VDoS of a single water molecule in the liquid has four regions: hindered translations ($\lesssim$ 300 cm$^{-1}$,
# with the hydrogen-bond "cage rattling" around 50 cm$^{-1}$ and the O···O stretch near 200 cm$^{-1}$),
# librations (hindered rotations, 400-1000 cm$^{-1}$), the HOH bend and the OH stretches.
# The dashed red lines are the gas-phase CCSD(T) harmonic frequencies. Differences between the MD peaks and these lines combine
# two effects: **(i)** the force field is not CCSD(T), and **(ii)** the liquid environment (hydrogen bonds, anharmonicity, damping).
#
# Here (i) dominates. Our flexible TIP3P model (bond/angle terms from the `FLEXIBLE` block of GROMACS' `amber99sb-ildn.ff/tip3p.itp`)
# has a stiff angle term: its gas-phase harmonic bend is already at ≈ 2030 cm$^{-1}$, compared with 1646 cm$^{-1}$ from CCSD(T)
# and 1595 cm$^{-1}$ in experiment. Its OH bonds are purely harmonic with fixed charges, so the large hydrogen-bond red-shift of the real
# liquid's stretch band (≈ 3400 cm$^{-1}$, compared with ≈ 3700 cm$^{-1}$ in the gas) is missing. FRESEAN faithfully reports what the
# force field does, which makes it a sensitive diagnostic of force-field vibrational properties.
# The comparison of mode **shapes** below is much less sensitive to (i).
#
# ### Eigenvalues as a function of frequency
#
# With only 9 DOF per molecule we can look at all eigenvalues at once. At most frequencies one or two eigenvalues
# dominate: the VDoS at that frequency is carried by very few collective motions.

# %%
fig, ax = plt.subplots(figsize=(8, 3.5))
for k in range(9):
    ax.plot(freqs, eigenvalues[:, k], lw=1, label=f"$\\lambda_{k+1}$")
ax.plot(freqs, VDoStot, color="black", lw=1.5, ls=":", label="sum")
ax.set_xlim(0, 4170); ax.set_xlabel("wavenumber (cm$^{-1}$)"); ax.set_ylabel("eigenvalue (VDoS contribution)")
ax.legend(ncol=5, fontsize=8, frameon=False)
plt.tight_layout(); plt.savefig("figures/water-300K_eigenvalues.png", dpi=300); plt.show()

# %% [markdown]
# ## Part C: comparing FRESEAN modes with CCSD(T) normal modes
#
# ### 1D-VDoS of the gas-phase modes in the liquid (Eq. 11)
#
# <details>
#     <summary>Open for equation 11</summary>
#
# For any normalized collective coordinate $\mathbf{q}$ (in mass-weighted Cartesian space) the frequency-dependent
# VDoS contribution follows directly from the correlation matrix:
#
# $$
# I_{\mathrm{VDoS},q}(\omega) = \mathbf{q}^T \mathbf{C}_{\tilde{\mathrm{v}}}(\omega)\, \mathbf{q}
# \tag{11}
# $$
#
# This is identical to projecting the (aligned, mass-weighted) velocities on $\mathbf{q}$ and computing the power spectrum of
# that projection. Since the 9 reference modes form a complete orthonormal basis, their 1D-VDoS add up to the total VDoS.
# </details>

# %%
VDoSref = np.einsum("ki,fij,kj->kf", refModes, corrMatrix, refModes)  # Eq. 11 for all 9 reference modes
print("sum of 1D-VDoS equals total VDoS:", np.allclose(VDoSref.sum(0), VDoStot))

colors = ["#9ecae1", "#6baed6", "#2171b5", "#fdae6b", "#f16913", "#a63603", "tab:green", "tab:purple", "tab:pink"]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.5), gridspec_kw={"width_ratios": [1.1, 1]})
for ax, (lo, hi), ks in [(axs[0], (0, 1300), range(6)), (axs[1], (1300, 4170), range(6, 9))]:
    ax.plot(freqs, VDoStot, color="black", lw=1.5, label="total")
    for k in ks:
        ax.plot(freqs, VDoSref[k], color=colors[k], lw=1.2, label=refLabels[k])
        if refFreqs[k] > 0:
            ax.axvline(refFreqs[k], color=colors[k], ls="--", lw=1)
    ax.set_xlim(lo, hi); ax.set_ylim(0, None)
    ax.set_xlabel("wavenumber (cm$^{-1}$)"); ax.legend(fontsize=7, frameon=False)
axs[0].set_ylabel("1D-VDoS")
axs[0].set_title("gas-phase translations/rotations in the liquid", fontsize=9)
axs[1].set_title("gas-phase vibrations in the liquid (dashed: CCSD(T) frequency)", fontsize=9)
plt.tight_layout(); plt.savefig("figures/water-300K_ORCA-modes-1D-VDoS.png", dpi=300); plt.show()

# %% [markdown]
# Observations:
#
# - **Translations** ($T_{x,y,z}$) are no longer free (zero-frequency) motions: they have peaks at finite frequency
#   (cage rattling and hydrogen-bond stretching).
# - The three **rotations** turn into three *distinct* librational bands, with different frequencies for rotations
#   about the three molecular axes (the moments of inertia and the hydrogen-bond torques differ).
#   Translation along the C$_2$ axis ($T_z$, i.e., along the dipole) has extra intensity near 200-250 cm$^{-1}$: this is the
#   hydrogen-bond (O···O) stretching band.
# - The **bend** keeps its identity (a single, narrow peak), blue-shifted by the force field (see above).
# - The **stretches** stay close to their gas-phase frequencies in this force field and remain two distinct bands (symmetric and
#   asymmetric). They mix slightly with each other and with the bend.
#
# ### Overlap of the dominant FRESEAN mode with the gas-phase modes
#
# Now we go the other way: for every frequency we take the FRESEAN eigenvectors $\mathbf{Q}_n(\omega)$ and compute their
# squared overlaps with the 9 reference modes, $|\mathbf{Q}_n(\omega)\cdot\mathbf{q}_k|^2$ (these sum to 1 over $k$).
# Weighting by the eigenvalue gives an "overlap spectrum", $\sum_n \lambda_n(\omega)\,|\mathbf{Q}_n(\omega)\cdot\mathbf{q}_k|^2$,
# which is just Eq. 11 again: the two viewpoints are exactly consistent.

# %%
overlap = np.einsum("fni,ki->fnk", eigenvectors, refModes) ** 2   # (freq, FRESEAN mode n, reference mode k)
# where there is (almost) no VDoS the eigenvectors are just noise: blank those frequencies
dominantOverlap = np.where((VDoStot > 0.01 * VDoStot.max())[:, None], overlap[:, 0, :], np.nan)

fig, axs = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True, gridspec_kw={"height_ratios": [1, 1.4], "hspace": 0.35})
axs[0].plot(freqs, VDoStot, color="black")
axs[0].set_ylabel("total VDoS")
im = axs[1].imshow(dominantOverlap.T, aspect="auto", origin="lower", cmap="inferno", vmin=0, vmax=1,
                   extent=[freqs[0] - wn0 / 2, freqs[-1] + wn0 / 2, -0.5, 8.5], interpolation="nearest")
axs[1].set_yticks(range(9)); axs[1].set_yticklabels(refLabels, fontsize=8)
axs[1].set_xlabel("wavenumber (cm$^{-1}$)")
axs[1].set_title("squared overlap of the dominant FRESEAN eigenvector $\\mathbf{Q}_1(\\omega)$ with gas-phase modes\n(blank: no VDoS)", fontsize=9)
plt.colorbar(im, ax=axs, label="$|\\mathbf{Q}_1(\\omega)\\cdot\\mathbf{q}_k|^2$", shrink=0.6)
axs[1].set_xlim(0, 4170)
plt.savefig("figures/water-300K_FRESEAN-ORCA-overlap-vs-frequency.png", dpi=300, bbox_inches="tight"); plt.show()

# %% [markdown]
# ### Overlap matrix at the VDoS peaks
#
# Finally, a compact summary. For each reference mode $k$ we go to the peak frequency of its 1D-VDoS in the liquid. Among the
# FRESEAN eigenvectors at that frequency that carry a significant part of the VDoS (eigenvalue > 10 % of the largest one), we take the one
# that resembles mode $k$ most, and we compute its overlap $|\mathbf{Q}_n(\omega_{\mathrm{peak}})\cdot\mathbf{q}_{k'}|$ with all 9 reference modes $k'$
# (the same kind of comparison matrix as in the reference tutorial). A perfectly diagonal matrix would mean that each gas-phase mode
# survives in the liquid as a vibration of its own, only shifted in frequency. Off-diagonal weight means mixing.
# (Translations, for example, peak at similar frequencies, so looking only at the single dominant eigenvector would give three
# identical rows; that is why we pick the best-matching significant eigenvector and print its rank.)

# %%
peakIdx = np.array([np.argmax(VDoSref[k, 1:]) + 1 for k in range(9)])   # skip zero frequency
Qpeak, rank = [], []
for k, p in enumerate(peakIdx):
    significant = np.where(eigenvalues[p] > 0.1 * eigenvalues[p, 0])[0]
    n = significant[np.argmax(np.abs(eigenvectors[p, significant] @ refModes[k]))]
    Qpeak.append(eigenvectors[p, n]); rank.append(n)
Qpeak, rank = np.array(Qpeak), np.array(rank)
compare = np.abs(Qpeak @ refModes.T)
fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(compare, cmap="inferno", vmin=0, vmax=1, origin="lower")
for a in range(9):
    for b in range(9):
        ax.text(b, a, f"{compare[a, b]:.2f}", ha="center", va="center", fontsize=7,
                color="black" if compare[a, b] > 0.6 else "white")
ax.set_xticks(range(9)); ax.set_xticklabels(refLabels, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(9)); ax.set_yticklabels([f"Q$_{{{n+1}}}$ at {freqs[p]:.0f} cm$^{{-1}}$" for n, p in zip(rank, peakIdx)], fontsize=8)
ax.set_xlabel("gas-phase mode (CCSD(T) / translations / rotations)"); ax.set_ylabel("FRESEAN mode (liquid, 300 K)")
plt.colorbar(im, label="mode similarity $|\\mathbf{Q}\\cdot\\mathbf{q}|$", shrink=0.8)
plt.tight_layout(); plt.savefig("figures/water-300K_FRESEAN-ORCA-comparison-matrix.png", dpi=300); plt.show()

print(f"{'reference mode':>15s} {'harmonic (gas)':>15s} {'1D-VDoS peak (liquid)':>22s} {'eigenvector rank':>17s} {'share of VDoS':>14s} {'similarity':>11s}")
for k in range(9):
    share = eigenvalues[peakIdx[k], rank[k]] / VDoStot[peakIdx[k]]
    print(f"{refTags[k]:>15s} {refFreqs[k]:15.0f} {freqs[peakIdx[k]]:22.0f} {rank[k] + 1:17d} {share:14.2f} {compare[k, k]:11.2f}")

# %% [markdown]
# **Interpretation.** Where the matrix is close to diagonal, FRESEAN recovers the gas-phase mode as a vibration
# of its own in the liquid, at a shifted frequency: the bend and the librations about each molecular axis are good examples.
# Off-diagonal elements show **mixing**, for example:
# - translation and rotation: out-of-plane translation $T_x$ with wagging $R_y$, and rocking $R_x$ with twisting $R_z$.
#   In the hydrogen-bonded cage a hindered rotation also moves the center of mass. An isolated molecule cannot show this.
# - bend and symmetric stretch: both are totally symmetric, so any change of the potential (force field instead of CCSD(T), plus
#   the liquid) changes how the two internal coordinates combine into normal modes.
#
# Because the alignment, atom order and mass weighting are identical for both sets of vectors, these overlaps are a direct and fair comparison.
#
# ### Time correlation functions of the dominant FRESEAN modes
#
# As in the reference tutorial, Eq. 11 with two different vectors gives cross-correlations. Transforming back to the time domain
# gives auto/cross time correlation functions in units of temperature. In the liquid they decay within a few hundred femtoseconds
# (energy transfer to neighbouring molecules), except for the high-frequency intramolecular modes.

# %%
times = np.arange(nCorr) * dt
sel3 = [3, 6, 8]   # FRESEAN modes matching: rocking libration, bend, asymmetric stretch
fig, axs = plt.subplots(len(sel3), len(sel3), figsize=(7, 6), sharex=True, sharey=True)
tmp1 = np.zeros(2 * nCorr - 1)
for a, ka in enumerate(sel3):
    for b, kb in enumerate(sel3):
        tmp1[:nCorr] = np.einsum("i,fij,j->f", Qpeak[ka], corrMatrix, Qpeak[kb])
        tmp1[nCorr:] = tmp1[nCorr - 1:0:-1]
        # prefactor nCorr: with our VDoS normalization the auto-correlation at tau = 0 is the mode temperature
        # (checked: the trace over all 9 DOF gives 9 x avgTemp; note that the reference tutorial uses (2 nCorr - 1)
        # in its notebook 03, which doubles the values)
        vcf = np.real(ifft(tmp1))[:nCorr] * avgTemp * nCorr
        axs[a, b].plot(times, vcf / winTime[:nCorr] * winTime[0], color="black", lw=0.8, label="actual")
        axs[a, b].plot(times, vcf, color="red", lw=0.8, label="windowed")
        axs[a, b].axhline(0, color="gray", ls=":")
        axs[a, b].set_xlim(0, 0.5); axs[a, b].set_ylim(-350, 350)
    axs[0, a].set_title(f"{refLabels[ka]}-like @ {freqs[peakIdx[ka]]:.0f} cm$^{{-1}}$", fontsize=8)
for ax in axs[-1]:
    ax.set_xlabel("correlation time (ps)")
axs[1, 0].set_ylabel("time correlation function / $k_B$ (K)")
axs[0, -1].legend(fontsize=7)
plt.tight_layout(); plt.savefig("figures/water-300K_mode-time-correlations.png", dpi=300); plt.show()

# %% [markdown]
# ## Visualization of modes
#
# Eigenvectors are mass-weighted; for arrows we scale by $1/\sqrt{m}$ (heavier atoms move less). Change `freqIndex`/`modeNumber`
# to look at any FRESEAN eigenvector. Each call also writes a multi-frame `.xyz` animation into `figures/` that you can open in VMD
# (`vmd figures/<name>.xyz`, then play the trajectory).

# %%
for k in [3, 4, 5, 6, 7, 8]:
    p = peakIdx[k]
    modeviz.plot_water_modes(refPos, massesMD, [refModes[k], Qpeak[k]],
                             [f"gas: {refLabels[k]}", f"liquid: Q$_{{{rank[k]+1}}}$ at {freqs[p]:.0f} cm$^{{-1}}$"])
    modeviz.write_mode_xyz(f"figures/water_FRESEAN_{refTags[k]}-like_{freqs[p]:.0f}cm-1.xyz", ["O", "H", "H"], refPos,
                           Qpeak[k] / sqm, amplitude=0.4)

# %% [markdown]
# ## Summary and questions for discussion
#
# - FRESEAN mode analysis requires no harmonic approximation and no Hessian. The modes and their spectra come directly
#   from the thermal dynamics at 300 K, including hydrogen bonding, anharmonicity and damping.
# - For an intramolecular vibration that is well separated in frequency (the bend), FRESEAN and gas-phase harmonic
#   normal modes agree almost perfectly in shape. The frequency shift reflects force field + environment.
# - Motions that are "zero-frequency" in the gas phase (translations, rotations) become low-frequency vibrations in the liquid,
#   each with its own frequency. Harmonic analysis of an isolated molecule cannot describe them at all.
#
# Things to try: change `sigma` (5, 20 cm$^{-1}$) and `nCorr` (250, 1000); use fewer molecules (`nMol`) or frames and watch
# the noise; look at the second eigenvector `eigenvectors[p, 1]` at the stretch frequencies.
