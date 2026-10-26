# %% [markdown]
# # FRESEAN mode analysis: the idea in one toy model
#
# Before we look at real molecules, we use a system with **two degrees of freedom** where everything can be
# computed exactly: two masses, coupled by springs, optionally with an anharmonic (quartic) term. We simulate it with
# Langevin dynamics (many independent copies, generated in this notebook in a few seconds) and apply the complete FRESEAN
# workflow:
#
# $$
# \text{mass-weighted velocities } \tilde{\mathrm{v}}(t)
# \;\xrightarrow{\text{FFT}}\; \mathbf{C}_{\tilde{\mathrm{v}}}(\omega) = \langle \tilde{\mathrm{v}}(\omega)\,\tilde{\mathrm{v}}(\omega)^{\dagger}\rangle
# \;\xrightarrow{\text{diagonalize at each } \omega}\; \lambda_n(\omega),\; \mathbf{Q}_n(\omega)
# $$
#
# ### Why this works: the harmonic limit
#
# For a harmonic system, the mass-weighted velocities are a superposition of normal modes $\mathbf{q}_k$ with frequencies $\omega_k$
# and random (thermal) amplitudes and phases, $\tilde{\mathbf{v}}(t) = \sum_k \mathbf{q}_k\, A_k \cos(\omega_k t + \phi_k)$.
# With equipartition ($\langle A_k^2\rangle/2 = k_BT$) the velocity correlation matrix becomes
#
# $$
# \mathbf{C}_{\tilde{\mathrm{v}}}(\tau) = k_BT \sum_k \mathbf{q}_k \mathbf{q}_k^T \cos(\omega_k \tau)
# \quad\Longrightarrow\quad
# \mathbf{C}_{\tilde{\mathrm{v}}}(\omega) = \pi k_BT \sum_k \mathbf{q}_k \mathbf{q}_k^T \left[\delta(\omega-\omega_k) + \delta(\omega+\omega_k)\right]
# $$
#
# At $\omega = \omega_k$ the matrix is (proportional to) the projector $\mathbf{q}_k\mathbf{q}_k^T$: **its eigenvector is the normal mode and its
# eigenvalue is $k_BT$ worth of VDoS**. Nothing in the *procedure* assumes harmonicity, though: for an anharmonic system we simply get
# whatever collective motions carry the kinetic energy at each frequency. That is the FRESEAN idea.
#
# Notes:
# - The trace $\mathrm{Tr}\,\mathbf{C}_{\tilde{\mathrm{v}}}(\omega) = \sum_n \lambda_n(\omega)$ is the usual VDoS (power spectrum of $\sqrt{m}\,\mathrm{v}$).
# - In practice we have finite trajectories, so we smooth spectra with a window function (width $\sigma$) and keep only correlation
#   times up to $\tau_{\mathrm{max}}$; the details are in notebook 01.

# %%
import numpy as np
from scipy.fft import fft, ifft
import matplotlib.pyplot as plt

rng = np.random.default_rng(1)
plt.rcParams.update({"figure.dpi": 110, "font.size": 10})

# %% [markdown]
# ### The model
#
# $U(x_1, x_2) = \tfrac{1}{2}k_1 x_1^2 + \tfrac{1}{2}k_2 x_2^2 + \tfrac{1}{2}k_{12}(x_1 - x_2)^2 + \tfrac{a}{4} x_1^4$, masses $m_1 = 1$, $m_2 = 3$
# (reduced units, $k_BT = 1$). With $a = 0$ the system is harmonic.

# %%
m = np.array([1.0, 3.0])
k1, k2, k12 = 1.0, 2.0, 0.6

def forces(x, a):
    f1 = -k1 * x[:, 0] - k12 * (x[:, 0] - x[:, 1]) - a * x[:, 0] ** 3
    f2 = -k2 * x[:, 1] + k12 * (x[:, 0] - x[:, 1])
    return np.column_stack([f1, f2])

# exact harmonic normal modes (Eq. H1 of notebook 01)
hess = np.array([[k1 + k12, -k12], [-k12, k2 + k12]])
lam, Q = np.linalg.eigh(hess / np.sqrt(np.outer(m, m)))
nuHarm = np.sqrt(lam) / (2 * np.pi)            # in cycles per time unit
print("harmonic frequencies:", np.round(nuHarm, 4))
print("harmonic normal modes (mass-weighted, columns):\n", np.round(Q, 3))

# %% [markdown]
# ### Langevin dynamics (BAOAB integrator), 256 independent copies
#
# Weak friction ($\gamma = 0.02$) acts as a thermostat but barely broadens the peaks.

# %%
def simulate(a, kT=1.0, nRep=256, dt=0.05, nSteps=40000, stride=2, gamma=0.02):
    x = rng.normal(size=(nRep, 2)) * np.sqrt(kT / np.diag(hess))
    v = rng.normal(size=(nRep, 2)) * np.sqrt(kT / m)
    c1, c2 = np.exp(-gamma * dt), np.sqrt((1 - np.exp(-2 * gamma * dt)) * kT / m)
    f = forces(x, a)
    out = np.empty((nSteps // stride, nRep, 2))
    for s in range(nSteps):
        v += 0.5 * dt * f / m           # B
        x += 0.5 * dt * v               # A
        v = c1 * v + c2 * rng.normal(size=v.shape)  # O
        x += 0.5 * dt * v               # A
        f = forces(x, a)
        v += 0.5 * dt * f / m           # B
        if s % stride == 0:
            out[s // stride] = v
    return out, dt * stride

# %% [markdown]
# ### FRESEAN in 20 lines
#
# This function is the whole algorithm of notebooks 01/02 in compact form (Eqs. 2-10 there): FFT of mass-weighted velocities,
# cross power spectra averaged over copies, truncation to $\tau_{\mathrm{max}}$ with a Gaussian window, and diagonalization at every frequency.

# %%
def fresean(vel, masses, dtFrame, nCorr=800, sigma=0.005):
    """vel: (frames, copies, DOF). Returns frequencies, C(omega), eigenvalues, eigenvectors (rows).
    Normalized such that sum over frequencies of the total VDoS = number of DOF."""
    nF, nRep, nD = vel.shape
    vt = np.fft.fft(vel * np.sqrt(masses), axis=0)                       # Eq. 2
    power = np.einsum("fri,frj->ijf", vt, vt.conj()).real / nRep / nF    # Eqs. 3-4, averaged over copies
    freqs = np.arange(nCorr) / ((2 * nCorr - 1) * dtFrame)
    winF = np.exp(-0.5 * freqs**2 / sigma**2); winF = np.concatenate([winF, winF[:0:-1]])
    winT = np.real(ifft(winF)); winT /= winT[0]
    C = np.empty((nCorr, nD, nD))
    for i in range(nD):
        for j in range(nD):
            ct = np.real(ifft(power[i, j]))                              # Eq. 5
            ct = np.concatenate([ct[:nCorr], ct[nCorr - 1:0:-1]])        # Eq. 6 + time symmetry
            C[:, i, j] = np.real(fft(ct * winT))[:nCorr]                 # Eqs. 7-8
    total = C.trace(axis1=1, axis2=2)
    C *= nD / (total[0] + 2 * total[1:].sum()) * 2                       # sum over positive freqs ~ nDOF
    vals, vecs = np.linalg.eigh(C)                                       # Eq. 9
    return freqs, C, vals[:, ::-1], vecs[:, :, ::-1].transpose(0, 2, 1)

# %% [markdown]
# ### Case 1: harmonic ($a = 0$)

# %%
velH, dtF = simulate(a=0.0)
freqs, C_H, valsH, vecsH = fresean(velH, m, dtF)

fig, axs = plt.subplots(1, 2, figsize=(10, 3.5))
axs[0].plot(freqs, valsH.sum(1), "k", lw=2, label="total VDoS = $\\lambda_1+\\lambda_2$")
axs[0].plot(freqs, valsH[:, 0], "tab:red", label="$\\lambda_1(\\omega)$")
axs[0].plot(freqs, valsH[:, 1], "tab:blue", label="$\\lambda_2(\\omega)$")
for nu in nuHarm:
    axs[0].axvline(nu, color="gray", ls="--")
axs[0].set_xlim(0, 0.5); axs[0].set_xlabel("frequency (1/time)"); axs[0].set_ylabel("VDoS"); axs[0].legend(frameon=False)
axs[0].set_title("harmonic: VDoS peaks at normal mode freqs.", fontsize=9)
# overlap of the dominant eigenvector with the two exact normal modes, as a function of frequency
ov = np.abs(np.einsum("fi,ik->fk", vecsH[:, 0], Q))
# only show frequencies where the dominant eigenvalue is significant (elsewhere the eigenvector is noise)
sig = valsH[:, 0] > 0.05 * valsH[:, 0].max()
axs[1].plot(freqs[sig], ov[sig, 0], "o", ms=3, color="tab:green", label="$|\\mathbf{Q}_1(\\omega)\\cdot\\mathbf{q}_{\\mathrm{low}}|$")
axs[1].plot(freqs[sig], ov[sig, 1], "o", ms=3, color="tab:purple", label="$|\\mathbf{Q}_1(\\omega)\\cdot\\mathbf{q}_{\\mathrm{high}}|$")
for nu in nuHarm:
    axs[1].axvline(nu, color="gray", ls="--")
axs[1].set_xlim(0, 0.5); axs[1].set_ylim(0, 1.05); axs[1].set_xlabel("frequency (1/time)"); axs[1].legend(frameon=False)
axs[1].set_title("overlap of dominant eigenvector with normal modes", fontsize=9)
plt.tight_layout(); plt.show()
for k, nu in enumerate(nuHarm):
    i = np.argmin(np.abs(freqs - nu))
    print(f"normal mode {k+1}: |Q_1(nu_k) . q_k| = {ov[i, k]:.4f}")

# %% [markdown]
# Two things to note: (1) the VDoS has peaks at the harmonic frequencies and each peak is carried by a single eigenvalue;
# (2) at each peak the dominant eigenvector is the exact normal mode. Between the peaks the dominant eigenvector switches character.
#
# ### Case 2: anharmonic ($a = 0.8$) at two temperatures
#
# Now the potential stiffens for large $x_1$. The effective frequency of the $x_1$-dominated mode depends on temperature, the peaks broaden,
# and the "mode" carrying the VDoS at a given frequency is no longer a fixed vector.

# %%
results = {}
for kT in [0.2, 1.0]:
    vel, dtF = simulate(a=0.8, kT=kT)
    results[kT] = fresean(vel, m, dtF)

fig, axs = plt.subplots(1, 2, figsize=(10, 3.5))
for kT, color in zip(results, ["tab:blue", "tab:red"]):
    f, C, vals, vecs = results[kT]
    axs[0].plot(f, vals.sum(1), color=color, label=f"$k_BT$ = {kT}")
    # angle of dominant eigenvector in the (sqrt(m1) x1, sqrt(m2) x2) plane, weighted by its eigenvalue
    ang = np.degrees(np.arctan2(np.abs(vecs[:, 0, 1]), np.abs(vecs[:, 0, 0])))
    mask = vals[:, 0] > 0.05 * vals[:, 0].max()
    axs[1].plot(f[mask], ang[mask], "o", ms=3, color=color, label=f"$k_BT$ = {kT}")
for nu in nuHarm:
    axs[0].axvline(nu, color="gray", ls="--")
angH = np.degrees(np.arctan2(np.abs(Q[1]), np.abs(Q[0])))
for aH in angH:
    axs[1].axhline(aH, color="gray", ls="--")
axs[0].set_xlim(0, 0.5); axs[0].set_xlabel("frequency (1/time)"); axs[0].set_ylabel("total VDoS"); axs[0].legend(frameon=False)
axs[0].set_title("anharmonic: T-dependent shift + broadening", fontsize=9)
axs[1].set_xlim(0, 0.5); axs[1].set_ylim(0, 90); axs[1].set_xlabel("frequency (1/time)")
axs[1].set_ylabel("direction of $\\mathbf{Q}_1(\\omega)$ (deg)"); axs[1].legend(frameon=False)
axs[1].set_title("direction of dominant mode (dashed: harmonic modes)", fontsize=9)
plt.tight_layout(); plt.show()

# %% [markdown]
# **Take-home messages for the real systems:**
#
# 1. FRESEAN requires only velocities from an MD trajectory (thermal sampling at the temperature of interest) and no Hessian.
# 2. In the harmonic limit it reproduces normal mode analysis exactly; deviations from harmonic modes are physical
#    information (anharmonicity, temperature, environment), not noise.
# 3. Each frequency has its own complete, orthonormal set of modes; usually only a few eigenvalues are significant at a given frequency.
# 4. For molecules in solution or in a liquid we additionally need to (i) remove overall rotation by aligning each frame to a reference structure,
#    **rotating velocities together with positions**, and (ii) choose which atoms are analyzed (e.g., only the peptide atoms in notebook 02).
