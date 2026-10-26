# Presentation guide (≈ 90 min group meeting)

| Time | Part | Material |
|---|---|---|
| 0-5 min | Motivation: why go beyond harmonic normal modes? | — |
| 5-30 min | Theory | `00-theory_toy-model.ipynb` (markdown + live run, < 1 min) |
| 30-55 min | Water: FRESEAN in the liquid vs. CCSD(T) normal modes | `01-tutorial_water-box_vs_ORCA.ipynb` |
| 55-85 min | Phe-Tyr-Phe in water, peptide-only analysis | `02-tutorial_FYF-water-300K.ipynb` |
| 85-90 min | Summary, discussion, possible applications in our projects | — |

Tip: execute all notebooks once before the meeting (notebook 02 then loads its correlation matrix from `cache/`
and runs in about a minute). Figures are saved in `figures/` and can go straight onto slides.

## Talking points

**Motivation**
- Harmonic normal modes need a minimum-energy structure and a Hessian. They assume small-amplitude vibrations around one
  minimum, with no temperature dependence, no solvent dynamics and no damping. All of these fail for low-frequency (< 200 cm⁻¹)
  collective motions of biomolecules in solution, which are exactly the motions that drive conformational change.
- Quasi-harmonic analysis/PCA uses thermal fluctuations, but it loses all frequency information.
- FRESEAN keeps the frequency and needs only velocities from an ordinary MD trajectory.

**Theory (notebook 00)**
1. Mass-weighted velocities: equipartition gives every DOF k_BT/2 of kinetic energy, independent of anharmonicity.
2. Velocity correlation matrix C(ω) = Fourier transform of ⟨ṽ(t) ṽᵀ(t+τ)⟩, computed with FFTs (Wiener-Khinchin).
3. Its trace is the usual VDoS. Diagonalize C(ω) at each frequency to get eigenvalues (VDoS contribution) and eigenvectors (the collective motion active at ω).
4. Harmonic limit: C(ω) ∝ Σ_k q_k q_kᵀ δ(ω-ω_k), so the eigenvectors at the peaks are the normal modes (shown numerically in notebook 00).
5. Practical choices: τ_max (`nCorr`) sets the frequency spacing, the Gaussian window σ sets the smoothing, and the time between
   frames sets the maximum frequency (4 fs → 4170 cm⁻¹).
6. Molecules that rotate must be aligned to a reference **and their velocities rotated too**.
7. Eq. 11: the 1D-VDoS of any vector q is qᵀ C(ω) q. This is the tool for comparing with any other set of modes.

**Water (notebook 01)**
- ORCA CCSD(T)/aug-cc-pVTZ: 1646 / 3810 / 3919 cm⁻¹ (harmonic, gas phase).
- One 9×9 correlation matrix per molecule, averaged over 128 molecules.
- Gas-phase translations/rotations (0 cm⁻¹) become hindered translations (~50, ~200 cm⁻¹) and three distinct librations
  (one per rotation axis) in the liquid.
- Bend: the shape matches the CCSD(T) mode almost perfectly, so the frequency shift is a force field + environment effect.
- Stretches: broadened, red-shifted, and with symmetric/asymmetric mixing.
- Caveat to mention: the frequency differences mix force-field error and condensed-phase effects. The mode **shapes** are a fair comparison.

**FYF (notebook 02)**
- Only peptide atoms in the selection. The solvent acts through forces and damping but adds no DOF to C(ω).
- The trajectory segment is chosen in one conformation (backbone + χ1 states) and aligned to a structure (the GBn2 minimum) for which harmonic modes exist.
  In 2 ns the backbone stays extended, but the χ1 rotamers jump three times, so only 362 ps (state b-b-tg-g-) are used.
- Zero frequency: diffusion (translations/rotations) plus damped conformational modes, which are candidates for collective variables.
- Low frequency: few clustered anharmonic modes vs. many broad, mixed harmonic modes. Discuss the harmonic-vs-MD frequency scatter plot.
  The lowest clusters (42–100 cm⁻¹) still resemble a harmonic mode (overlap 0.5–0.8, blue-shifted); above ~140 cm⁻¹ no harmonic mode matches (< 0.2).
- High frequency (amide I/COO⁻): localized and close to harmonic in shape (amide I 1678 cm⁻¹ vs. harmonic 1672 cm⁻¹, overlap 0.8).

## Possible questions
- *Why 0.5 fs and no constraints?* X-H stretches must be integrated explicitly (period ~9 fs). Constraints would remove DOF and
  distort the high-frequency spectrum; flexible water is then needed so that solvent and solute can exchange energy at all frequencies.
- *Why Nose-Hoover and not Langevin in production?* A stochastic thermostat adds artificial damping to every mode. Nose-Hoover with
  τ = 1 ps perturbs the dynamics only weakly (same choice as the reference tutorial).
- *Are classical MD and harmonic QM frequencies comparable?* Classical nuclei, force-field PES, and anharmonicity all shift
  frequencies. The overlaps of mode vectors are the robust comparison.
