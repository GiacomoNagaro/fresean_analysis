# FRESEAN mode analysis tutorial: liquid water and the Phe-Tyr-Phe tripeptide

Hands-on Jupyter notebooks for **FRE**quency-**SE**lective **AN**harmonic (FRESEAN) mode analysis of
vibrations in molecular dynamics (MD) trajectories, prepared for a group meeting.
They follow, and reuse helper code from, the Heyden lab tutorial
<https://github.com/HeydenLabASU-collab/FRESEAN-tutorial> (MIT license, see `LICENSE-FRESEAN-tutorial`).
The difference is the systems:

| Notebook | System | Comparison |
|---|---|---|
| `00-theory_toy-model.ipynb` | two coupled anharmonic oscillators (generated in the notebook, < 1 min) | exact normal modes of the toy model |
| `01-tutorial_water-box_vs_ORCA.ipynb` | liquid water, 300 K (flexible TIP3P) | **CCSD(T)/aug-cc-pVTZ** normal modes of gas-phase H₂O (ORCA 6.1.1) |
| `02-tutorial_FYF-water-300K.ipynb` | Phe-Tyr-Phe zwitterion in water, 300 K (AMBER ff14SB + flexible TIP3P). **Only peptide atoms enter the VDoS.** | harmonic modes (ff14SB, GBn2 implicit water) |

Suggested order for a ~90 min session: theory slides/notebook 00 (≈30 min) → notebook 01 (≈25 min) → notebook 02 (≈30 min).
Run times on one core: 00 < 1 min, 01 ≈ 1 min, 02 ≈ 3 min on the first run, then ≈ 1.5 min (the correlation matrix is cached in `cache/`).

## Setup

```bash
conda env create -f environment.yml          # creates the "fresean-tutorial" environment
conda activate fresean-tutorial
python -m ipykernel install --user --name fresean-tutorial
bash ctypes/compile.sh                        # C helpers for unwrapping/alignment (needs gcc)
jupyter lab                                   # run the notebooks from the repository root
```

On the BU SCC (where the data were generated) a ready-made environment exists at
`/projectnb/fpmats/giacomo/FRESEAN_Tutorial_for_GM/env/fresean-tutorial`
(`conda activate /projectnb/fpmats/giacomo/FRESEAN_Tutorial_for_GM/env/fresean-tutorial`).

## Data

Small input files (topologies, ORCA output, harmonic modes) are in `data/`. The trajectories are too large for GitHub
(> 100 MB) and are git-ignored; see `data/README.md` for where to get them.

## How the data were generated

Unfortunately due to disk space issues, I have deleted the `simulations/` 
directory. Hopefully everything else is self-documenting to the point that 
reproduction isn't a problem.

Everything needed to reproduce the data is in `simulations/` (see also `SESSION_LOG.md` for all decisions):

- `simulations/forcefield/` — ff14SB peptide topology (tleap → ParmEd) and flexible TIP3P water.
- `simulations/mdp/` — EM, NVT (100 ps), NPT (500 ps) and production parameters: 300 K, 0.5 fs time step, **no constraints**,
  positions and velocities written every 4 fs, NVT Nose-Hoover (τ = 1 ps) during production at the average NPT volume
  (Parrinello-Rahman with these settings was unstable; see `SESSION_LOG.md`).
- `simulations/run_md.sh` — runs one system through all stages; `simulations/extract_data.sh` — writes the files in `data/`.
- `simulations/orca_water/water.inp` — ORCA CCSD(T)/aug-cc-pVTZ optimization + numerical frequencies.
- `simulations/fyf_harmonic/fyf_harmonic_nma.py` — OpenMM normal mode analysis of FYF (ff14SB/GBn2).
- `simulations/movies/make_movies.sh` — VMD (Tachyon, headless) movies of the full production runs, written to `figures/movies/`:
  `water_single.gif` (one water molecule, 300 ps) and `FYF_peptide.gif` (the peptide, 2 ns). Each is 30 s at 20 fps (600 frames),
  so one movie frame is 0.5 ps (water) or 3.3 ps (FYF): the movies show tumbling and conformational changes, not bond vibrations.
  The molecule is kept centred (translation removed, no rotational fit).

## Literature

- M. A. Sauer & M. Heyden, "Frequency-Selective Anharmonic Mode Analysis of Thermally Excited Vibrations in Proteins",
  *J. Chem. Theory Comput.* **2023**, 19, 5481-5490.
- S. Mondal, M. A. Sauer, M. Heyden, "Exploring Conformational Landscapes Along Anharmonic Low-Frequency Vibrations",
  *J. Phys. Chem. B* **2024**, 128, 7112-7120.
- M. A. Sauer, S. Mondal, B. Neff, S. Maiti, M. Heyden, "Fast Sampling of Protein Conformational Dynamics", arXiv:2411.08154.
