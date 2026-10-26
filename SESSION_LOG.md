# Session log — FRESEAN tutorial build (FYF tripeptide, water box, ORCA water)

This file records what was done, why, and where everything lives, so the work can be
resumed in a later session (by a human or by Claude Code). Newest status is at the top
of the "Status" section; decisions and their rationale are below.

Project root: `/projectnb/fpmats/giacomo/FRESEAN_Tutorial_for_GM`
Target GitHub repo: <https://github.com/GiacomoNagaro/fresean_analysis> (not pushed yet: no
GitHub credentials on the cluster — see "Pushing to GitHub").
Reference tutorial: <https://github.com/HeydenLabASU-collab/FRESEAN-tutorial> (MIT, M. Heyden).

---

## Status

| Item | State |
|---|---|
| Conda env `env/fresean-tutorial` | done (python 3.11, numpy 1.26, MDAnalysis 2.11, OpenMM 8.6, pyvista+trame); kernel "fresean-tutorial" |
| ORCA CCSD(T)/aug-cc-pVTZ water opt + NumFreq | **done**: 1645.9 / 3810.0 / 3919.2 cm⁻¹, r(OH) 0.9616 Å, 104.18°; files in `data/orca-water/` |
| Water box: EM → NVT → NPT → **NVT prod 300 ps** | **done**; `data/water-300K/` extracted (128 molecules, 200 ps) |
| FYF in water: EM → NVT → NPT | done |
| FYF in water: **NVT prod 2 ns** | **done** 23:37 (24.6 ns/day on 8 ranks); `data/FYF-water-300K/` extracted (64 peptide atoms, 2 ns, 828 MB) |
| Notebook 00 (toy model) | **final**, executed |
| Notebook 01 (water vs ORCA) | **final**, executed with final data (≈ 1 min run time) |
| Notebook 02 (FYF) | **final**, executed with the full 2 ns (≈ 3 min first run, ≈ 1.5 min with cache) |
| FYF harmonic modes (OpenMM, ff14SB/GBn2) | **final**, from the final `conformation-1.xyz` (minimum 1.00 Å RMSD from it, no imaginary modes) |
| git repo | initialised locally, remote = GiacomoNagaro/fresean_analysis (not pushed) |

### Remaining steps
All computations and notebooks are done and committed locally. Left for the user:
1. Push (`git push -u origin main`) after adding the SSH key to GitHub (see "Pushing to GitHub").
2. Decide where to host the git-ignored trajectories for people outside the SCC (`data/README.md`).
3. Optional: delete the 74 GB full FYF trajectory `simulations/fyf_water/04_prod/04_prod.trr` (and the 5.4 GB water
   one) once the extracted `data/` files are no longer needed for re-extraction.

If the FYF analysis is ever redone (new trajectory or selection): run notebook 02 → run
`simulations/fyf_harmonic/fyf_harmonic_nma.py` → **delete the `cache/FYF_corrMatrix_*` file** (it was aligned to the old
`min.xyz`) and the `data/FYF-water-300K/.traj.trr_offsets.*` files → run notebook 02 again.

---

## Environment notes (important, non-obvious)

* GROMACS: `module load openmpi/4.1.5_gnu-12.2.0 gromacs/2025.3` (gromacs refuses to load without
  the openmpi module). CPU node → only the MPI build `gmx_mpi` exists. Run as
  `mpirun -np N gmx_mpi mdrun -ntomp 1`.
* ORCA: `module load orca/6.1.1`, run with the full path `$ORCA_EXEC input.inp > output`.
* AmberTools: `module load amber/22` provides `tleap`; ParmEd runs with
  `/share/pkg.8/python3/3.10.12/install/bin/python` (after `module load amber/22`).
* `module load ... | tail` runs `module` in a subshell → nothing gets loaded. Don't pipe it.
* **Run ORCA on node-local `/scratch`**, not on `/projectnb` (GPFS, 96 % full): on projectnb the CCSD(T)
  job sat in I/O wait (`D` state) for > 10 min in the first gradient; on `/scratch/giacomo/orca_water`
  the full opt + NumFreq took ~ 10 min. (This matches the user's own notes in `module help orca/6.1.1`.)
* **MDAnalysis ≥ 2.9 is required** to read GROMACS 2025 `.tpr` files (tpx version 137); 2.7.0 fails.
* `pkill -f <pattern>` / `pgrep -f` inside a Bash tool call can match the tool's own shell command line
  and kill it (exit code 144). Use `pgrep -x <name>` or explicit PIDs.
* Home directory (`/usr3/graduate/giacomo`) is at its disk quota (`~/miniconda3/pkgs` is 8.4 GB).
  The tutorial conda env is therefore created with a prefix:
  ```bash
  source ~/miniconda3/etc/profile.d/conda.sh
  export CONDA_PKGS_DIRS=/projectnb/fpmats/giacomo/FRESEAN_Tutorial_for_GM/env/pkgs
  conda env create -p /projectnb/fpmats/giacomo/FRESEAN_Tutorial_for_GM/env/fresean-tutorial -f environment.yml
  conda activate /projectnb/fpmats/giacomo/FRESEAN_Tutorial_for_GM/env/fresean-tutorial
  ```
  (`conda clean --all` on the home miniconda would free space, but I did not touch it.)
* Allocation: interactive job with 16 cores (Xeon E5-2650 v2), 256 GB RAM, 72 h wall time.
  `OMP_NUM_THREADS=1` is set by default in the shell.

---

## Decisions (made autonomously while the user was away) and rationale

### Force field / models
* **Peptide:** zwitterionic Phe-Tyr-Phe (NH3+ / COO−, net charge 0), **AMBER ff14SB**, built with
  `tleap` (`sequence { NPHE TYR CPHE }`), converted to GROMACS with ParmEd 4.0.0.
  Files: `simulations/fyf_water/build/`, include file `simulations/forcefield/fyf_ff14SB.itp`.
  (User chose ff14SB + TIP3P at the start of the session.)
* **Water:** **flexible TIP3P** (`simulations/forcefield/tip3p_flexible.itp`): TIP3P charges/LJ +
  harmonic bond/angle terms from GROMACS' `amber99sb-ildn.ff/tip3p.itp` FLEXIBLE block.
  Reason: same as the reference tutorial (which used flexible SPC) — no constraints on the solute,
  so the solvent must be flexible too, and the water-box notebook needs the intramolecular
  bend/stretch bands to compare against ORCA.
* **No constraints at all**, dt = 0.5 fs (required to integrate O–H/C–H stretches).

### MD protocol (all at 300 K) — `simulations/mdp/`
* EM (steepest descent, Fmax < 100) → NVT 100 ps (v-rescale, τ=0.1 ps) → NPT 500 ps
  (v-rescale + C-rescale, τp=2 ps) → production.
* Production: **NVT**, Nose-Hoover (τ=1 ps), PME, 1.0 nm cut-offs, `comm-mode = Linear`,
  **x and v written every 8 steps = 4 fs** (Nyquist limit 4170 cm⁻¹, enough for O–H stretches).
  - Originally NPT with Parrinello-Rahman (τp = 2 ps) like the reference tutorial, but **both systems blew up
    within ~1 ps** ("Pressure scaling more than 1%" every coupling step → "atoms moved too far between DD steps").
    Switched to NVT from the end of the C-rescale NPT run (logs: `*/pipeline_failed_PR.log`). NVT also means no box
    rescaling touches the analysed velocities.
  - The water box's final NPT frame was 1.45 % below the average NPT volume (NVT pressure +349 bar), so its
    production was re-run from `03_npt/npt_avgvol.gro` (`gmx editconf -scale 1.004868`, velocities kept):
    pressure 32 ± 24 bar, T 300.0 K. FYF's final NPT box was fine (−48 ± 13 bar), so it was not rescaled.
* FYF in water: 1 FYF + 2175 waters (cubic 4.05 nm box, 6589 atoms); production 2 ns.
  Speed: ~31 ns/day on 8 MPI ranks.
* Water box: 1054 waters (3.2 nm cubic box); production length set when it starts (see Status).
* Pipeline script: `simulations/run_md.sh <system> <n_ranks> <prod_ps> [nvt|npt|prod]`.

### Analysis-related findings
* **Flexible TIP3P bend is too stiff**: the GROMACS FLEXIBLE angle constant (628 kJ/mol/rad²) gives a gas-phase
  bend ≈ 2030 cm⁻¹ (analytic estimate) and 2070 cm⁻¹ in the liquid vs. 1646 (CCSD(T)) / 1595 (exp.). The OH stretches
  are harmonic, so the liquid shows almost no H-bond red-shift (3848/3907 cm⁻¹). Kept, because the user chose TIP3P
  and re-running everything with another flexible model (e.g. SPC/Fw) would cost ~3 h. Notebook 01 discusses it as a
  force-field effect; mode *shapes* still overlap 0.99–1.00 with CCSD(T).
* **Time-correlation prefactor**: the reference tutorial uses `avgTemp * nCorr` in notebook 01 but
  `avgTemp * (2*nCorr-1)` in notebook 03; the latter is 2× too large. Verified numerically (trace at τ=0 = nDOF·T
  with `nCorr`). Our notebooks use `nCorr`.
* **Peptide temperature fluctuates slowly**: 20 ps block averages of the FYF kinetic temperature range 262–313 K
  (system thermostat 300 K); first 100 ps average 298.9 K (same in `gmx traj -ot`). Energy exchange with the solvent
  takes tens of ps. Segments therefore give T ≠ 300 K by several K. This is explained in notebook 02.
* Water notebook results (final data): librations R_z (twist) 434, R_x (rock) 476, R_y (wag) 718 cm⁻¹; translations
  peak at 42 cm⁻¹ (T_z also ~250 cm⁻¹ = H-bond stretch); every gas-phase mode has a 0.99–1.00 overlap with a
  significant FRESEAN eigenvector at its liquid peak.
* FYF final (2 ns): backbone β/PPII throughout; χ1 jumps of Phe3 (0.4 ns) and Tyr2 (0.55, 1.75 ns). States:
  b-b-tg-g- 59.6 %, b-b-ttt 20.1 %, b-b-tg+g- 12.9 %, b-b-ttg- 7.2 %. Analysed segment: frames 319535–410085
  (362 ps of b-b-tg-g-); peptide T from VDoS 302.6 K; sum of VDoS 192.14 (191.96 DOF). One low-frequency peak at 42 cm⁻¹.
  Zero-frequency modes 1–5 are 86–99 % translation/rotation. 26 clusters at cutoff 0.3 → 8 largest, peaks
  42–175 cm⁻¹; best harmonic overlaps 0.54–0.79 for the 4 lowest clusters, < 0.2 above 140 cm⁻¹. Harmonic modes
  below ~200 cm⁻¹ are blue-shifted in explicit water. Amide I at 1678 cm⁻¹ (Tyr2 C=O), 0.80 overlap with harmonic
  mode 147 (1672 cm⁻¹).

### Electronic structure (ORCA 6.1.1) — `simulations/orca_water/`
* Gas-phase H2O, **CCSD(T)/aug-cc-pVTZ** (frozen core), TightOpt + VeryTightSCF, **NumFreq**
  (analytic CCSD(T) Hessians are not implemented in ORCA 6.1.1: "AutoCI analytic frequency is not
  implemented yet"; analytic gradients are, so the Hessian is from finite differences of gradients).
  Expected harmonic frequencies ≈ 1650 / 3830 / 3940 cm⁻¹.
* In the notebook the Hessian from `water.hess` is mass-weighted **with the same masses as the MD
  topology** and diagonalized, so that the harmonic eigenvectors live in exactly the same
  mass-weighted coordinate space as the FRESEAN eigenvectors. The ORCA-optimized geometry is used
  as the alignment reference for the MD water molecules, so mode overlaps are directly meaningful.

---

## Pushing to GitHub
`ssh -T git@github.com` → "Permission denied (publickey)", and `gh` is not installed. The repo is
committed locally with `origin` set to `git@github.com:GiacomoNagaro/fresean_analysis.git`.
To push: add `~/.ssh/id_ed25519.pub` to GitHub (Settings → SSH keys), then `git push -u origin main`.
Large trajectories are **git-ignored** (GitHub's limit is 100 MB per file); see `data/README.md`.

---

## Timeline
* 2026-10-25 ~20:50 — session start; environment survey; reference tutorial cloned to scratch.
* 20:55 — ORCA CCSD(T) job started (first attempt with analytic `Freq` failed → `NumFreq`).
* 20:57 — FYF built (tleap/ParmEd), systems solvated and minimized.
* 21:00 — FYF NVT → NPT → 2 ns production pipeline launched (8 ranks).
* 21:05 — ORCA restarted on local scratch (was I/O bound on projectnb).
* 21:10 — env built under projectnb (home quota full); MDAnalysis upgraded to 2.11 for tpx 137.
* 21:19 — ORCA finished; water box pipeline (NVT 100 ps, NPT 500 ps, prod 300 ps) auto-started.
* 21:20 — notebooks 00/01/02 drafted as percent-format scripts in `notebooks_src/` (convert with
  `python tools/py2nb.py notebooks_src/X.py X.ipynb`, execute with
  `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=fresean-tutorial X.ipynb`
  from the repo root; `python tools/nb_outputs.py X.ipynb <dir>` dumps text + figures for checking).
* 21:29 — production runs (NPT, Parrinello-Rahman) crashed; 21:40 relaunched as NVT.
* 21:50 — water production done; re-run at average NPT volume 21:52–22:01; data extracted 22:17.
* 22:00–22:20 — notebook 02 tested on 200 ps of FYF production; harmonic modes computed; plots/clustering refined.
* 22:20 — notebook 01 final.
* 23:37 — FYF production finished; extraction 23:38–23:56.
* 23:57–00:10 — notebook 02 pre-analysis, harmonic modes recomputed for the new conformation, notebook 02 final.
* 2026-10-26 01:00–01:35 — user request: 30 s GIF movies (VMD) of the full trajectories, single water + peptide →
  `simulations/movies/make_movies.sh`, output `figures/movies/{water_single,FYF_peptide}.gif` (committed; ~7 and ~10 MB).
  VMD notes: use `module load vmd/1.9.4-alpha` (1.9.3 needs an intel/netcdf module chain); in `-dispdev text`,
  `display resize` silently aborts the script on this cluster, so frames are rendered at the default 672x848 and
  cropped with ImageMagick. Do not use `make_ndx ... name 1` to name a new group (renames the default group 1);
  the script writes the one-water index file directly.
