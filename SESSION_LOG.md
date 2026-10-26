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
| FYF in water: EM → NVT 100 ps → NPT 500 ps | done |
| FYF in water: production 2 ns | running (`simulations/fyf_water/04_prod`) |
| Water box: EM → NVT → NPT → prod 300 ps | running (started automatically after ORCA by `simulations/after_orca.sh`) |
| Notebook 00 (toy model) | written + executed OK |
| Notebook 01 (water vs ORCA) | written; Part A (ORCA) tested OK; Part B waits for water trajectory |
| Notebook 02 (FYF) | written, untested (waits for production + harmonic modes) |
| FYF harmonic modes (OpenMM, ff14SB/GBn2) | script written + tested on EM structure; real run needs `conformation-1.xyz` from notebook 02 |
| git repo | not yet initialised |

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
* Production follows the reference tutorial's `MD-water-300K` settings: Nose-Hoover (τ=1 ps) +
  Parrinello-Rahman (τp=2 ps), PME, 1.0 nm cut-offs, `comm-mode = Linear`,
  **x and v written every 8 steps = 4 fs** (Nyquist limit 4170 cm⁻¹, enough for O–H stretches).
* FYF in water: 1 FYF + 2175 waters (cubic 4.05 nm box, 6589 atoms); production 2 ns.
  Speed: ~31 ns/day on 8 MPI ranks.
* Water box: 1054 waters (3.2 nm cubic box); production length set when it starts (see Status).
* Pipeline script: `simulations/run_md.sh <system> <n_ranks> <prod_ps> [nvt|npt|prod]`.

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
  `python tools/py2nb.py notebooks_src/X.py X.ipynb`); notebook 00 executed OK.
