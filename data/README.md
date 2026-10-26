# Data

| Folder | Content | In git? |
|---|---|---|
| `orca-water/` | ORCA 6.1.1 CCSD(T)/aug-cc-pVTZ optimization + numerical frequencies of gas-phase H₂O (`water.hess`, `water.out`, `water.xyz`) | yes |
| `water-300K/` | flexible TIP3P water, 300 K: topology (`topol.tpr`) and trajectory with velocities (`traj.trr`) of the **first 128 molecules** of the 1054-molecule box, 200 ps, frames every 4 fs | `topol.tpr` only |
| `FYF-water-300K/` | Phe-Tyr-Phe in flexible TIP3P water, 300 K: **peptide atoms only** (64 atoms): `topol.tpr`, `traj.trr` (2 ns, frames every 4 fs), `first_frame.gro`, `conformation-1.xyz` (representative structure) | all but `traj.trr` |
| `harmonic-normal-modes-FYF/` | harmonic normal modes of FYF (ff14SB + GBn2 implicit water): `min.xyz`, `eigenfreq.dat`, `eigenvec.npy` | yes |

## Getting the trajectories

The `traj.trr` files exceed GitHub's 100 MB file limit and are git-ignored.

- On the BU SCC: copy (or symlink) them from `/projectnb/fpmats/giacomo/FRESEAN_Tutorial_for_GM/data/`:
  ```bash
  ln -s /projectnb/fpmats/giacomo/FRESEAN_Tutorial_for_GM/data/water-300K/traj.trr     data/water-300K/traj.trr
  ln -s /projectnb/fpmats/giacomo/FRESEAN_Tutorial_for_GM/data/FYF-water-300K/traj.trr data/FYF-water-300K/traj.trr
  ```
- Elsewhere: regenerate with `simulations/run_md.sh` + `simulations/extract_data.sh`, or download them from a shared
  location (add a link here once they are uploaded, e.g., to Zenodo/Dropbox/Box).
