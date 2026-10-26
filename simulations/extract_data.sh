#!/bin/bash
# Extract the analysis subsets that go into data/ from the full production runs.
#   FYF in water : peptide atoms only (64 atoms), all frames  -> data/FYF-water-300K/
#   water box    : first 128 molecules (384 atoms), 200 ps     -> data/water-300K/
# Only the peptide (resp. the selected waters) is written, so only those atoms can
# contribute to the VDoS computed in the notebooks.
# Usage: ./extract_data.sh fyf|water
set -e
module load openmpi/4.1.5_gnu-12.2.0 gromacs/2025.3
export GMX_MAXBACKUP=-1
P=/projectnb/fpmats/giacomo/FRESEAN_Tutorial_for_GM
S=$P/simulations
case $1 in
fyf)
  D=$P/data/FYF-water-300K; mkdir -p $D; cd $S/fyf_water/04_prod
  # group 1 = Protein in the default index
  echo 1 | gmx_mpi convert-tpr -s 04_prod.tpr -o $D/topol.tpr
  echo 1 | gmx_mpi trjconv -s 04_prod.tpr -f 04_prod.trr -o $D/traj.trr -pbc mol > trjconv_extract.log 2>&1
  echo 1 | gmx_mpi trjconv -s 04_prod.tpr -f 04_prod.trr -o $D/first_frame.gro -dump 0 -pbc mol > /dev/null 2>&1
  ;;
water)
  D=$P/data/water-300K; mkdir -p $D; cd $S/water_box/04_prod
  printf 'a 1-384\nname 3 first128\nq\n' | gmx_mpi make_ndx -f 04_prod.tpr -o first128.ndx
  echo first128 | gmx_mpi convert-tpr -s 04_prod.tpr -n first128.ndx -o $D/topol.tpr
  echo first128 | gmx_mpi trjconv -s 04_prod.tpr -f 04_prod.trr -n first128.ndx -o $D/traj.trr -e 200 > trjconv_extract.log 2>&1
  ;;
esac
ls -la $D
