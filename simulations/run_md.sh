#!/bin/bash
# Run equilibration + production for one system.
# Usage: ./run_md.sh <system_dir> <n_mpi_ranks> <production_ps> [first_stage]
#   stages: nvt npt prod   (energy minimization is in 01_em, see SESSION_LOG.md)
set -e
SYS=$1; NP=$2; PROD_PS=$3; FIRST=${4:-nvt}
module load openmpi/4.1.5_gnu-12.2.0 gromacs/2025.3
export GMX_MAXBACKUP=-1 OMP_NUM_THREADS=1
cd "$(dirname "$0")/$SYS"
MDP=../mdp
run_stage () {  # name mdp_file input_gro [checkpoint]
  local name=$1 mdp=$2 gro=$3 cpt=$4
  mkdir -p $name
  gmx_mpi grompp -f $mdp -c $gro ${cpt:+-t $cpt} -p topol.top -o $name/$name.tpr -po $name/mdout.mdp > $name/grompp.log 2>&1
  (cd $name && mpirun -np $NP gmx_mpi mdrun -deffnm $name -ntomp 1 > mdrun.log 2>&1)
}
case $FIRST in
  nvt)  run_stage 02_nvt $MDP/nvt.mdp 01_em/em.gro ;&
  npt)  run_stage 03_npt $MDP/npt.mdp 02_nvt/02_nvt.gro 02_nvt/02_nvt.cpt ;&
  prod) NSTEPS=$(( PROD_PS * 2000 ))
        sed "s/NSTEPS_PLACEHOLDER/$NSTEPS/" $MDP/prod.mdp > prod_${PROD_PS}ps.mdp
        run_stage 04_prod prod_${PROD_PS}ps.mdp 03_npt/03_npt.gro 03_npt/03_npt.cpt ;;
esac
echo "$SYS finished at $(date)"
