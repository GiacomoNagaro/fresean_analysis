#!/bin/bash
# wait for ORCA (running on node-local scratch) to finish, copy results, start water-box MD
P=/projectnb/fpmats/giacomo/FRESEAN_Tutorial_for_GM
W=/scratch/giacomo/orca_water
while pgrep -x orca > /dev/null; do sleep 20; done
cp $W/water.inp $W/water.out $W/water.hess $W/water.xyz $W/water_trj.xyz $W/water.property.txt $W/water.opt $P/simulations/orca_water/ 2>/dev/null
mkdir -p $P/data/orca-water
cp $W/water.hess $W/water.out $W/water.xyz $P/data/orca-water/
echo "ORCA done $(date)"
$P/simulations/run_md.sh water_box 8 300 > $P/simulations/water_box/pipeline.log 2>&1
