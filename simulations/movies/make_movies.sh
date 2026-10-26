#!/bin/bash
# 30 s GIF movies (600 frames at 20 fps) of the full production trajectories:
#   water_single.gif : one water molecule (resid 1) from the 300 ps water-box production
#   FYF_peptide.gif  : the Phe-Tyr-Phe peptide from the 2 ns FYF production
# Each trajectory is strided to 600 frames and the molecule is centred in the box every frame
# (translation only, no rotational fit), so tumbling and conformational changes stay visible
# while diffusion is removed. Output goes to figures/movies/.
# Usage (from anywhere): simulations/movies/make_movies.sh [water|fyf|all]
set -e
P=/projectnb/fpmats/giacomo/FRESEAN_Tutorial_for_GM
M=$P/simulations/movies
OUT=$P/figures/movies
WORK=${TMPDIR:-/tmp}/fresean_movies
NFRAMES=600       # 30 s * 20 fps
DELAY=5           # GIF frame delay in 1/100 s -> 20 fps
mkdir -p $OUT $WORK
module load openmpi/4.1.5_gnu-12.2.0 gromacs/2025.3
module load vmd/1.9.4-alpha
export GMX_MAXBACKUP=-1

make_gif() {   # <name> <structure> <trajectory> <zoom> <ps per frame> <title>
    rm -rf $WORK/$1_frames
    vmd -dispdev text -e $M/render_movie.tcl -args $2 $3 $WORK/$1_frames $4 > $WORK/$1_vmd.log 2>&1
    # square crop (VMD's text-mode render window is 672x848), downscale, and stamp title + simulation time
    for f in $WORK/$1_frames/f*.tga; do
        i=$(basename $f .tga); i=$((10#${i#f}))
        t=$(awk -v i=$i -v dt=$5 'BEGIN{printf "%.1f", i*dt}')
        convert $f -gravity center -crop 672x672+0+0 +repage -resize 400x400 \
            -gravity NorthWest -pointsize 16 -annotate +10+8 "$6" \
            -gravity SouthEast -pointsize 16 -annotate +10+8 "t = $t ps" ${f%.tga}.png
    done
    convert -delay $DELAY -loop 0 $WORK/$1_frames/f*.png -layers Optimize $OUT/$1.gif
    ls -la $OUT/$1.gif
}

if [[ $1 == water || $1 == all ]]; then
    D=$P/simulations/water_box/04_prod          # 75001 frames (300 ps, 4 fs)
    printf '[ water1 ]\n1 2 3\n' > $WORK/water1.ndx   # O, H, H of the first water molecule
    printf 'water1\nwater1\n' | gmx_mpi trjconv -s $D/04_prod.tpr -f $D/04_prod.trr -n $WORK/water1.ndx \
        -o $WORK/water1.trr -skip 125 -pbc mol -center > $WORK/water_trjconv.log 2>&1
    printf 'water1\nwater1\n' | gmx_mpi trjconv -s $D/04_prod.tpr -f $D/04_prod.trr -n $WORK/water1.ndx \
        -o $WORK/water1.gro -dump 0 -pbc mol -center > /dev/null 2>&1
    make_gif water_single $WORK/water1.gro $WORK/water1.trr 0.8 0.5 "flexible TIP3P water, 300 K"
fi

if [[ $1 == fyf || $1 == all ]]; then
    D=$P/data/FYF-water-300K                    # peptide only, 500001 frames (2 ns, 4 fs)
    printf '1\n1\n' | gmx_mpi trjconv -s $D/topol.tpr -f $D/traj.trr -o $WORK/fyf.trr \
        -skip 834 -pbc mol -center > $WORK/fyf_trjconv.log 2>&1
    printf '1\n1\n' | gmx_mpi trjconv -s $D/topol.tpr -f $D/traj.trr -o $WORK/fyf.gro \
        -dump 0 -pbc mol -center > /dev/null 2>&1
    make_gif FYF_peptide $WORK/fyf.gro $WORK/fyf.trr 1.3 3.336 "Phe-Tyr-Phe in water, 300 K"
fi
