# Render every frame of a (small, pre-strided) trajectory with Tachyon, headless.
# Usage: vmd -dispdev text -e render_movie.tcl -args <structure> <trajectory> <framedir> <zoom>
lassign $argv struct traj framedir zoom

mol new $struct waitfor all
animate delete all
mol addfile $traj waitfor all
set nf [molinfo top get numframes]
puts "loaded $nf frames"

display projection Orthographic
display depthcue off
display nearclip set 0.01
axes location off
color Display Background white
color Name C gray
mol delrep 0 top
mol representation CPK 1.0 0.3 30 30
mol material AOChalky
mol addrep top

# fit the first frame into the view, then zoom
display resetview
scale by $zoom

file mkdir $framedir
for {set i 0} {$i < $nf} {incr i} {
    animate goto $i
    render TachyonInternal [format "%s/f%04d.tga" $framedir $i]
}
quit
