"""Convert the tleap peptide topology to GROMACS format with ParmEd."""
import parmed as pmd
s = pmd.load_file("fyf.prmtop", "fyf.inpcrd")
s.save("fyf_ff14SB.top", format="gromacs", overwrite=True)
s.save("fyf_ff14SB.gro", overwrite=True)
print(len(s.atoms), "atoms; net charge", round(sum(a.charge for a in s.atoms), 4))
