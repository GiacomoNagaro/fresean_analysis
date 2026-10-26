"""Lightweight mode visualization that works on headless machines (matplotlib only),
plus export of mode animations as multi-frame XYZ files (open with VMD, Avogadro, ...).

All mode vectors passed to these functions are *mass-weighted* unit vectors unless noted;
they are converted to Cartesian displacements with 1/sqrt(m).
"""
import numpy as np
import matplotlib.pyplot as plt

ELEMENT_COLORS = {"C": "0.25", "N": "tab:blue", "O": "tab:red", "H": "0.85", "S": "gold"}
ELEMENT_SIZES = {"C": 70, "N": 70, "O": 80, "H": 30, "S": 90}


def _displacements(mode, masses):
    d = np.asarray(mode).reshape(len(masses), 3) / np.sqrt(masses)[:, None]
    return d / np.abs(d).max()


def plot_water_modes(pos, masses, modes, titles, filename=None, scale=0.5):
    """Draw water modes in the molecular frame (molecule in the y-z plane).
    In-plane displacements are arrows; out-of-plane (x) components are shown as
    filled (towards viewer) / open (away) circles whose size scales with |dx|."""
    n = len(modes)
    fig, axs = plt.subplots(1, n, figsize=(2.6 * n, 2.8))
    axs = np.atleast_1d(axs)
    for ax, mode, title in zip(axs, modes, titles):
        d = _displacements(mode, masses) * scale
        for a, b in [(0, 1), (0, 2)]:
            ax.plot(pos[[a, b], 1], pos[[a, b], 2], color="0.5", lw=3, zorder=1)
        ax.scatter(pos[:, 1], pos[:, 2], s=[400, 150, 150], c=["tab:red", "0.85", "0.85"],
                   edgecolors="black", zorder=2)
        for i in range(3):
            if np.hypot(d[i, 1], d[i, 2]) > 0.02:
                ax.annotate("", xy=(pos[i, 1] + d[i, 1], pos[i, 2] + d[i, 2]), xytext=(pos[i, 1], pos[i, 2]),
                            arrowprops=dict(arrowstyle="-|>", color="tab:orange", lw=2), zorder=3)
            if abs(d[i, 0]) > 0.02:
                ax.scatter(pos[i, 1], pos[i, 2], s=2000 * abs(d[i, 0]), facecolors="tab:blue" if d[i, 0] > 0 else "none",
                           edgecolors="tab:blue", lw=2, alpha=0.6, zorder=4)
        ax.set_title(title, fontsize=9)
        ax.set_aspect("equal"); ax.set_xlim(-1.4, 1.4); ax.set_ylim(-1.2, 1.0)
        ax.set_xticks([]); ax.set_yticks([])
    fig.text(0.5, 0.01, "arrows: in-plane displacement; blue circles: out-of-plane (filled = towards viewer)",
             ha="center", fontsize=7)
    plt.tight_layout(rect=(0, 0.05, 1, 1))
    if filename:
        plt.savefig(filename, dpi=300)
    plt.show()


def plot_molecule_mode(pos, elements, bonds, masses, mode, title="", scale=1.5, filename=None, ax=None):
    """3D ball-and-stick drawing of a molecule with displacement arrows for one mode.
    pos: (N,3) Angstrom, elements: list of symbols, bonds: list of (i,j) index pairs."""
    pos = np.asarray(pos, dtype=float)
    d = _displacements(mode, masses) * scale
    # view the molecule in its principal-axis frame (longest extent along x), rotating arrows alike
    c = pos.mean(0)
    _, _, axes = np.linalg.svd(pos - c)
    pos = (pos - c) @ axes.T
    d = d @ axes.T
    own = ax is None
    if own:
        fig = plt.figure(figsize=(7, 4))
        ax = fig.add_subplot(111, projection="3d")
    for i, j in bonds:
        ax.plot(*pos[[i, j]].T, color="0.6", lw=2)
    ax.scatter(*pos.T, s=[ELEMENT_SIZES.get(e, 50) for e in elements],
               c=[ELEMENT_COLORS.get(e, "purple") for e in elements], edgecolors="black", depthshade=False)
    big = np.linalg.norm(d, axis=1) > 0.05 * scale
    ax.quiver(*pos[big].T, *d[big].T, color="tab:orange", lw=1.5, arrow_length_ratio=0.3)
    lo, hi = pos.min(0) - 0.8, pos.max(0) + 0.8
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo); ax.view_init(elev=75, azim=-90)  # look (almost) along the shortest principal axis
    ax.set_axis_off(); ax.set_title(title, fontsize=9)
    if own:
        plt.tight_layout()
        if filename:
            plt.savefig(filename, dpi=300)
        plt.show()


def write_mode_xyz(filename, elements, pos, disp, amplitude=0.5, nframes=24):
    """Write an animation of Cartesian displacement vector `disp` (N,3 or 3N; already 1/sqrt(m)-scaled)
    as a multi-frame XYZ file. The largest atomic displacement equals `amplitude` (Angstrom)."""
    pos = np.asarray(pos)
    disp = np.asarray(disp).reshape(len(pos), 3)
    disp = disp / np.linalg.norm(disp, axis=1).max() * amplitude
    with open(filename, "w") as f:
        for k in range(nframes):
            s = np.sin(2 * np.pi * k / nframes)
            f.write(f"{len(pos)}\nframe {k}\n")
            for e, x in zip(elements, pos + s * disp):
                f.write(f"{e:2s} {x[0]:12.6f} {x[1]:12.6f} {x[2]:12.6f}\n")
