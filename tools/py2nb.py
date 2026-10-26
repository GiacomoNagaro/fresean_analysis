"""Convert a percent-format Python script into a Jupyter notebook.

Cells are separated by lines starting with ``# %%``. A cell whose marker line is
``# %% [markdown]`` is a markdown cell; its lines must be comments (``# ...``), the
leading ``# `` is stripped.

Usage: python tools/py2nb.py notebooks_src/01-....py 01-....ipynb
"""
import sys
import nbformat


def convert(src, dst):
    cells = []
    kind, buf = None, []

    def flush():
        if kind is None:
            return
        text = "\n".join(buf).strip("\n")
        if kind == "markdown":
            lines = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.split("\n")]
            cells.append(nbformat.v4.new_markdown_cell("\n".join(lines)))
        elif text:
            cells.append(nbformat.v4.new_code_cell(text))

    with open(src) as f:
        for line in f.read().split("\n"):
            if line.startswith("# %%"):
                flush()
                kind = "markdown" if "[markdown]" in line else "code"
                buf = []
            else:
                buf.append(line)
    flush()
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "fresean-tutorial",
                                 "display_name": "Python (fresean-tutorial)",
                                 "language": "python"}
    nbformat.write(nb, dst)


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
