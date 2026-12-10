"""Fig. 1: architecture of the swarm with the safety layer (schematic without data).

The figure is drawn with TikZ in the fonts of the manuscript; the source is fig_arch_tikz.tex next to this script.
draw(path) compiles it with pdflatex (TeX Live with the packages stix, tikz and standalone) and copies the PDF to path.
"""
import os, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def draw(path):
    src = os.path.join(HERE, "fig_arch_tikz.tex")
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(src, tmp)
        for _ in range(2):
            r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "fig_arch_tikz.tex"], cwd=tmp,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if r.returncode != 0:
                sys.exit("pdflatex failed on fig_arch_tikz.tex:\n" + r.stdout[-3000:])
        shutil.copy(os.path.join(tmp, "fig_arch_tikz.pdf"), path)


if __name__ == "__main__":
    draw(os.path.join(HERE, "figs", "fig_arch.pdf"))
