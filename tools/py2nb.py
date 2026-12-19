"""Збирає .ipynb із .py, розміченого маркерами клітинок.

Маркери:
    # %% [markdown]   -> markdown-клітинка (текст у рядках, що починаються з #)
    # %%              -> code-клітинка

Запуск:  python tools/py2nb.py notebooks/01_warmup.py
"""
import json
import pathlib
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def split_cells(text):
    cells, kind, buf = [], "code", []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("# %%"):
            if buf:
                cells.append((kind, buf))
            kind = "markdown" if "[markdown]" in s else "code"
            buf = []
        else:
            buf.append(line)
    if buf:
        cells.append((kind, buf))
    return cells


def clean(kind, lines):
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    if kind == "markdown":
        out = []
        for ln in lines:
            s = ln.lstrip()
            out.append(s[2:] if s.startswith("# ") else ("" if s == "#" else ln))
        lines = out
    return [ln + "\n" for ln in lines[:-1]] + lines[-1:] if lines else []


def build(src: pathlib.Path):
    cells = []
    for kind, lines in split_cells(src.read_text(encoding="utf-8")):
        body = clean(kind, lines)
        if not body:
            continue
        if kind == "markdown":
            cells.append({"cell_type": "markdown", "metadata": {}, "source": body})
        else:
            cells.append({"cell_type": "code", "execution_count": None,
                          "metadata": {}, "outputs": [], "source": body})
    nb = {
        "cells": cells,
        "metadata": {
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    dst = src.with_suffix(".ipynb")
    dst.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{src.name} -> {dst.name}  ({len(cells)} клітинок)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("вкажіть .py файли")
    for a in sys.argv[1:]:
        build(pathlib.Path(a))
