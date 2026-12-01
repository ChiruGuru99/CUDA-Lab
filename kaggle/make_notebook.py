"""Builds kaggle/notebook/ (a Kaggle notebook plus kernel-metadata.json) from the CUDA sources.

The notebook writes each source file with %%writefile, so the repo stays the single source of truth.
Run:  python kaggle/make_notebook.py   then push the folder with the Kaggle API (T4 GPU).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "kaggle" / "notebook"
SOURCES = ["cuda/common.cuh", "cuda/reduction.cu", "cuda/sgemm.cu", "Makefile"]
KERNEL_ID = "naveenvenubagadi/cuda-lab-benchmarks"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text}


cells = [
    md("# CUDA-Lab benchmarks\nBuilds and runs the reduction and SGEMM kernels from "
       "github.com/ChiruGuru99/CUDA-Lab on a Tesla T4, then profiles them."),
    code("!nvidia-smi\n!nvcc --version\n!mkdir -p cuda"),
]
for src in SOURCES:
    cells.append(code(f"%%writefile {src}\n" + (ROOT / src).read_text(encoding="utf-8")))
cells += [
    code("!make ARCH=sm_75"),
    md("## Register and shared-memory use per kernel (ptxas)"),
    code("!nvcc -O3 -std=c++17 -arch=sm_75 -Xptxas -v -c cuda/sgemm.cu -o /dev/null 2>&1 "
         "| grep -E 'Compiling entry|registers' | tee ptxas_sgemm.txt"),
    md("## Reduction"),
    code("!./bin/reduction | tee reduction.md"),
    md("## SGEMM"),
    code("!./bin/sgemm 1024 2048 4096 | tee sgemm.md"),
    md("## Nsight Compute (if the image ships it and allows GPU performance counters)"),
    code("!which ncu || echo 'ncu not on PATH'\n"
         "!for k in sgemm_naive sgemm_smem sgemm_2d_blocktile; do "
         "ncu --set basic -k regex:$k --launch-count 1 ./bin/sgemm 1024 > ncu_$k.txt 2>&1; "
         "echo \"== $k\"; tail -40 ncu_$k.txt; done"),
]

notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "NvidiaTeslaT4",
        "kaggle": {"accelerator": "NvidiaTeslaT4", "isGpuEnabled": True},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}
metadata = {
    "id": KERNEL_ID,
    "title": "CUDA-Lab Benchmarks",
    "code_file": "cuda-lab-benchmarks.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_internet": True,
    "machine_shape": "NvidiaTeslaT4",
    "dataset_sources": [],
    "competition_sources": [],
    "kernel_sources": [],
}

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "cuda-lab-benchmarks.ipynb").write_text(json.dumps(notebook, indent=1), encoding="utf-8")
(OUT / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
print(f"wrote {OUT}")

# Same cells for Google Colab; Colab reads the GPU type from this metadata when the notebook opens.
colab = dict(notebook, metadata={
    "accelerator": "GPU",
    "colab": {"gpuType": "T4", "provenance": []},
    "kernelspec": notebook["metadata"]["kernelspec"],
    "language_info": {"name": "python"},
})
COLAB = ROOT / "colab" / "cuda-lab-colab.ipynb"
COLAB.parent.mkdir(exist_ok=True)
COLAB.write_text(json.dumps(colab, indent=1), encoding="utf-8")
print(f"wrote {COLAB}")
