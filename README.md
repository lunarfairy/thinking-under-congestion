# Thinking Under Congestion

Replication code and public trace inputs for the paper *Thinking Under Congestion: Queue-Length-Dependent Reasoning Budgets for Large Language Model Services*.

## Requirements

- Python >= 3.10 with the packages listed in `requirements.txt` (`numpy>=1.26`, `scipy>=1.11`, `pandas>=2.0`, `matplotlib>=3.7`)
- A C compiler (`gcc` or `clang`; set `CC` to override) to compile `code/sim.c` automatically on first run

## Usage

```bash
python -m pip install -r requirements.txt
python code/run_all.py                  # full run
python code/run_all.py --resume         # reuse completed checkpoints in output/build/
python code/run_all.py --out <dir>      # write outputs to a custom directory
python code/run_all.py --quick          # fewer simulation replications for smoke testing
```

All generated files are written under `output/`:

- `output/numerics/` — CSV files of numerical results and structural checks
- `output/tables/` — LaTeX table bodies included by the manuscript and electronic companion
- `output/figures/` — Figures 1–4 (PNG, 400 dpi)
- `output/build/` — runtime checkpoints and compiled shared library (created at run time)

## Data and Calibration Inputs

- **`data/AzureLLMInferenceTrace_code.csv` and `data/AzureLLMInferenceTrace_conv.csv`**: Unmodified (byte-identical) samples from Microsoft Azure's *Azure LLM Inference Trace 2023* ([AzurePublicDataset](https://github.com/Azure/AzurePublicDataset)), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ([upstream LICENSE](https://github.com/Azure/AzurePublicDataset/blob/master/LICENSE)). Please cite Patel et al. (2024), *Splitwise: Efficient Generative LLM Inference Using Phase Splitting*, ISCA 2024 (https://doi.org/10.1109/ISCA59077.2024.00019).
  - `54e9a6d2a4bd06ba1e060304b900abbc74cbea53de96506e60fe5bb4f2277fb6  data/AzureLLMInferenceTrace_code.csv`
  - `2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8  data/AzureLLMInferenceTrace_conv.csv`
- **Model calibration parameters (`OB_TABLE` in `code/thinking_congestion.py`)**: Taken from Table I of Ozbas and Bastopcu (2026a), *Proc. IEEE ISIT 2026* (https://doi.org/10.1109/ISIT62367.2026.11653787), directly verifiable in Table I of the author HTML version at https://arxiv.org/html/2601.10274v1.

## Reproducibility Notes

- Dynamic-programming solvers are deterministic.
- Simulations use `numpy.random.default_rng` with fixed seeds; results reproduce identically under the same NumPy/SciPy environment and may vary in the last reported digit across library versions.

## License

Code in `code/` is licensed under the MIT License (see `LICENSE`). The MIT License does not apply to the third-party trace files in `data/`, which remain governed by Microsoft Azure's CC BY 4.0 license.
