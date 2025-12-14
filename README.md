# Aurora Flux Forecasting

This project processes POES satellite electron flux data and OMNI solar wind parameters to build supervised machine learning models that predict high-energy electron precipitation (E4_0, E4_90).

## Pipeline

- `build_poes_2s_201401.py` – loads NetCDF POES files, cleans flux, interpolates L-shell, and saves 2-second cadence POES data.
- `merge_poes2s_omni_parth.py` – merges 2-second POES rows with 1-minute OMNI drivers and builds a history window for each sample.
- `NN_model_copy.py` – trains a neural network and Ridge baseline on the merged dataset and saves metrics + plots.

## How to Run (high level)

1. Run `build_poes_2s_201401.py` to generate `POES_2s_201401.csv`.
2. Run `merge_poes2s_omni_parth.py` to generate `whole_set_parth_2s_q90.csv`.
3. Run `NN_model_copy.py` to train models and write results under `results/`.
