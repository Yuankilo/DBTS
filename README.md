# DBTS: A Robust Diffusion-Based Generative Framework for Spatiotemporal Metro Passenger Flow Forecasting

Official PyTorch implementation for *A Robust Diffusion-Based Generative Framework for Spatiotemporal Metro Passenger Flow Forecasting*.

## Overview

DBTS is a conditional denoising diffusion framework designed for network-wide urban rail transit passenger flow forecasting under both normal and perturbed operating conditions. Its main components include:

- **Dual-Branch Spatiotemporal Diffusion Backbone (`dbts/model.py`)**: Combines a Transformer-based Temporal Dependency Block (TDB) with a Graph Convolutional Network (GCN) Spatial Dependency Block (SDB) normalized by the degree matrix $D$, using parallel additive fusion (`decoder_fusion="paper_add"`).
- **Trend-Periodic-Residual Reconstruction Block (`dbts/model.py`, `dbts/layers/transformer.py`)**: Decomposes denoised station ridership trajectories into trend, periodic (Fourier), and residual components following additive decomposition.
- **Dynamic Contrastive Learning (`dbts/model.py`, `dbts/diffusion.py`)**: Applied on the encoder during training over paired original and randomly masked flow views via the Projector and cosine similarity loss.
- **Two-Term Condition-Consistency Reverse Guidance (`dbts/scenario.py`, `dbts/diffusion.py`)**: Incorporates reconstruction constraints and scenario-consistency score gradients into reverse diffusion sampling.
- **Time-Domain and Frequency-Domain Joint Objective (`dbts/diffusion.py`)**: Combines timestep-weighted time-domain and FFT frequency-domain reconstruction losses with the Dynamic Contrastive Learning loss on the encoder, while fitting the two guidance functions in Eq. (6) on training data.

## Repository Structure

```text
DBTS/
├── README.md
├── requirements.txt
├── sample_data/                     # Anonymized real Beijing Metro sample (10 connected stations, 10 days)
│   ├── flow.csv                     # 30-minute station entry flows (Station_01–Station_10, 480 steps)
│   ├── adjacency.csv                # Real undirected physical subgraph adjacency matrix (10 × 10)
│   ├── static.csv                   # Real station-level POI density and bus-accessibility counts
│   ├── timetable_period.csv         # 48-slot periodic train schedule service frequency
│   └── weather_daily.csv            # Real daily Beijing meteorological observations
├── configs/
│   ├── sample_demo.json             # Runnable end-to-end verification config using sample_data/
│   ├── paper_guidance_s2026.json    # Full DBTS model with two-term scenario guidance
│   ├── E1_full_inputs.json          # Full multi-source external feature configuration
│   ├── E2_without_sdb.json          # Module ablation: disable SDB (GCN)
│   └── E2_without_weather.json      # Feature ablation: remove weather features
└── dbts/
    ├── __init__.py
    ├── model.py                     # Normalized GCN, TDB/SDB/RB, DCL, and module ablation controls
    ├── diffusion.py                 # Forward/reverse diffusion, time-/frequency-domain + DCL loss, guidance
    ├── scenario.py                  # Reference mapping and scenario-consistency score (ScenarioGuidance)
    ├── layers/
    │   ├── __init__.py
    │   ├── transformer.py           # Transformer encoder/decoder, TrendBlock, FourierLayer
    │   ├── model_utils.py           # AdaLayerNorm, positional encoding, Conv_MLP
    │   └── lr_sch.py                # Warmup learning-rate schedulers
    ├── data.py                      # Ridership/graph loading, external feature alignment, scaling, splitting
    ├── batching.py                  # Training batch sampler with non-overlapping DCL window support
    ├── training.py                  # Adam optimization, EMA updates, checkpoint save/load
    ├── runner.py                    # End-to-end training and evaluation CLI
    ├── metrics.py                   # Evaluation metrics (RMSE, MAE, R2, and WMAPE)
    ├── cohorts.py                   # Temporal regime slicing (peak/non-peak, weekday/weekend)
    ├── point_models.py              # LSTM and GRU point forecasting baselines
    ├── transformer_baseline.py      # Transformer point forecasting baseline
    └── xgb_baseline.py              # XGBoost station-level baseline
```

## Installation

Python 3.10+ and PyTorch 2.1+ are recommended:

```bash
pip install -r requirements.txt
```

## Data Availability and Real Sample Dataset

Due to transit operator confidentiality agreements and data-sharing restrictions, the full network-wide Beijing Metro passenger flow dataset cannot be publicly released. To support transparent code verification without synthetic placeholders, this repository includes an **anonymized real-data sample** under `sample_data/` consisting of **10 connected stations (`Station_01`–`Station_10`) over 10 consecutive days (`2022-10-03` to `2022-10-12`, 480 half-hour steps)** together with the corresponding physical subgraph adjacency matrix, POI and bus-accessibility attributes, periodic timetable frequency, and daily weather observations.

For running on your own full dataset, place files with the same schema under `data/` (paths are configurable in `configs/*.json`):

- `data/flow.csv`: Timestamp column followed by station ridership columns at fixed 30-minute intervals.
- `data/adjacency.csv`: Square symmetric nonnegative station adjacency matrix indexed by station IDs.
- `data/static.csv`: Station-level POI and bus-accessibility attributes.
- `data/timetable_period.csv`: 48-slot periodic train schedule features.
- `data/weather_daily.csv`: Daily meteorological observations.

## Quick Verification on Real Sample Data

Run a complete end-to-end training and DDIM conditional forecasting check (with GCN, DCL, and two-term scenario guidance all active) directly on `sample_data/`:

```bash
python -m dbts.runner --config configs/sample_demo.json --out runs/sample_demo
```

## Full Training and Evaluation

Run training and evaluation with any JSON configuration file:

```bash
python -m dbts.runner --config configs/paper_guidance_s2026.json --out runs/dbts_main
```

To resume from the latest saved checkpoint:

```bash
python -m dbts.runner --config configs/paper_guidance_s2026.json --out runs/dbts_main --resume
```

Outputs saved under `--out` include `config.json`, `metadata.json`, `training.jsonl`, `last.pt`, `{val,test}_metrics.json`, `{val,test}_station_metrics.csv`, `{val,test}_predictions.npz`, and `run_summary.json`.

## Module-to-Paper Correspondence

| Component | Paper Reference | Implementation |
| --- | --- | --- |
| Normalized GCN | Section III-E, Eq. (9) | `dbts/model.py` (`normalize_graph`, `GCN`) |
| Parallel TDB + SDB fusion & RB decomposition | Section III-E–F, Eqs. (10), (19), Fig. 5 | `dbts/model.py` (`DBTS.forward`) |
| Dynamic Contrastive Learning (DCL) | Section III-F, Eqs. (12)–(13), Fig. 6 | `dbts/model.py` (`contrastive`, `DBTS.dcl_loss`), `dbts/diffusion.py` (`Diffusion.loss`) |
| Two-term condition-consistency reverse guidance | Section III-C, Eq. (6) | `dbts/scenario.py` (`ScenarioGuidance`), `dbts/diffusion.py` (`Diffusion.guide_scenario`, `Diffusion.forecast`) |
| Time-domain and frequency-domain joint objective | Section III-G, Eqs. (24)–(26) | `dbts/diffusion.py` (`Diffusion.__init__`, `Diffusion.loss`) |
| Module ablation controls | Section V-C, Tables VI–VII | `dbts/model.py` (`DBTS.module_activation`) |
