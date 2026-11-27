# DBTS: A Robust Diffusion-Based Generative Framework for Spatiotemporal Metro Passenger Flow Forecasting

Official PyTorch implementation for *A Robust Diffusion-Based Generative Framework for Spatiotemporal Metro Passenger Flow Forecasting*.

## Overview

DBTS is a conditional denoising diffusion framework for network-wide urban rail transit passenger flow forecasting under both normal and perturbed operating conditions. Its main components include:

- **Dual-Branch Spatiotemporal Diffusion Backbone (`dbts/model.py`)**: Combines a Transformer-based Temporal Dependency Block (TDB) with a Graph Convolutional Network (GCN) Spatial Dependency Block (SDB) normalized by the degree matrix $D$, using parallel additive fusion (`decoder_fusion="paper_add"`) and post-residual normalization (`decoder_tdb_norm="paper_postnorm"`).
- **Trend-Periodic-Residual Reconstruction Block (`dbts/model.py`, `dbts/layers/transformer.py`)**: Decomposes denoised station ridership trajectories into trend, periodic (Fourier), and residual components.
- **Dynamic Contrastive Learning (`dbts/model.py`, `dbts/diffusion.py`)**: Applied on the encoder during training over paired original and randomly masked flow views via the Projector and cosine similarity loss.
- **Scenario-Consistency Reverse Guidance (`dbts/scenario.py`, `dbts/diffusion.py`)**: Incorporates reference reconstruction constraints and scenario-consistency score gradients into reverse diffusion sampling.
- **Time-Domain and Frequency-Domain Joint Objective (`dbts/diffusion.py`)**: Combines timestep-weighted time-domain and FFT frequency-domain reconstruction losses with Dynamic Contrastive Learning on the encoder and auxiliary scenario-guidance supervision.

## Repository Structure

```text
DBTS/
├── README.md
├── requirements.txt
├── pytest.ini
├── sample_data/                     # Anonymized real Beijing Metro sample (10 connected stations, 10 days)
│   ├── flow.csv                     # 30-minute station entry flows (Station_01–Station_10, 480 steps)
│   ├── adjacency.csv                # Real undirected physical subgraph adjacency matrix (10 × 10)
│   ├── static.csv                   # Real station-level POI density and bus-accessibility counts
│   ├── timetable_period.csv         # 48-slot periodic train schedule profile
│   └── weather_daily.csv            # Real daily Beijing meteorological observations
├── configs/
│   ├── sample_demo.json             # Runnable end-to-end verification config using sample_data/
│   ├── manuscript_r2.json           # Full DBTS model with 80/20 seeded window-split protocol
│   ├── paper_guidance_s2026.json    # Chronological-split configuration with scenario guidance
│   ├── E1_full_inputs.json          # Full multi-source external feature configuration
│   ├── E2_without_sdb.json          # Module ablation: disable SDB (GCN)
│   └── E2_without_weather.json      # Feature ablation: remove weather features
├── dbts/
│   ├── __init__.py
│   ├── model.py                     # Normalized GCN, TDB/SDB/RB, DCL, and module ablation controls
│   ├── diffusion.py                 # Forward/reverse diffusion, time-/frequency-domain + DCL loss, guidance
│   ├── scenario.py                  # Reference mapping and scenario-consistency score (ScenarioGuidance)
│   ├── layers/
│   │   ├── __init__.py
│   │   ├── transformer.py           # Transformer encoder/decoder, TrendBlock, FourierLayer
│   │   ├── model_utils.py           # AdaLayerNorm, positional encoding, Conv_MLP
│   │   └── lr_sch.py                # Warmup learning-rate schedulers
│   ├── data.py                      # Ridership/graph loading, external feature alignment, scaling, splitting
│   ├── batching.py                  # Training batch sampler with non-overlapping DCL window support
│   ├── training.py                  # Adam optimization, EMA updates, checkpoint save/load
│   ├── runner.py                    # End-to-end training and evaluation CLI
│   ├── metrics.py                   # Evaluation metrics (RMSE, MAE, R2, WMAPE, and CRPS)
│   ├── cohorts.py                   # Temporal regime slicing (peak/non-peak, weekday/weekend, disruptions)
│   ├── point_models.py              # LSTM and GRU point forecasting baselines
│   ├── transformer_baseline.py      # Transformer point forecasting baseline
│   └── xgb_baseline.py              # XGBoost station-level baseline
└── tests/
    ├── test_diffusion_equations.py  # Unit tests for diffusion schedules, losses, and WMAPE
    ├── test_temporal_equation.py    # Unit tests for decoder post-residual normalization
    └── test_window_protocol.py      # Unit tests for seeded 80/20 window splitting and scaling
```

## Installation

Python 3.10+ and PyTorch 2.1+ are recommended:

```bash
pip install -r requirements.txt
```

## Data Availability and Real Sample Dataset

Due to transit operator confidentiality agreements and data-sharing restrictions, the full network-wide Beijing Metro passenger flow dataset cannot be released publicly. To support transparent end-to-end verification, `sample_data/` includes an anonymized real-data sample covering 10 connected stations (`Station_01`–`Station_10`) over 10 consecutive days (`2022-10-03` to `2022-10-12`, 480 half-hour intervals), together with the corresponding physical subgraph adjacency matrix, station-level POI and bus-accessibility counts, a 48-slot periodic timetable profile, and daily meteorological observations.

To run on your own full dataset, place files with the same schema under `data/` (paths are configurable in `configs/*.json`):

- `data/flow.csv`: Timestamp column followed by station ridership columns at fixed 30-minute intervals.
- `data/adjacency.csv`: Square symmetric nonnegative station adjacency matrix indexed by station IDs.
- `data/static.csv`: Station-level POI and bus-accessibility attributes.
- `data/timetable_period.csv`: `slot` column plus one or more periodic train service frequency columns.
- `data/weather_daily.csv`: Daily meteorological observations.
- `data/observed_stations.json`: JSON array of station identifiers for observed-station evaluation.

## Quick Verification on Real Sample Data

Run a complete end-to-end training and DDIM conditional forecasting check (with normalized GCN, DCL, and scenario-consistency guidance active) directly on `sample_data/`:

```bash
python -m dbts.runner --config configs/sample_demo.json --out runs/sample_demo
```

## Full Training and Evaluation

To run full training and evaluation following the 80%/20% window-split protocol in Section IV (48 historical half-hour steps and 24 future prediction steps), use `configs/manuscript_r2.json`:

```bash
python -m dbts.runner --config configs/manuscript_r2.json --out runs/dbts_main
```

To resume from the latest saved checkpoint:

```bash
python -m dbts.runner --config configs/manuscript_r2.json --out runs/dbts_main --resume
```

Outputs saved under `--out` include `config.json`, `metadata.json`, `training.jsonl`, `last.pt`, `{val,test}_metrics.json`, `{val,test}_station_metrics.csv`, `{val,test}_predictions.npz`, and `run_summary.json`. Fixed random seeds (`seed` and `split_seed`) are set in the configuration files for reproducible runs; chronological-split configurations (e.g., `configs/paper_guidance_s2026.json`) are also included.

For linked feature ablation (Section V-C), set `model.gate_modules_by_external_features` to `true` and disable the relevant input blocks (when both weather and timetable are removed, also set `diffusion.scenario_loss_weight` and evaluation guidance strengths to zero). For fixed-input module ablation, keep the inputs enabled and set `tdb`, `gcn`, or `rb` to `false`; for DCL ablation, set `diffusion.lambda_dcl` to zero.

## Unit Tests

Run the test suite from the repository root:

```bash
pytest
```

## Module-to-Paper Correspondence

| Component | Paper Reference | Implementation |
| --- | --- | --- |
| Decoder self-attention and post-residual LayerNorm | Section III-D, Eqs. (7)–(8) | `dbts/model.py` (`DBTS.forward`, `decoder_tdb_norm="paper_postnorm"`) |
| Normalized GCN | Section III-E, Eq. (9) | `dbts/model.py` (`normalize_graph`, `GCN`) |
| Parallel TDB + SDB fusion & RB decomposition | Section III-E–F, Eqs. (10), (19), Fig. 5 | `dbts/model.py` (`DBTS.forward`) |
| Dynamic Contrastive Learning (DCL) | Section III-F, Eqs. (12)–(13), Fig. 6 | `dbts/model.py` (`contrastive`, `DBTS.dcl_loss`), `dbts/diffusion.py` (`Diffusion.loss`) |
| Scenario-consistency reverse guidance | Section III-C, Eq. (6) | `dbts/scenario.py` (`ScenarioGuidance`), `dbts/diffusion.py` (`Diffusion.guide_scenario`, `Diffusion.forecast`) |
| Time-domain and frequency-domain joint objective | Section III-G, Eqs. (24)–(26) | `dbts/diffusion.py` (`Diffusion.__init__`, `Diffusion.loss`) |
| Module ablation controls | Section V-C, Tables VI–VII | `dbts/model.py` (`DBTS.module_activation`) |
| Window-split protocol | Section IV | `dbts/data.py`, `dbts/runner.py` |
| WMAPE | Section V, Eq. (30) | `dbts/metrics.py` (`wmape_percent`, with ratio `wmape`) |

### Implementation Notes

- **Clean-flow parameterization & sampling**: The denoiser directly predicts clean ridership trajectories $\hat{x}_0$ under the cosine noise schedule with timestep weights $\lambda_s / \beta_s$, supporting both DDIM (`method="ddim"`) and DDPM (`method="ddpm"`) reverse sampling while clamping observed historical steps.
- **Scenario-consistency guidance**: At each reverse step, `Diffusion.guide_scenario` applies gradients from the reference-trajectory discrepancy and the conditional log-likelihood $\log p(c \mid \hat{x}_0)$ fitted on dynamic external conditions (weather and train schedule), while static station attributes enter the denoiser directly.
- **Dynamic Contrastive Learning**: During training, `DBTS.dcl_loss` encodes intact and randomly masked views of each window through the shared encoder and computes temperature-scaled cosine similarity across minibatch pairs.
- **Joint objective logging**: `Diffusion.loss` supports both `"sum"` (used in `configs/manuscript_r2.json` for Eq. (25)) and `"mean"` reductions over time-domain and forward-normalized FFT errors, and logs reconstruction, DCL, denoiser objective (Eq. (26)), and scenario-guidance loss components separately.
