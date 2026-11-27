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
├── sample_data/                     # Real Beijing Metro sample with replaced station identifiers
│   ├── flow.csv                     # 30-minute station entry flows (Station_01–Station_10, 480 steps)
│   ├── adjacency.csv                # Real undirected physical subgraph adjacency matrix (10 × 10)
│   ├── static.csv                   # Real station-level POI density and bus-accessibility counts
│   ├── timetable_period.csv         # 48-slot aggregate timetable profile
│   └── weather_daily.csv            # Real daily Beijing meteorological observations
├── configs/
│   ├── sample_demo.json             # Runnable end-to-end verification config using sample_data/
│   ├── manuscript_r2.json           # R2 method and seeded 80/20 random-window protocol
│   ├── paper_guidance_s2026.json    # Prior chronological guidance configuration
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

The full network-wide Beijing Metro dataset is subject to the operator's data-sharing restrictions. The repository includes a real-data sample under `sample_data/` with station identifiers replaced. It covers 10 connected stations over 10 consecutive days (3–12 October 2022, 480 half-hour intervals) and supplies the physical subgraph, station attributes, and daily weather observations. The sample's timetable column is a 48-slot network profile formed by averaging the source timetable columns per slot and rounding to four decimal places.

For running on your own full dataset, place files with the same schema under `data/` (paths are configurable in `configs/*.json`):

- `data/flow.csv`: Timestamp column followed by station ridership columns at fixed 30-minute intervals.
- `data/adjacency.csv`: Square symmetric nonnegative station adjacency matrix indexed by station IDs.
- `data/static.csv`: Station-level POI and bus-accessibility attributes.
- `data/timetable_period.csv`: `slot` plus one or more periodic train service frequency columns. The manuscript configuration uses all columns other than `slot`.
- `data/weather_daily.csv`: Daily meteorological observations.
- `data/observed_stations.json`: JSON array of the station identifiers to include in the additional observed-station evaluation.

## Quick Verification on Real Sample Data

The public sample exercises the R2 model, including both guidance terms, on a small chronological train, validation, and test split.

```bash
python -m dbts.runner --config configs/sample_demo.json --out runs/sample_demo
```

## Full Training and Evaluation

For the protocol in R2 Section IV, use the full input files and the manuscript configuration. It uses a common window stride and a fixed split seed to assign 80% of the eligible windows to training and 20% to testing. Each window contains 48 half-hour observations and 24 future intervals. The test output records split membership and the number of shared timestamps. Distinct randomly assigned windows may overlap in time.

```bash
python -m dbts.runner --config configs/manuscript_r2.json --out runs/dbts_r2
```

Use the same configuration to resume from a saved checkpoint.

```bash
python -m dbts.runner --config configs/manuscript_r2.json --out runs/dbts_r2 --resume
```

Outputs saved under `--out` include `config.json`, `metadata.json`, `training.jsonl`, `last.pt`, `{val,test}_metrics.json`, `{val,test}_station_metrics.csv`, `{val,test}_predictions.npz`, and `run_summary.json`.

The manuscript does not specify a numeric split seed or window stride. The included seed and stride are reproducible configuration choices. The chronological configurations retain their prior settings. The demo and manuscript configurations do not establish the provenance of historical results in the submission.

For the linked feature ablation in Section V-C, set `model.gate_modules_by_external_features` to `true` and disable the relevant input blocks. If weather and timetable are both absent, set `diffusion.scenario_loss_weight` and both evaluation guidance strengths to zero. For a fixed-input module ablation, retain the inputs and set the corresponding `tdb`, `gcn`, or `rb` flag to `false`. For the DCL ablation, set `diffusion.lambda_dcl` to zero.

## Module-to-Paper Correspondence

| Component | Paper Reference | Implementation |
| --- | --- | --- |
| Decoder self-attention and post-residual LayerNorm | Section III-D, Eqs. (7)–(8) | `dbts/model.py` (`DBTS.forward`, `decoder_tdb_norm="paper_postnorm"`) |
| Normalized GCN | Section III-E, Eq. (9) | `dbts/model.py` (`normalize_graph`, `GCN`) |
| Parallel TDB + SDB fusion & RB decomposition | Section III-E–F, Eqs. (10), (19), Fig. 5 | `dbts/model.py` (`DBTS.forward`) |
| Dynamic Contrastive Learning (DCL) | Section III-F, Eqs. (12)–(13), Fig. 6 | `dbts/model.py` (`contrastive`, `DBTS.dcl_loss`), `dbts/diffusion.py` (`Diffusion.loss`) |
| Two-term condition-consistency reverse guidance | Section III-C, Eq. (6) | `dbts/scenario.py` (`ScenarioGuidance`), `dbts/diffusion.py` (`Diffusion.guide_scenario`, `Diffusion.forecast`) |
| Time-domain and frequency-domain joint objective | Section III-G, Eqs. (24)–(26) | `dbts/diffusion.py` (`Diffusion.__init__`, `Diffusion.loss`) |
| Module ablation controls | Section V-C, Tables VI–VII | `dbts/model.py` (`DBTS.module_activation`) |
| Seeded random window split | Section IV | `dbts/data.py` and `dbts/runner.py` |
| WMAPE | Section V, Eq. (30) | `dbts/metrics.py` (`wmape_percent`, with ratio also reported as `wmape`) |

### Notation and implementation

- Eqs. (4)–(5) motivate state-wise conditioning and sampling. The product of reverse transitions, multiplied by the terminal prior, is the joint density of the reverse path. The output density marginalizes its intermediate states.
- Eq. (6) takes gradients through the current denoised flow estimate. The two guidance functions use weather and timetable features; station attributes enter the denoiser. Observed ridership is held fixed in the completed sample.
- Eq. (13) uses every other example in the minibatch as a negative in the manuscript configuration. The paired views are the original and randomly masked versions of the same training window.
- Eq. (21) expresses the relation between noisy flow, clean flow, and noise at the same diffusion step. The network directly estimates clean flow, and the sampler derives noise from that estimate. In the DDPM update corresponding to Eq. (22), the coefficient of the noisy state uses the square root of the single-step retention factor, alpha, distinct from cumulative alpha-bar. The published R2 configuration uses deterministic DDIM updates for a given initial noise seed.
- In Eq. (24), the configured weight is `lambda_s / beta_s`. With the included cosine schedule and a constant `lambda_s`, earlier steps receive larger weights.
- The manuscript configuration sums the squared entries within each example for Eq. (25) before averaging across examples. Its forward-normalized, full-spectrum FFT uses uniform frequency weights. The log records the denoiser objective of Eq. (26) and the separately fitted scenario objective, as well as the loss used in optimization.

## Third-party code

`dbts/layers/transformer.py`, `dbts/layers/model_utils.py`, and `dbts/layers/lr_sch.py` incorporate code from [Diffusion-TS](https://github.com/Y-debug-sys/Diffusion-TS) (Yuan and Qiao, ICLR 2024). Its copyright and permission notice are retained in [LICENSE-Diffusion-TS.txt](LICENSE-Diffusion-TS.txt).
