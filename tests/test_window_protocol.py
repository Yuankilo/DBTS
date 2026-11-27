import json

import numpy as np
import pandas as pd
import pytest

from dbts.data import random_window_origins, window_row_mask
from dbts.runner import prepare, run


def test_seeded_split_partitions_origins_can_share_underlying_rows():
    args = (40, 2, 2)
    origins = random_window_origins(*args, stride=1, seed=11)
    replay = random_window_origins(*args, stride=1, seed=11)
    assert set(origins) == {"train", "test"}
    assert len(origins["train"]) == 29
    np.testing.assert_array_equal(np.sort(np.r_[origins["train"], origins["test"]]), np.arange(2, 39))
    np.testing.assert_array_equal(origins["test"], replay["test"])
    assert not np.array_equal(origins["test"], random_window_origins(*args, stride=1, seed=12)["test"])
    assert (window_row_mask(40, origins["train"], 2, 2) & window_row_mask(40, origins["test"], 0, 2)).any()
    with pytest.raises(ValueError, match="split_seed"):
        random_window_origins(*args, stride=1, seed=None)


def test_random_protocol_only_fits_training_rows_and_writes_origin_timestamps(tmp_path):
    times = pd.date_range("2022-10-03", periods=40, freq="30min")
    origins = random_window_origins(len(times), 2, 2, stride=4, seed=11)
    tr = window_row_mask(len(times), origins["train"], 2, 2)
    flow = np.arange(40, dtype=float) + 1
    flow[~tr] = 1000
    flow_path, graph_path, feature_path, periodic_path = (tmp_path / f"{key}.csv" for key in ("flow", "graph", "feature", "periodic"))
    pd.DataFrame({"timestamp": times, "a": flow, "b": 2 * flow}).to_csv(flow_path, index=False)
    pd.DataFrame([[0, 1], [1, 0]], index=["a", "b"], columns=["a", "b"]).to_csv(graph_path)
    vintages = pd.DataFrame({"valid_time": times, "available_at": times[0] - pd.Timedelta(days=1), "feature": flow})
    late = vintages.assign(available_at=times[-1] + pd.Timedelta(days=1), feature=10000)
    pd.concat([vintages, late]).to_csv(feature_path, index=False)
    pd.DataFrame({"slot": np.arange(48), "line_a": np.arange(48), "line_b": np.arange(48)[::-1]}).to_csv(periodic_path, index=False)
    config = {
        "seed": 3, "device": "cpu", "history": 2, "horizon": 2, "stride": 4,
        "data": {
            "flow": str(flow_path), "adjacency": str(graph_path),
            "split_policy": "random_window_80_20", "split_seed": 11, "scaling": "zero_one",
            "dynamic_blocks": {"forecast": {"path": str(feature_path), "columns": ["feature"]}},
            "fixed_periodic_blocks": {"timetable": {"path": str(periodic_path), "anchor_minutes": 0}},
        },
        "model": {"width": 8, "heads": 2, "enc_layers": 1, "dec_layers": 1},
        "diffusion": {"steps": 4, "lambda_dcl": 0.1, "scenario_loss_weight": 0.1},
        "training": {"steps": 1, "batch_size": 3, "optimizer": {}},
        "evaluation": {"sample_seeds": [13, 17], "sampler": {"sampling_steps": 2}},
    }
    _, _, raw, norm, _, prepared, _, dynamic, _, metadata = prepare(config)
    expected_range = np.ptp(raw[tr], axis=0)
    np.testing.assert_allclose(metadata["normalization"]["observed_train_range"], expected_range)
    assert norm[~tr].min() > 1
    assert dynamic["train"].shape == (8, 4, 3)
    assert dynamic["train"][:, :, 0].max() == 1
    np.testing.assert_allclose(dynamic["test"][:, :, 0], 2 * (1000 - raw[tr, 0].min()) / expected_range[0] - 1)
    assert metadata["split"]["test_target_occurrences_in_train_windows"] == 0
    assert metadata["split"]["test_target_occurrences"] == 4
    assert "train_end_exclusive" not in metadata

    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    out = tmp_path / "run"
    results = run(path, out)
    assert set(results) == {"test"}
    with np.load(out / "split.npz") as split, np.load(out / "test_predictions.npz") as predictions:
        np.testing.assert_array_equal(split["test"], prepared["test"])
        np.testing.assert_array_equal(predictions["origins"], prepared["test"])
        np.testing.assert_array_equal(split["test_target_start"], [times[o].isoformat() for o in prepared["test"]])
        np.testing.assert_array_equal(predictions["observed_cutoff"], [times[o - 1].isoformat() for o in prepared["test"]])
        assert predictions["samples"].shape == (2, 2, 2, 2)
        assert np.isfinite(predictions["samples"]).all()
