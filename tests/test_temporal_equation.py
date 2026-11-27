import pytest
import torch
from torch.nn import functional as F

from dbts.model import DBTS


def make_model(**options):
    adjacency = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    return DBTS(nodes=2, length=8, adj=adjacency, width=8, heads=2, **options)


@pytest.mark.parametrize("mode", ["paper_postnorm", "legacy"])
def test_decoder_self_attention_normalization_precedes_cross_attention(mode):
    torch.manual_seed(64)
    model = make_model(decoder_tdb_norm=mode)
    block = model.core.decoder.blocks[0]
    captured = {}
    hooks = [
        block.ln1.register_forward_hook(
            lambda module, args, output: captured.update(residual=args[0], timestep=args[1], adaptive=output)
        ),
        block.attn1.register_forward_hook(
            lambda module, args, output: captured.update(attention_input=args[0], self_attention=output[0])
        ),
        block.ln1_1.register_forward_pre_hook(
            lambda module, args: captured.update(cross_input=args[0], cross_timestep=args[1])
        ),
    ]
    timesteps = torch.tensor([2, 9])
    try:
        model(torch.randn(2, 8, 2), timesteps)
    finally:
        for hook in hooks:
            hook.remove()

    residual = captured["residual"] + captured["self_attention"]
    if mode == "paper_postnorm":
        expected = F.layer_norm(residual, (8,))
        assert not torch.allclose(expected, residual)
    else:
        expected = residual
    torch.testing.assert_close(captured["cross_input"], expected)
    torch.testing.assert_close(captured["attention_input"], captured["adaptive"])
    torch.testing.assert_close(captured["timestep"], timesteps)
    torch.testing.assert_close(captured["cross_timestep"], timesteps)


def test_default_model_loads_legacy_state_dict_and_matches_forecasts():
    legacy = make_model(decoder_tdb_norm="legacy")
    default = make_model()
    legacy_weights = legacy.state_dict()
    assert not any(key.startswith("temporal_post_norm.") for key in legacy_weights)
    default.load_state_dict(legacy_weights, strict=True)
    observations = torch.randn(1, 8, 2)
    timesteps = torch.tensor([7])
    with torch.no_grad():
        torch.testing.assert_close(default.eval()(observations, timesteps), legacy.eval()(observations, timesteps))
