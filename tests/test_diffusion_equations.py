import pytest
import torch
from torch import nn

from dbts.diffusion import Diffusion
from dbts.metrics import point


class FixedDenoiser(nn.Module):
    nodes = 2
    dynamic_features = 1
    use_dcl = True

    def forward(self, x, t, dynamic, static):
        return torch.zeros_like(x)

    def dcl_loss(self, clean, dynamic, static, origins):
        return clean.new_tensor(2.0)


@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_reconstruction_and_denoiser_objective(reduction):
    model = Diffusion(
        FixedDenoiser(), steps=4, lambda_time=0.8, lambda_fft=0.4,
        lambda_dcl=0.3, scenario_loss_weight=0.1, reconstruction_reduction=reduction,
    )
    clean = torch.arange(16, dtype=torch.float32).reshape(2, 4, 2) / 10
    conditions = torch.ones(2, 4, 1)
    steps = torch.tensor([0, 2])
    spectrum = torch.fft.fft(clean, dim=1, norm="forward")
    reducer = torch.sum if reduction == "sum" else torch.mean
    time_error = reducer(clean.square(), dim=(1, 2))
    frequency_error = reducer(spectrum.abs().square(), dim=(1, 2))
    expected_rec = (model.weights[steps] * (0.8 * time_error + 0.4 * frequency_error)).mean()

    total, terms = model.loss(clean, dynamic=conditions, t=steps, noise=torch.zeros_like(clean))

    torch.testing.assert_close(terms["weighted_reconstruction"], expected_rec)
    torch.testing.assert_close(terms["denoiser_objective"], expected_rec + 0.3 * 2)
    torch.testing.assert_close(total, terms["denoiser_objective"] + 0.1 * terms["scenario"])


def test_ddpm_posterior_and_step_weights():
    model = Diffusion(FixedDenoiser(), steps=8, lambda_dcl=0)
    alpha = 1 - model.beta
    alpha_bar = alpha.cumprod(0)
    previous = torch.cat((torch.ones(1), alpha_bar[:-1]))
    denominator = 1 - alpha_bar

    torch.testing.assert_close(model.coef0, model.beta * previous.sqrt() / denominator)
    torch.testing.assert_close(model.coeft, alpha.sqrt() * (1 - previous) / denominator)
    torch.testing.assert_close(model.posterior_var, model.beta * (1 - previous) / denominator)
    torch.testing.assert_close(model.weights, model.beta.reciprocal())


def test_wmape_ratio_and_percent_use_same_value():
    metrics = point([1, 3], [0, 2])
    assert metrics["wmape"] == 0.5
    assert metrics["wmape_percent"] == 50.0
    assert point([0, 0], [0, 1])["wmape_percent"] is None
