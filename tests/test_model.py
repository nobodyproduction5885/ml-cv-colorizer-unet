"""Evidence that the shipped UNet performs real CPU computation."""

from __future__ import annotations

import pytest
import torch

from model_parts.unet import GrayToColorUNet, count_trainable_parameters


def test_forward_shape_range_and_non_identity() -> None:
    torch.manual_seed(10)
    model = GrayToColorUNet(base_features=4).cpu()
    grayscale = torch.linspace(0.0, 1.0, 2 * 17 * 19).reshape(2, 1, 17, 19)

    output = model(grayscale)

    assert output.shape == (2, 3, 17, 19)
    assert float(output.detach().min()) >= 0.0
    assert float(output.detach().max()) <= 1.0
    assert not torch.allclose(output, grayscale.repeat(1, 3, 1, 1))


def test_cpu_backward_populates_parameter_gradients() -> None:
    torch.manual_seed(11)
    model = GrayToColorUNet(base_features=4).cpu()
    grayscale = torch.rand(2, 1, 16, 16)
    target = torch.rand(2, 3, 16, 16)

    loss = torch.nn.functional.mse_loss(model(grayscale), target)
    loss.backward()

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    gradients = [parameter.grad for parameter in trainable]
    assert trainable
    assert all(gradient is not None for gradient in gradients)
    assert any(
        gradient is not None and torch.count_nonzero(gradient).item() > 0 for gradient in gradients
    )


def test_fixed_initialization_and_input_are_deterministic() -> None:
    grayscale = torch.linspace(0.0, 1.0, 64).reshape(1, 1, 8, 8)
    torch.manual_seed(99)
    first = GrayToColorUNet(base_features=4).eval()
    first_output = first(grayscale)

    torch.manual_seed(99)
    second = GrayToColorUNet(base_features=4).eval()
    second_output = second(grayscale)

    torch.testing.assert_close(first_output, second_output, rtol=0.0, atol=0.0)


def test_parameter_count_reporting() -> None:
    model = GrayToColorUNet(base_features=4)
    reported = count_trainable_parameters(model)
    direct = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    assert reported == direct == 30_479


@pytest.mark.parametrize(
    "invalid",
    [
        torch.rand(1, 8, 8),
        torch.rand(1, 2, 8, 8),
    ],
)
def test_invalid_input_shape_has_clear_error(invalid: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="Expected input"):
        GrayToColorUNet(base_features=2)(invalid)


def test_non_floating_input_has_clear_error() -> None:
    with pytest.raises(TypeError, match="floating-point"):
        GrayToColorUNet(base_features=2)(torch.ones(1, 1, 8, 8, dtype=torch.uint8))
