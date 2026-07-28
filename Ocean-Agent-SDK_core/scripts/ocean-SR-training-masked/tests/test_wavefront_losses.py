import torch

from trainers.wavefront_losses import (
    DTCWTPhaseLoss,
    PolarizationConsistencyLoss,
    WavefrontCoherenceLoss,
    delayed_linear_warmup,
)


def _structured_target(size=32):
    coordinate = torch.linspace(-1.0, 1.0, size)
    yy, xx = torch.meshgrid(coordinate, coordinate, indexing="ij")
    envelope = torch.exp(-4.0 * (xx.square() + yy.square()))
    return torch.stack(
        (
            envelope * torch.sin(9.0 * xx),
            envelope * torch.cos(7.0 * yy),
            envelope * torch.sin(5.0 * (xx + yy)),
        ),
        dim=0,
    ).unsqueeze(0)


def test_phase_loss_is_zero_for_identity_and_detects_sign_flip():
    target = _structured_target()
    loss = DTCWTPhaseLoss()

    torch.testing.assert_close(
        loss(target, target),
        torch.tensor(0.0),
        atol=1e-5,
        rtol=0,
    )
    assert loss(-target, target) > 0


def test_polarization_loss_is_zero_for_identity_and_detects_reversal():
    target = _structured_target()
    loss = PolarizationConsistencyLoss()

    torch.testing.assert_close(
        loss(target, target),
        torch.tensor(0.0),
        atol=1e-6,
        rtol=0,
    )
    assert loss(-target, target) > 1.0


def test_coherence_loss_is_zero_for_identity_and_detects_shift():
    target = _structured_target()
    loss = WavefrontCoherenceLoss()

    torch.testing.assert_close(
        loss(target, target),
        torch.tensor(0.0),
        atol=1e-7,
        rtol=0,
    )
    assert loss(torch.roll(target, shifts=2, dims=-1), target) > 0


def test_losses_are_quiet_safe_and_keep_backward_graph():
    target = torch.zeros(1, 3, 32, 32)
    prediction = torch.zeros_like(target, requires_grad=True)
    losses = [
        DTCWTPhaseLoss()(prediction, target),
        WavefrontCoherenceLoss()(prediction, target),
        PolarizationConsistencyLoss()(prediction, target),
    ]

    assert all(torch.isfinite(value) for value in losses)
    sum(losses).backward()
    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()


def test_each_nonzero_loss_has_finite_prediction_gradients():
    target = _structured_target()
    predictions = [
        (-target).clone().requires_grad_(True),
        torch.roll(target, shifts=2, dims=-1).clone().requires_grad_(True),
        (-target).clone().requires_grad_(True),
    ]
    modules = [
        DTCWTPhaseLoss(),
        WavefrontCoherenceLoss(),
        PolarizationConsistencyLoss(),
    ]

    for module, prediction in zip(modules, predictions):
        value = module(prediction, target)
        assert value > 0
        value.backward()
        assert prediction.grad is not None
        assert torch.isfinite(prediction.grad).all()


def test_delayed_linear_warmup_boundaries():
    assert delayed_linear_warmup(4, delay=5, duration=15) == 0.0
    assert delayed_linear_warmup(5, delay=5, duration=15) == 1.0 / 15.0
    assert delayed_linear_warmup(19, delay=5, duration=15) == 1.0
    assert delayed_linear_warmup(100, delay=5, duration=15) == 1.0
