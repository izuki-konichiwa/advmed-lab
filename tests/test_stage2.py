"""Stage 2 unit tests for FGSM/PGD attacks, bounds, probabilities, and eval() mode."""

from __future__ import annotations

import pytest
import torch

from src.attacks import (
    DEMO_MAX_PGD_STEPS,
    build_attack,
    eps_255_to_float,
    generate_adversarial_examples,
)
from src.models import build_resnet18_1ch
from src.utils import set_seed


@pytest.mark.parametrize("attack_name", ["fgsm", "pgd"])
@pytest.mark.parametrize("eps_255", [1, 2, 4, 8])
def test_attack_perturbation_and_pixel_bounds(attack_name: str, eps_255: int) -> None:
    """Perturbation must stay within epsilon and pixels must stay inside [0, 1]."""
    set_seed(42)
    model = build_resnet18_1ch().eval()

    # Include extreme 0.0 and 1.0 edge pixels to test box clamping.
    images = torch.rand(4, 1, 28, 28)
    images[0, :, 0, 0] = 0.0
    images[0, :, 0, 1] = 1.0
    labels = torch.tensor([0, 1, 0, 1], dtype=torch.long)

    adv = generate_adversarial_examples(
        model=model,
        images=images,
        labels=labels,
        attack_name=attack_name,
        eps_255=eps_255,
        steps=5,
    )

    eps_float = eps_255_to_float(eps_255)
    linf = float((adv - images).abs().max().item())
    assert linf <= eps_float + 1e-6
    assert float(adv.min().item()) >= 0.0
    assert float(adv.max().item()) <= 1.0

    with torch.no_grad():
        probs = torch.softmax(model(adv), dim=1)
    assert probs.shape == (4, 2)
    assert torch.allclose(probs.sum(dim=1), torch.ones(4), atol=1e-5)
    assert bool((probs >= 0.0).all() and (probs <= 1.0).all())


@pytest.mark.parametrize("attack_name", ["fgsm", "pgd"])
def test_model_is_in_eval_mode_during_attack(attack_name: str) -> None:
    """Even if caller passes a model in .train(), attacking must run in eval() mode."""
    set_seed(7)
    model = build_resnet18_1ch()
    model.train()  # Intentionally start in train mode.

    observed_training_states: list[bool] = []
    handle = model.backbone.bn1.register_forward_hook(
        lambda mod, _inp, _out: observed_training_states.append(mod.training)
    )

    try:
        images = torch.rand(2, 1, 28, 28)
        labels = torch.tensor([0, 1], dtype=torch.long)
        _ = generate_adversarial_examples(
            model=model,
            images=images,
            labels=labels,
            attack_name=attack_name,
            eps_255=4,
            steps=3,
        )
    finally:
        handle.remove()

    assert len(observed_training_states) > 0
    assert all(state is False for state in observed_training_states)
    assert model.training is False


def test_zero_epsilon_returns_identical_images() -> None:
    """Epsilon 0 should produce zero perturbation."""
    model = build_resnet18_1ch().eval()
    images = torch.rand(2, 1, 28, 28)
    labels = torch.tensor([0, 1], dtype=torch.long)
    adv = generate_adversarial_examples(model, images, labels, "pgd", eps_255=0)
    assert torch.equal(adv, images)


def test_demo_mode_caps_pgd_steps() -> None:
    """Live demo mode must cap PGD steps at DEMO_MAX_PGD_STEPS (10)."""
    model = build_resnet18_1ch().eval()
    attacker = build_attack(model, "pgd", eps_255=4, steps=50, for_demo=True)
    assert attacker.steps == DEMO_MAX_PGD_STEPS
