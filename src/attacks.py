"""Adversarial attack wrappers using Torchattacks on [0, 1] pixel-space inputs."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torchattacks

AttackName = Literal["fgsm", "pgd"]

DEFAULT_EPSILONS_255: tuple[int, ...] = (1, 2, 4, 8)
EVAL_PGD_STEPS: int = 20
DEMO_MAX_PGD_STEPS: int = 10


def eps_255_to_float(eps_255: float) -> float:
    """Convert an L-infinity epsilon expressed in /255 units to [0, 1] scale."""
    if eps_255 < 0:
        raise ValueError(f"eps_255 must be non-negative, got {eps_255}.")
    return float(eps_255) / 255.0


def build_attack(
    model: nn.Module,
    attack_name: str,
    eps_255: float,
    steps: int = EVAL_PGD_STEPS,
    alpha_255: float | None = None,
    random_start: bool = True,
    for_demo: bool = False,
) -> torchattacks.Attack:
    """Construct a Torchattacks FGSM or PGD attacker with model forced to eval().

    Args:
        model: Classifier accepting [0, 1] input tensors.
        attack_name: "fgsm" or "pgd" (case-insensitive).
        eps_255: L-infinity perturbation budget in 1/255 units (e.g. 1, 2, 4, 8).
        steps: Number of PGD steps (ignored for FGSM).
        alpha_255: Optional PGD step size in 1/255 units; defaults to eps_255 / 4.
        random_start: Whether PGD starts from a uniform random point inside the ball.
        for_demo: If True, caps PGD steps at DEMO_MAX_PGD_STEPS (10) for CPU latency.
    """
    model.eval()
    name = attack_name.strip().lower()
    eps = eps_255_to_float(eps_255)

    if name == "fgsm":
        return torchattacks.FGSM(model, eps=eps)

    if name == "pgd":
        effective_steps = min(int(steps), DEMO_MAX_PGD_STEPS) if for_demo else int(steps)
        if effective_steps < 1:
            raise ValueError(f"PGD steps must be >= 1, got {effective_steps}.")
        alpha = (eps / 4.0) if alpha_255 is None else eps_255_to_float(alpha_255)
        return torchattacks.PGD(
            model,
            eps=eps,
            alpha=alpha,
            steps=effective_steps,
            random_start=random_start,
        )

    raise ValueError(f"Unsupported attack '{attack_name}'. Expected 'fgsm' or 'pgd'.")


def project_linf_box(
    adv_images: torch.Tensor,
    clean_images: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Project adversarial images back onto the L-inf ball and valid [0, 1] range."""
    delta = torch.clamp(adv_images - clean_images, min=-eps, max=eps)
    return torch.clamp(clean_images + delta, min=0.0, max=1.0)


def generate_adversarial_examples(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    attack_name: str,
    eps_255: float,
    steps: int = EVAL_PGD_STEPS,
    alpha_255: float | None = None,
    random_start: bool = True,
    for_demo: bool = False,
) -> torch.Tensor:
    """Generate L-inf adversarial examples in [0, 1] with the model in eval() mode."""
    model.eval()
    clean = torch.clamp(images.detach(), min=0.0, max=1.0)
    if eps_255 == 0:
        return clean.clone()

    attacker = build_attack(
        model=model,
        attack_name=attack_name,
        eps_255=eps_255,
        steps=steps,
        alpha_255=alpha_255,
        random_start=random_start,
        for_demo=for_demo,
    )
    # Re-assert eval() right before crafting so BatchNorm/Dropout stay deterministic.
    model.eval()
    adv = attacker(clean, labels.detach().long())
    return project_linf_box(adv.detach(), clean, eps=eps_255_to_float(eps_255))
