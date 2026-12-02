"""Adversarial attack wrappers using Torchattacks on [0, 1] pixel-space inputs."""

from __future__ import annotations

from typing import Literal

import torch
import torchattacks
from torch import nn

AttackName = Literal["fgsm", "pgd", "pgd_strong"]

DEFAULT_EPSILONS_255: tuple[int, ...] = (1, 2, 4, 8)
EVAL_PGD_STEPS: int = 20
DEMO_MAX_PGD_STEPS: int = 10
STRONG_PGD_STEPS: int = 50
STRONG_PGD_RESTARTS: int = 3

WEAK_ATTACK_NOTE: str = (
    "Single-step FGSM and un-restarted few-step attacks can get stuck on flat or "
    "curved loss surfaces (gradient masking), making an adversarially trained model "
    "look stronger than it truly is. Running 50-step PGD with multiple random restarts "
    "provides a stricter sanity check (note: Torchattacks AutoAttack uses targeted DLR "
    "loss requiring >=4 classes and raises an IndexError on 2-class PneumoniaMNIST)."
)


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
        attack_name: "fgsm", "pgd", or "pgd_strong" (case-insensitive).
        eps_255: L-infinity perturbation budget in 1/255 units (e.g. 1, 2, 4, 8).
        steps: Number of PGD steps (ignored for FGSM).
        alpha_255: Optional PGD step size in 1/255 units; defaults to eps_255 / 4
            for standard PGD and eps_255 / 10 for pgd_strong.
        random_start: Whether PGD starts from a uniform random point inside the ball.
        for_demo: If True, caps PGD steps at DEMO_MAX_PGD_STEPS (10) for CPU latency.
    """
    model.eval()
    name = attack_name.strip().lower()
    eps = eps_255_to_float(eps_255)

    if name == "fgsm":
        return torchattacks.FGSM(model, eps=eps)

    if name in {"pgd", "pgd_strong"}:
        default_steps = STRONG_PGD_STEPS if name == "pgd_strong" else steps
        effective_steps = (
            min(int(default_steps), DEMO_MAX_PGD_STEPS) if for_demo else int(default_steps)
        )
        if effective_steps < 1:
            raise ValueError(f"PGD steps must be >= 1, got {effective_steps}.")
        default_alpha = (eps / 10.0) if name == "pgd_strong" else (eps / 4.0)
        alpha = default_alpha if alpha_255 is None else eps_255_to_float(alpha_255)
        return torchattacks.PGD(
            model,
            eps=eps,
            alpha=alpha,
            steps=effective_steps,
            random_start=random_start,
        )

    raise ValueError(
        f"Unsupported attack '{attack_name}'. Expected 'fgsm', 'pgd', or 'pgd_strong'."
    )


def project_linf_box(
    adv_images: torch.Tensor,
    clean_images: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Project adversarial images back onto the L-inf ball and valid [0, 1] range."""
    delta = torch.clamp(adv_images - clean_images, min=-eps, max=eps)
    return torch.clamp(clean_images + delta, min=0.0, max=1.0)


def generate_strong_pgd_restarts(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    eps_255: float,
    steps: int = STRONG_PGD_STEPS,
    restarts: int = STRONG_PGD_RESTARTS,
) -> torch.Tensor:
    """Run multi-restart 50-step PGD and keep the highest-loss adversarial sample per input."""
    model.eval()
    clean = torch.clamp(images.detach(), min=0.0, max=1.0)
    if eps_255 == 0:
        return clean.clone()

    if restarts < 1:
        raise ValueError(f"restarts must be >= 1, got {restarts}.")

    eps = eps_255_to_float(eps_255)
    labels_long = labels.detach().long()
    criterion = nn.CrossEntropyLoss(reduction="none")

    best_adv = clean.clone()
    best_loss = torch.full(
        (clean.size(0),), float("-inf"), device=clean.device, dtype=torch.float32
    )

    for _ in range(restarts):
        attacker = build_attack(
            model=model,
            attack_name="pgd_strong",
            eps_255=eps_255,
            steps=steps,
            random_start=True,
            for_demo=False,
        )
        model.eval()
        candidate = project_linf_box(attacker(clean, labels_long).detach(), clean, eps=eps)
        with torch.no_grad():
            loss = criterion(model(candidate), labels_long)
        improved = loss > best_loss
        if improved.any():
            best_loss = torch.where(improved, loss, best_loss)
            best_adv[improved] = candidate[improved]

    return best_adv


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
    restarts: int = STRONG_PGD_RESTARTS,
) -> torch.Tensor:
    """Generate L-inf adversarial examples in [0, 1] with the model in eval() mode."""
    model.eval()
    clean = torch.clamp(images.detach(), min=0.0, max=1.0)
    if eps_255 == 0:
        return clean.clone()

    name = attack_name.strip().lower()
    if name == "pgd_strong" and not for_demo:
        return generate_strong_pgd_restarts(
            model=model,
            images=clean,
            labels=labels,
            eps_255=eps_255,
            steps=steps if steps != EVAL_PGD_STEPS else STRONG_PGD_STEPS,
            restarts=restarts,
        )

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
