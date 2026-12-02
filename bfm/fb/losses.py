"""Successor-measure TD estimator, matching Meta Motivo's basic FB update.

Rows are transitions i; columns are their next states j. Only i=j is the
immediate successor. Off-diagonal columns are independent replay references.
"""
import math

import torch


def reduce_forward(predictions, pessimism):
    if predictions.shape[0] == 1:
        if pessimism != 0:
            raise ValueError("Single Forward Network requires zero ensemble pessimism")
        return predictions[0]
    if predictions.shape[0] != 2:
        raise ValueError("Expected one or two Forward Networks")
    # Keep the original twin reduction, including its arithmetic order.
    return predictions.mean(0) - pessimism * (predictions[0] - predictions[1]).abs()


def q_values(forwards, z):
    """Task-conditioned Q from [ensemble, batch, latent] predictions."""
    if forwards.ndim != 3 or forwards.shape[0] not in (1, 2) or z.shape != forwards.shape[1:]:
        raise ValueError("Q values require [E,N,D] forwards and [N,D] latents for E in {1,2}")
    values = (forwards * z.unsqueeze(0)).sum(-1)
    # Direct minimum avoids cancellation in the equivalent mean-minus-disagreement formula.
    return values[0] if len(values) == 1 else torch.minimum(values[0], values[1])


def fb_loss(forwards, backwards, target_forwards, target_backwards, discount, *, ortho_coef=1., pessimism=0.):
    if (backwards.ndim != 2 or len(backwards) < 2 or forwards.ndim != 3
            or forwards.shape[0] not in (1, 2) or forwards.shape[1:] != backwards.shape
            or target_forwards.shape != forwards.shape or target_backwards.shape != backwards.shape
            or discount.shape != (len(backwards), 1)):
        raise ValueError("FB requires matching online/target [E,N,D] forwards, [N,D] backwards, [N,1] discounts, E in {1,2} and N>=2")
    if not math.isfinite(pessimism):
        raise ValueError("FB ensemble pessimism must be finite")
    n = len(backwards)
    off = ~torch.eye(n, dtype=torch.bool, device=backwards.device)
    with torch.no_grad():
        target = reduce_forward(target_forwards @ target_backwards.T, pessimism)
        bootstrap = discount * target
    matrices = forwards @ backwards.T
    residual = matrices - bootstrap.unsqueeze(0)
    # Sum the per-head TD contributions. Backward orthogonality is applied once.
    off_diagonal = 0.5 * residual[:, off].square().sum(0).mean()
    # Subtracting detached target diagonals changes the scalar diagnostic only,
    # not the immediate-transition gradient -sum_k mean_i F_k(i)^T B(i).
    diagonal = -residual.diagonal(dim1=-2, dim2=-1).sum(0).mean()
    gram = backwards @ backwards.T
    orthogonality = 0.5 * gram[off].square().mean() - gram.diag().mean()
    td = off_diagonal + diagonal
    return td + ortho_coef * orthogonality, {
        "fb_td_loss": td, "fb_off_diagonal_loss": off_diagonal,
        "fb_diagonal_loss": diagonal, "backward_orthogonality_loss": orthogonality,
    }


def actor_loss(forwards, z):
    return -q_values(forwards, z).mean()
