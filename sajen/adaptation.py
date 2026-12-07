"""Four-source adaptation objective components, independent of the REVE model loader.

The caller supplies class-balanced, differentiable means for each session of
one external participant. Backpropagate and step the optimizer before passing
detached classification risks to update(); the next visit uses the new weights.
"""
import math


class SessionRisk:
    """Maintain one adversarial distribution per dataset and participant."""

    def __init__(self, eta=0.01, ema=0.9, fraction=0.25):
        self.eta, self.ema, self.fraction = eta, ema, fraction
        self.groups = {}

    def weights(self, group, sessions):
        sessions = tuple(sessions)
        if not sessions or len(set(sessions)) != len(sessions):
            raise ValueError("Expected unique, ordered session IDs")
        state = self.groups.setdefault(group, {"sessions": sessions, "logq": [0.0]*len(sessions), "risk": None})
        if state["sessions"] != sessions:
            raise ValueError("Session order changed")
        relative = [math.exp(v) for v in state["logq"]]
        return {s: (1-self.fraction)/len(sessions) + self.fraction*q/sum(relative)
                for s, q in zip(sessions, relative, strict=True)}

    def update(self, group, classification_risks):
        state = self.groups[group]
        values = [float(classification_risks[s]) for s in state["sessions"]]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Session risks must be finite")
        if state["risk"] is not None:
            values = [self.ema*prior + (1-self.ema)*now
                      for prior, now in zip(state["risk"], values, strict=True)]
        logq = [q + self.eta*r for q, r in zip(state["logq"], values, strict=True)]
        maximum = max(logq)
        state.update(logq=[q-maximum for q in logq], risk=values)


def subject_objective(risk, group, classification, reconstruction, mask_weight=0.1):
    """Weight classification by session risk; average reconstruction uniformly."""
    sessions = tuple(sorted(classification))
    if set(sessions) != set(reconstruction):
        raise ValueError("Classification and reconstruction must cover the same sessions")
    weights = risk.weights(group, sessions)
    return sum(weights[s]*classification[s] for s in sessions) + (
        mask_weight * sum(reconstruction.values()) / len(sessions)
    )


def masked_token_mse(prediction, patch_embedding, targets):
    """Per-trial masked MSE against detached, layer-normalized patch embeddings.

    The encoder input must already hide target patches and overlapping
    same-channel neighbours. Only target positions contribute to the loss.
    """
    from torch.nn import functional as F

    expected = F.layer_norm(patch_embedding.detach().float(), (patch_embedding.shape[-1],))
    error = (prediction.float() - expected).square().mean(-1)
    return (error * targets).sum(1) / targets.sum(1)
