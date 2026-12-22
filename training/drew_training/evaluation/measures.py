import torch

from ..drawings.check import check
from ..drawings.codec import Rejected, Tokens, decode


def accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Returns the share of rows whose highest logit is at their target subject: top-1 accuracy, from 0 to 1"""
    max_id_per_image = torch.argmax(logits, dim=1)

    return (max_id_per_image == targets).float().mean().item()


def diversity(features: torch.Tensor) -> float:
    """Returns the mean Euclidean distance between every two different rows of one prompt's feature vectors"""
    return torch.pdist(features).mean().item()


def validity(samples: list[Tokens]) -> float:
    """Returns the share of samples that decode and pass the checker, from 0 to 1"""
    valid = 0
    for sample in samples:
        try:
            drawing = decode(sample)
        except Rejected:
            continue
        if check(drawing) is None:
            valid += 1

    return valid / len(samples)


def confident_failures(probs: torch.Tensor, targets: torch.Tensor, count: int) -> list[int]:
    """Returns the rows of up to count wrong guesses, the judge's surest wrong guess first"""
    values, guesses = probs.max(dim=-1)
    failures = torch.where(guesses != targets)[0]
    top = torch.topk(values[failures], min(count, len(failures)))[1]

    return failures[top].tolist()
