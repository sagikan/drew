import numpy as np
import pytest
import torch
from torch.nn import functional as F

from drew_training.drawings.drawing import GRID_SIZE
from drew_training.drawings.raster import rasterize
from drew_training.evaluation.judge import Judge

SUBJECTS = 5
BATCH = 3
SEED = 0
# Feature size for each grid size: 128 channels times the side left after three halvings, squared
FEATURES = {GRID_SIZE: 128 * 4 * 4, 8: 128 * 1 * 1, 20: 128 * 2 * 2}
TINY = 8
STEPS = 60
LR = 1e-2


def to_images(drawings: list, size: int) -> torch.Tensor:
    """Returns drawings as the judge's input: float images shaped (batch size, 1, size, size)"""
    return torch.from_numpy(np.stack([rasterize(drawing, size) for drawing in drawings])).float().unsqueeze(1)


def random_images(count: int, size: int) -> torch.Tensor:
    """Returns count seeded images of random ink, shaped (count, 1, size, size)"""
    generator = torch.Generator().manual_seed(SEED)

    return torch.randint(0, 2, (count, 1, size, size), generator=generator).float()


class TestJudge:
    @pytest.mark.parametrize("size", FEATURES)
    def test_returns_logits_shaped_batch_by_subjects(self, size):
        judge = Judge(SUBJECTS, size)
        logits = judge(random_images(BATCH, size))

        assert logits.shape == (BATCH, SUBJECTS)

    @pytest.mark.parametrize(("size", "features"), FEATURES.items())
    def test_returns_one_feature_vector_per_image(self, size, features):
        judge = Judge(SUBJECTS, size)
        vectors = judge.features(random_images(BATCH, size))

        assert vectors.shape == (BATCH, features)

    def test_scores_an_image_alone_as_it_does_in_a_batch(self):
        torch.manual_seed(SEED)
        judge = Judge(SUBJECTS).eval()
        images = random_images(BATCH, GRID_SIZE)
        batched = judge(images)
        alone = torch.cat([judge(images[i : i + 1]) for i in range(BATCH)])

        assert torch.allclose(alone, batched, atol=1e-5)

    def test_learns_to_tell_two_tiny_subjects_apart(self):
        torch.manual_seed(SEED)
        horizontal = [[[(0, i), (TINY - 1, i)]] for i in range(TINY)]
        vertical = [[[(i, 0), (i, TINY - 1)]] for i in range(TINY)]
        images = to_images(horizontal + vertical, TINY)
        targets = torch.tensor([0] * TINY + [1] * TINY)
        judge = Judge(2, TINY)
        optimizer = torch.optim.Adam(judge.parameters(), lr=LR)
        for _ in range(STEPS):
            optimizer.zero_grad()
            F.cross_entropy(judge(images), targets).backward()
            optimizer.step()
        guesses = judge.eval()(images).argmax(dim=-1)

        assert torch.equal(guesses, targets)
