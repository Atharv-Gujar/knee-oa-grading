"""Tests for loss functions and CORN ordinal decoding.

Covers:
  - CORNLoss: loss decreases on a tiny overfit batch
  - corn_predict: hand-made logits produce expected grades
  - corn_predict: cumulative product is applied (not plain sigmoid)
  - ordinal evaluate(): decoded grades are used for early-stopping metric
"""
from __future__ import annotations

import torch
import pytest

from src.losses import CORNLoss, corn_predict


# ---------------------------------------------------------------------------
# corn_predict unit tests
# ---------------------------------------------------------------------------

class TestCornPredict:
    """Verify the cumulative-product decoding rule."""

    def test_all_logits_very_positive_gives_max_grade(self):
        """All rank probs >> 0.5 → grade K-1 = 4."""
        logits = torch.tensor([[10.0, 10.0, 10.0, 10.0]])  # (1, 4)
        pred = corn_predict(logits)
        assert pred.item() == 4

    def test_all_logits_very_negative_gives_grade_zero(self):
        """All rank probs << 0.5 → grade 0."""
        logits = torch.tensor([[-10.0, -10.0, -10.0, -10.0]])
        pred = corn_predict(logits)
        assert pred.item() == 0

    def test_first_logit_negative_stops_chain(self):
        """σ(logit_0) = ~0 → P(y>0) ≈ 0 → grade 0, regardless of later logits.

        This is the key property of cumulative product: once one conditional
        probability is below 0.5, all subsequent P(y>r) also fall below 0.5
        because they are multiplied by a value < 0.5.
        """
        # logit_0 very negative → σ ≈ 0; logits 1-3 very positive → σ ≈ 1
        logits = torch.tensor([[-10.0, 10.0, 10.0, 10.0]])
        pred = corn_predict(logits)
        # With cumprod: P(y>0)≈0, P(y>1)≈0*1=0, P(y>2)≈0, P(y>3)≈0 → grade 0
        assert pred.item() == 0

    def test_plain_sigmoid_would_disagree(self):
        """Confirm that plain sigmoid (without cumprod) gives a different answer,
        so we know the test actually distinguishes the two implementations."""
        logits = torch.tensor([[-10.0, 10.0, 10.0, 10.0]])
        probs_plain = torch.sigmoid(logits)
        grade_plain = (probs_plain > 0.5).sum(dim=1).item()
        grade_corn = corn_predict(logits).item()
        # Plain sigmoid: logits 1-3 all > 0.5 → grade 3
        assert grade_plain == 3
        # CORN cumulative product: grade 0 (chain killed by first logit)
        assert grade_corn == 0

    def test_grade_two_from_hand_logits(self):
        """σ(10)*σ(10) > 0.5, σ(10)*σ(10)*σ(-10) < 0.5 → grade 2."""
        # P(y>0) = σ(10)≈1 > 0.5  ✓
        # P(y>1) = σ(10)*σ(10)≈1  > 0.5  ✓
        # P(y>2) = σ(10)*σ(10)*σ(-10)≈0 < 0.5  ✗
        # P(y>3) ≈0  ✗   → grade = 2
        logits = torch.tensor([[10.0, 10.0, -10.0, 10.0]])
        pred = corn_predict(logits)
        assert pred.item() == 2

    def test_batch_multiple_grades(self):
        """Batch with varied logits produces correct per-sample grades."""
        logits = torch.tensor([
            [10.0, 10.0, 10.0, 10.0],   # grade 4
            [-10.0, -10.0, -10.0, -10.0],  # grade 0
            [10.0, 10.0, -10.0, 10.0],  # grade 2 (chain stops at r=2)
            [-10.0, 10.0, 10.0, 10.0],  # grade 0 (chain stops at r=0)
        ])
        preds = corn_predict(logits)
        expected = torch.tensor([4, 0, 2, 0])
        assert torch.equal(preds, expected), f"Got {preds.tolist()}, expected {expected.tolist()}"


# ---------------------------------------------------------------------------
# CORNLoss unit tests
# ---------------------------------------------------------------------------

class TestCORNLoss:
    """Verify the CORN loss behaves correctly."""

    def test_loss_decreases_on_overfit_batch(self):
        """Loss should decrease when the model overfits a tiny fixed batch.

        Uses a single-sample batch so the signal is unambiguous.
        Runs 50 SGD steps and checks that final loss < initial loss.
        """
        torch.manual_seed(0)
        num_classes = 5
        loss_fn = CORNLoss(num_classes=num_classes)

        # Tiny linear model: input_dim → K-1 outputs
        model = torch.nn.Linear(8, num_classes - 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

        x = torch.randn(4, 8)       # 4 samples
        y = torch.tensor([0, 2, 3, 4])  # ordinal labels

        # Initial loss
        logits0 = model(x)
        loss0 = loss_fn(logits0, y).item()

        for _ in range(100):
            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()

        logits_final = model(x)
        loss_final = loss_fn(logits_final, y).item()

        assert loss_final < loss0, (
            f"Loss did not decrease: initial={loss0:.4f}, final={loss_final:.4f}"
        )

    def test_loss_is_scalar(self):
        """CORNLoss always returns a scalar."""
        loss_fn = CORNLoss(num_classes=5)
        logits = torch.randn(8, 4)
        targets = torch.randint(0, 5, (8,))
        loss = loss_fn(logits, targets)
        assert loss.shape == torch.Size([])

    def test_loss_non_negative(self):
        """BCE-based loss must be ≥ 0."""
        loss_fn = CORNLoss(num_classes=5)
        logits = torch.randn(16, 4)
        targets = torch.randint(0, 5, (16,))
        loss = loss_fn(logits, targets)
        assert loss.item() >= 0.0


# ---------------------------------------------------------------------------
# Integration test: ordinal evaluate() uses decoded grades
# ---------------------------------------------------------------------------

class TestOrdinalEvaluate:
    """Confirm that evaluate() with ordinal=True uses corn_predict decoding,
    not argmax, so the early-stopping metric is based on decoded grades."""

    def test_ordinal_evaluate_uses_corn_predict(self, tmp_path):
        """With ordinal=True, predictions must match corn_predict output.

        Creates a fake DataLoader and a fixed model, runs evaluate() twice
        (ordinal=False and ordinal=True), confirms they differ when the
        model outputs K-1=4 logits arranged so argmax ≠ corn_predict.
        """
        import numpy as np
        from torch.utils.data import DataLoader, TensorDataset
        from src.evaluate import evaluate

        # Fixed logits: [-10, 10, 10, 10] per sample → argmax=3, corn=0
        # (chain killed by first logit)
        B = 8
        logits_fixed = torch.tensor([-10.0, 10.0, 10.0, 10.0]).expand(B, -1)
        labels = torch.zeros(B, dtype=torch.long)  # true grade 0

        class FixedModel(torch.nn.Module):
            def forward(self, x):
                return logits_fixed

        # Wrap in a DataLoader with dict-style batches
        class DictDataset(torch.utils.data.Dataset):
            def __len__(self): return B
            def __getitem__(self, i):
                return {"image": torch.zeros(3, 224, 224), "label": labels[i]}

        loader = DataLoader(DictDataset(), batch_size=B)
        model = FixedModel()
        device = torch.device("cpu")

        results_argmax = evaluate(model, loader, device, ordinal=False)
        results_corn   = evaluate(model, loader, device, ordinal=True)

        # argmax of [-10, 10, 10, 10] = index 3 → grade 3 (misclassified)
        # corn_predict → grade 0 (correct, chain product of σ(-10)*... ≈ 0)
        assert results_argmax["accuracy"] < 1.0, "argmax should misclassify"
        assert results_corn["accuracy"] == pytest.approx(1.0), \
            "corn_predict should correctly decode grade 0"

