"""
evaluate.py — PyTorch knowledge assessment
==========================================
Fill in each function below, then run:  python evaluate.py
Results are saved to scores.json with a timestamp.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import json, math, time
from datetime import datetime

# ══════════════════════════════════════════════════════════════════════════════
# PART 1 — CODING CHALLENGES  (10 points)
# Implement each function. Do not import answers from your notebooks.
# ══════════════════════════════════════════════════════════════════════════════

def ch1_softmax(x: torch.Tensor) -> torch.Tensor:
    """Return softmax of 1D tensor x. No F.softmax allowed."""
    # YOUR CODE HERE
    sum = 0
    for num in x:
        sum += num
    
    for i in range(len(x)):
        x[i] = i / sum

    return x
    
    raise NotImplementedError


def ch2_normalize(X: torch.Tensor) -> torch.Tensor:
    """Z-score normalize X along dim=0 (per column). Return same shape."""
    # YOUR CODE HERE
    raise NotImplementedError


def ch3_mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error loss. Return a scalar tensor."""
    # YOUR CODE HERE
    raise NotImplementedError


def ch4_cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Cross-entropy loss from scratch. No F.cross_entropy allowed.
    logits: (N, C), labels: (N,) integer class indices. Return scalar."""
    # YOUR CODE HERE
    raise NotImplementedError


class ch5_MLP(nn.Module):
    """3-layer MLP: in_features → 64 → 32 → out_features, ReLU activations."""
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        # YOUR CODE HERE

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # YOUR CODE HERE
        raise NotImplementedError


def ch6_training_step(model, optimizer, X, y, criterion):
    """Run one training step. Return the loss value as a Python float."""
    # YOUR CODE HERE — zero_grad, forward, loss, backward, step
    raise NotImplementedError


def ch7_count_params(model: nn.Module) -> int:
    """Return total number of trainable parameters in model."""
    # YOUR CODE HERE
    raise NotImplementedError


def ch8_causal_mask(T: int) -> torch.Tensor:
    """Return a (T, T) lower-triangular boolean mask for causal attention."""
    # YOUR CODE HERE
    raise NotImplementedError


def ch9_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """Scaled dot-product attention. Q/K/V shape: (B, T, d).
    Returns (B, T, d)."""
    # YOUR CODE HERE
    raise NotImplementedError


class ch10_ResidualBlock(nn.Module):
    """Linear residual block: output = LayerNorm(x + Linear→ReLU→Linear(x))"""
    def __init__(self, dim: int):
        super().__init__()
        # YOUR CODE HERE

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # YOUR CODE HERE
        raise NotImplementedError


# ══════════════════════════════════════════════════════════════════════════════
# PART 2 — MULTIPLE CHOICE  (5 points)
# Edit the ANSWERS dict — keys are question numbers, values are 'a','b','c','d'
# ══════════════════════════════════════════════════════════════════════════════

ANSWERS = {
    1: None,   # replace None with 'a', 'b', 'c', or 'd'
    2: None,
    3: None,
    4: None,
    5: None,
}

QUESTIONS = {
    1: {
        "q": "You call model(x) during validation. What two things must you do?",
        "a": "model.eval() only",
        "b": "torch.no_grad() only",
        "c": "model.eval() AND torch.no_grad()",
        "d": "Neither — they only matter during training",
        "answer": "c",
        "explain": "eval() disables dropout & uses BN running stats. no_grad() skips graph building (memory). Both are needed."
    },
    2: {
        "q": "Why does optimizer.zero_grad() come BEFORE loss.backward()?",
        "a": "It clears the loss value so backward starts fresh",
        "b": "Gradients accumulate by default — not zeroing gives wrong updates",
        "c": "It resets the learning rate",
        "d": "It doesn't matter — order is irrelevant",
        "answer": "b",
        "explain": "PyTorch adds gradients to .grad each backward call. If you don't zero, grad from this batch adds to last batch's grad."
    },
    3: {
        "q": "For a Transformer model, which normalization should you use and why?",
        "a": "BatchNorm2d — standard for all neural nets",
        "b": "BatchNorm1d — works on sequence data",
        "c": "LayerNorm — normalizes per sample, independent of batch size",
        "d": "No normalization — Transformers are stable without it",
        "answer": "c",
        "explain": "LayerNorm normalizes per-token across features. BatchNorm depends on batch statistics — bad for variable-length sequences and small batches."
    },
    4: {
        "q": "What is the time complexity of self-attention for a sequence of length T?",
        "a": "O(T)",
        "b": "O(T log T)",
        "c": "O(T²·d)",
        "d": "O(T³)",
        "answer": "c",
        "explain": "Computing QKᵀ is (T×d)·(d×T) = O(T²·d). The T² is why long sequences are expensive."
    },
    5: {
        "q": "What is the key difference between Adam and AdamW?",
        "a": "AdamW uses a different momentum formula",
        "b": "AdamW applies weight decay directly to weights, not through the gradient",
        "c": "AdamW has a higher default learning rate",
        "d": "There is no practical difference",
        "answer": "b",
        "explain": "Adam naively adds λw to the gradient before the adaptive scaling, making effective weight decay vary by parameter. AdamW decouples it: w -= lr*(adam_update) + lr*λ*w."
    },
}

# ══════════════════════════════════════════════════════════════════════════════
# GRADER — do not edit below this line
# ══════════════════════════════════════════════════════════════════════════════

def grade():
    coding_results = {}
    mc_results     = {}
    errors         = {}

    print("\n" + "="*60)
    print("  PyTorch Assessment")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("="*60)

    # ── Coding challenges ──────────────────────────────────────────
    print("\n── Part 1: Coding Challenges ──\n")

    def run(name, fn):
        try:
            fn()
            coding_results[name] = True
            print(f"  ✓  {name}")
        except NotImplementedError:
            coding_results[name] = False
            errors[name] = "not implemented"
            print(f"  ✗  {name}  (not implemented)")
        except AssertionError as e:
            coding_results[name] = False
            errors[name] = str(e)
            print(f"  ✗  {name}  — {e}")
        except Exception as e:
            coding_results[name] = False
            errors[name] = str(e)
            print(f"  ✗  {name}  — {type(e).__name__}: {e}")

    def test_ch1():
        x   = torch.tensor([2.0, 1.0, 0.1, -1.0])
        out = ch1_softmax(x)
        ref = F.softmax(x, dim=0)
        assert out.shape == x.shape
        assert out.allclose(ref, atol=1e-4), f"got {out}, expected {ref}"
        assert abs(out.sum().item() - 1.0) < 1e-5

    def test_ch2():
        torch.manual_seed(0)
        X   = torch.randn(100, 4) * 5 + 3
        out = ch2_normalize(X)
        assert out.shape == X.shape
        assert out.mean(dim=0).abs().max() < 1e-4
        assert (out.std(dim=0) - 1).abs().max() < 0.02

    def test_ch3():
        torch.manual_seed(0)
        p, t = torch.randn(8, 1), torch.randn(8, 1)
        out  = ch3_mse_loss(p, t)
        ref  = F.mse_loss(p, t)
        assert out.allclose(ref, atol=1e-5), f"got {out.item():.4f}, expected {ref.item():.4f}"

    def test_ch4():
        torch.manual_seed(42)
        logits = torch.randn(32, 10)
        labels = torch.randint(0, 10, (32,))
        out    = ch4_cross_entropy(logits, labels)
        ref    = F.cross_entropy(logits, labels)
        assert out.allclose(ref, atol=1e-4), f"got {out.item():.4f}, expected {ref.item():.4f}"

    def test_ch5():
        m   = ch5_MLP(in_features=16, out_features=5)
        x   = torch.randn(8, 16)
        out = m(x)
        assert out.shape == (8, 5), f"expected (8,5), got {out.shape}"
        expected = 16*64+64 + 64*32+32 + 32*5+5
        got      = sum(p.numel() for p in m.parameters())
        assert got == expected, f"wrong param count: {got} (expected {expected})"

    def test_ch6():
        model     = nn.Linear(4, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        X, y      = torch.randn(16, 4), torch.randint(0, 2, (16,))
        loss_val  = ch6_training_step(model, optimizer, X, y, nn.CrossEntropyLoss())
        assert isinstance(loss_val, float), f"must return Python float, got {type(loss_val)}"
        assert loss_val > 0

    def test_ch7():
        m     = nn.Sequential(nn.Linear(4, 8), nn.Linear(8, 2))
        count = ch7_count_params(m)
        ref   = 4*8+8 + 8*2+2
        assert count == ref, f"expected {ref}, got {count}"

    def test_ch8():
        mask = ch8_causal_mask(5)
        assert mask.shape == (5, 5)
        ref  = torch.tril(torch.ones(5, 5))
        assert mask.float().allclose(ref), "must be lower-triangular"

    def test_ch9():
        torch.manual_seed(0)
        B, T, d = 2, 6, 16
        Q = K = V = torch.randn(B, T, d)
        out   = ch9_attention(Q, K, V)
        ref   = F.scaled_dot_product_attention(Q, K, V)
        assert out.shape == (B, T, d)
        assert out.allclose(ref, atol=1e-4), f"max diff: {(out-ref).abs().max():.6f}"

    def test_ch10():
        block = ch10_ResidualBlock(32)
        x     = torch.randn(4, 32)
        out   = block(x)
        assert out.shape == (4, 32)
        # residual: output should differ from input but not drastically
        assert not out.allclose(x), "residual block shouldn't be identity"
        # gradients must flow
        out.sum().backward()
        for p in block.parameters():
            assert p.grad is not None, f"no grad for {p.shape}"

    tests = [
        ("ch1 softmax",         test_ch1),
        ("ch2 normalize",       test_ch2),
        ("ch3 mse_loss",        test_ch3),
        ("ch4 cross_entropy",   test_ch4),
        ("ch5 MLP",             test_ch5),
        ("ch6 training_step",   test_ch6),
        ("ch7 count_params",    test_ch7),
        ("ch8 causal_mask",     test_ch8),
        ("ch9 attention",       test_ch9),
        ("ch10 ResidualBlock",  test_ch10),
    ]
    for name, fn in tests:
        run(name, fn)

    coding_score = sum(coding_results.values())

    # ── Multiple choice ────────────────────────────────────────────
    print("\n── Part 2: Multiple Choice ──\n")
    for qnum, info in QUESTIONS.items():
        user_ans = ANSWERS.get(qnum)
        correct  = info["answer"]
        if user_ans is None:
            mc_results[qnum] = False
            print(f"  ✗  Q{qnum}: not answered")
        elif user_ans.lower() == correct:
            mc_results[qnum] = True
            print(f"  ✓  Q{qnum}: correct")
        else:
            mc_results[qnum] = False
            print(f"  ✗  Q{qnum}: you answered ({user_ans}), correct is ({correct})")
            print(f"       {info['explain']}")

    mc_score = sum(mc_results.values())

    # ── Summary ───────────────────────────────────────────────────
    total = coding_score + mc_score
    out_of = len(tests) + len(QUESTIONS)
    pct    = 100 * total / out_of

    print(f"\n{'='*60}")
    print(f"  Score: {total}/{out_of}  ({pct:.0f}%)")
    print(f"  Coding: {coding_score}/{len(tests)}   MC: {mc_score}/{len(QUESTIONS)}")
    print(f"{'='*60}\n")

    if errors:
        print("Errors to fix:")
        for k, v in errors.items():
            print(f"  {k}: {v}")
        print()

    # ── Save to JSON ──────────────────────────────────────────────
    record = {
        "timestamp": datetime.now().isoformat(),
        "score":     total,
        "out_of":    out_of,
        "pct":       round(pct, 1),
        "coding":    {k: v for k, v in coding_results.items()},
        "mc":        {str(k): v for k, v in mc_results.items()},
        "errors":    errors,
    }

    scores_path = __file__.replace("evaluate.py", "scores.json")
    try:
        with open(scores_path) as f:
            history = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        history = []

    history.append(record)

    with open(scores_path, "w") as f:
        json.dump(history, f, indent=2)

    print(f"Saved to scores.json  (attempt #{len(history)})")

    # ── Progress vs last attempt ──────────────────────────────────
    if len(history) > 1:
        prev = history[-2]
        diff = total - prev["score"]
        sign = "+" if diff >= 0 else ""
        print(f"vs last attempt: {sign}{diff} points  ({prev['pct']}% → {pct:.0f}%)\n")


if __name__ == "__main__":
    grade()
