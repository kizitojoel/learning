"""Run this once to generate all .ipynb files."""
import nbformat as nbf
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def nb(*cells):
    n = nbf.v4.new_notebook()
    n.cells = list(cells)
    return n


def md(src):
    return nbf.v4.new_markdown_cell(src)


def code(src):
    return nbf.v4.new_code_cell(src)


def todo(hint=""):
    body = "# YOUR CODE HERE"
    if hint:
        body += f"\n# Hint: {hint}"
    return nbf.v4.new_code_cell(body)


# ══════════════════════════════════════════════════════════════════════════════
# NOTEBOOK 1 — Tensors & Shapes
# ══════════════════════════════════════════════════════════════════════════════
nb1 = nb(
    md("# 01 — Tensors & Shapes\n\nEverything in PyTorch is a tensor. This notebook makes shapes second nature."),

    md("## 1.1 Creating tensors"),
    code("""\
import torch
import torch.nn.functional as F

# From data
a = torch.tensor([1.0, 2.0, 3.0])
print(a.shape, a.dtype, a.device)

# Initializers
print(torch.zeros(3, 4).shape)
print(torch.ones(2, 3).shape)
print(torch.randn(4, 4).shape)   # N(0,1)
print(torch.eye(3))              # identity
print(torch.arange(0, 10, 2))   # [0,2,4,6,8]
"""),

    md("### Exercise 1.1\nCreate a `(5, 5)` identity matrix. Multiply it by 7. Assert every diagonal element equals 7."),
    todo("torch.eye, diagonal()"),
    code("""\
# Test 1.1
assert 'I7' in dir(), "define I7"
assert I7.shape == (5, 5)
assert I7.diagonal().allclose(torch.full((5,), 7.0)), f"got {I7.diagonal()}"
print("✓ 1.1 passed")
"""),

    md("## 1.2 Reshaping"),
    code("""\
x = torch.arange(24)
print(x.shape)             # (24,)

a = x.reshape(4, 6)        # new shape, same data
b = a.view(2, 12)          # same memory (must be contiguous)
c = a.unsqueeze(0)         # (1, 4, 6) — adds a dim
d = c.squeeze(0)           # (4, 6)   — removes dim of size 1
e = a.flatten()            # back to (24,)
f = a.permute(1, 0)        # (6, 4)  — transpose

print(a.shape, b.shape, c.shape, d.shape, f.shape)
"""),

    md("### Exercise 1.2\nGiven `x = torch.arange(60)`, reshape it into `(3, 4, 5)`. Then:\n- Grab the element at position `[2, 1, 3]`\n- Extract the entire second \"slice\" along the first dimension (shape should be `(4, 5)`)"),
    todo("reshape, indexing with []"),
    code("""\
# Test 1.2
assert 'x3d' in dir(), "define x3d as the (3,4,5) tensor"
assert x3d.shape == torch.Size([3, 4, 5])
assert x3d[2, 1, 3].item() == 48
assert x3d[1].shape == torch.Size([4, 5])
print("✓ 1.2 passed")
"""),

    md("## 1.3 Indexing & masking"),
    code("""\
m = torch.arange(9).reshape(3, 3).float()
print(m)

print(m[1])       # second row
print(m[:, 2])    # third column
print(m[0, 1])    # scalar element

# Boolean masking
mask = m > 4
print(mask)
print(m[mask])    # 1D result: elements where mask is True
m[mask] = -1      # set those positions in-place
print(m)
"""),

    md("### Exercise 1.3\nGiven a `(6, 6)` random tensor, **zero out** every element below the main diagonal (keep diagonal and above). This is the *upper-triangular* mask used in Transformer causal attention."),
    todo("torch.triu — look it up"),
    code("""\
# Test 1.3
torch.manual_seed(0)
raw = torch.randn(6, 6)
# apply your operation to 'raw' and call the result 'out'
assert 'out' in dir(), "define out"
assert out.shape == (6, 6)
assert (out == torch.triu(raw)).all(), "lower triangle should be zero"
print("✓ 1.3 passed")
"""),

    md("## 1.4 Math & broadcasting"),
    code("""\
A = torch.randn(3, 4)
B = torch.randn(4, 5)

print((A @ B).shape)             # (3,5) — matrix multiply

v = torch.tensor([1., 2., 3.])
print(v.dot(v))                  # 14.0
print((v * v).sum())             # same

# Broadcasting: shapes align right-to-left, dims of size 1 stretch
x = torch.ones(3, 1)
y = torch.ones(1, 4)
print((x + y).shape)             # (3, 4)

# Reductions
t = torch.randn(4, 5)
print(t.sum())                   # scalar
print(t.sum(dim=0).shape)        # (5,) — sum over rows
print(t.sum(dim=1).shape)        # (4,) — sum over columns
print(t.mean(), t.std(), t.max())
"""),

    md("### Exercise 1.4\nImplement **softmax from scratch** — no `F.softmax` allowed.\n$$\\text{softmax}(x)_i = \\frac{e^{x_i}}{\\sum_j e^{x_j}}$$\nThen verify it matches `F.softmax`. Also implement the **numerically stable** version (subtract max before exp)."),
    todo("x.exp(), .sum(), broadcasting"),
    code("""\
# Test 1.4
logits = torch.tensor([2.0, 1.0, 0.1, -1.0])
# define: my_softmax(x) -> tensor
assert 'my_softmax' in dir(), "define my_softmax(x)"
out = my_softmax(logits)
ref = F.softmax(logits, dim=0)
assert out.allclose(ref, atol=1e-5), f"got {out}, expected {ref}"
assert abs(out.sum().item() - 1.0) < 1e-5, "must sum to 1"
print("✓ 1.4 passed")
"""),

    md("### Exercise 1.5 (stretch)\nImplement **z-score normalization** of a tensor along `dim=0` (normalize each column independently for a 2D tensor)."),
    todo("mean(dim=0), std(dim=0), broadcasting"),
    code("""\
# Test 1.5
torch.manual_seed(7)
X = torch.randn(100, 4) * 5 + 3   # mean≈3, std≈5 per column
# define: z_norm(X) -> normalized tensor
assert 'z_norm' in dir(), "define z_norm(X)"
out = z_norm(X)
assert out.shape == X.shape
assert out.mean(dim=0).abs().max() < 1e-4, "column means should be ~0"
assert (out.std(dim=0) - 1).abs().max() < 0.01, "column stds should be ~1"
print("✓ 1.5 passed")
"""),
)

# ══════════════════════════════════════════════════════════════════════════════
# NOTEBOOK 2 — Autograd & Backprop
# ══════════════════════════════════════════════════════════════════════════════
nb2 = nb(
    md("# 02 — Autograd & Backprop\n\nPyTorch records every op on `requires_grad=True` tensors. `.backward()` walks that graph in reverse, filling `.grad` on leaf tensors via the chain rule."),

    md("## 2.1 The basics"),
    code("""\
import torch

# requires_grad tells torch to track this tensor
x = torch.tensor(3.0, requires_grad=True)

# f(x) = x² + 2x,  f'(x) = 2x + 2
y = x**2 + 2*x
y.backward()

print("y =", y.item())
print("dy/dx at x=3:", x.grad.item())   # 2*3+2 = 8
"""),

    md("### Exercise 2.1\nFor `f(x) = x³ - 4x² + x - 7` at `x = 2.0`:\n1. Compute `f'(x)` by hand\n2. Verify with autograd"),
    todo("x.backward(), x.grad"),
    code("""\
# Test 2.1
x = torch.tensor(2.0, requires_grad=True)
# compute f(x), call backward, check x.grad
assert 'f_val' in dir() and 'x' in dir(), "define f_val and compute x.grad"
expected_grad = 3*(2**2) - 8*2 + 1   # f'(x) = 3x²-8x+1 at x=2
assert abs(x.grad.item() - expected_grad) < 1e-4, f"got {x.grad.item()}, expected {expected_grad}"
print("✓ 2.1 passed")
"""),

    md("## 2.2 Gradients accumulate — always zero before backward"),
    code("""\
x = torch.tensor(2.0, requires_grad=True)

# First backward
(x**2).backward()
print("after 1st backward:", x.grad)   # 4.0

# Second backward WITHOUT zeroing
(x**2).backward()
print("after 2nd backward (bug!):", x.grad)  # 8.0  ← wrong, accumulated!

# Correct way
x.grad.zero_()
(x**2).backward()
print("after zeroing + backward:", x.grad)  # 4.0 ✓
"""),

    md("### Exercise 2.2\nImplement **one step of gradient descent** manually (no optimizer).\nGiven `w`, a loss function `loss = (w * 2 - 6)²`, do 20 steps of GD with `lr=0.1`.\nAfter convergence, `w` should be close to 3."),
    todo("compute loss, backward, then w.data -= lr * w.grad, then zero grad"),
    code("""\
# Test 2.2
torch.manual_seed(0)
w = torch.tensor(0.0, requires_grad=True)
lr = 0.1
# run 20 gradient descent steps
# hint: update w.data (not w itself) to avoid breaking the graph
assert abs(w.item() - 3.0) < 0.1, f"w should be ~3.0, got {w.item()}"
print(f"✓ 2.2 passed — w converged to {w.item():.4f}")
"""),

    md("## 2.3 no_grad and detach"),
    code("""\
x = torch.tensor([1., 2., 3.], requires_grad=True)

# no_grad: context manager, no graph built inside
with torch.no_grad():
    y = x * 2
print("y.requires_grad:", y.requires_grad)   # False

# detach: severs ONE tensor from the graph
y2 = (x * 2).detach()
print("y2.requires_grad:", y2.requires_grad)  # False

# Use no_grad during validation/inference — saves memory & time
# detach when you want to use a value as a constant in a larger graph
"""),

    md("### Exercise 2.3\nYou're training a model and you want to log the loss value each epoch.\nWrite a snippet that:\n1. Computes a fake loss `loss = (pred - target).pow(2).mean()`\n2. Extracts the scalar Python float WITHOUT keeping it in the graph\n3. Appends it to a `loss_history` list"),
    todo("loss.item() or loss.detach(), don't use backward here"),
    code("""\
# Test 2.3
pred   = torch.randn(10, requires_grad=True)
target = torch.randn(10)
loss_history = []
# your code here — compute loss, append scalar to loss_history
assert len(loss_history) == 1, "should append exactly one value"
assert isinstance(loss_history[0], float), "should be a Python float, not a tensor"
print(f"✓ 2.3 passed — logged loss: {loss_history[0]:.4f}")
"""),

    md("## 2.4 The computation graph"),
    code("""\
x = torch.tensor(2.0, requires_grad=True)
y = x**3
z = y + 5

# Each op creates a node in the graph
print("z.grad_fn:", z.grad_fn)                         # AddBackward0
print("parent:", z.grad_fn.next_functions[0][0])       # PowBackward0
print("parent's parent:", z.grad_fn.next_functions[0][0].next_functions[0][0])  # AccumulateGrad (leaf)

z.backward()
print("dz/dx:", x.grad)   # 3x² = 12
"""),

    md("### Exercise 2.4 (stretch)\nProve the chain rule numerically.\n\nLet `f(x) = sigmoid(x²)`. Compute `df/dx` at `x = 1.5` using:\n1. Autograd\n2. Manually: `f'(x) = sigmoid(x²)(1 - sigmoid(x²)) * 2x`"),
    todo("torch.sigmoid, chain rule"),
    code("""\
# Test 2.4
x_val = torch.tensor(1.5, requires_grad=True)
# compute autograd_grad and manual_grad
assert 'autograd_grad' in dir() and 'manual_grad' in dir()
assert abs(autograd_grad - manual_grad) < 1e-5, f"mismatch: {autograd_grad} vs {manual_grad}"
print(f"✓ 2.4 passed — df/dx = {autograd_grad:.6f}")
"""),
)

# ══════════════════════════════════════════════════════════════════════════════
# NOTEBOOK 3 — nn.Module & Layers
# ══════════════════════════════════════════════════════════════════════════════
nb3 = nb(
    md("# 03 — nn.Module & Layers\n\n`nn.Module` is the base class for everything. Learn to build with it; the rest of PyTorch flows naturally."),

    md("## 3.1 Your first Module"),
    code("""\
import torch
import torch.nn as nn
import torch.nn.functional as F

class Linear(nn.Module):
    \"\"\"A single linear layer: y = xWᵀ + b\"\"\"
    def __init__(self, in_features, out_features):
        super().__init__()     # ALWAYS call this first
        # nn.Parameter wraps a tensor so .parameters() can find it
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.01)
        self.bias   = nn.Parameter(torch.zeros(out_features))

    def forward(self, x):
        return x @ self.weight.T + self.bias

layer = Linear(4, 3)
x = torch.randn(5, 4)
print("out:", layer(x).shape)   # calls forward() via __call__
print("params:", sum(p.numel() for p in layer.parameters()))  # 4*3+3 = 15
"""),

    md("### Exercise 3.1\nBuild a 3-layer MLP:\n- Layer 1: `in_features → 64`, ReLU\n- Layer 2: `64 → 32`, ReLU  \n- Layer 3: `32 → out_features`, no activation\n\nDon't use `nn.Sequential` — define each layer as an attribute and wire them in `forward`."),
    todo("class MLP(nn.Module): __init__ + forward"),
    code("""\
# Test 3.1
assert 'MLP' in dir(), "define class MLP"
m = MLP(in_features=16, out_features=5)
x = torch.randn(8, 16)
out = m(x)
assert out.shape == (8, 5), f"expected (8,5), got {out.shape}"
n_params = sum(p.numel() for p in m.parameters())
assert n_params == 16*64+64 + 64*32+32 + 32*5+5, f"wrong param count: {n_params}"
print(f"✓ 3.1 passed — {n_params} params")
"""),

    md("## 3.2 Common layers"),
    code("""\
# nn.Linear — learnable affine transform
fc = nn.Linear(10, 5)
print("weight:", fc.weight.shape)  # (out, in) = (5, 10)
print("bias:  ", fc.bias.shape)    # (5,)

# nn.Embedding — lookup table for discrete tokens
emb = nn.Embedding(num_embeddings=1000, embedding_dim=64)
idx = torch.tensor([1, 42, 7])
print("embed:", emb(idx).shape)    # (3, 64)

# nn.Conv2d — learnable spatial filters
conv = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)
img  = torch.randn(8, 3, 32, 32)  # (B, C, H, W)
print("conv:", conv(img).shape)    # (8, 16, 32, 32)

# Output size formula: floor((W - K + 2P) / S) + 1
W, K, P, S = 32, 3, 1, 1
print("output size:", (W - K + 2*P) // S + 1)  # 32

# nn.BatchNorm1d / nn.BatchNorm2d
bn = nn.BatchNorm2d(16)
print("bn:", bn(conv(img)).shape)

# nn.Dropout
drop = nn.Dropout(p=0.3)
"""),

    md("### Exercise 3.2\nCompute the output spatial size of this sequence **without running the code**:\n```\nConv2d(3→32, k=3, pad=0, stride=1)  on input (B,3,28,28)\nMaxPool2d(kernel=2, stride=2)\nConv2d(32→64, k=3, pad=0, stride=1)\n```\nThen verify by building the layers and printing the output shape."),
    todo("formula: floor((W-K+2P)/S)+1, then MaxPool halves, then formula again"),
    code("""\
# Test 3.2
# define layers and run a forward pass
assert 'h' in dir(), "h = output after 3 layers, shape (B,64,?,?)"
B = h.shape[0]
# 28 → conv(k=3,p=0): 26 → maxpool(2): 13 → conv(k=3,p=0): 11
assert h.shape[2] == 11 and h.shape[3] == 11, f"expected 11x11, got {h.shape[2]}x{h.shape[3]}"
assert h.shape[1] == 64
print(f"✓ 3.2 passed — output: {tuple(h.shape)}")
"""),

    md("## 3.3 Activations"),
    code("""\
x = torch.linspace(-3, 3, 100)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 4, figsize=(12, 3))
for ax, (name, fn) in zip(axes, [
    ('ReLU',    F.relu),
    ('GELU',    F.gelu),
    ('Sigmoid', torch.sigmoid),
    ('Tanh',    torch.tanh),
]):
    ax.plot(x.numpy(), fn(x).detach().numpy())
    ax.set_title(name); ax.grid(True)
plt.tight_layout()
plt.savefig('/tmp/activations.png', dpi=80)
print("Saved /tmp/activations.png")
print("ReLU: max(0,x) — fast, no saturation, dying neuron problem")
print("GELU: smooth ReLU approximation — used in Transformers (GPT, BERT)")
print("Sigmoid: squashes to (0,1) — used for binary output, gates")
print("Tanh: squashes to (-1,1) — used in RNN hidden states")
"""),

    md("### Exercise 3.3\nBuild a CNN for CIFAR-10 style input `(B, 3, 32, 32)` → `(B, 10)` using:\n- Conv(3→32, k=3, pad=1) → BN → ReLU → MaxPool(2)\n- Conv(32→64, k=3, pad=1) → BN → ReLU → MaxPool(2)\n- Conv(64→128, k=3, pad=1) → BN → ReLU → AdaptiveAvgPool → flatten\n- Linear(128, 10)"),
    todo("nn.Conv2d, nn.BatchNorm2d, nn.AdaptiveAvgPool2d(1)"),
    code("""\
# Test 3.3
assert 'CNN' in dir(), "define class CNN"
cnn = CNN()
x = torch.randn(4, 3, 32, 32)
out = cnn(x)
assert out.shape == (4, 10), f"expected (4,10), got {out.shape}"
print(f"✓ 3.3 passed — {sum(p.numel() for p in cnn.parameters()):,} params")
"""),

    md("### Exercise 3.4 (stretch) — Custom Linear from scratch\nImplement `MyLinear` using only `nn.Parameter` and matrix ops. It must:\n- Match `nn.Linear`'s output for the same weights\n- Have `.weight` of shape `(out, in)` and `.bias` of shape `(out,)`\n- Pass gradients correctly"),
    todo("nn.Parameter, x @ self.weight.T + self.bias"),
    code("""\
# Test 3.4
assert 'MyLinear' in dir()
torch.manual_seed(0)
ref = nn.Linear(8, 4)
mine = MyLinear(8, 4)
mine.weight.data = ref.weight.data.clone()
mine.bias.data   = ref.bias.data.clone()
x = torch.randn(5, 8)
assert ref(x).allclose(mine(x), atol=1e-5), "outputs must match nn.Linear"
# check gradients flow
mine(x).sum().backward()
assert mine.weight.grad is not None, "weight must have grad"
print("✓ 3.4 passed")
"""),
)

# ══════════════════════════════════════════════════════════════════════════════
# NOTEBOOK 4 — Loss Functions & Optimizers
# ══════════════════════════════════════════════════════════════════════════════
nb4 = nb(
    md("# 04 — Loss Functions & Optimizers\n\nThe loss defines *what* you're optimising. The optimizer defines *how* you move."),

    md("## 4.1 Loss functions"),
    code("""\
import torch
import torch.nn as nn
import torch.nn.functional as F

# Cross-entropy: multi-class classification
# Expects raw logits (no softmax) + integer class labels
logits = torch.randn(8, 10)        # 8 samples, 10 classes
labels = torch.randint(0, 10, (8,))
ce = nn.CrossEntropyLoss()(logits, labels)
print("CE loss:", ce.item())

# BCEWithLogitsLoss: binary or multi-label
# Expects raw logits + float targets in {0, 1}
logits2 = torch.randn(8, 5)
targets = torch.randint(0, 2, (8, 5)).float()
bce = nn.BCEWithLogitsLoss()(logits2, targets)
print("BCE loss:", bce.item())

# MSE: regression
pred = torch.randn(8, 1)
true = torch.randn(8, 1)
mse = nn.MSELoss()(pred, true)
print("MSE:", mse.item())
"""),

    md("### Exercise 4.1 — Implement cross-entropy from scratch\nCross-entropy = log-softmax + negative log-likelihood:\n$$\\text{CE}(logits, y) = -\\frac{1}{N}\\sum_i \\log\\left(\\frac{e^{logits_{i,y_i}}}{\\sum_j e^{logits_{i,j}}}\\right)$$"),
    todo("log_softmax: logits - log(exp(logits).sum(dim=1, keepdim=True)), then index by label"),
    code("""\
# Test 4.1
torch.manual_seed(42)
logits = torch.randn(32, 10)
labels = torch.randint(0, 10, (32,))

# define: my_cross_entropy(logits, labels) -> scalar
assert 'my_cross_entropy' in dir()
mine = my_cross_entropy(logits, labels)
ref  = F.cross_entropy(logits, labels)
assert mine.allclose(ref, atol=1e-4), f"got {mine.item():.4f}, expected {ref.item():.4f}"
print(f"✓ 4.1 passed — CE = {mine.item():.4f}")
"""),

    md("## 4.2 Optimizers"),
    code("""\
# Every optimizer follows the same interface:
#   1. optimizer.zero_grad()
#   2. loss.backward()
#   3. optimizer.step()

model = nn.Linear(10, 1)

# SGD: w -= lr * grad
sgd  = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

# Adam: adaptive per-parameter learning rates using first + second moment
adam = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8)

# AdamW: Adam + correct weight decay (use this by default)
adamw = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

# Inspect: what does Adam actually store?
print(adam.state_dict().keys())   # param_groups + state
"""),

    md("### Exercise 4.2 — Implement one SGD step from scratch\nWithout using any optimizer, update `w` manually:\n`w = w - lr * grad`\nVerify the loss decreases."),
    todo("loss.backward(), then w.data -= lr * w.grad, then w.grad.zero_()"),
    code("""\
# Test 4.2
torch.manual_seed(0)
w = torch.tensor(5.0, requires_grad=True)
lr = 0.1
losses = []
for _ in range(30):
    loss = (w - 2)**2          # minimum at w=2
    # YOUR CODE HERE — backward, update, zero grad
    losses.append(loss.item())

assert w.item() < 2.1, f"w should converge to ~2, got {w.item():.3f}"
assert losses[-1] < losses[0] * 0.01, "loss should decrease by >99%"
print(f"✓ 4.2 passed — w={w.item():.4f}, final loss={losses[-1]:.6f}")
"""),

    md("## 4.3 LR Schedulers"),
    code("""\
model = nn.Linear(4, 2)
opt   = torch.optim.Adam(model.parameters(), lr=0.01)

# StepLR: multiply lr by gamma every step_size epochs
s1 = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5)

# CosineAnnealingLR: decay lr smoothly to near 0
s2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)

# OneCycleLR: warmup + cosine (best for fast training)
opt2 = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
s3 = torch.optim.lr_scheduler.OneCycleLR(opt2, max_lr=0.1, total_steps=100)

# Warmup with LinearLR
s4 = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.01, total_iters=50)

# In your training loop: call scheduler.step() AFTER optimizer.step()
"""),

    md("### Exercise 4.3 — Compare optimizers\nTrain a 2-layer MLP on synthetic data for 200 epochs using:\n- SGD (lr=0.1)\n- Adam (lr=1e-3)\n- AdamW (lr=1e-3, weight_decay=1e-2)\n\nRecord loss history for each and print which converged lowest."),
    todo("define a train function that takes an optimizer and returns loss history"),
    code("""\
# Test 4.3
torch.manual_seed(42)
X = torch.randn(200, 8)
y = torch.randint(0, 3, (200,))

assert 'train_with' in dir(), "define train_with(optimizer_class, **kwargs) -> list of losses"
sgd_losses   = train_with(torch.optim.SGD,   lr=0.1)
adam_losses  = train_with(torch.optim.Adam,  lr=1e-3)
adamw_losses = train_with(torch.optim.AdamW, lr=1e-3, weight_decay=1e-2)

best = min([('SGD', sgd_losses[-1]), ('Adam', adam_losses[-1]), ('AdamW', adamw_losses[-1])], key=lambda x: x[1])
print(f"✓ 4.3 passed — {best[0]} converged lowest: {best[1]:.4f}")
"""),
)

# ══════════════════════════════════════════════════════════════════════════════
# NOTEBOOK 5 — The Training Loop
# ══════════════════════════════════════════════════════════════════════════════
nb5 = nb(
    md("# 05 — The Training Loop\n\nKnow this by heart. Every deep learning job runs some version of this loop."),

    md("## 5.1 DataLoader"),
    code("""\
import torch
from torch.utils.data import DataLoader, TensorDataset, Dataset

# TensorDataset: simplest case — wrap tensors directly
X = torch.randn(1000, 16)
y = torch.randint(0, 4, (1000,))
ds = TensorDataset(X, y)
print("dataset length:", len(ds))
print("first item:", ds[0][0].shape, ds[0][1])

dl = DataLoader(ds, batch_size=32, shuffle=True)
batch_X, batch_y = next(iter(dl))
print("batch:", batch_X.shape, batch_y.shape)

# Custom Dataset: when your data doesn't fit in memory
class MyDataset(Dataset):
    def __init__(self, X, y):
        self.X, self.y = X, y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
"""),

    md("### Exercise 5.1\nCreate a `DataLoader` from a dataset of 500 samples with 8 features and 2 classes.\nVerify: iterating over it yields the correct number of batches for `batch_size=50`."),
    todo("TensorDataset, DataLoader, then len(list(dl))"),
    code("""\
# Test 5.1
assert 'dl' in dir(), "define dl as a DataLoader"
batches = list(dl)
assert len(batches) == 10, f"expected 10 batches, got {len(batches)}"
assert batches[0][0].shape == (50, 8), f"wrong batch shape: {batches[0][0].shape}"
print("✓ 5.1 passed")
"""),

    md("## 5.2 The canonical loop"),
    code("""\
import torch.nn as nn

# THIS IS THE PATTERN. Burn it into memory.
#
# for epoch in range(N_EPOCHS):
#     model.train()
#     for X_b, y_b in train_loader:
#         pred  = model(X_b)
#         loss  = criterion(pred, y_b)
#         optimizer.zero_grad()   # ← MUST be before backward
#         loss.backward()
#         optimizer.step()
#
#     model.eval()
#     with torch.no_grad():
#         for X_b, y_b in val_loader:
#             ...

def make_data(n=800, in_f=8, n_class=3, seed=42):
    torch.manual_seed(seed)
    X = torch.randn(n, in_f)
    y = torch.randint(0, n_class, (n,))
    split = int(0.8 * n)
    from torch.utils.data import DataLoader, TensorDataset
    tr = DataLoader(TensorDataset(X[:split], y[:split]), batch_size=64, shuffle=True)
    va = DataLoader(TensorDataset(X[split:], y[split:]), batch_size=64)
    return tr, va

train_dl, val_dl = make_data()
"""),

    md("### Exercise 5.2 — Write the full training loop from scratch\nTrain for 20 epochs. Track and print `train_loss`, `val_loss`, and `val_acc` per epoch.\n- Model: 3-layer MLP (8 → 64 → 32 → 3)\n- Loss: CrossEntropyLoss\n- Optimizer: Adam lr=1e-3"),
    todo("model.train(), zero_grad, backward, step — then model.eval() + no_grad for val"),
    code("""\
# Test 5.2
assert 'history' in dir(), "define history = {'train_loss': [...], 'val_loss': [...], 'val_acc': [...]}"
assert len(history['val_acc']) == 20, "should run 20 epochs"
assert history['val_acc'][-1] > 0.4, f"val_acc suspiciously low: {history['val_acc'][-1]:.3f}"
assert history['train_loss'][-1] < history['train_loss'][0], "loss should decrease"
print(f"✓ 5.2 passed — final val_acc: {history['val_acc'][-1]:.3f}")
"""),

    md("## 5.3 Saving & loading checkpoints"),
    code("""\
import torch.nn as nn

model = nn.Linear(4, 2)

# Save: only state_dict (not the model class)
torch.save(model.state_dict(), '/tmp/ckpt.pt')

# Load: must instantiate model first
model2 = nn.Linear(4, 2)
model2.load_state_dict(torch.load('/tmp/ckpt.pt', weights_only=True))
model2.eval()

x = torch.randn(3, 4)
print("outputs match:", model(x).allclose(model2(x)))

# Save more (optimizer state, epoch) for resumable training
torch.save({
    'epoch': 10,
    'model': model.state_dict(),
    'optimizer': torch.optim.Adam(model.parameters()).state_dict(),
    'val_loss': 0.42,
}, '/tmp/full_ckpt.pt')
ckpt = torch.load('/tmp/full_ckpt.pt', weights_only=True)
print("saved at epoch:", ckpt['epoch'])
"""),

    md("### Exercise 5.3 — Add early stopping to your loop\nModify the training loop from 5.2 to:\n1. Save a checkpoint whenever `val_loss` improves\n2. Stop training if `val_loss` hasn't improved for 5 consecutive epochs\n3. Restore the best weights at the end"),
    todo("track best_val_loss, patience counter, save state_dict copy"),
    code("""\
# Test 5.3
assert 'stopped_epoch' in dir(), "define stopped_epoch = epoch where training stopped"
assert stopped_epoch <= 20, "should stop by epoch 20"
print(f"✓ 5.3 passed — stopped at epoch {stopped_epoch} with best val_loss restored")
"""),

    md("### Exercise 5.4 (stretch) — L2 regularization two ways\nShow that `weight_decay=λ` in AdamW is equivalent to manually adding `λ * sum(p.pow(2) for p in model.parameters())` to the loss for SGD (but NOT for Adam — explain why)."),
    todo("compare loss+manual_l2 with SGD vs weight_decay in optimizer"),
    code("""\
# Test 5.4 — qualitative check
# Run 50 steps of SGD with manual L2 and SGD with weight_decay=1e-3
# Print final weights side by side — they should match
print("Exercise 5.4 — inspect outputs manually")
"""),
)

# ══════════════════════════════════════════════════════════════════════════════
# NOTEBOOK 6 — RNNs & Sequential Models
# ══════════════════════════════════════════════════════════════════════════════
nb6 = nb(
    md("# 06 — RNNs & Sequential Models\n\nRNNs process sequences one step at a time, threading a hidden state through time.\nLSTMs and GRUs fix the vanishing gradient problem with gates."),

    md("## 6.1 Vanilla RNN"),
    code("""\
import torch
import torch.nn as nn
import torch.nn.functional as F

# h_t = tanh(W_hh * h_{t-1} + W_xh * x_t + b)
rnn = nn.RNN(input_size=16, hidden_size=32, num_layers=1, batch_first=True)

x   = torch.randn(4, 10, 16)  # (B, T, input_size)
h0  = torch.zeros(1, 4, 32)   # (num_layers, B, hidden_size)
out, hn = rnn(x, h0)

print("out:", out.shape)  # (4, 10, 32) — hidden state at EVERY time step
print("hn: ", hn.shape)   # (1, 4, 32)  — hidden state at LAST time step
"""),

    md("### Exercise 6.1 — Implement an RNN cell from scratch\nThe formula: `h_t = tanh(x_t @ W_xh.T + h_{t-1} @ W_hh.T + b)`\nThen run it over a sequence manually and verify it matches `nn.RNNCell`."),
    todo("class MyRNNCell(nn.Module) with W_xh, W_hh, b — then loop over time steps"),
    code("""\
# Test 6.1
assert 'MyRNNCell' in dir()
torch.manual_seed(0)
cell_ref  = nn.RNNCell(8, 16)
cell_mine = MyRNNCell(8, 16)
# copy weights
cell_mine.W_xh.weight.data = cell_ref.weight_ih.data.clone()
cell_mine.W_hh.weight.data = cell_ref.weight_hh.data.clone()
cell_mine.W_xh.bias.data   = cell_ref.bias_ih.data.clone()

x_t = torch.randn(4, 8)
h   = torch.zeros(4, 16)
ref_h  = cell_ref(x_t, h)
mine_h = cell_mine(x_t, h)
assert ref_h.allclose(mine_h, atol=1e-5), f"mismatch: max diff = {(ref_h - mine_h).abs().max():.6f}"
print("✓ 6.1 passed")
"""),

    md("## 6.2 LSTM — the gates"),
    code("""\
# LSTM adds: forget gate, input gate, output gate, cell state
# f_t = sigmoid(W_f [h_{t-1}, x_t] + b_f)   # how much to forget
# i_t = sigmoid(W_i [h_{t-1}, x_t] + b_i)   # how much to write
# g_t = tanh(W_g [h_{t-1}, x_t] + b_g)      # what to write
# o_t = sigmoid(W_o [h_{t-1}, x_t] + b_o)   # how much to expose
# c_t = f_t * c_{t-1} + i_t * g_t            # cell state update
# h_t = o_t * tanh(c_t)                      # hidden state

lstm = nn.LSTM(input_size=16, hidden_size=32, num_layers=2,
               batch_first=True, dropout=0.1)
x    = torch.randn(4, 20, 16)
out, (hn, cn) = lstm(x)
print("out:", out.shape)   # (4, 20, 32)
print("hn: ", hn.shape)    # (2, 4, 32) — num_layers × B × H
print("cn: ", cn.shape)    # (2, 4, 32) — cell state
"""),

    md("### Exercise 6.2 — Sequence classifier\nBuild a sentiment classifier:\n- Input: `(B, T)` integer token IDs, vocab_size=5000\n- Embedding(5000, 64) → LSTM(64, 128, 2 layers) → take last hidden state → Linear(128, 2)\n- Verify output shape is `(B, 2)`"),
    todo("class SentimentLSTM(nn.Module) — embed, lstm, head"),
    code("""\
# Test 6.2
assert 'SentimentLSTM' in dir()
model = SentimentLSTM()
tokens = torch.randint(0, 5000, (8, 30))
out = model(tokens)
assert out.shape == (8, 2), f"expected (8,2), got {out.shape}"
print(f"✓ 6.2 passed — {sum(p.numel() for p in model.parameters()):,} params")
"""),

    md("## 6.3 GRU — simpler than LSTM"),
    code("""\
# GRU merges forget+input gate into one 'update gate', no separate cell state
# Often matches LSTM quality with fewer params

gru = nn.GRU(input_size=32, hidden_size=64, num_layers=1, batch_first=True)
x   = torch.randn(4, 15, 32)
out, hn = gru(x)
print("GRU out:", out.shape)   # (4, 15, 64)
print("GRU hn: ", hn.shape)    # (1, 4, 64)

# LSTM vs GRU params
lstm2 = nn.LSTM(32, 64)
gru2  = nn.GRU(32, 64)
print("LSTM params:", sum(p.numel() for p in lstm2.parameters()))
print("GRU params: ", sum(p.numel() for p in gru2.parameters()))
"""),

    md("### Exercise 6.3 (stretch) — Character-level language model\nBuild a tiny char-RNN that predicts the next character:\n- GRU(vocab_size, hidden=128) — treat one-hot chars as input\n- Linear(128, vocab_size) head\n- Run one forward pass on a sequence of 20 chars\n- The output should be `(B, T, vocab_size)` logits"),
    todo("one-hot via F.one_hot, GRU, Linear — output all time steps"),
    code("""\
# Test 6.3
assert 'CharRNN' in dir()
vocab_size = 50
model = CharRNN(vocab_size=vocab_size, hidden=128)
x = torch.randint(0, vocab_size, (4, 20))
out = model(x)
assert out.shape == (4, 20, vocab_size), f"expected (4,20,{vocab_size}), got {out.shape}"
print("✓ 6.3 passed")
"""),
)

# ══════════════════════════════════════════════════════════════════════════════
# NOTEBOOK 7 — Attention & Transformers
# ══════════════════════════════════════════════════════════════════════════════
nb7 = nb(
    md("# 07 — Attention & Transformers\n\nThe key idea: instead of threading a fixed-size hidden state through time, let every position look directly at every other position.\n\n$$\\text{Attention}(Q, K, V) = \\text{softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V$$"),

    md("## 7.1 Scaled dot-product attention"),
    code("""\
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# Q: queries — what am I looking for?
# K: keys   — what do I have?
# V: values — what do I return?
# scores[i,j] = how much query i attends to key j

def attention(Q, K, V, mask=None):
    d_k    = Q.shape[-1]
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)  # (B, T, T)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    weights = F.softmax(scores, dim=-1)                  # (B, T, T)
    return weights @ V                                    # (B, T, d_v)

# Single-head example
B, T, d = 2, 6, 16
Q = K = V = torch.randn(B, T, d)
out = attention(Q, K, V)
print("attention out:", out.shape)  # (2, 6, 16)
"""),

    md("### Exercise 7.1 — Implement attention from scratch (your turn)\nImplement the `my_attention(Q, K, V, mask=None)` function. Also implement the **causal mask** that prevents position `i` from attending to position `j > i`."),
    todo("QK^T / sqrt(d_k), softmax, @ V — mask with masked_fill"),
    code("""\
# Test 7.1
assert 'my_attention' in dir()
torch.manual_seed(0)
B, T, d = 3, 5, 8
Q = K = V = torch.randn(B, T, d)

# without mask
out = my_attention(Q, K, V)
ref = attention(Q, K, V)
assert out.allclose(ref, atol=1e-5), "attention output mismatch"

# with causal mask
mask = torch.tril(torch.ones(T, T))
out_masked = my_attention(Q, K, V, mask)
ref_masked = attention(Q, K, V, mask)
assert out_masked.allclose(ref_masked, atol=1e-5)
print("✓ 7.1 passed")
"""),

    md("## 7.2 Multi-head attention"),
    code("""\
# Split d_model into H heads of size d_k = d_model/H
# Each head learns different attention patterns
# Concatenate and project back

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.h   = num_heads
        self.d_k = d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, q, k, v, mask=None):
        B, T, _ = q.shape
        def split(x, W):
            return W(x).view(B, -1, self.h, self.d_k).transpose(1, 2)
        Q, K, V = split(q, self.W_q), split(k, self.W_k), split(v, self.W_v)
        scores  = Q @ K.transpose(-2, -1) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        out = F.softmax(scores, dim=-1) @ V                       # (B,H,T,d_k)
        out = out.transpose(1, 2).contiguous().view(B, T, -1)     # (B,T,d_model)
        return self.W_o(out)

mha = MultiHeadAttention(128, 4)
x   = torch.randn(2, 10, 128)
print("MHA out:", mha(x, x, x).shape)   # (2, 10, 128)
"""),

    md("### Exercise 7.2 — Build the Transformer block\nA single encoder block:\n1. `x = x + Dropout(MHA(LN(x), LN(x), LN(x)))`  ← pre-norm with residual\n2. `x = x + Dropout(FFN(LN(x)))`\n\nWhere `FFN = Linear(d, 4d) → GELU → Linear(4d, d)`"),
    todo("class TransformerBlock(nn.Module) — use MultiHeadAttention from above"),
    code("""\
# Test 7.2
assert 'TransformerBlock' in dir()
block = TransformerBlock(d_model=128, num_heads=4, dropout=0.0)
x     = torch.randn(2, 10, 128)
out   = block(x)
assert out.shape == (2, 10, 128), f"expected (2,10,128), got {out.shape}"

# residual: output + input should differ but shapes must match
assert not out.allclose(x), "residual connection should change x"
print("✓ 7.2 passed")
"""),

    md("## 7.3 Positional encoding"),
    code("""\
# Transformers have no notion of order — positional encoding adds it.
# Sinusoidal (fixed, no params):
# PE(pos, 2i)   = sin(pos / 10000^(2i/d))
# PE(pos, 2i+1) = cos(pos / 10000^(2i/d))

def sinusoidal_pe(max_len, d_model):
    pe  = torch.zeros(max_len, d_model)
    pos = torch.arange(max_len).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000) / d_model))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe

pe = sinusoidal_pe(100, 64)
print("PE shape:", pe.shape)
print("PE[0, :4]:", pe[0, :4])   # first position, first 4 dims
"""),

    md("### Exercise 7.3 — Build TinyGPT\nStack 4 Transformer blocks into a minimal autoregressive language model:\n- Token embedding + positional embedding (learned)\n- 4× TransformerBlock with causal mask\n- LayerNorm → Linear(d, vocab_size) head\n- `generate(idx, max_new_tokens)` method that samples from the model"),
    todo("class TinyGPT — remember causal mask = torch.tril(torch.ones(T,T))"),
    code("""\
# Test 7.3
assert 'TinyGPT' in dir()
gpt = TinyGPT(vocab_size=500, d_model=64, num_heads=4, num_layers=4)
idx = torch.randint(0, 500, (2, 10))
logits = gpt(idx)
assert logits.shape == (2, 10, 500), f"expected (2,10,500), got {logits.shape}"

# test generation
generated = gpt.generate(idx[:1], max_new_tokens=5)
assert generated.shape == (1, 15), f"expected (1,15), got {generated.shape}"
print(f"✓ 7.3 passed — {sum(p.numel() for p in gpt.parameters()):,} params")
"""),

    md("### Exercise 7.4 (stretch) — Why does scaling by √d_k matter?\nFor large `d_k`, the dot products grow large → softmax saturates → gradients vanish.\n\nDemonstrate this:\n1. Compute attention scores with and without the scaling factor for `d_k=512`\n2. Print the std of scores before softmax\n3. Print the entropy of the resulting attention weights (high entropy = spread attention; low = peaked)"),
    todo("entropy = -(w * w.log()).sum(-1).mean() — compare scaled vs unscaled"),
    code("""\
# Test 7.4 — qualitative
torch.manual_seed(0)
d_k = 512
Q = K = torch.randn(1, 10, d_k)
scores_raw   = (Q @ K.transpose(-2, -1))
scores_scale = scores_raw / math.sqrt(d_k)

w_raw   = F.softmax(scores_raw,   dim=-1)
w_scale = F.softmax(scores_scale, dim=-1)

def entropy(w):
    return -(w * (w + 1e-9).log()).sum(-1).mean()

print(f"Unscaled score std: {scores_raw.std():.1f},  attention entropy: {entropy(w_raw):.3f}")
print(f"Scaled   score std: {scores_scale.std():.1f},  attention entropy: {entropy(w_scale):.3f}")
print("Higher entropy = more distributed attention (better for learning)")
"""),
)

# ══════════════════════════════════════════════════════════════════════════════
# NOTEBOOK 8 — Putting it Together
# ══════════════════════════════════════════════════════════════════════════════
nb8 = nb(
    md("# 08 — Putting It All Together\n\nNo guided examples this time. You build everything from scratch using what you've learned."),

    md("## Project A — Train an MLP on FashionMNIST\n\nFashionMNIST: 28×28 grayscale images, 10 classes. Download and train. Target: >88% test accuracy."),
    code("""\
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
train_ds = datasets.FashionMNIST(root='/tmp/data', train=True,  download=True, transform=transform)
test_ds  = datasets.FashionMNIST(root='/tmp/data', train=False, download=True, transform=transform)
train_dl = DataLoader(train_ds, batch_size=256, shuffle=True,  num_workers=0)
test_dl  = DataLoader(test_ds,  batch_size=256, shuffle=False, num_workers=0)
print(f"Train: {len(train_ds):,}   Test: {len(test_ds):,}")
"""),

    md("### Exercise A — Build & train\nRequirements:\n- Model: your choice (MLP or CNN — CNN will hit 88% easier)\n- Optimizer: AdamW\n- At least 5 epochs\n- Print train/test accuracy each epoch\n- Achieve >88% test accuracy"),
    todo("define model, training loop, print final test accuracy"),
    code("""\
# Test A
assert 'test_acc' in dir(), "define test_acc = final test accuracy (float 0-1)"
assert test_acc > 0.88, f"target is >88%, got {test_acc*100:.1f}%"
print(f"✓ Project A passed — test accuracy: {test_acc*100:.1f}%")
"""),

    md("## Project B — Bigram Language Model (Karpathy-style)\n\nReproduce the BigramLanguageModel from lesson 0, but fix all the bugs and make it actually generate text."),
    code("""\
# Tiny Shakespeare (or any text)
import urllib.request
url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
try:
    with urllib.request.urlopen(url, timeout=5) as r:
        text = r.read().decode()
    print(f"Downloaded {len(text):,} chars")
except:
    # Fallback: synthetic text
    text = "hello world this is pytorch " * 500
    print("Using synthetic text fallback")

chars     = sorted(set(text))
vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join(itos[i] for i in l)

data   = torch.tensor(encode(text), dtype=torch.long)
split  = int(0.9 * len(data))
train_data, val_data = data[:split], data[split:]
print(f"vocab_size={vocab_size}, train={len(train_data):,}, val={len(val_data):,}")
"""),

    md("### Exercise B\n1. Fix the `BigramLanguageModel` from the top of this session (the `forward` signature bug, the incomplete `generate`)\n2. Add a `get_batch` function\n3. Train for 5000 steps\n4. Generate 200 characters of text"),
    todo("BigramLanguageModel.forward(idx, targets=None), generate loop, get_batch"),
    code("""\
# Test B
assert 'BigramLanguageModel' in dir()
assert 'generated_text' in dir(), "define generated_text = model.generate(...) decoded"
assert len(generated_text) >= 100, "generate at least 100 chars"
print("✓ Project B — generated text:")
print(generated_text[:300])
"""),

    md("## Project C (stretch) — Your own character-level LSTM LM\n\nReplace the bigram model with an LSTM-based language model.\n- Embedding(vocab_size, 64) → LSTM(64, 256, 2 layers) → Linear(256, vocab_size)\n- Compare the generated text quality to the bigram model after same training steps"),
    todo("LSTMLanguageModel — note: you need to handle h0/c0 state between batches"),
    code("""\
# Test C (qualitative)
if 'LSTMLanguageModel' in dir():
    model = LSTMLanguageModel(vocab_size)
    # train and generate
    print("LSTM model defined ✓")
else:
    print("Skipped — come back to this one")
"""),
)

# ══════════════════════════════════════════════════════════════════════════════
# Write all notebooks
# ══════════════════════════════════════════════════════════════════════════════
notebooks = [
    ("01_tensors.ipynb",             nb1),
    ("02_autograd.ipynb",            nb2),
    ("03_nn_module.ipynb",           nb3),
    ("04_loss_optimizers.ipynb",     nb4),
    ("05_training_loop.ipynb",       nb5),
    ("06_rnn_lstm.ipynb",            nb6),
    ("07_attention_transformer.ipynb", nb7),
    ("08_putting_it_together.ipynb", nb8),
]

for fname, notebook in notebooks:
    path = os.path.join(HERE, fname)
    nbf.write(notebook, path)
    print(f"wrote {fname}")

print("\nDone — open any .ipynb in Jupyter or VS Code.")
