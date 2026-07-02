# Minimal torchvision stub: this venv runs a nightly torch with no matching
# torchvision. We only need FrozenBatchNorm2d (for timm.layers) and a dummy
# `models` module so the vendored losses import chain succeeds. Real torchvision
# models are never constructed (we don't build the perceptual loss).
__version__ = "0.0.0-stub"
