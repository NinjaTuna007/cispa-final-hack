# Shadow shim for `timm`: this venv can't install real timm (it drags in a
# torchvision that doesn't exist for the nightly torch). rar.py only needs
# timm.layers.Mlp, so we provide a checkpoint-compatible Mlp (params fc1/fc2)
# and nothing else. Placed earlier on sys.path than the real timm.
__version__ = "shim"
