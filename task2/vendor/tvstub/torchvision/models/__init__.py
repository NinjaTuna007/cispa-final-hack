# dummy: satisfies `from torchvision import models` in perceptual_loss.py.
def __getattr__(name):
    raise RuntimeError(f"torchvision.models.{name} is stubbed and unavailable")
