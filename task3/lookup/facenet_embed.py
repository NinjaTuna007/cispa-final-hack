"""FaceNet (InceptionResnetV1, vggface2) embedding for the lookup matcher.

We only need the recognition backbone. facenet_pytorch's package __init__ eagerly
imports MTCNN -> torchvision, which isn't installed (and torch here is 2.12, no matching
torchvision wheel). So we stub torchvision just enough for the import to succeed; we never
call MTCNN. The InceptionResnetV1 module itself depends only on torch.

Usage:
    from lookup.facenet_embed import Embedder
    emb = Embedder(device="mps")
    v = emb.embed(x)   # x: (N,3,64,64) float[0,1] or uint8 -> (N,512) L2-normalized float32
"""
import sys, types


def _stub_torchvision():
    if "torchvision" in sys.modules:
        return
    tv = types.ModuleType("torchvision")
    tr = types.ModuleType("torchvision.transforms")
    fn = types.ModuleType("torchvision.transforms.functional")
    ops = types.ModuleType("torchvision.ops")
    boxes = types.ModuleType("torchvision.ops.boxes")
    boxes.batched_nms = lambda *a, **k: None
    boxes.nms = lambda *a, **k: None
    ops.boxes = boxes
    ops.batched_nms = boxes.batched_nms
    ops.nms = boxes.nms
    tr.functional = fn
    tv.transforms = tr
    tv.ops = ops
    sys.modules.update({
        "torchvision": tv, "torchvision.transforms": tr,
        "torchvision.transforms.functional": fn, "torchvision.ops": ops,
        "torchvision.ops.boxes": boxes,
    })


class Embedder:
    def __init__(self, device="cpu", size=160):
        _stub_torchvision()
        import torch
        from facenet_pytorch import InceptionResnetV1
        self.torch = torch
        self.device = device
        self.size = size
        self.net = InceptionResnetV1(pretrained="vggface2").eval().to(device)

    def embed(self, x, batch=256):
        """x: (N,3,64,64) in [0,1] float or uint8. Returns (N,512) float32 L2-normalized (CPU)."""
        import torch
        import torch.nn.functional as F
        if x.dtype == torch.uint8:
            x = x.float().div(255)
        outs = []
        with torch.no_grad():
            for s in range(0, x.shape[0], batch):
                xb = x[s:s + batch].to(self.device)
                if xb.shape[-1] != self.size:
                    xb = F.interpolate(xb, size=(self.size, self.size), mode="bilinear", align_corners=False)
                xb = (xb - 0.5) / 0.5                      # facenet fixed standardization
                e = self.net(xb)
                e = F.normalize(e, dim=1)
                outs.append(e.float().cpu())
        return torch.cat(outs, 0)


if __name__ == "__main__":
    import torch
    e = Embedder(device="mps")
    v = e.embed(torch.rand(5, 3, 64, 64))
    print("embed", v.shape, "norm", float(v.norm(dim=1).mean()))
