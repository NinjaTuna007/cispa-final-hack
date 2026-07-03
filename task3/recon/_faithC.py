import lib, torch, replica, numpy as np
import torch.nn.functional as F
from skimage.restoration import denoise_tv_chambolle

def transmit(i):
    m=lib.state(i); cw=m['conv.weight'].float(); cb=m['conv.bias'].float()
    center=cw[:,:,1,1]
    tmap=[int(center[:,ic].argmax()) for ic in range(3)]
    M=torch.stack([cw[tmap[oc]].sum(dim=(1,2)) for oc in range(3)])
    ctap=torch.tensor([center[tmap[oc],oc] for oc in range(3)])
    tbias=torch.tensor([cb[tmap[oc]] for oc in range(3)])
    return tmap,M,ctap,tbias

def tvd(sel,w):
    out=np.stack([denoise_tv_chambolle(im.numpy().transpose(1,2,0),weight=w,channel_axis=2) for im in sel])
    return torch.from_numpy(out).permute(0,3,1,2).float()

def ups(rgb,up):
    return F.interpolate(rgb,size=(64,64),mode=up,align_corners=False) if rgb.shape[-1]!=64 else rgb

def build(feat_noisy,tmap,M,ctap,tbias,act,color,up):
    z=lib._inv_act(feat_noisy[:,tmap,:,:],act)
    if color=='full':
        rgb=torch.einsum('oc,nchw->nohw',torch.linalg.inv(M),(z-tbias.view(1,3,1,1)))
    else:
        rgb=(z-tbias.view(1,3,1,1))/ctap.view(1,3,1,1)
    return ups(rgb,up)

def make(color,up,w=0.5):
    def f(cand,conf,gdict,faces,i):
        gd=lib.grads(i); C,H,Wd=gd['feature_shape']; act=gd['activation']
        W,b=gdict['fc1.weight'].float(),gdict['fc1.bias'].float()
        feat=(W/b[:,None]).reshape(-1,C,H,Wd)
        tmap,M,ctap,tbias=transmit(i)
        # calibrate feat-level noise so the CENTER/BILINEAR final matches real in-range
        target=replica.real_inr(i)
        torch.manual_seed(1); noise=torch.randn_like(feat)
        def inr(a):
            fn=feat+a*noise
            r=build(fn,tmap,M,ctap,tbias,act,'center','bilinear').clamp(-9,9)
            return ((r>=0)&(r<=1)).float().mean().item()
        lo,hi=0.0,3.0
        if inr(0.0)>target:
            for _ in range(22):
                a=(lo+hi)/2; lo,hi=(a,hi) if inr(a)>target else (lo,a)
        else:
            a=0.0
        feat_noisy=feat+a*noise
        rgb=build(feat_noisy,tmap,M,ctap,tbias,act,color,up)
        sel=rgb[b.abs().argsort(descending=True)[:128]].clamp(0,1)
        return tvd(sel,w)
    return f

if __name__=='__main__':
    for i in [2,3,7]:
        res={}
        for color in ['center','full']:
            for up in ['bilinear','bicubic']:
                res[(color,up)]=np.mean([replica.eval_recon(i,make(color,up),seed=s) for s in range(5)])
        base=res[('center','bilinear')]
        print(f"model{i} faithful(5seeds) base={base:.4f}")
        for k,v in res.items():
            print(f"    {k[0]:6}/{k[1]:8} = {v:.4f}  ({v-base:+.4f})")
