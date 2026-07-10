import lib, torch, replica, numpy as np
import torch.nn.functional as F
from skimage.restoration import denoise_tv_chambolle
from cnn_downsample import transmit, _descale, CONFIG

def tvd(sel,w):
    out=np.stack([denoise_tv_chambolle(im.numpy().transpose(1,2,0),weight=w,channel_axis=2) for im in sel])
    return torch.from_numpy(out).permute(0,3,1,2).float()

def build(feat_noisy,tmap,M,ctap,tbias,act,color,up):
    z=lib._inv_act(feat_noisy[:,tmap,:,:],act)
    rgb=_descale(z,M,ctap,tbias,color)
    if rgb.shape[-1]!=64:
        kw={'align_corners':False} if up in('bilinear','bicubic') else {}
        rgb=F.interpolate(rgb,size=(64,64),mode=up,**kw)
    return rgb

def make(color,up,w=0.5):
    def f(cand,conf,gdict,faces,i):
        gd=lib.grads(i); C,H,Wd=gd['feature_shape']; act=gd['activation']
        W,b=gdict['fc1.weight'].float(),gdict['fc1.bias'].float()
        feat=(W/b[:,None]).reshape(-1,C,H,Wd)
        tmap,M,ctap,tbias=transmit(i)
        target=replica.real_inr(i)
        torch.manual_seed(1); noise=torch.randn_like(feat)
        def inr(a):
            r=build(feat+a*noise,tmap,M,ctap,tbias,act,'center','bilinear')
            return ((r>=0)&(r<=1)).float().mean().item()
        lo,hi=0.0,3.0; a=0.0
        if inr(0.0)>target:
            for _ in range(22):
                a=(lo+hi)/2; lo,hi=(a,hi) if inr(a)>target else (lo,a)
        rgb=build(feat+a*noise,tmap,M,ctap,tbias,act,color,up)
        return tvd(rgb[b.abs().argsort(descending=True)[:128]].clamp(0,1),w)
    return f

if __name__=='__main__':
    seeds=range(7)
    for i in [2,3,7]:
        base=np.mean([replica.eval_recon(i,make('center','bilinear'),seed=s) for s in seeds])
        c,u=CONFIG[i]
        rec=np.mean([replica.eval_recon(i,make(c,u),seed=s) for s in seeds])
        print(f"model{i}: baseline(center,bilinear)={base:.4f}  recommended({c},{u})={rec:.4f}  delta={rec-base:+.4f}  (7 seeds)")
