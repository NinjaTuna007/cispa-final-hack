import lib, torch, replica, numpy as np
import torch.nn.functional as F
from skimage.restoration import denoise_tv_chambolle

def transmit(i):
    m = lib.state(i); cw = m['conv.weight'].float(); cb = m['conv.bias'].float()
    center = cw[:,:,1,1]
    tmap=[int(center[:,ic].argmax()) for ic in range(3)]
    M = torch.stack([cw[tmap[oc]].sum(dim=(1,2)) for oc in range(3)])   # (out,in) spatial-sum
    ctap = torch.tensor([center[tmap[oc],oc] for oc in range(3)])
    tbias = torch.tensor([cb[tmap[oc]] for oc in range(3)])
    return tmap, M, ctap, tbias

def A_full(i):
    _,M,ctap,_ = transmit(i); return torch.linalg.inv(M) @ torch.diag(ctap)
def A_diag(i):
    _,M,ctap,_ = transmit(i); return torch.diag(ctap/torch.diag(M))

def tvd(sel, w):
    out=np.stack([denoise_tv_chambolle(im.numpy().transpose(1,2,0),weight=w,channel_axis=2) for im in sel])
    return torch.from_numpy(out).permute(0,3,1,2).float()

# --- Experiment A: color post-transform on given noise-calibrated cand ---
def make_color_pp(mode, w):
    def f(cand,conf,gdict,faces,i):
        sel=cand[conf.argsort(descending=True)[:128]]
        if mode=='full': A=A_full(i); sel=torch.einsum('oc,nchw->nohw',A,sel)
        elif mode=='diag': A=A_diag(i); sel=torch.einsum('oc,nchw->nohw',A,sel)
        return tvd(sel.clamp(0,1), w)
    return f

def base_pp(w):
    def f(cand,conf,gdict,faces,i):
        return tvd(cand[conf.argsort(descending=True)[:128]].clamp(0,1), w)
    return f

# --- Experiment B: upsampler, re-derive low-res from gdict (isolate upsampler) ---
def make_ups(mode_up, color='full', w=0.5):
    def f(cand,conf,gdict,faces,i):
        gd=lib.grads(i); C,H,Wd=gd['feature_shape']; act=gd['activation']
        W,b=gdict['fc1.weight'].float(),gdict['fc1.bias'].float()
        feat=(W/b[:,None]).reshape(-1,C,H,Wd)
        tmap,M,ctap,tbias=transmit(i)
        rgb=feat[:,tmap,:,:]
        z=lib._inv_act(rgb,act)
        if color=='full':
            A=torch.linalg.inv(M)
            rgb=torch.einsum('oc,nchw->nohw',A,(z-tbias.view(1,3,1,1)))
        else:
            rgb=(z-tbias.view(1,3,1,1))/ctap.view(1,3,1,1)
        order=b.abs().argsort(descending=True)[:128]
        rgb=rgb[order]
        if mode_up=='nearest':
            up=F.interpolate(rgb,size=(64,64),mode='nearest')
        elif mode_up=='bilinear':
            up=F.interpolate(rgb,size=(64,64),mode='bilinear',align_corners=False)
        elif mode_up=='bicubic':
            up=F.interpolate(rgb,size=(64,64),mode='bicubic',align_corners=False)
        elif mode_up=='bilinear_ac':
            up=F.interpolate(rgb,size=(64,64),mode='bilinear',align_corners=True)
        return tvd(up.clamp(0,1), w)
    return f

if __name__=='__main__':
    import sys
    exp=sys.argv[1]
    if exp=='A':
        for i in [2,3,7]:
            r={}
            for mode in ['base','diag','full']:
                pp = base_pp(0.5) if mode=='base' else make_color_pp(mode,0.5)
                r[mode]=np.mean([replica.eval_recon(i,pp,seed=s) for s in range(5)])
            db=r['diag']-r['base']; fb=r['full']-r['base']
            print(f"model{i} A(5seeds): base={r['base']:.4f} diag={r['diag']:.4f} full={r['full']:.4f} (diag{db:+.4f} full{fb:+.4f})")
    if exp=='B':
        for i in [2,3,7]:
            r={}
            for u in ['nearest','bilinear','bicubic','bilinear_ac']:
                r[u]=np.mean([replica.eval_recon(i,make_ups(u,'full',0.5),seed=s) for s in range(4)])
            best=max(r,key=r.get)
            print(f'model{i} B(4seeds,full-color): '+' '.join(f'{k}={v:.4f}' for k,v in r.items())+f'  best={best}')
