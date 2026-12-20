"""Exact whole-trial ordering and padding used by the joint family."""
import hashlib
import random
import numpy as np
import torch

def canonical_frame(frame):
    result=frame.copy()
    result['_tie']=[hashlib.sha256(('rice-milling-tie-v1|'+str(x)).encode()).hexdigest() for x in result.row_id]
    return result.sort_values(['trial_id','_tie'],kind='stable').drop(columns='_tie').reset_index(drop=True)


def seed_everything(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False


def groups_from(frame,x,labels=True):
    output=[]
    for trial,idx in frame.groupby('trial_id',sort=True).indices.items():
        idx=np.asarray(idx)
        output.append({'trial_id':str(trial),'indices':idx,'x':x[idx],
          'h':frame.head_rice_pct.to_numpy(dtype=float)[idx] if labels else np.zeros(len(idx)),
          'yield':frame.grain_yield.to_numpy(dtype=float)[idx]})
    return output


def pack(groups,device):
    b=len(groups);n=max(len(g['x']) for g in groups);d=groups[0]['x'].shape[1]
    x=np.zeros((b,n,d),np.float32);h=np.zeros((b,n),np.float32);y=np.ones((b,n),np.float64);mask=np.zeros((b,n),bool)
    for i,g in enumerate(groups):
        size=len(g['x']);x[i,:size]=g['x'];h[i,:size]=g['h'];y[i,:size]=g['yield'];mask[i,:size]=True
    return tuple(torch.as_tensor(a,device=device) for a in (x,mask,h,y))
