import torch
import argparse

def dump(p, o):
    print(f"Loading {p}...")
    torch.serialization.add_safe_globals([argparse.Namespace])
    d = torch.load(p, map_location='cpu', weights_only=False)
    
    if 'model' in d: d = d['model']
    elif 'state_dict' in d: d = d['state_dict']
    
    with open(o, 'w') as f:
        for k, v in d.items():
            if isinstance(v, torch.Tensor):
                f.write(f"{k}: {list(v.shape)}\n")
            else:
                f.write(f"{k}: {type(v)}\n")
    print(f"Saved {o}")

dump("weights/55M_kd.pth", "weights/manifest_55M_kd.txt")
dump("weights/55M_kd_T4.pth", "weights/manifest_55M_kd_T4.txt")
