"""Export frozen paired 256x256 quantized DSSDD inputs for the GPU run."""
from external_prep import images,torch,np,OUT,sha,SEEDS,hashlib
if __name__=='__main__':
    a=images(dict(disjoint_ossdd={}))
    payload=dict(img=a[:,:2,::2,::2].contiguous().numpy())
    for seed in SEEDS:
        data=torch.load(OUT/f'external_{seed}.pt',weights_only=True)
        for pol,v in data.items():
            payload[f'{seed}_{pol}']=v['full'].numpy()
            payload[f'h{seed}_{pol}']=hashlib.sha256(v['p'].numpy().tobytes()).hexdigest()
    np.savez_compressed(OUT/'compact.npz',**payload)
    print((OUT/'compact.npz').stat().st_size,sha(OUT/'compact.npz'))
