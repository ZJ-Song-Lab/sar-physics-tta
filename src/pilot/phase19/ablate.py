from reference import *
if __name__=='__main__':
    start()
    for seed in reversed(SEEDS[1:]):
        need=[k for k in ('blend','low','scene') if not fname(k,seed).exists() and (seed,k)!=(42,'scene')]
        if need:
            _,sample=next(data(seed,'fit'))
            for k in need:
                print('reference',k,seed,flush=True)
                safe(lambda dev:fit(seed,sample,k,dev))
            del sample
