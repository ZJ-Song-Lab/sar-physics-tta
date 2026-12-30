import os
from common import SEEDS
import phys_residual
dev=os.environ.get('PHYS_DEVICE','cuda')
for seed in SEEDS:
    print('BEGIN',seed,flush=True)
    phys_residual.train_one(seed,dev)
    phys_residual.evaluate_one(seed,dev)
    print('END',seed,flush=True)
