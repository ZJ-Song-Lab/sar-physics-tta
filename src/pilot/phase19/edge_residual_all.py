import os
from common import SEEDS
import edge_residual
dev=os.environ.get('EDGE_DEVICE','cuda')
for seed in SEEDS:
 print('BEGIN',seed,flush=True)
 edge_residual.train_one(seed,dev);edge_residual.evaluate_one(seed,dev);print('END',seed,flush=True)
