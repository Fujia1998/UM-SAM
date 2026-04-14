"""
https://pytorch.org/docs/stable/notes/randomness.html

torch.use_deterministic_algorithms(True)  can find the nondeterministic behavior
"""

import numpy as np
import random
import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    
    
def seed(random_seed):
    cudnn.benchmark = False
    cudnn.deterministic = True
    
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)


# random_seed = 3407
# g = torch.Generator()
# g.manual_seed(random_seed)
# db_train = BaseDatasets()
# trainloader = DataLoader(db_train, batch_size=32, shuffle=True, num_workers=8, pin_memory=True, worker_init_fn=seed_worker, drop_last=True, generator=g)