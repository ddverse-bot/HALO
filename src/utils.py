import random
import numpy as np
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEEDS = [0, 1, 2, 3, 4]                        # 5 seeds used by the HALO sweep
LABEL_BUDGETS = [0.01, 0.03, 0.05, 0.10, 0.20]  # 5 label budgets used by the HALO sweep
BUDGET_NAMES = ["1%", "3%", "5%", "10%", "20%"]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
