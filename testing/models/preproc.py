from models.nemdo_x_and_lap import NEMDO_X_LAP
from models.nemdo_1 import NEMDO1
from models.nemdo_2 import NEMDO2
from models.nemdo_trained import NEMDO
import logging
import pickle as pk
from collections import OrderedDict
import os
import torch
from torch.optim import Adam
import math
from torch_geometric.nn.aggr import SumAggregation

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Architectures a checkpoint can belong to. 'nemdo' is the class written by
# training/main_train_gpu.py, i.e. what any newly trained model will be.
ARCHITECTURES = OrderedDict([
    ('x_and_lap', NEMDO_X_LAP),   # nemdo_x.pth, nemdo_lap.pth
    ('nemdo_1',   NEMDO1),        # nemdo_1.pth
    ('nemdo_2',   NEMDO2),        # nemdo_2.pth
    ('nemdo',     NEMDO),         # training/models/NEMDO_mod.py
])


def _strip_ddp_prefix(weights):
    return OrderedDict(
        (k[len("module."):], v) if k.startswith("module.") else (k, v) for k, v in weights.items())


def load_gnn(path, model_class='auto'):
    """Load a NeMDO checkpoint.

    model_class is one of ARCHITECTURES, or 'auto' to pick the first architecture
    whose parameter names and shapes match the checkpoint exactly.
    """
    attrs = torch.load(path,
                       map_location='cpu',
                       weights_only=False)

    layers = attrs['layers']
    embedding_size = attrs['embedding_size']
    weight_dict = _strip_ddp_prefix(attrs['weights'])

    model_class = model_class.lower()
    if model_class == 'auto':
        candidates = list(ARCHITECTURES.items())
    elif model_class in ARCHITECTURES:
        candidates = [(model_class, ARCHITECTURES[model_class])]
    else:
        raise ValueError(f"model_class must be 'auto' or one of {list(ARCHITECTURES)}, got {model_class!r}")

    model_instance, errors = None, []
    for name, cls in candidates:
        candidate = cls(embedding_size=embedding_size, layers=layers)
        try:
            candidate.load_state_dict(weight_dict)
        except RuntimeError as e:
            errors.append(f"{name}: {str(e).splitlines()[0]}")
            continue
        model_instance, model_class = candidate, name
        break

    if model_instance is None:
        raise RuntimeError(f"{path} does not match any known NeMDO architecture:\n  " + "\n  ".join(errors))

    optimizer = None
    if 'optimizer' in attrs:
        optimizer = Adam(model_instance.parameters())
        optimizer.load_state_dict(attrs['optimizer'])

    logger.info(f"Model loaded from {path} (architecture: {model_class})")

    return model_instance, optimizer

# Used in GNN to compute moments of predicted errors
def monomial_power(polynomial):
    monomial_exponent = []
    for total_polynomial in range(1, polynomial + 1):
        for i in range(total_polynomial + 1):
            monomial_exponent.append((total_polynomial - i, i))
    return monomial_exponent


def calc_moments_torch(inputs, outputs, batch, approximation_order=2):
    mon_power = monomial_power(approximation_order)
    monomial = []

    for power_x, power_y in mon_power:
        inv_factorial = 1.0 / (math.factorial(power_x) * math.factorial(power_y))
        monomial_term = inv_factorial * (inputs[:, 0] ** power_x * inputs[:, 1] ** power_y)

        monomial.append(monomial_term)

    mon = torch.stack(monomial)
    batch = batch.to(torch.long)
    outs = outputs.squeeze(1)
    weighted = mon * outs.unsqueeze(0)

    sum_aggr = SumAggregation()
    mm = []

    for i in range(mon.shape[0]):
        mm.append(sum_aggr(x=weighted[i, :], index=batch, dim=0))

    moments = torch.stack(mm)

    return moments