import torch.nn as nn


def build_auth_loss() -> nn.Module:
    return nn.BCEWithLogitsLoss()
