"""Utility for freezing model parameters."""

import torch.nn as nn


def no_grad(module: nn.Module) -> nn.Module:
    for param in module.parameters():
        param.requires_grad = False
    return module


def freeze_model(module: nn.Module) -> nn.Module:
    module.eval()
    return no_grad(module)
