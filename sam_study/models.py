import torch
from torch import nn


def build_model(name: str, classes: int) -> nn.Module:
    if name == "tiny":
        # Fast offline integration tests; this is not the research architecture.
        return nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1, bias=False), nn.BatchNorm2d(8), nn.ReLU(),
            nn.AvgPool2d(4), nn.Conv2d(8, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, classes),
        )
    if name != "resnet18":
        raise ValueError(name)
    from torchvision.models import resnet18

    model = resnet18(weights=None, num_classes=classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    nn.init.kaiming_normal_(model.conv1.weight, mode="fan_out", nonlinearity="relu")
    model.maxpool = nn.Identity()
    # Avoid in-place activations when differentiating gradients for Hessian products.
    for module in model.modules():
        if isinstance(module, nn.ReLU):
            module.inplace = False
    return model
