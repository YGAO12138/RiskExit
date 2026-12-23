from __future__ import annotations

from typing import Sequence, Tuple

from torchvision import transforms


def build_face_transforms(input_size: int, mean: Sequence[float], std: Sequence[float]):
    """
    Phase-1 face-only FAS transforms.

    Deliberately mild augmentation:
    - horizontal flip
    - small color jitter
    - occasional Gaussian blur

    Strong illumination invariance / physical augmentation belongs to a later
    experiment, not the initial E1 baseline.
    """
    mean = tuple(float(x) for x in mean)
    std = tuple(float(x) for x in std)

    train_tf = transforms.Compose(
        [
            transforms.Resize((input_size, input_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(
                brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02
            ),
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.10
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    eval_tf = transforms.Compose(
        [
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return train_tf, eval_tf
