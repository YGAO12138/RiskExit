"""Label order used for the 40 live-face attributes.

This compatibility module follows the CelebA list_attr_celeba.txt header.
CelebA-Spoof assigns the first 40 annotation fields to these labels. Keep
this order when exporting checkpoints and indexing attribute priors.

Dataset references:
https://github.com/ZhangYuanhan-AI/CelebA-Spoof
https://www.tensorflow.org/datasets/catalog/celeb_a
"""

import numpy as np
import torch

from datasets.celeba_spoof_multiscale_context import CelebASpoofMultiScaleContextDataset

FACE_ATTRIBUTE_NAMES = (
    "5_o_Clock_Shadow",
    "Arched_Eyebrows",
    "Attractive",
    "Bags_Under_Eyes",
    "Bald",
    "Bangs",
    "Big_Lips",
    "Big_Nose",
    "Black_Hair",
    "Blond_Hair",
    "Blurry",
    "Brown_Hair",
    "Bushy_Eyebrows",
    "Chubby",
    "Double_Chin",
    "Eyeglasses",
    "Goatee",
    "Gray_Hair",
    "Heavy_Makeup",
    "High_Cheekbones",
    "Male",
    "Mouth_Slightly_Open",
    "Mustache",
    "Narrow_Eyes",
    "No_Beard",
    "Oval_Face",
    "Pale_Skin",
    "Pointy_Nose",
    "Receding_Hairline",
    "Rosy_Cheeks",
    "Sideburns",
    "Smiling",
    "Straight_Hair",
    "Wavy_Hair",
    "Wearing_Earrings",
    "Wearing_Hat",
    "Wearing_Lipstick",
    "Wearing_Necklace",
    "Wearing_Necktie",
    "Young",
)
NUM_FACE_ATTRIBUTES = len(FACE_ATTRIBUTE_NAMES)


class CelebASpoofMultiScaleContextAttributeDataset(CelebASpoofMultiScaleContextDataset):
    """Adapter for genuine-only supervision on the multiscale dataset.

    Bind labels to the original fields while normalizing records, before the
    parent applies its index subset. The resulting matrix is in local subset
    order. Attack images have a zero mask, regardless of the attribute fields
    in the source file. Missing genuine labels fail by default.
    """

    def __init__(self, *args, strict_annotation_check: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.face_attributes = np.zeros(
            (len(self.records), NUM_FACE_ATTRIBUTES), dtype=np.uint8
        )
        self.face_attribute_mask = np.zeros(len(self.records), dtype=np.uint8)
        for row, record in enumerate(self.records):
            labels = record["_attribute_labels"]
            if record["label"] != 0:
                continue
            if labels is None:
                if strict_annotation_check:
                    raise ValueError(
                        f"Missing 40 genuine-face attributes at annotation index {self.record_indices[row]}"
                    )
                continue
            attributes = np.asarray(labels[:NUM_FACE_ATTRIBUTES])
            if attributes.shape != (NUM_FACE_ATTRIBUTES,) or not np.all(
                (attributes == 0) | (attributes == 1)
            ):
                raise ValueError(
                    f"Expected 40 binary attributes at annotation index {self.record_indices[row]}"
                )
            self.face_attributes[row] = attributes
            self.face_attribute_mask[row] = 1

        # A sampled subset can reference a record several times. Discard
        # the full annotation only after every local row has been copied.
        for record in self.records:
            record.pop("_attribute_labels", None)

    def _normalize_record(self, record):
        normalized = super()._normalize_record(record)
        labels = record.get("labels")
        normalized["_attribute_labels"] = (
            labels
            if isinstance(labels, (list, tuple)) and len(labels) >= 44
            else record.get("face_attributes")
        )
        return normalized

    def __getitem__(self, index: int):
        sample = super().__getitem__(index)
        sample["face_attributes"] = torch.as_tensor(
            self.face_attributes[index], dtype=torch.float32
        )
        sample["face_attribute_mask"] = torch.tensor(
            self.face_attribute_mask[index], dtype=torch.float32
        )
        return sample
