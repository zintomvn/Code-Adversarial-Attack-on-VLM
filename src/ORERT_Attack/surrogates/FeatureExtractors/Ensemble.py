from typing import List

from torch import nn

from utils import unit
from .Base import BaseFeatureExtractor


class EnsembleFeatureExtractorORERT(nn.Module):
    """The surrogate CLIPs of the ERT attack, kept in the given order (B16, B32, Laion by default).

    fuse() is the image-text fusion lam * image + (1 - lam) * text, normalised (lam 0.6 image, 0.4 text).
    --no-ensemble runs the same class with a one-element list, so the fuse path of the attack is unchanged.
    """

    def __init__(self, extractors: List[BaseFeatureExtractor], lam):
        super(EnsembleFeatureExtractorORERT, self).__init__()
        self.extractors = nn.ModuleList(extractors)
        self.lam = lam

    def __len__(self):
        return len(self.extractors)

    def __iter__(self):
        return iter(self.extractors)

    def __getitem__(self, index):
        return self.extractors[index]

    def fuse(self, feature, text):
        return unit(self.lam * feature + (1 - self.lam) * text)
