import torch
from torch import nn


class FeatureTokenizer(nn.Module):
    def __init__(self, numeric_columns, cardinalities, width):
        super().__init__()
        self.register_buffer("numeric_columns", torch.tensor(numeric_columns, dtype=torch.long))
        self.numeric_weight = nn.Parameter(torch.empty(len(numeric_columns), width))
        self.numeric_bias = nn.Parameter(torch.zeros(len(numeric_columns), width))
        self.cls = nn.Parameter(torch.empty(1, 1, width))
        nn.init.normal_(self.numeric_weight, std=0.02)
        nn.init.normal_(self.cls, std=0.02)
        self.categories = None
        if cardinalities:
            sizes = torch.tensor(cardinalities, dtype=torch.long)
            self.register_buffer("offsets", sizes.cumsum(0) - sizes)
            self.categories = nn.Embedding(sum(cardinalities), width)
            nn.init.normal_(self.categories.weight, std=0.02)

    def forward(self, features, categories):
        numeric = features.index_select(1, self.numeric_columns)
        tokens = numeric.unsqueeze(-1) * self.numeric_weight + self.numeric_bias
        blocks = [self.cls.expand(len(features), -1, -1), tokens]
        if self.categories is not None:
            blocks.append(self.categories(categories + self.offsets))
        return torch.cat(blocks, dim=1)
