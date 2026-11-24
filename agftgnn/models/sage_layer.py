from torch import nn


class MeanSAGELayer(nn.Module):
    def __init__(self, in_width, out_width):
        super().__init__()
        self.self_projection = nn.Linear(in_width, out_width)
        self.neighbor_projection = nn.Linear(in_width, out_width, bias=False)

    def forward(self, root_features, neighbor_mean):
        return self.self_projection(root_features) + self.neighbor_projection(neighbor_mean)
