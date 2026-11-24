import torch
from torch import nn


class AdaptiveGate(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.tabular_projection = nn.Linear(width, width)
        self.graph_projection = nn.Linear(width, width)
        self.gate = nn.Linear(2 * width, width)

    def forward(self, tabular, graph):
        tabular = self.tabular_projection(tabular)
        graph = self.graph_projection(graph)
        weight = torch.sigmoid(self.gate(torch.cat((tabular, graph), dim=-1)))
        return weight * tabular + (1.0 - weight) * graph
