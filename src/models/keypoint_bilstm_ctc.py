"""BiLSTM trained with connectionist temporal classification on hand keypoints."""

from __future__ import annotations

import torch
import torch.nn as nn


class BiLSTMCTC(nn.Module):
    def __init__(
        self,
        num_classes: int,
        input_dim: int = 42 * 7,
        hidden: int = 128,
        layers: int = 2,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.blank = num_classes
        self.projection = nn.Linear(input_dim, hidden)
        self.lstm = nn.LSTM(
            hidden, hidden, num_layers=layers, batch_first=True, bidirectional=True
        )
        self.head = nn.Linear(hidden * 2, num_classes + 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Returns logits of shape (T, B, C + 1) for the CTC loss.
        batch, frames = x.shape[:2]
        features = torch.relu(self.projection(x.reshape(batch, frames, -1)))
        encoded, _ = self.lstm(features)
        return self.head(encoded).transpose(0, 1)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.forward(x).softmax(dim=-1).transpose(0, 1)
        best = logits.argmax(dim=-1).cpu()
        outputs = []
        for sequence in best:
            collapsed = []
            previous = -1
            for token in sequence.tolist():
                if token != previous and token != self.blank:
                    collapsed.append(token)
                previous = token
            if collapsed:
                outputs.append(collapsed[0])
            else:
                # Fallback when the whole sequence is blank.
                scores = logits[:, :, : self.num_classes].sum(dim=0).mean(dim=0)
                outputs.append(int(scores.argmax().item()))
        return torch.tensor(outputs, device=x.device)
