
from __future__ import annotations

import torch
from torch import nn


class ModelRNN(nn.Module):

    def __init__(
        self,
        input_size,
        jumlah_kelas=6,
        hidden_size=64,
        num_layers=2,
        dropout=0.3,
        jenis="rnn",
        bidirectional=True,
    ):
        super().__init__()

        arsitektur = {
            "rnn": nn.RNN,
            "lstm": nn.LSTM,
            "gru": nn.GRU,
        }

        jenis = jenis.lower()

        if jenis not in arsitektur:
            raise ValueError("Jenis harus rnn, lstm, atau gru.")

        arah = 2 if bidirectional else 1

        self.jenis = jenis
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional

        self.recurrent = arsitektur[jenis](
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Linear(
            hidden_size * arah,
            jumlah_kelas,
        )

    def forward(self, x):

        if x.ndim != 3:
            raise ValueError(
                "Input harus [batch, sequence, features]."
            )

        _, hidden = self.recurrent(x)

        if self.jenis == "lstm":
            hidden = hidden[0]

        arah = 2 if self.bidirectional else 1

        hidden = hidden.reshape(
            self.num_layers,
            arah,
            x.shape[0],
            self.hidden_size,
        )

        hidden = hidden[-1]

        if self.bidirectional:
            hidden = torch.cat(
                [hidden[0], hidden[1]],
                dim=1,
            )

        return self.classifier(self.dropout(hidden))


def buat_model(
    jenis="rnn",
    input_size=99,
    jumlah_kelas=6,
    hidden_size=64,
    num_layers=2,
    dropout=0.3,
    bidirectional=True,
):
    return ModelRNN(
        input_size=input_size,
        jumlah_kelas=jumlah_kelas,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        jenis=jenis,
        bidirectional=bidirectional,
    )
