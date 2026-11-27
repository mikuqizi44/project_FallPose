"""Sequence classifiers used in the fall-detection experiments.

The three legacy classes are kept byte-for-byte compatible with the checkpoints
that were produced before the extended comparison/ablation study.  A new
``ConfigurableSequenceClassifier`` exposes explicit switches for bidirectional
encoding and attention, so structural ablations can be run under the same
training budget instead of being inferred from a comparison between unrelated
architectures.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class LSTMClassifier(nn.Module):
    """A unidirectional LSTM baseline followed by a binary classification head."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        recurrent_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=recurrent_dropout,
            bidirectional=False,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Map [batch, time, features] to [batch, classes] logits."""
        outputs, _ = self.lstm(inputs)
        return self.classifier(outputs[:, -1, :])


class BiLSTMClassifier(nn.Module):
    """A bidirectional LSTM using the final forward/backward hidden states."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        recurrent_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=recurrent_dropout,
            bidirectional=True,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, num_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.lstm(inputs)
        final_forward = hidden[-2]
        final_backward = hidden[-1]
        return self.classifier(torch.cat([final_forward, final_backward], dim=1))


class BiLSTMAttentionClassifier(nn.Module):
    """A BiLSTM with learned additive attention over all time steps."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
        num_classes: int = 2,
        attention_size: int = 64,
    ) -> None:
        super().__init__()
        recurrent_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=recurrent_dropout,
            bidirectional=True,
        )
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, attention_size),
            nn.Tanh(),
            nn.Linear(attention_size, 1),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, num_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs, _ = self.lstm(inputs)
        scores = self.attention(outputs).squeeze(-1)
        weights = torch.softmax(scores, dim=1)
        context = torch.sum(outputs * weights.unsqueeze(-1), dim=1)
        return self.classifier(context)


class MultiHeadTemporalAttention(nn.Module):
    """Multi-head time attention with a learned query over LSTM time steps.

    The learned query works like a class token: it lets the model emphasise the
    imbalance / rapid-descent / grounded time steps of a fall window instead of
    averaging every frame uniformly.
    """

    def __init__(
        self,
        feature_size: int,
        attention_size: int = 64,
        num_heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if attention_size % num_heads != 0:
            raise ValueError("attention_size must be divisible by attention_heads")
        self.num_heads = int(num_heads)
        self.head_dim = attention_size // self.num_heads
        self.scale = math.sqrt(self.head_dim)
        self.query = nn.Parameter(torch.empty(1, 1, attention_size))
        nn.init.xavier_uniform_(self.query)
        self.query_proj = nn.Linear(attention_size, attention_size)
        self.key_proj = nn.Linear(feature_size, attention_size)
        self.value_proj = nn.Linear(feature_size, attention_size)
        self.output_proj = nn.Linear(attention_size, feature_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, outputs: torch.Tensor) -> torch.Tensor:
        batch, time, _ = outputs.shape
        query = self.query_proj(self.query).expand(batch, -1, -1)
        key = self.key_proj(outputs)
        value = self.value_proj(outputs)
        query = query.reshape(batch, self.num_heads, 1, self.head_dim)
        key = key.reshape(batch, time, self.num_heads, self.head_dim).transpose(1, 2)
        value = value.reshape(batch, time, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(query, key.transpose(-1, -2)) / self.scale
        weights = torch.softmax(scores, dim=-1)
        context = torch.matmul(self.dropout(weights), value)
        context = context.transpose(1, 2).reshape(batch, self.num_heads * self.head_dim)
        return self.output_proj(context), weights.detach()


class ConfigurableSequenceClassifier(nn.Module):
    """One network with switches for controlled structural ablations.

    ``bidirectional`` and ``use_attention`` are the two structural factors in
    the ablation study.  ``use_final_state`` concatenates the LSTM's final
    hidden state to the attention context (hybrid pooling), which keeps the
    explicit end-of-window information that plain attention can wash out.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
        num_classes: int = 2,
        bidirectional: bool = True,
        use_attention: bool = True,
        attention_type: str = "additive",
        attention_size: int = 64,
        attention_heads: int = 4,
        attention_dropout: float = 0.0,
        use_final_state: bool = False,
        use_layer_norm: bool = False,
    ) -> None:
        super().__init__()
        self.bidirectional = bool(bidirectional)
        self.use_attention = bool(use_attention)
        self.attention_type = str(attention_type).lower()
        self.use_final_state = bool(use_final_state)
        self.directions = 2 if self.bidirectional else 1
        self.feature_size = hidden_size * self.directions
        recurrent_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=recurrent_dropout,
            bidirectional=self.bidirectional,
        )

        self.additive_attention: nn.Module | None = None
        self.multihead_attention: nn.Module | None = None
        if self.use_attention:
            if self.attention_type == "additive":
                self.additive_attention = nn.Sequential(
                    nn.Linear(self.feature_size, attention_size),
                    nn.Tanh(),
                    nn.Linear(attention_size, 1),
                )
            elif self.attention_type in ("multihead", "mha"):
                self.multihead_attention = MultiHeadTemporalAttention(
                    feature_size=self.feature_size,
                    attention_size=int(attention_size),
                    num_heads=int(attention_heads),
                    dropout=float(attention_dropout),
                )
                self.attention_type = "multihead"
            else:
                raise ValueError(f"Unsupported attention_type: {attention_type}")

        # The final state is concatenated only when attention is enabled.
        # Without attention the representation is either the final state or the
        # last time step, both of which have ``feature_size`` columns.
        concatenate_final_state = self.use_attention and self.use_final_state
        representation_size = self.feature_size * (2 if concatenate_final_state else 1)
        self.normalization: nn.Module = (
            nn.LayerNorm(representation_size) if use_layer_norm else nn.Identity()
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(representation_size, num_classes),
        )
        self.last_attention_weights: torch.Tensor | None = None

    def _final_state(self, outputs: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        if self.bidirectional:
            return torch.cat([hidden[-2], hidden[-1]], dim=1)
        return hidden[-1]

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs, (hidden, _) = self.lstm(inputs)
        representation = self._final_state(outputs, hidden) if self.use_final_state else None

        if self.use_attention:
            if self.multihead_attention is not None:
                context, weights = self.multihead_attention(outputs)
            else:
                assert self.additive_attention is not None
                scores = self.additive_attention(outputs).squeeze(-1)
                weights = torch.softmax(scores, dim=1)
                context = torch.sum(outputs * weights.unsqueeze(-1), dim=1)
            self.last_attention_weights = weights.detach()
            representation = context if representation is None else torch.cat(
                [context, representation], dim=1
            )
        elif representation is None:
            representation = outputs[:, -1, :]

        return self.classifier(self.normalization(representation))


def create_sequence_model(config: dict) -> nn.Module:
    """Build the configured model while keeping all experiments on one API.

    Legacy model names produce exactly the original architectures, so existing
    checkpoints remain loadable.  ``attention_v2`` / ``sequence`` use the new
    configurable network and read the structural switches from ``config``.
    """
    common = {
        "input_size": int(config["input_size"]),
        "hidden_size": int(config["hidden_size"]),
        "num_layers": int(config["num_layers"]),
        "dropout": float(config["dropout"]),
        "num_classes": int(config["num_classes"]),
    }
    model_name = str(config["model_name"]).lower()
    if model_name == "lstm":
        return LSTMClassifier(**common)
    if model_name == "bilstm":
        return BiLSTMClassifier(**common)
    if model_name == "bilstm_attention":
        return BiLSTMAttentionClassifier(
            **common, attention_size=int(config.get("attention_size", common["hidden_size"]))
        )
    if model_name in ("attention_v2", "bilstm_attention_v2"):
        return ConfigurableSequenceClassifier(
            **common,
            bidirectional=True,
            use_attention=True,
            attention_type=str(config.get("attention_type", "multihead")),
            attention_size=int(config.get("attention_size", common["hidden_size"])),
            attention_heads=int(config.get("attention_heads", 4)),
            attention_dropout=float(config.get("attention_dropout", 0.0)),
            use_final_state=bool(config.get("use_final_state", True)),
            use_layer_norm=bool(config.get("use_layer_norm", True)),
        )
    if model_name in ("sequence", "sequence_ablation", "configurable"):
        return ConfigurableSequenceClassifier(
            **common,
            bidirectional=bool(config.get("bidirectional", True)),
            use_attention=bool(config.get("use_attention", True)),
            attention_type=str(config.get("attention_type", "additive")),
            attention_size=int(config.get("attention_size", common["hidden_size"])),
            attention_heads=int(config.get("attention_heads", 4)),
            attention_dropout=float(config.get("attention_dropout", 0.0)),
            use_final_state=bool(config.get("use_final_state", False)),
            use_layer_norm=bool(config.get("use_layer_norm", False)),
        )
    raise ValueError(f"Unsupported model_name: {model_name}")
