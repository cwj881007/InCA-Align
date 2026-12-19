import json
from pathlib import Path

import torch
from torch import Tensor, nn


class GroupAttention(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.energy = nn.Sequential(
            nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1, bias=False)
        )

    def forward(self, values: Tensor, groups: Tensor, count: int) -> Tensor:
        logits: Tensor = self.energy(values).flatten().float()
        largest = logits.new_full((count,), -torch.inf)
        largest.scatter_reduce_(0, groups, logits.detach(), reduce="amax")
        positive = (logits - largest[groups]).exp()
        mass = logits.new_zeros(count).index_add_(0, groups, positive)
        weights = positive / mass[groups]
        pooled = logits.new_zeros(count, values.size(-1))
        return pooled.index_add_(0, groups, values.float() * weights[:, None])


class AbstractBert(nn.Module):
    def __init__(self, folder: Path):
        super().__init__()
        config = json.loads((folder / "config.json").read_text())
        if config["model_type"] != "bert" or config["hidden_act"] != "gelu":
            raise ValueError("Expected the PubMedBERT encoder")
        self.width = int(config["hidden_size"])
        self.word = nn.Embedding(config["vocab_size"], self.width, padding_idx=0)
        self.location = nn.Embedding(config["max_position_embeddings"], self.width)
        self.segment = nn.Embedding(config["type_vocab_size"], self.width)
        self.layer_norm = nn.LayerNorm(self.width, eps=config.get("layer_norm_eps", 1e-12))
        self.dropout = nn.Dropout(config["hidden_dropout_prob"])
        self.layers = nn.ModuleList()
        for _ in range(config["num_hidden_layers"]):
            layer = nn.TransformerEncoderLayer(
                self.width,
                config["num_attention_heads"],
                dim_feedforward=config["intermediate_size"],
                activation="gelu",
                batch_first=True,
                dropout=config["hidden_dropout_prob"],
                layer_norm_eps=self.layer_norm.eps,
            )
            layer.dropout.p = 0.0
            layer.self_attn.dropout = config["attention_probs_dropout_prob"]
            self.layers.append(layer)
        self.import_weights(folder / "pytorch_model.bin")

    def import_weights(self, path: Path) -> None:
        state = torch.load(path, map_location="cpu", weights_only=True)
        mapped: dict[str, Tensor] = {}
        for dest, source in (
            ("word", "word_embeddings"),
            ("location", "position_embeddings"),
            ("segment", "token_type_embeddings"),
            ("layer_norm", "LayerNorm"),
        ):
            for suffix in ("weight", "bias") if dest == "layer_norm" else ("weight",):
                mapped[f"{dest}.{suffix}"] = state[f"bert.embeddings.{source}.{suffix}"]
        transforms = {
            "self_attn.out_proj": "attention.output.dense",
            "norm1": "attention.output.LayerNorm",
            "linear1": "intermediate.dense",
            "linear2": "output.dense",
            "norm2": "output.LayerNorm",
        }
        for i in range(len(self.layers)):
            prefix = f"bert.encoder.layer.{i}."
            for field in ("weight", "bias"):
                parts = [
                    state[prefix + f"attention.self.{p}.{field}"] for p in ("query", "key", "value")
                ]
                mapped[f"layers.{i}.self_attn.in_proj_{field}"] = torch.cat(parts)
                for name, source in transforms.items():
                    mapped[f"layers.{i}.{name}.{field}"] = state[prefix + source + "." + field]
        self.load_state_dict(mapped, strict=True)

    def forward(self, ids: Tensor) -> Tensor:
        positions = torch.arange(ids.size(1), device=ids.device)
        embedding = self.word(ids) + self.segment(torch.zeros_like(ids)) + self.location(positions)
        x: Tensor = self.dropout(self.layer_norm(embedding))
        padding = ids.eq(0)
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=padding)
        return x


class ReportEncoder(nn.Module):
    def __init__(self, folder: Path, joint: int):
        super().__init__()
        self.bert = AbstractBert(folder)
        width = self.bert.width
        self.words = GroupAttention(width)
        self.sentences = GroupAttention(width)
        self.project = nn.Linear(width, joint)

    def forward(self, tokens: Tensor, groups: Tensor) -> Tensor:
        hidden = self.bert(tokens)
        counts = groups.amax(1) + 1
        offsets = counts.cumsum(0) - counts
        valid = groups >= 0
        owner = (groups + offsets[:, None])[valid]
        documents = torch.arange(len(groups), device=groups.device).repeat_interleave(counts)
        sentence = self.words(hidden[valid], owner, len(documents))
        summary = self.sentences(sentence, documents, len(groups))
        projection: Tensor = self.project(summary)
        return projection
