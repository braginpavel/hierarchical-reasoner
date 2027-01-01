from types import SimpleNamespace

import torch
from torch import nn

from .training.losses import masked_ce


class Bytes:
    eos_token_id = 256

    def encode(self, text, **kwargs):
        return list(text.encode())


class TinyLM(nn.Module):
    def __init__(self, width=32, context=1024, heads=4):
        super().__init__()
        self.words = nn.Embedding(257, width)
        self.pos = nn.Embedding(context, width)
        self.layer = nn.TransformerEncoderLayer(
            width, heads, 4 * width, 0.0, batch_first=True, norm_first=True
        )
        self.out = nn.Linear(width, 257)

    def get_input_embeddings(self):
        return self.words

    def forward(self, inputs_embeds, attention_mask, position_ids):
        n = inputs_embeds.size(1)
        mask = torch.ones(n, n, dtype=torch.bool, device=inputs_embeds.device).triu(1)
        h = self.layer(
            inputs_embeds + self.pos(position_ids),
            src_mask=mask,
            src_key_padding_mask=~attention_mask.bool(),
        )
        return SimpleNamespace(hidden_states=(h,), logits=self.out(h))


def pretrained(path, quantized=False):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kwargs = {}
    if quantized:
        if not torch.cuda.is_available():
            raise ValueError("4-bit requires CUDA")
        from transformers import BitsAndBytesConfig

        kwargs.update(
            quantization_config=BitsAndBytesConfig(load_in_4bit=True),
            device_map={"": 0},
        )
    return (
        AutoModelForCausalLM.from_pretrained(path, local_files_only=True, **kwargs),
        AutoTokenizer.from_pretrained(path, local_files_only=True),
    )


class Bridge(nn.Module):
    def __init__(self, c, lm, tokenizer):
        super().__init__()
        self.lm = lm.requires_grad_(False).eval()
        self.tokenizer = tokenizer
        width = lm.get_input_embeddings().weight.size(-1)
        self.project = nn.Linear(
            getattr(getattr(lm, "config", None), "hidden_size", width), c.width
        )
        self.queries = nn.Parameter(torch.randn(c.prefix, c.width) * 0.02)
        self.read = nn.MultiheadAttention(c.width, c.heads, batch_first=True)
        self.output = nn.Linear(c.width, width)
        self.chunk = c.chunk

    def train(self, mode=True):
        super().train(mode)
        self.lm.eval()
        return self

    def tokens(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False) + [
            self.tokenizer.eos_token_id
        ]

    def embed(self, tokens):
        return self.lm.get_input_embeddings()(
            torch.tensor(tokens, device=self.queries.device)
        )

    def run(self, x, mask, encode=False):
        pos = (mask.long().cumsum(1) - 1).clamp_min(0)
        return self.lm(
            inputs_embeds=x,
            attention_mask=mask.long(),
            position_ids=pos,
            **(
                {}
                if isinstance(self.lm, TinyLM)
                else {
                    "output_hidden_states": encode,
                    "use_cache": False,
                    "return_dict": True,
                }
            ),
        )

    def encode(self, tokens):
        for chunk in torch.tensor(tokens, device=self.queries.device).split(self.chunk):
            with torch.no_grad():
                x = self.lm.get_input_embeddings()(chunk[None])
                h = self.run(x, torch.ones_like(chunk[None]), True).hidden_states[-1][0]
            yield self.project(h.to(self.project.weight))

    def prefix(self, latent):
        return self.output(
            self.read(self.queries, latent, latent, need_weights=False)[0]
        )

    def decode(self, obs, commands, prefix=None):
        """Return next-token logits aligned to padded command targets, including EOS."""
        prompt = self.embed(obs)
        if prefix is not None:
            prompt = torch.cat([prefix.to(prompt), prompt])
        lengths = torch.tensor(list(map(len, commands)), device=prompt.device)
        n = max(map(len, commands))
        targets = torch.tensor(
            [a + [0] * (n - len(a)) for a in commands], device=prompt.device
        )
        valid = torch.arange(n, device=prompt.device) < lengths[:, None]
        inputs = torch.cat(
            [
                prompt.expand(len(commands), -1, -1),
                self.lm.get_input_embeddings()(targets[:, :-1]),
            ],
            1,
        )
        mask = nn.functional.pad(valid[:, :-1], (len(prompt), 0), value=True)
        logits = self.run(inputs, mask).logits[:, len(prompt) - 1 :].float()
        return logits, targets, valid

    def policy(self, obs, commands, prefix, temperature):
        logits, targets, valid = self.decode(obs, commands, prefix)
        lp = logits.log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        return (lp.masked_fill(~valid, 0).sum(1) / temperature).log_softmax(0)

    def ce(self, obs, command, prefix):
        return masked_ce(*self.decode(obs, [command], prefix))
