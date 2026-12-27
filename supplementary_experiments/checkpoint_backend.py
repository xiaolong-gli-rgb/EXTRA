"""Load the platform EXTRA checkpoint without changing trained layers."""

import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from checkpoint_experiments.core import CHANNELS, depth_from_keys, entropy, load_state


class Backend:
    def __init__(self, args):
        import torch
        import transformers

        from core.dataset import MMDataset
        from model.EXTRA import EXTRA

        self.torch, self.args = torch, args
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        self.device = torch.device(args.device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA unavailable; use --device cpu only for CPU execution"
            )
        state = load_state(torch, args.checkpoint)
        depth = depth_from_keys(state, "text_router_moe_trans.encoder.layers.")
        expert_key = (
            "text_router_moe_trans.encoder.layers.0.1.fn.router.topkroute_linear.weight"
        )
        experts = state[expert_key].shape[0]
        if not 1 <= args.baseline_top_k <= experts:
            raise ValueError("baseline-top-k must lie within the trained expert count")
        self.model = EXTRA(
            dataset="mosi",
            fusion_layer_depth=depth,
            num_experts=experts,
            top_k=args.baseline_top_k,
            capacity_factor=1.0,
            dropout=0.0,
            bert_pretrained=str(args.pretrained_model),
        )
        self.model.load_state_dict(state, strict=True)
        del state
        if not torch.equal(self.model.mod_mask, torch.ones(3)):
            raise ValueError("Expected full TAV platform checkpoint")
        self.model.to(self.device).eval().requires_grad_(False)
        self.tokenizer = self.model.bertmodel.get_tokenizer()
        self.experts = experts
        self.moes = [
            module
            for module in self.model.modules()
            if module.__class__.__name__ == "Sample_SparseMoE"
        ]
        with Path(args.data_path).open("rb") as stream:
            raw = pickle.load(stream)
        self.raw = {split: raw[split] for split in ("valid", "test")}
        del raw
        options = SimpleNamespace(
            datasetName="mosi",
            dataPath=str(args.data_path),
            text_bert="text_bert",
            use_bert=True,
            train_mode="regression",
            need_data_aligned=True,
            need_truncated=True,
            need_normalize=False,
            seq_lens=[50, 50, 50],
        )
        self.datasets = {
            split: MMDataset(options, mode=split) for split in ("valid", "test")
        }
        self.capture, self.statistics = False, {}
        self.handles = []
        for layer, moe in enumerate(self.moes):
            self.handles.append(
                moe.router.register_forward_hook(self.router_hook(layer))
            )
        self.handles.append(
            self.model.cls_head.gate.register_forward_hook(self.gate_hook)
        )
        self.metadata = {
            "model": "EXTRA",
            "layers_inferred": depth,
            "experts_inferred": experts,
            "baseline_top_k": args.baseline_top_k,
            "capacity_factor": 1.0,
            "batch_size": 1,
            "strict_state_dict": True,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "preprocessing": "original MMDataset; 50 tokens/frames; no normalization",
            "batch_protocol": "batch=1 matches EXTRA_test.py and avoids expert capacity dropping",
        }

    def router_hook(self, layer):
        def hook(module, inputs, output):
            if self.capture:
                weights = output[0][0].detach().cpu().numpy()
                self.statistics[f"router_L{layer}_entropy"] = entropy(weights)
                for expert, value in enumerate(weights):
                    self.statistics[f"router_L{layer}_E{expert}"] = float(value)
                    self.statistics[f"selected_L{layer}_E{expert}"] = float(
                        expert in output[1][0].tolist()
                    )

        return hook

    def gate_hook(self, module, inputs, output):
        if self.capture:
            weights = self.torch.softmax(output, dim=-1)[0].detach().cpu().numpy()
            for name, value in zip("TAV", weights):
                self.statistics[f"gate_{name}"] = float(value)

    def record(self, split, index):
        raw = self.raw[split]
        sid = raw["id"][index]
        sid = sid.decode("utf-8") if isinstance(sid, bytes) else str(sid)
        result = {
            "id": sid,
            "text": str(raw["raw_text"][index]),
            "truth": float(np.asarray(raw["regression_labels"][index]).reshape(-1)[0]),
        }
        for channel in CHANNELS:
            field = channel + "_clue"
            if field in raw:
                result[field] = str(raw[field][index])
            else:
                tokens = self.datasets[split][index][field + "_bert"][0].long().tolist()
                result[field] = self.tokenizer.decode(tokens, skip_special_tokens=True)
        return result

    def size(self, split):
        return len(self.datasets[split])

    def predict(
        self, split, index, setting=None, overrides=None, trace=False, detail=False
    ):
        torch = self.torch
        top_k = self.args.baseline_top_k if setting is None else int(setting)
        if not 1 <= top_k <= self.experts:
            raise ValueError("top-k outside trained expert count")
        for moe in self.moes:
            moe.top_k = moe.router.top_k = top_k
        sample = self.datasets[split][index]
        fields = {
            "text": "text",
            "audio": "audio",
            "visual": "vision",
            **{c + "_clue": c + "_clue_bert" for c in CHANNELS},
        }
        inputs = {
            target: sample[source].unsqueeze(0).to(self.device)
            for target, source in fields.items()
        }
        for channel, donor in (overrides or {}).items():
            if donor is None:
                encoded = self.tokenizer(
                    "",
                    max_length=50,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                )
                value = torch.stack(
                    [
                        encoded[k][0]
                        for k in ("input_ids", "attention_mask", "token_type_ids")
                    ]
                )
            else:
                value = self.datasets[split][donor][channel + "_clue_bert"]
            inputs[channel + "_clue"] = value.unsqueeze(0).to(self.device)
        self.capture, self.statistics = trace, {}
        with torch.inference_mode():
            result = self.model(**inputs)
        self.capture = False
        return {"M": float(result.item())}, dict(self.statistics), {}
