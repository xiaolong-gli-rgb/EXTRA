"""Dataset loading for EXTRA."""

import logging
import pickle

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)
__all__ = ["MMDataset", "MMDataLoader"]


class MMDataset(Dataset):
    def __init__(self, args, mode="train"):
        self.mode = mode
        self.args = args
        loaders = {
            "mosi": self._load_data,
            "mosei": self._load_data,
        }
        loaders[args.datasetName]()

    def _load_data(self):
        with open(self.args.dataPath, "rb") as file:
            split = pickle.load(file)[self.mode]

        text_key = self.args.text_bert if self.args.use_bert else "text"
        self.text = split[text_key].astype(np.float32)
        self.vision = split["vision"].astype(np.float32)
        self.audio = split["audio"].astype(np.float32)
        self.audio_clue_bert = split["audio_clue_bert"].astype(np.float32)
        self.visual_clue_bert = split["visual_clue_bert"].astype(np.float32)
        self.text_clue_bert = split["text_clue_bert"].astype(np.float32)

        self.rawText = split["raw_text"]
        self.ids = split["id"]
        label_prefix = self.args.train_mode + "_labels"
        self.labels = {"M": split[label_prefix].astype(np.float32)}

        if not self.args.need_data_aligned:
            self.audio_lengths = split["audio_lengths"]
            self.vision_lengths = split["vision_lengths"]

        self.audio[np.isneginf(self.audio)] = 0
        self.vision[np.isneginf(self.vision)] = 0

        if self.args.need_truncated:
            self._truncate()
        if self.args.need_normalize:
            self._normalize()

        logger.info(
            "%s data loaded: text=%s, audio=%s, vision=%s, "
            "audio_clue=%s, visual_clue=%s, text_clue=%s",
            self.mode,
            self.text.shape,
            self.audio.shape,
            self.vision.shape,
            self.audio_clue_bert.shape,
            self.visual_clue_bert.shape,
            self.text_clue_bert.shape,
        )

    @staticmethod
    def _truncate_text(features, length):
        if features.shape[2] >= length:
            return features[:, :, :length]
        padding = np.zeros(
            (features.shape[0], features.shape[1], length - features.shape[2]),
            dtype=features.dtype,
        )
        return np.concatenate((features, padding), axis=2)

    @staticmethod
    def _truncate_modality(features, length):
        if features.shape[1] == length:
            return features

        truncated = []
        zero_frame = np.zeros(features.shape[2], dtype=features.dtype)
        for instance in features:
            for index, frame in enumerate(instance):
                if np.array_equal(frame, zero_frame):
                    if index + length >= features.shape[1]:
                        truncated.append(instance[index : index + length])
                        break
                else:
                    truncated.append(instance[index : index + length])
                    break
        return np.asarray(truncated)

    def _truncate(self):
        text_length, audio_length, video_length = self.args.seq_lens
        self.text = self._truncate_text(self.text, text_length)
        self.audio = self._truncate_modality(self.audio, audio_length)
        self.vision = self._truncate_modality(self.vision, video_length)
        self.audio_clue_bert = self._truncate_text(self.audio_clue_bert, 50)
        self.visual_clue_bert = self._truncate_text(self.visual_clue_bert, 50)
        self.text_clue_bert = self._truncate_text(self.text_clue_bert, 50)

    def _normalize(self):
        self.vision = np.mean(
            np.transpose(self.vision, (1, 0, 2)), axis=0, keepdims=True
        )
        self.audio = np.mean(np.transpose(self.audio, (1, 0, 2)), axis=0, keepdims=True)
        self.vision = np.nan_to_num(self.vision)
        self.audio = np.nan_to_num(self.audio)
        self.vision = np.transpose(self.vision, (1, 0, 2))
        self.audio = np.transpose(self.audio, (1, 0, 2))

    def __len__(self):
        return len(self.labels["M"])

    def get_seq_len(self):
        text_length = self.text.shape[2] if self.args.use_bert else self.text.shape[1]
        return text_length, self.audio.shape[1], self.vision.shape[1]

    def get_feature_dim(self):
        return self.text.shape[2], self.audio.shape[2], self.vision.shape[2]

    def __getitem__(self, index):
        sample = {
            "raw_text": self.rawText[index],
            "text": torch.as_tensor(self.text[index]),
            "audio": torch.as_tensor(self.audio[index]),
            "vision": torch.as_tensor(self.vision[index]),
            "index": index,
            "id": self.ids[index],
            "labels": {
                key: torch.as_tensor(value[index].reshape(-1))
                for key, value in self.labels.items()
            },
            "audio_clue_bert": torch.as_tensor(self.audio_clue_bert[index]),
            "visual_clue_bert": torch.as_tensor(self.visual_clue_bert[index]),
            "text_clue_bert": torch.as_tensor(self.text_clue_bert[index]),
        }
        if not self.args.need_data_aligned:
            sample["audio_lengths"] = self.audio_lengths[index]
            sample["vision_lengths"] = self.vision_lengths[index]
        return sample


def MMDataLoader(args):
    datasets = {
        split: MMDataset(args, mode=split) for split in ("train", "valid", "test")
    }
    if hasattr(args, "seq_lens"):
        args.seq_lens = datasets["train"].get_seq_len()

    return {
        split: DataLoader(
            dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=split == "train",
        )
        for split, dataset in datasets.items()
    }
