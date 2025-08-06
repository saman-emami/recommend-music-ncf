import torch
from torch.utils.data import Dataset


class LastFMDataset(Dataset):
    def __init__(self, pairs, labels):
        self.pairs = torch.tensor(pairs, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.pairs[idx], self.labels[idx]
