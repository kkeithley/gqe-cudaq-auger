from torch.utils.data import Dataset
import numpy as np

class DummyDataset(Dataset):
    def __init__(self, total):
        self.total = total

    def __len__(self):
        return self.total

    def __getitem__(self, idx):
        return {"idx": np.array([0])}
