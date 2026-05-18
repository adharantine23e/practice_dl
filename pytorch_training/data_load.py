import os
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T
from PIL import Image
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from typing import Tuple, Optional, Callable
load_dotenv()

def visualize_data(data_path: str):
    data = pd.read_csv(data_path)

    # Shape
    print(f"The shape of dataset: {data.shape}")
    # Label
    print(f"Unique label of the dataset: {np.sort(data["label"].unique())}")

    # Distribution
    percentage_distri_label = data["label"].value_counts(normalize= True) * 100
    percentage_distri_label.sort_index().plot(kind="bar", figsize=(12, 5))
    plt.title("Percentage Distribution of Labels")
    plt.xlabel("Label")
    plt.ylabel("Percentage (%)")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig("label_distribution.png")
    plt.close()

    # Plot out image from each label
    fig, axes = plt.subplots(2, len(data["label"].unique()) // 2 + 1, figsize=(10, 5))

    for idx in range(2):
        idx_label = [int(label) for label in data["label"].unique() if label % 2 == idx]
        for col_idx, i in enumerate(idx_label):
            sampled_data = data[data["label"] == i].sample(n = 1).loc[:, "pixel1":"pixel784"].values.reshape(28, 28, 1)
            axes[idx, col_idx].imshow(sampled_data)
            axes[idx, col_idx].axis("off")
            axes[idx, col_idx].set_title(f"Label {i}", fontsize= 5)
        
    # Remove axis  that is not contain
    axes[1, 12].remove()
    axes[1, 11].remove()
    plt.tight_layout()
    plt.savefig("Unique_value_label.png")
    plt.close()

def data_processing(data_path: str) -> Tuple:
    df = pd.read_csv(data_path)

    X = df.drop("label", axis= 1).values.astype(np.int8)

    # Transfer [0 .. 8 10 .. 24]  -> [0..23]
    df.loc[df["label"] > 8, "label"] -= 1
    Y = df["label"].values.astype(np.int8)
    return X, Y

class SignDataset(Dataset):
    def __init__(self, X, Y, transform: Callable = None):
        self.X = X
        self.Y = Y
        self.transform = transform

    def __len__(self):
        return len(self.Y)
    
    def __getitem__(self, idx):
        img= self.X[idx].reshape(28, 28)
        img = Image.fromarray(img).convert("L")

        if self.transform:
            img_tensor = self.transform(img)
        else:
            img_tensor = T.ToTensor()(img)
        
        label = int(self.Y[idx])
        return img_tensor, label

def create_dataloader(train_path: str,
                      val_path: str,
                      batch_size: int = 32,
                      train_transform: Callable = None,
                      val_transform: Callable = None):
    """
    Create dataloader for train

    Parameters
    ----------
        train_path: Train csv file path
        val_path: Validation csv file path
        batch_size: Batch size for training
        train_transform: Transform compose for train image
        val_transform: Transform compose for validation image

    Returns
    ----------
        train_loader: DataLoader Train
        val_loader: DataLoader Validation
    """
    X_train, y_train = data_processing(data_path= train_path)
    X_val, y_val = data_processing(data_path= val_path)

    train_set = SignDataset(X= X_train,
                            Y= y_train,
                            transform= train_transform)
    val_set = SignDataset(X= X_val,
                          Y= y_val,
                          transform= val_transform)
    
    train_loader = DataLoader(train_set,
                              batch_size= batch_size,
                              shuffle= True,
                              pin_memory= True)
    val_loader = DataLoader(val_set,
                            batch_size= batch_size,
                            shuffle= False,
                            pin_memory= True)
    return train_loader, val_loader
    


if __name__ == "__main__":
    import time
    train_data_path = os.getenv("TEST_DATA_PATH")
    start = time.time()
    X, Y = data_processing(train_data_path)
    end = time.time()

    print(f"Time: {end - start:.4f}s")
