from torch.utils.data import DataLoader
from typing import Literal, Any
import torchvision

def create_dataset(dataset_name: Literal['mnist', 'celeba']) -> tuple[DataLoader[Any], DataLoader[Any]]:
    """Creates datasets for training

    Args:
        dataset_name (Literal[&#39;mnist&#39;, &#39;celeba&#39;]): which dataset to create

    Returns:
        tuple[DataLoader[Any], DataLoader[Any]]: First DataLoader is for training data, second is for test data
    """
    
    raise NotImplementedError()

def visualize_dataset(dataloader: DataLoader[Any]) -> None:
    """Visualize a few images from dataset

    Args:
        dataloader (DataLoader[Any]): DataLoader which contains images
    """
    raise NotImplementedError()