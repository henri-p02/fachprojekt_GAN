from torch.utils.data import DataLoader
from networks import DCGAN

def evaluate(model: DCGAN, test_loader: DataLoader) -> float:
    """Calculate the mean loss for the entire test dataset.

    Args:
        model (DCGAN): model to evaluate
        test_loader (DataLoader): DataLoader for test dataset

    Returns:
        float: mean loss for whole test dataset
    """
    raise NotImplementedError()