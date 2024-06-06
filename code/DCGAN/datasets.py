import torch
from torch.utils.data import DataLoader
from typing import Literal, Any, Optional
import torchvision
import matplotlib.pyplot as plt
import torchvision.transforms.v2 as transforms
from tqdm import tqdm

MNIST_NORM = transforms.Normalize([0.1306605190038681], [0.308107852935791])
CELEBA_NORM: dict[int, transforms.Normalize] = {
    32: transforms.Normalize([0.5084, 0.4223, 0.3768], [0.3072, 0.2849, 0.2833]),
    64: transforms.Normalize([0.5084, 0.4224, 0.3767], [0.3012, 0.2788, 0.2773])
}

#######################################
########    HOW TO - CELEBA    ########
#######################################
# Usually at the first run, the library should download this files
# on its own, but it doesn't (:
#
# 1. Create folder data/celeba
# 2. Download the following files from this link:
#       https://drive.google.com/drive/folders/0B7EVK8r0v71pWEZsZE9oNnFzTm8?resourcekey=0-5BR16BdXnb8hVj6CNHKzLg
#
#   * img_align_celeba.zip
#   * identity_CelebA.txt
#   * list_attr_celeba.txt
#   * list_bbox_celeba.txt
#   * list_eval_partition.txt
#   * list_landmarks_align_celeba.txt
#
# 3. Move them all to data/celeba
# 4. Done -> run the code
#


def create_dataset(dataset_name: Literal['mnist', 'celeba'], batch_size: int, normalize: Optional[transforms.Normalize] = None, celeba_crop: int = 64) -> tuple[DataLoader[Any], DataLoader[Any]]:
    """Creates datasets for training

    Args:
        dataset_name (Literal[&#39;mnist&#39;, &#39;celeba&#39;]): which dataset to create
        batch_size (int): batch size of the dataloader
        normalize (Normalize | None): normalization layer for data transform. Defaults to None.
        celeba_crop (int): size that the CelebA images are cropped to. Has no effect for MNIST. Defaults to 64.

    Returns:
        tuple[DataLoader[Any], DataLoader[Any]]: First DataLoader is for training data, second is for test data
    """
    if dataset_name == 'celeba':
        return load_celeba(batch_size, celeba_crop, normalize)
    else:
        return load_mnist(batch_size, normalize)
    

def load_mnist(batch_size: int, normalize: transforms.Normalize | None) -> tuple[DataLoader[Any], DataLoader[Any]]:
    transform = transforms.Compose([
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
    ])
    if not normalize is None:
        transform = transforms.Compose([
            transform,
            normalize
        ])
        
    training_data = torchvision.datasets.MNIST(root="data", train=True, download=True, transform=transform)
    test_data = torchvision.datasets.MNIST(root="data", train=False, download=True, transform=transform)
    
    train_loader = DataLoader(training_data, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=batch_size)
    
    return (train_loader, test_loader)

def load_celeba(batch_size: int, crop_size: int, normalize: transforms.Normalize | None) -> tuple[DataLoader[Any], DataLoader[Any]]:
    transform = transforms.Compose([
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.CenterCrop(178),
        transforms.Resize(64)
    ])
    
    if not normalize is None:
        transform = transforms.Compose([
            transform,
            normalize
        ])
    
    training_data = torchvision.datasets.CelebA(root="data", download=True, split='train', transform=transform)
    print("Successfully loaded CelebA training data ({} pictures)".format(len(training_data)))
    test_data = torchvision.datasets.CelebA(root="data", download=True, split='test', transform=transform)
    print("Successfully loaded CelebA test data ({} pictures)".format(len(training_data)))
    
    train_loader = DataLoader(training_data, batch_size=batch_size, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_data, batch_size=batch_size,num_workers=4)
    
    return (train_loader, test_loader)

def visualize_dataset(dataloader: DataLoader[Any], nRows: int = 4, normalizer: transforms.Normalize | None = None) -> None:
    """Visualize a few images from dataset

    Args:
        dataloader (DataLoader[Any]): DataLoader which contains images
        nRows (int): number of rows and columns. Defaults to 4.
        normalizer (Normalize | None): normalize function which was applied to dataloader. Used to inverse the normalization. Defaults to None.
    """
    collected_images: list[torch.Tensor] = []

    for images, _ in dataloader:
        images: torch.Tensor
        
        collected_images.extend([images[i] for i in range(min(images.shape[0], nRows ** 2 - len(collected_images)))])
        if(len(collected_images) >= nRows ** 2):
            break
    
    images = torch.stack(collected_images)
    
    if not normalizer is None:
        inv_normalizer = inverse_normalize(normalizer)
        images = inv_normalizer(images)
    
    grid = torchvision.utils.make_grid(images, nrow=nRows, padding=4)
    grid = grid.permute(1, 2, 0)
    plt.imshow(grid)
    plt.axis('off')
    
def calc_mean_std(dataloader: DataLoader[Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """Calculates the mean and std over all pixels for each channel

    Args:
        dataloader (DataLoader[Any]): DataLoader providing the images

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Tupel. First tensor is mean, second is std.
    """
    one_img = next(iter(dataloader))[0]
    image_size = one_img.size(2) * one_img.size(3)
    dims = one_img.size(1)

    psum = torch.zeros(dims)
    psums = torch.zeros(dims)
    for inputs in tqdm(dataloader):
        psum += inputs[0].sum([0, 2, 3])
        psums += (inputs[0] **2).sum([0, 2, 3])

    countp = len(dataloader.dataset) * image_size  # type: ignore
    avg = (psum/countp)
    std = torch.sqrt((psums / countp) - avg ** 2)
    return (avg, std)

def inverse_normalize(normalizer: transforms.Normalize) -> transforms.Transform:
    """Calculates an inverse function to normalizer

    Args:
        normalizer (transforms.Normalize): function to inverse

    Returns:
        transforms.Transform: inverse normalization
    """
    mean = torch.as_tensor(normalizer.mean)
    std = torch.as_tensor(normalizer.std)
    std_inv = 1 / (std + 1e-7)
    mean_inv = -mean * std_inv
    return transforms.Normalize(mean_inv.tolist(), std_inv.tolist())