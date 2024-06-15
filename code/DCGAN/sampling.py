import math
import matplotlib.pyplot as plt
import torch
import numpy as np

from networks_mnist import Generator as GeneratorMNIST
from networks_cifar import Generator as GeneratorCIFAR


def sample_mnist(G: GeneratorMNIST, n: int = 25, seed: int = None, filename: str|None = None, device: torch.device = torch.device('cpu')) -> None:
    """Samples from a given GAN Generator for MNIST data. Either prints out the results or writes
    it into given file

    Args:
        G (Generator): the generator network of the GAN
        n (int): number of samples
        seed (int): seed to use for generating noise
        filename (str): file to save samples into. If None, just display samples. Defaults to None.
        device (device): the desired device for the noise tensor
    """
    
    G.eval()
    
    if seed:
        torch.manual_seed(seed)
    
    noise = torch.randn((n, 100), device=device)
    samples = G(noise)
    
    samples = (samples + 1) / 2

    cols = round(math.sqrt(n))
    rows = math.ceil(n / cols)

    fig, axs = plt.subplots(rows, cols, figsize=(10, 10))
    axs = axs.flatten()
    for img, ax in zip(samples, axs):
        ax.imshow(img.squeeze().detach().cpu().numpy(), cmap='gray')
        ax.axis('off')

    # delete empty plots
    [fig.delaxes(ax) for ax in axs if not ax.has_data()]

    plt.tight_layout()

    if filename: 
        plt.savefig(filename)
    else: 
        plt.show()


def sample_cifar(G: GeneratorCIFAR, n: int = 25, seed: int = None, filename: str|None = None, device: torch.device = torch.device('cpu')) -> None:
    """Samples from a given GAN Generator for CIFAR data. Either prints out the results or writes
    it into given file

    Args:
        g (Generator): the generator network of the GAN
        num (int): number of samples
        seed (int): seed to use for generating noise
        filename (str): file to save samples into. If None, just display samples. Defaults to None.
        device (device): the desired device for the noise tensor
    """
    
    G.eval()
    
    if seed:
        torch.manual_seed(seed)
    
    noise = torch.randn((n, 100), device=device)
    samples = G(noise)

    samples = (samples + 1) / 2 #check if correct

    cols = round(math.sqrt(n))
    rows = math.ceil(n / cols)

    fig, axs = plt.subplots(rows, cols, figsize=(10, 10))
    axs = axs.flatten()
    for img, ax in zip(samples, axs):
        img = img.detach().cpu().numpy()
        img = np.moveaxis(img, 0, -1)
        ax.imshow(img)
        ax.axis('off')

    # delete empty plots
    [fig.delaxes(ax) for ax in axs if not ax.has_data()]

    plt.tight_layout()

    if filename:
        plt.savefig(filename)
    else:
        plt.show()
