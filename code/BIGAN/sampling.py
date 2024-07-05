import math
import matplotlib.pyplot as plt
import torch
import numpy as np
import itertools

from networks_mnist import Generator as GeneratorMNIST
from networks_celeba import Generator as GeneratorCELEBA


def sample_mnist(G: GeneratorMNIST, noise_dim: int, n: int = 25, seed: int = None, filename: str|None = None, device: torch.device = torch.device('cpu'), latent_distribution = torch.randn) -> None:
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
    
    noise = latent_distribution((n, noise_dim), device=device)
    samples = G(noise)
    
    samples = (samples + 1) / 2

    cols = round(math.sqrt(n))
    rows = math.ceil(n / cols)

    fig, axs = plt.subplots(rows, cols, figsize=(cols, rows))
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


def sample_celeba(G: GeneratorCELEBA, noise_dim:int, n: int = 25, seed: int = None, filename: str|None = None, device: torch.device = torch.device('cpu'), latent_distribution = torch.randn) -> None:
    """Samples from a given GAN Generator for CELEBA data. Either prints out the results or writes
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
    
    noise = latent_distribution((n, 100), device=device)
    samples = G(noise)

    samples = (samples + 1) / 2

    cols = round(math.sqrt(n))
    rows = math.ceil(n / cols)

    fig, axs = plt.subplots(rows, cols, figsize=(cols, rows))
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
        
        
def reconstruction_examples(G, E, data_loader, n):
    images: torch.Tensor = next(iter(data_loader))[0][:n]
    
    device = next(G.parameters()).device
    images = images.to(device)
    
    recon_imgs = G(E(images))
    
    images = (images + 1) / 2
    recon_imgs = (recon_imgs + 1) / 2
    
    all_imgs = torch.vstack((images, recon_imgs))
    fig, axs = plt.subplots(2, n, figsize=(n, 3))
    axs = axs.flatten()
    for img, ax in zip(all_imgs, axs):
       img = img.detach().cpu().numpy()
       img = np.moveaxis(img, 0, -1)
       if img.shape[2] == 1:
        ax.imshow(img, cmap="gray")
       else:
        ax.imshow(img)
       ax.axis('off')
       
    # delete empty plots
    [fig.delaxes(ax) for ax in axs if not ax.has_data()]

    plt.tight_layout()
    plt.show()
