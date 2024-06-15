import numpy as np
from torch.utils.data import DataLoader
from networks import DCGAN

from networks_mnist import Generator as GeneratorMNIST
from networks_mnist import Discriminator as DiscriminatorMNIST

def evaluate(G: GeneratorMNIST, D: DiscriminatorMNIST, test_loader: DataLoader) -> tuple[float, float]:
    """Calculate the mean loss for the entire test dataset.

    Args:
        G (GeneratorMnist): Generator for MNIST data
        D (DiscriminatorMnist): Discriminator for MNIST data
        test_loader (DataLoader): DataLoader for test dataset

    Returns:
        tuple[float, float]: tuple of mean Generator loss and mean Discriminator loss for whole test dataset
    """
    noise_dim = 100
    batch_size = DataLoader.batch_size

    G_losses = []
    D_losses = []

    for batch_index, (data, _) in enumerate(test_loader):           #Replace with (data, _) in test_loader? batch_index not needed
        real_data = data.to(device) 
        noise = torch.randn((batch_size, noise_dim), device=device)
        fake_data = G(noise)

        with torch.no_grad():
            D_output_real = D(real_data).reshape(-1)
            D_loss_real = nn.functional.binary_cross_entropy(D_output_real, torch.ones_like(D_output_real))

            D_output_fake = D(fake_data.detach()).reshape(-1)
            D_loss_fake = nn.functional.binary_cross_entropy(D_output_fake, torch.zeros_like(D_output_fake))

            D_loss = D_loss_real + D_loss_fake


            D_output = D(fake_data).reshape(-1)
            G_loss = nn.functional.binary_cross_entropy(D_output, torch.ones_like(D_output))


            G_losses.append(G_loss.item())
            D_losses.append(D_loss.item())

    return [np.sum(G_losses)/enumerate(test_loader), np.sum(D_losses)/enumerate(test_loader)]