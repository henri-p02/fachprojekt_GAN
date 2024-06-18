import torch
import torch.nn as nn

#from networks_mnist import Generator as GeneratorMNIST
#from networks_mnist import Discriminator as DiscriminatorMNIST

def discriminator_loss(D_output_real, D_output_fake):
    loss = nn.BCEWithLogitsLoss()
    return loss(D_output_real, torch.ones_like(D_output_real)) + loss(D_output_fake, torch.zeros_like(D_output_fake))

def generator_loss(D_output_fake):
    loss = nn.BCEWithLogitsLoss()
    return loss(D_output_fake, torch.ones_like(D_output_fake))


#def evaluate(G: GeneratorMNIST, D: DiscriminatorMNIST, test_loader: DataLoader, device: torch.cuda.device) -> tuple[float, float]:
def evaluate(G, D, test_loader, device):
    """Calculate the mean loss for the entire test dataset.

    Args:
        G (GeneratorMnist): Generator for MNIST data
        D (DiscriminatorMnist): Discriminator for MNIST data
        test_loader (DataLoader): DataLoader for test dataset

    Returns:
        tuple[float, float]: tuple of mean Generator loss and mean Discriminator loss for whole test dataset
    """
    G.eval()
    D.eval()

    noise_dim = 100
    batch_size = test_loader.batch_size

    num_batches = 0.0

    G_losses = 0.0
    D_losses = 0.0

    for data, _ in test_loader:
        real_data = data.to(device) 
        noise = torch.randn((len(data), noise_dim), device=device)
        fake_data = G(noise)
        batch_size_ratio = len(data)/batch_size
        num_batches += batch_size_ratio

        with torch.no_grad():
            fake_data = G(noise)

            D_output_real = D(real_data).reshape(-1)
            D_output_fake = D(fake_data).reshape(-1)

            D_loss = discriminator_loss(D_output_real, D_output_fake).item()

            G_loss = generator_loss(D_output_fake).item()

        G_losses += batch_size_ratio * G_loss
        D_losses += batch_size_ratio * D_loss

    return G_losses/num_batches, D_losses/num_batches