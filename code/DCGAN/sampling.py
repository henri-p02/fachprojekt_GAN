from io import BufferedWriter
from typing import Optional
from networks_mnist import Generator as GeneratorMNIST
from networks_cifar import Generator as GeneratorCIFAR
import matplotlib.pyplot as plt

#TODO BufferedWriter not needed?
def sample_mnist(g: GeneratorMNIST, num: int = 100, savePDF: bool = False, file: Optional[BufferedWriter] = None) -> None:
    """Samples from a given GAN Generator for MNIST data. Either prints out the results or writes
    it into given file

    Args:
        g (Generator): the generator network of the GAN
        num (int): number of samples
        file (BufferedWriter, optional): Opened file to write samples to. If None, just display samples. Defaults to None.
    """
    rows = 10           #TODO Find clean way to display any number of samples; currently only squared amount clean -> keep cols + hide empty plots?
    cols = 10
    images = []

    for i in range(num):
        noise = torch.randn((1, 100))           #TODO correct??
        sampleImage = g(noise)
        images.append(sampleImage.reshape((28,28)))     #TODO specify image? Color etc.

    fig, axs = plt.subplots(rows, cols, figsize=(28, 28))
    axs = axs.flatten()
    for img, ax in zip(images, axs):
        ax.imshow(img.detach().numpy())   #TODO avoid detach numpy??
        ax.axis('off')

    plt.tight_layout()
    #plt.subplots_adjust(hspace=0.2)

    if(savePDF): plt.savefig(f'sampleMNIST.pdf', format='pdf')      #TODO naming convention
    else: plt.show()

#TODO BufferedWriter not needed?
def sample_cifar(g: GeneratorCIFAR, num: int = 25, savePFD: bool = False, file: Optional[BufferedWriter] = None) -> None:
    """Samples from a given GAN Generator for CIFAR data. Either prints out the results or writes
    it into given file

    Args:
        g (Generator): the generator network of the GAN
        num (int): number of samples
        file (BufferedWriter, optional): Opened file to write samples to. If None, just display samples. Defaults to None.
    """
    rows = 5            #TODO Find clean way to display any number of samples; currently only squared amount clean -> keep cols + hide empty plots?
    cols = 5
    images = []
    for i in range(num):
        noise = torch.randn((1, 100))
        sampleImage = g(noise)
        images.append(sampleImage.reshape((64,64)))

    fig, axs = plt.subplots(rows, cols, figsize=(64, 64))
    axs = axs.flatten()
    for img, ax in zip(images, axs):
        ax.imshow(img.detach().numpy())   #TODO avoid detach numpy??
        ax.axis('off')

    plt.tight_layout()

    if(savePDF): plt.savefig('sampleCIFAR.pdf', format='pdf')       #TODO naming convention
    else: plt.show()
