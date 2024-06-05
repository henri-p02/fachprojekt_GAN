from io import BufferedWriter
from typing import Optional
from networks import Generator

def sample(g: Generator, num: int, file: Optional[BufferedWriter] = None) -> None:
    """Samples from a given GAN Generator. Either prints out the results or writes
    it into given file

    Args:
        g (Generator): the generator network of the GAN
        num (int): number of samples
        file (BufferedWriter, optional): Opened file to write samples to. If None, just display samples. Defaults to None.
    """
    raise NotImplementedError()
