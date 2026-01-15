# Fachprojekt Deep Learning

In this group project we implemented a DCGAN (https://doi.org/10.48550/arXiv.1511.06434) in a frist step.
We used this architecture and the PyTorch frameworkto create a generative model.
We trained this model on the MNIST dataset for a proof of concept and moved on to
the CelebA dataset to show perforance on a more complex dataset.

In a second step we extended our architecture to a BIGAN (https://doi.org/10.48550/arXiv.1605.09782) to also map back
from the domain data to our latent generating space.
Training this architecture in specific turned out to be very dependent on the specific layout of the three different
models encorporated in the process. Huge thanks goes to @antonmoer for conducting a
huge hyperparameter search for this purpose.

## Contributions
This project is the result of a group work of @antonmoer, @TrstnSch, @jmaen and @henri-p02.

