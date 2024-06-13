import torch.nn as nn

class Generator(nn.Module):
  def __init__(self):
    super().__init__()

    self.model = nn.Sequential(
      # 1x100
      nn.Linear(100, 256*4*4, bias=False),
      # 1x4096
      nn.Unflatten(1, (256, 4, 4)),
      # 256@4x4
      nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1, bias=False),
      nn.BatchNorm2d(128),
      nn.ReLU(),
      # nn.Dropout2d(0.1),
      # 128@7x7
      nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False),
      nn.BatchNorm2d(64),
      nn.ReLU(),
      # nn.Dropout2d(0.1),
      # 64@14x14
      nn.ConvTranspose2d(64, 1, kernel_size=4, stride=2, padding=1, bias=False),
      nn.Tanh(),
      # 1@28x28
    )

  def forward(self, x):
    return self.model(x)


class Discriminator(nn.Module):
  def __init__(self):
    super().__init__()

    self.model = nn.Sequential(
      # 1@28x28
      nn.Conv2d(1, 64, kernel_size=5, stride=2, padding=2, bias=False),
      nn.LeakyReLU(0.2),
      # nn.Dropout2d(0.1),
      # 64@14x14
      nn.Conv2d(64, 128, kernel_size=5, stride=2, padding=2, bias=False),
      nn.BatchNorm2d(128),
      nn.LeakyReLU(0.2),
      # nn.Dropout2d(0.1),
      # 128@7@7
      nn.Flatten(),
      # 1x6272
      nn.Linear(128*7*7, 1, bias=False),
      nn.Sigmoid(),
      # 1x1
    )

  def forward(self, x):
    return self.model(x)
