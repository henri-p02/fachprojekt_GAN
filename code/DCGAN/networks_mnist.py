import torch.nn as nn

class Generator(nn.Module):
  def __init__(self):
    super().__init__()

    self.model = nn.Sequential(
      # 1x100
      nn.Linear(100, 512*7*7),
      # 1x25088
      nn.Unflatten(1, (512, 7, 7)),
      # 512@7x7
      nn.ConvTranspose2d(512, 256, kernel_size=5, stride=1, padding=2),
      nn.BatchNorm2d(256),
      nn.ReLU(),
      # 256@7x7
      nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
      nn.BatchNorm2d(128),
      nn.ReLU(),
      # 128@14x14
      nn.ConvTranspose2d(128, 1, kernel_size=4, stride=2, padding=1),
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
      nn.Conv2d(1, 128, kernel_size=5, stride=1, padding=2),
      nn.LeakyReLU(0.2),
      # 128@28x28
      nn.Conv2d(128, 256, kernel_size=5, stride=2, padding=2),
      nn.BatchNorm2d(256),
      nn.LeakyReLU(0.2),
      # 256@14x14
      nn.Conv2d(256, 512, kernel_size=5, stride=2, padding=2),
      nn.BatchNorm2d(512),
      nn.LeakyReLU(0.2),
      # 512@7x7
      nn.Conv2d(512, 1024, kernel_size=5, stride=2, padding=2),
      nn.BatchNorm2d(1024),
      nn.LeakyReLU(0.2),
      # 1024@4x4
      nn.Flatten(),
      # 1x16384
      nn.Linear(1024*4*4, 1),
      nn.Sigmoid(),
      # 1x1
    )

  def forward(self, x):
    return self.model(x)
