import torch.nn as nn


class Generator(nn.Module):
  def __init__(self):
    super().__init__()

    self.model = nn.Sequential(
      # 1x100
      nn.Linear(100, 1024*4*4, bias=False),
      # 1x16384
      nn.Unflatten(1, (1024, 4, 4)),
      # 1024@4x4
      nn.ConvTranspose2d(1024, 512, kernel_size=4, stride=2, padding=1, bias=False),
      nn.BatchNorm2d(512),
      nn.ReLU(),
      # 512@8x8
      nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1, bias=False),
      nn.BatchNorm2d(256),
      nn.ReLU(),
      # 256@16x16
      nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, bias=False),
      nn.BatchNorm2d(128),
      nn.ReLU(),
      # 128@32x32
      nn.ConvTranspose2d(128, 1, kernel_size=4, stride=2, padding=1, bias=False),
      nn.Tanh(),
      # 1@64x64
    )

  def forward(self, x):
    return self.model(x)


class Discriminator(nn.Module):
  def __init__(self):
    super().__init__()

    self.model = nn.Sequential(
      # 1@64x64
      nn.Conv2d(1, 128, kernel_size=5, stride=2, padding=2, bias=False),
      nn.LeakyReLU(0.2),
      # 128@32x32
      nn.Conv2d(128, 256, kernel_size=5, stride=2, padding=2, bias=False),
      nn.BatchNorm2d(256),
      nn.LeakyReLU(0.2),
      # 256@16x16
      nn.Conv2d(256, 512, kernel_size=5, stride=2, padding=2, bias=False),
      nn.BatchNorm2d(512),
      nn.LeakyReLU(0.2),
      # 512@8x8
      nn.Conv2d(512, 1024, kernel_size=5, stride=2, padding=2, bias=False),
      nn.BatchNorm2d(1024),
      nn.LeakyReLU(0.2),
      # 1024@4x4
      nn.Flatten(),
      # 1x16384
      nn.Linear(1024*4*4, 1, bias=False),
      # nn.Sigmoid(), # use BCEWithLogitsLoss instead (needed for autocast)
      # 1x1
    )

  def forward(self, x):
    return self.model(x)
