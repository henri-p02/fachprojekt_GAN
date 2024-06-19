import torch.nn as nn

class Generator(nn.Module):
  def __init__(self):
    super().__init__()

    self.model = nn.Sequential(
      # 1x100
      nn.Unflatten(1, (100, 1, 1)),
      # 100x1x1
      nn.ConvTranspose2d(100, 1024, kernel_size=4, stride=1, padding=0),
      # 1024@4x4
      self.block(1024, 512, kernel_size=4, stride=2, padding=1),
      # 512@8x8
      self.block(512, 256, kernel_size=4, stride=2, padding=1),
      # 256@16x16
      self.block(256, 128, kernel_size=4, stride=2, padding=1),
      # 128@32x32
      nn.ConvTranspose2d(128, 3, kernel_size=4, stride=2, padding=1),
      nn.Tanh(),
      # 3@64x64
    )

  def block(self, c_in, c_out, kernel_size, stride, padding):
    return nn.Sequential(
      nn.ConvTranspose2d(c_in, c_out, kernel_size, stride, padding, bias=False),
      nn.BatchNorm2d(c_out),
      nn.ReLU()
    )
  
  def forward(self, x):
    return self.model(x)


class Discriminator(nn.Module):
  def __init__(self):
    super().__init__()

    self.model = nn.Sequential(
      # 3@64x64
      nn.Conv2d(3, 128, kernel_size=4, stride=2, padding=1),
      nn.LeakyReLU(0.2),
      # 128@32x32
      self.block(128, 256, kernel_size=4, stride=2, padding=1),
      # 256@16x16
      self.block(256, 512, kernel_size=4, stride=2, padding=1),
      # 512@8x8
      self.block(512, 1024, kernel_size=4, stride=2, padding=1),
      # 1024@4x4
      nn.Conv2d(1024, 1, kernel_size=4, stride=2, padding=0),
      nn.Sigmoid(),
      # 1x1
    )

  def block(self, c_in, c_out, kernel_size, stride, padding):
    return nn.Sequential(
      nn.Conv2d(c_in, c_out, kernel_size, stride, padding, bias=False),
      nn.BatchNorm2d(c_out),
      nn.LeakyReLU(0.2)
    )


  def forward(self, x):
    return self.model(x)
