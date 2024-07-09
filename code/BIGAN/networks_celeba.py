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
      nn.ConvTranspose2d(128, 3, kernel_size=4, stride=2, padding=1, bias=False),
      nn.Tanh(),
      # 3@64x64
    )

  def forward(self, x):
    return self.model(x)
  
class Encoder(nn.Module):
  def __init__(self, noise_dim):
    super().__init__()
    
    self.model = nn.Sequential(
      # 3@64x64
      nn.Conv2d(3, 128, kernel_size=5, stride=2, padding=2, bias=False),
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
      nn.Conv2d(512, 512, kernel_size=5, stride=2, padding=2, bias=False),
      nn.BatchNorm2d(512),
      nn.LeakyReLU(0.2),
      # 512@4x4,
      nn.Conv2d(512, 1024, kernel_size=4, bias=False),
      nn.BatchNorm2d(1024),
      nn.LeakyReLU(0.2),
      #1024@1x1,
      nn.Flatten(),
      nn.Linear(1024, noise_dim)
    )
  
  
class XZConv(nn.Module):
  def __init__(self, channels_in, channels_out, out_size, noise_dim, **kwargs):
    super().__init__()
    self.conv = nn.Conv2d(channels_in, channels_out, **kwargs)
    
    linear_size = out_size[0] * out_size[1] * out_size[2]
    self.z_transformation = nn.Sequential(
      nn.Linear(noise_dim, linear_size),
      nn.Unflatten(1, out_size)
    )
    
    self.bnnl = nn.Sequential(nn.BatchNorm2d(channels_out), nn.LeakyReLU(0.2))
    
  def forward(self, x, z):
    x = self.conv(x)
    z = self.z_transformation(z)
    x = x + z
    return self.bnnl(x)


class Discriminator(nn.Module):
  def __init__(self, noise_dim):
    super().__init__()
    
    # 3@64x64
    self.input_layer = nn.Sequential(nn.Conv2d(3, 128, kernel_size=5, stride=2, padding=2, bias=False), nn.LeakyReLU(0.2))
    self.layers = [
      # 128@32x32
      XZConv(128, 256, (256, 16, 16), noise_dim, kernel_size=5, stride=2, padding=2, bias=False),
      # 256@16x16
      XZConv(256, 512, (512, 8, 8), noise_dim, kernel_size=5, stride=2, padding=2, bias=False),
      # 512@8x8
      XZConv(512, 1024, (1024, 4, 4), noise_dim, kernel_size=5, stride=2, padding=2, bias=False),
      # 1024@4x4
      XZConv(1024, 1, (1, 1, 1), noise_dim, kernel_size=4, bias=False)
    ]
    self.output_layer = nn.Sigmoid()

  def forward(self, x, z):
    x = self.input_layer(x)
    for layer in self.layers:
      x = layer(x, z)
    x = self.output_layer(x)
    x = x.squeeze(1, 2)
    return x
