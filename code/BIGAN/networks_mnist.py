import torch.nn as nn
import torch
import torch.nn.functional as f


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
      # 128@7x7
      nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False),
      nn.BatchNorm2d(64),
      nn.ReLU(),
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
      # 64@14x14
      nn.Conv2d(64, 128, kernel_size=5, stride=2, padding=2, bias=False),
      nn.BatchNorm2d(128),
      nn.LeakyReLU(0.2),
      # 128@7@7
      nn.Flatten(),
      # 1x6272
      nn.Linear(128*7*7, 1, bias=False),
      # nn.Sigmoid(), # use BCEWithLogitsLoss instead (needed for autocast)
      # 1x1
    )

  def forward(self, x):
    return self.model(x)

class SimpleGenerator(nn.Module):
  def __init__(self, noise_dim):
    super().__init__()

    self.model = nn.Sequential(
      nn.Linear(noise_dim, 1024),     # HL1
      nn.ReLU(),
      nn.Linear(1024, 1024),          # HL2
      nn.BatchNorm1d(1024),
      nn.ReLU(),
      nn.Linear(1024, 28*28),
      nn.Tanh()                  #Remove?? No!!
    )

  def forward(self, x):
    x = self.model(x)
    x = x.view(-1, 1, 28, 28)
    return x

class SimpleEncoder(nn.Module):
  def __init__(self, noise_dim):
    super().__init__()

    self.model = nn.Sequential(
      nn.Linear(28*28, 1024),       # HL1
      nn.LeakyReLU(0.2),
      nn.Linear(1024, 1024),        # HL2
      nn.BatchNorm1d(1024),
      nn.LeakyReLU(0.2),
      nn.Linear(1024, noise_dim),
      nn.Tanh()
    )
  
  def forward(self, x):
    x = x.view(-1, 28*28)
    x = self.model(x)
    return x

class SimpleDiscriminator(nn.Module):
  def __init__(self, noise_dim):
    super().__init__()

    self.lin_x = nn.Sequential(
      nn.Linear(28*28, 1024)       # HL1?
    )

    self.lin_z = nn.Sequential(
      nn.Linear(noise_dim, 1024)        #Has to be initialized independently?
    )

    self.lin_xz = nn.Sequential(
      nn.LeakyReLU(0.2),
      nn.Linear(1024, 1024),        # HL2?
      nn.BatchNorm1d(1024),
      nn.LeakyReLU(0.2),
      nn.Linear(1024, 1),
      nn.Sigmoid()
    )

  def forward(self, x, z):
    x = x.view(-1, 28*28)
    x = self.lin_x(x)
    z = self.lin_z(z)
    xz = x.add(z)
    xz = self.lin_xz(xz)
    return xz

class OriginalDiscriminator(nn.Module):
  def __init__(self, z_dim):
    super().__init__()
    self.lin1 = nn.Linear(28*28, 1024)
    self.lin2 = nn.Linear(1024, 1024)
    self.lin3 = nn.Linear(1024, 1)

    self.batch_norm = nn.BatchNorm1d(1024, affine=False)

    self.lin_z = nn.Linear(z_dim, 1024)

    nn.init.normal_(self.lin1.weight, 0.0, 0.02)
    nn.init.normal_(self.lin2.weight, 0.0, 0.02)
    nn.init.normal_(self.lin3.weight, 0.0, 0.02)
    nn.init.normal_(self.lin_z.weight, 0.0, 0.1)

  def forward(self, x, z):
    x = x.view(-1, 28*28)
    x = self.lin1(x)
    x = f.leaky_relu(x + self.lin_z(z), negative_slope=0.2)
    x = self.lin2(x)
    x = self.batch_norm(x)
    x = f.leaky_relu(x + self.lin_z(z), negative_slope=0.2)
    x = self.lin3(x)
    x = f.sigmoid(x)
    return x

class OriginalEncoder(nn.Module):
  def __init__(self, z_dim):
    super().__init__()
    self.lin1 = nn.Linear(28*28, 1024)
    self.lin2 = nn.Linear(1024, 1024)
    self.lin3 = nn.Linear(1024, z_dim)

    self.batch_norm = nn.BatchNorm1d(1024, affine=False)

    nn.init.normal_(self.lin1.weight, 0.0, 0.02)
    nn.init.normal_(self.lin2.weight, 0.0, 0.02)
    nn.init.normal_(self.lin3.weight, 0.0, 0.02)

  def forward(self, x):
    x = x.view(-1, 28*28)
    x = f.leaky_relu(self.lin1(x), negative_slope=0.2)
    x = self.lin2(x)
    x = self.batch_norm(x)
    x = f.leaky_relu(x, negative_slope=0.2)
    x = self.lin3(x)
    return x

class OriginalGenerator(nn.Module):
  def __init__(self, z_dim):
    super().__init__()
    self.lin1 = nn.Linear(z_dim, 1024)
    self.lin2 = nn.Linear(1024, 1024)
    self.lin3 = nn.Linear(1024, 28*28)

    self.batch_norm = nn.BatchNorm1d(1024, affine=False)

    nn.init.normal_(self.lin1.weight, 0.0, 0.02)
    nn.init.normal_(self.lin2.weight, 0.0, 0.02)
    nn.init.normal_(self.lin3.weight, 0.0, 0.02)

  def forward(self, x):
    x = f.leaky_relu(self.lin1(x), negative_slope=0.2)
    x = self.lin2(x)
    x = self.batch_norm(x)
    x = f.leaky_relu(x, negative_slope=0.2)
    x = self.lin3(x)
    x = f.tanh(x)
    x = x.view(-1, 1, 28, 28)
    return x

class AlternativeDiscriminator(nn.Module):
  def __init__(self, noise_dim):
    super().__init__()

    self.lin_x = nn.Sequential(
      nn.Linear(28*28, 512),
      nn.ReLU(),
      nn.Linear(512, 256)
    )

    self.lin_z = nn.Sequential(
      nn.Linear(noise_dim, 256)
    )

    self.lin_xz = nn.Sequential(
      nn.ReLU(),
      nn.Linear(512, 512),
      nn.ReLU(),
      nn.Linear(512, 256),
      nn.ReLU(),
      nn.Linear(256, 128),
      nn.ReLU(),
      nn.Linear(128, 1),
      nn.Sigmoid()
    )

  def forward(self, x, z):
    x = x.view(-1, 28*28)
    x = self.lin_x(x)
    z = self.lin_z(z)
    xz = torch.cat((x,z), dim=1)
    xz = self.lin_xz(xz)
    return xz