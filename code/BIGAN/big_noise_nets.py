import torch.nn as nn
import torch
import torch.nn.functional as f

class Discriminator(nn.Module):
    def __init__(self, z_dim, bias=True, affine=True, emb_b=True):
        super().__init__()

        self.input_layer = nn.Sequential(
            nn.Conv2d(3, 256, kernel_size=4, stride=2, padding=1, bias=bias)
            # 256@32x32
        )

        self.conv1 = nn.Sequential(
            nn.LeakyReLU(0.2),
            nn.Conv2d(256, 128, kernel_size=4, stride=2, padding=1, bias=False),
            # 128@16x16
        )

        self.conv2 = nn.Sequential(
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False)
            # 64@8x8
        )

        self.conv3 = nn.Sequential(
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 32, kernel_size=4, stride=2, padding=1, bias=False)
            # 16@4x4
        )

        self.emb1 = nn.Conv2d(3, 256, kernel_size=4, stride=2, padding=1, bias=emb_b)
        self.emb2 = nn.Conv2d(256, 128, kernel_size=4, stride=2, padding=1, bias=emb_b)
        self.emb3 = nn.Conv2d(128, 64, kernel_size=4, stride=2, padding=1, bias=emb_b)
        self.emb_lin = nn.Linear(z_dim, 3*64*64, bias=bias)
        self.lin_z = nn.Linear(z_dim, 256, bias=emb_b)

        self.output_layer = nn.Sequential(
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 256, kernel_size=4, stride=1, padding=0, bias=False),
            nn.Flatten()
        )

        self.final_lin = nn.Linear(512, 1, bias=bias)

    def forward(self, x, z):
        fz = self.lin_z(z)
        z = self.emb_lin(z)
        z = z.view(-1, 3, 64, 64)
        z1 = self.emb1(z)
        z2 = self.emb2(z1)
        z3 = self.emb3(z2)
        x = self.input_layer(x)
        x = self.conv1(x + z1)
        x = self.conv2(x + z2)
        x = self.conv3(x + z3)
        x = self.output_layer(x)
        x = torch.cat((x, fz), dim=1)
        x = self.final_lin(x)
        return x

class Generator(nn.Module):
    def __init__(self, z_dim, bias=True, affine=True):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(z_dim, 3*64*64),
            nn.Unflatten(1, (3, 64, 64)),
            nn.Conv2d(3, 256, kernel_size=5, stride=1, padding=2, bias=bias),
            nn.BatchNorm2d(256, affine=affine),
            nn.ReLU(),

            nn.Conv2d(256, 128, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm2d(128, affine=affine),
            nn.ReLU(),

            nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64, affine=affine),
            nn.ReLU(),

            nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32, affine=affine),
            nn.ReLU(),

            nn.Conv2d(32, 3, kernel_size=3, stride=1, padding=1, bias=bias),
            nn.Tanh()
        )

    def forward(self, x):
        x = self.net(x)
        return x

class Encoder(nn.Module):
    def __init__(self, z_dim, bias=True, affine=True):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(3, 256, kernel_size=5, stride=1, padding=2, bias=bias),
            nn.LeakyReLU(0.2),

            nn.Conv2d(256, 128, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm2d(128, affine=affine),
            nn.LeakyReLU(0.2),

            nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64, affine=affine),
            nn.LeakyReLU(0.2),

            nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32, affine=affine),
            nn.LeakyReLU(0.2),

            nn.Conv2d(32, 3, kernel_size=3, stride=1, padding=1, bias=False),
            nn.LeakyReLU(),
            nn.Flatten(),

            nn.Linear(3*64*64, z_dim, bias=bias)
        )

    def forward(self, x):
        x = self.net(x)
        return x