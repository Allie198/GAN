import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils


import os


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
Z_DIM = 100
IMG_SIZE = 32
IMG_CHANNEL = 3
BATCH_SIZE = 32
LEARNING_RATE = 0.0002
EPOCHS = 20
FEATURES_GENERATOR = 128
FEATURES_DISCRIMINATOR = 128

os.makedirs("samples", exist_ok=True)
torch.manual_seed(42)

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

dataset = datasets.CIFAR10(root="./data", train=True, transform=transform, download=True)

data_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

class Generator(nn.Module):
    def __init__(self,z_dim=Z_DIM,img_channel=IMG_CHANNEL,features=FEATURES_GENERATOR):
        super().__init__()

        self.net = nn.Sequential(
            nn.ConvTranspose2d(z_dim,features*4,kernel_size=4,stride=1,padding=0, bias=False),
            nn.BatchNorm2d(features*4),
            nn.ReLU(True),

            nn.ConvTranspose2d(features*4,features*2,kernel_size=4,stride=2,padding=1, bias=False),
            nn.BatchNorm2d(features*2),
            nn.ReLU(True),

            nn.ConvTranspose2d(features*2,features,kernel_size=4,stride=2,padding=1, bias=False),
            nn.BatchNorm2d(features),
            nn.ReLU(True),

            nn.ConvTranspose2d(features,img_channel,kernel_size=4,stride=2,padding=1, bias=False),
            nn.Tanh()
        )

    def forward(self, z):
        return self.net(z)




class Discriminator(nn.Module):
    def __init__(self, img_channel=IMG_CHANNEL, features=FEATURES_DISCRIMINATOR):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(img_channel,features,kernel_size=4,stride=2,padding=1, bias=False),
            nn.LeakyReLU(0.2,inplace=True),

            nn.Conv2d(features,features*2,kernel_size=4,stride=2,padding=1, bias=False),
            nn.BatchNorm2d(features*2),
            nn.LeakyReLU(0.2,inplace=True),

            nn.Conv2d(features*2,features*4,kernel_size=4,stride=2,padding=1, bias=False),
            nn.BatchNorm2d(features*4),
            nn.LeakyReLU(0.2,inplace=True),

            nn.Conv2d(features*4,1,kernel_size=4,stride=1,padding=0, bias=False),
            nn.Sigmoid(),
            nn.Flatten()


        )


    def forward(self, z):
        return self.net(z)



def init_weights(model):
    if isinstance(model, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(model.weight.data, mean=0.0, std = 0.02)

    elif isinstance(model, nn.BatchNorm2d):
        nn.init.normal_(model.weight.data, 1.0, 0.02)
        nn.init.constant_(model.bias.data, 0.0)


GENERATOR = Generator().to(DEVICE)
DISCRIMINATOR = Discriminator().to(DEVICE)

GENERATOR.apply(init_weights)
DISCRIMINATOR.apply(init_weights)

criterion = nn.BCELoss()

optimizer_G = optim.Adam(GENERATOR.parameters(), lr=LEARNING_RATE, betas=(0.5,0.999))
optimizer_D = optim.Adam(DISCRIMINATOR.parameters(), lr=LEARNING_RATE, betas=(0.5,0.999))

fixed_noise = torch.randn(64, Z_DIM, 1, 1, device=DEVICE)


def train():
    step = 0
    for epoch in range(EPOCHS):
        for batch_idx, (real, _) in enumerate(data_loader):
            real = real.to(DEVICE)
            cur_batch_size = real.size(0)

            optimizer_D.zero_grad()

            labels_real = torch.ones(cur_batch_size,1, device=DEVICE)
            labels_real_smoothed = labels_real * 0.9
            output_real = DISCRIMINATOR(real)
            lossD_real = criterion(output_real, labels_real_smoothed)

            noise = torch.randn(cur_batch_size, Z_DIM, 1, 1, device=DEVICE)
            fake = GENERATOR(noise)

            labels_fake = torch.zeros(cur_batch_size,1, device=DEVICE)
            output_fake = DISCRIMINATOR(fake.detach())
            lossD_Fake = criterion(output_fake, labels_fake)

            lossD = lossD_real + lossD_Fake
            lossD.backward()
            torch.nn.utils.clip_grad_norm_(DISCRIMINATOR.parameters(), 1)
            optimizer_D.step()

            optimizer_G.zero_grad()
            output_fake_g = DISCRIMINATOR(fake)
            lossG = criterion(output_fake_g, labels_real)
            lossG.backward()
            torch.nn.utils.clip_grad_norm_(GENERATOR.parameters(), 1)
            optimizer_G.step()

            if batch_idx % 100 == 0:
                print(
                    f"Epoch [{epoch+1}/{EPOCHS}] "
                    f"Batch [{batch_idx}/{len(data_loader)}] "
                    f"Discriminator Loss {lossD.item():.4f} "
                    f"Generator Loss {lossG.item():.4f}"
                )

                with torch.no_grad():
                    fake_samples = GENERATOR(fixed_noise).detach().cpu()
                    fake_samples = (fake_samples + 1) / 2
                    utils.save_image(
                        fake_samples,
                        f"samples/fake_epoch{epoch + 1}_step{step}.png",
                        nrow=8,
                        normalize=False,
                    )


            step += 1



if __name__ == '__main__':
    print(f"Device : {DEVICE}")
    train()
    print("Train is completed")

    torch.save(GENERATOR.state_dict(), "generator.pth")
    torch.save(DISCRIMINATOR.state_dict(), "discriminator.pth")




