import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils
from torch.autograd import grad
import os


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
Z_DIM = 100
IMG_SIZE = 32
IMG_CHANNEL = 1
BATCH_SIZE = 64
LEARNING_RATE = 0.0001
EPOCHS = 20
FEATURES_GENERATOR = 64
FEATURES_CRITIC = 64
LAMBDA_GP = 10
N_CRITIC = 5

os.makedirs('samples', exist_ok=True)

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]),
])

datasets = datasets.MNIST(
    root='./data',
    train=True,
    transform=transform,
    download=True
)

dataloader = DataLoader(datasets, batch_size=BATCH_SIZE, shuffle=True)

class Generator(nn.Module):
    def __init__(self, z_dim=Z_DIM, img_channel=IMG_CHANNEL, features=FEATURES_GENERATOR):
        super().__init__()
        self.net = nn.Sequential(
             nn.ConvTranspose2d(z_dim, features*4, kernel_size=4, stride=1, padding=0, bias=False),
             nn.BatchNorm2d(features*4),
             nn.ReLU(True),

             nn.ConvTranspose2d(features*4, features*2, kernel_size=4, stride=2, padding=1, bias=False),
             nn.BatchNorm2d(features*2),
             nn.ReLU(True),

             nn.ConvTranspose2d(features*2, features, kernel_size=4, stride=2, padding=1, bias=False),
             nn.BatchNorm2d(features),
             nn.ReLU(True),

             nn.ConvTranspose2d(features, img_channel, kernel_size=4, stride=2, padding=1, bias=False),
             nn.Tanh()
        )

    def forward(self, z):
        return self.net(z)

class Critic(nn.Module):
    def __init__(self, img_channel = IMG_CHANNEL, features=FEATURES_CRITIC):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(img_channel, features, kernel_size=4, stride=2, padding=1),  # 32 -> 16
            nn.LeakyReLU(0.2, True),

            nn.Conv2d(features, features * 2, kernel_size=4, stride=2, padding=1, bias=False),  # 16 -> 8
            nn.InstanceNorm2d(features * 2, affine=True),
            nn.LeakyReLU(0.2, True),

            nn.Conv2d(features * 2, features * 4, kernel_size=4, stride=2, padding=1, bias=False),  # 8 -> 4
            nn.InstanceNorm2d(features * 4, affine=True),
            nn.LeakyReLU(0.2, True),

            nn.Conv2d(features * 4, 1, kernel_size=4, stride=1, padding=0, bias=False),  # 4 -> 1

        )

    def forward(self, z):
        return self.net(z)



def init_weights(model):
    if isinstance(model, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(model.weight.data, 0.0, 0.02)
    elif isinstance(model, (nn.BatchNorm2d, nn.InstanceNorm2d)): # InstanceNorm eklendi
        nn.init.normal_(model.weight.data, 1.0, 0.02)
        nn.init.constant_(model.bias.data, 0.0)

GENERATOR = Generator().to(DEVICE)
CRITIC = Critic().to(DEVICE)

GENERATOR.apply(init_weights)
CRITIC.apply(init_weights)

optimizer_G = optim.Adam(GENERATOR.parameters(), lr=LEARNING_RATE, betas=(0.0, 0.9))
optimizer_C = optim.Adam(CRITIC.parameters(), lr=LEARNING_RATE, betas=(0.0, 0.9))

fixed_noise = torch.randn(64, Z_DIM, 1, 1, device=DEVICE)


def gradient_penalty(critic, real, fake, device=DEVICE):
    batch_size, c, h, w = real.shape

    alpha = torch.rand(batch_size,1,1,1, device=DEVICE)
    alpha = alpha.expand_as(real)

    interpolated = alpha * real + (1 - alpha) * fake
    interpolated = interpolated.to(DEVICE)
    interpolated.requires_grad_(True)
    mixed_scores = critic(interpolated)

    grad_outputs = torch.ones_like(mixed_scores, device=DEVICE)

    gradients = grad(
        outputs=mixed_scores,
        inputs=interpolated,
        grad_outputs=grad_outputs,
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]

    gradients = gradients.view(batch_size, -1)
    gradients_norm = gradients.norm(2, dim=1)

    gp = ((gradients_norm - 1) ** 2).mean()
    return gp

def train():
    step = 0
    GENERATOR.train()
    CRITIC.train()

    for epoch in range(EPOCHS):
        for batch_idx, (real, _) in enumerate(dataloader):
            real = real.to(DEVICE)

            for _ in range(N_CRITIC):
                noise = torch.randn(real.size(0), Z_DIM, 1, 1, device=DEVICE)
                fake = GENERATOR(noise)

                critic_real = CRITIC(real)
                critic_fake = CRITIC(fake.detach())

                loss_C_real = critic_real.mean()
                loss_C_fake = critic_fake.mean()

                gp = gradient_penalty(CRITIC, real, fake.detach(), device=DEVICE)
                loss_C = -(loss_C_real - loss_C_fake) + LAMBDA_GP * gp

                optimizer_C.zero_grad()
                loss_C.backward()
                optimizer_C.step()

            noise = torch.randn(real.size(0), Z_DIM, 1, 1, device=DEVICE)
            fake = GENERATOR(noise)
            critic_fake = CRITIC(fake)

            loss_G = -critic_fake.mean()
            optimizer_G.zero_grad()
            loss_G.backward()
            optimizer_G.step()

            if batch_idx % 100 == 0:
                print(
                    f"Epoch [{epoch + 1}/{EPOCHS}] "
                    f"Batch [{batch_idx}/{len(dataloader)}] "
                    f"Critic Loss {loss_C.item():.4f} "
                    f"Generator Loss {loss_G.item():.4f}"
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
    torch.save(CRITIC.state_dict(), "critic.pth")




