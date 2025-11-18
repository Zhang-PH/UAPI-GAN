import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import scipy.io
from scipy.interpolate import griddata
from torch.utils.data import TensorDataset, DataLoader


class Darcy_PINN:
    def __init__(self, x_u, y_u, x_b, x_f,
                 N_u, G, kG, device,
                 num_epochs, lambdas, noise=0.0):

        super(Darcy_PINN, self).__init__()

        # adding noise to the labeled point
        self.y_u = y_u + noise * np.std(y_u) * np.random.randn(y_u.shape[0], y_u.shape[1])

        # labeled point
        self.train_x_u = torch.tensor(x_u, requires_grad=True).float().to(device)
        self.train_y_u = torch.tensor(y_u, requires_grad=True).float().to(device)
        # boundary point
        self.train_x_b1 = torch.tensor(x_b[:, 0:2], requires_grad=True).float().to(device)
        self.train_x_b2 = torch.tensor(x_b[:, 2:4], requires_grad=True).float().to(device)
        self.train_x_b3 = torch.tensor(x_b[:, 4:6], requires_grad=True).float().to(device)
        self.train_x_b4 = torch.tensor(x_b[:, 6:8], requires_grad=True).float().to(device)
        # collocation point
        self.train_x_f = torch.tensor(x_f, requires_grad=True).float().to(device)

        # train loader
        batch_size = N_u
        shuffle = True
        self.train_loader = DataLoader(
            list(zip(self.train_x_u, self.train_y_u)),
            batch_size=batch_size, shuffle=shuffle
        )

        # models
        self.G = G
        self.kG = kG

        self.device = device
        self.num_epochs = num_epochs
        self.lambda_q = lambdas

        self.G_optimizer = torch.optim.Adam(self.G.parameters(), lr=1e-4, betas=(0.9, 0.999))
        self.kG_optimizer = torch.optim.Adam(self.kG.parameters(), lr=1e-4, betas=(0.9, 0.999))

    def boundary_1_loss(self, train_x_b1, generator, k_generator, q=1.):
        x1 = torch.tensor(train_x_b1[:, 0:1], requires_grad=True).float().to(self.device)
        x2 = torch.tensor(train_x_b1[:, 1:2], requires_grad=True).float().to(self.device)
        u = generator(torch.cat([x1, x2], dim=1))
        u_x1 = torch.autograd.grad(
            u, x1,
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True
        )[0]
        k = k_generator(u)
        temp = q + k * u_x1
        return (temp ** 2).mean()

    def boundary_2_loss(self, train_x_b2, generator):
        x1 = torch.tensor(train_x_b2[:, 0:1], requires_grad=True).float().to(self.device)
        x2 = torch.tensor(train_x_b2[:, 1:2], requires_grad=True).float().to(self.device)
        u = generator(torch.cat([x1, x2], dim=1))
        u_x2 = torch.autograd.grad(
            u, x2,
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True
        )[0]
        return (u_x2 ** 2).mean()

    def boundary_3_loss(self, train_x_b3, generator, u_0=-10):
        x1 = torch.tensor(train_x_b3[:, 0:1], requires_grad=True).float().to(self.device)
        x2 = torch.tensor(train_x_b3[:, 1:2], requires_grad=True).float().to(self.device)
        u = generator(torch.cat([x1, x2], dim=1))
        temp = u - u_0
        return (temp ** 2).mean()

    def boundary_4_loss(self, train_x_b4, generator):
        x1 = torch.tensor(train_x_b4[:, 0:1], requires_grad=True).float().to(self.device)
        x2 = torch.tensor(train_x_b4[:, 1:2], requires_grad=True).float().to(self.device)
        u = generator(torch.cat([x1, x2], dim=1))
        u_x2 = torch.autograd.grad(
            u, x2,
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True
        )[0]
        return (u_x2 ** 2).mean()

    def phy_residual(self, x1, x2, u, k):
        """ The pytorch autograd version of calculating residual """
        u_x1 = torch.autograd.grad(
            u, x1,
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True
        )[0]
        u_x2 = torch.autograd.grad(
            u, x2,
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True
        )[0]
        f_1 = torch.autograd.grad(
            k * u_x1, x1,
            grad_outputs=torch.ones_like(u_x1),
            retain_graph=True,
            create_graph=True
        )[0]
        f_2 = torch.autograd.grad(
            k * u_x2, x2,
            grad_outputs=torch.ones_like(u_x2),
            retain_graph=True,
            create_graph=True
        )[0]
        f = f_1 + f_2
        return f

    def n_phy_prob(self, train_x, generator, k_generator):
        # physics loss for collocation/boundary points
        x1 = torch.tensor(train_x[:, 0:1], requires_grad=True).float().to(self.device)
        x2 = torch.tensor(train_x[:, 1:2], requires_grad=True).float().to(self.device)

        u = generator(torch.cat([x1, x2], dim=1))
        k = k_generator(u)
        phyloss = self.phy_residual(x1, x2, u, k)
        return phyloss, u, k

    def predict(self, X):
        x1 = torch.tensor(X[:, 0:1], requires_grad=True).float().to(self.device)
        x2 = torch.tensor(X[:, 1:2], requires_grad=True).float().to(self.device)

        self.G.eval()
        self.kG.eval()
        u = self.G(torch.cat([x1, x2], dim=1))
        k = self.kG(u)
        f = self.phy_residual(x1, x2, u, k)
        u = u.detach().cpu().numpy()
        f = f.detach().cpu().numpy()
        k = k.detach().cpu().numpy()
        return u, f, k

    def train(self):
        TOT_loss = np.zeros(self.num_epochs)
        MSE_loss = np.zeros(self.num_epochs)
        PHY_loss = np.zeros(self.num_epochs)

        for epoch in range(self.num_epochs):
            epoch_loss = 0
            for i, (x, y) in enumerate(self.train_loader):
                self.G_optimizer.zero_grad()
                self.kG_optimizer.zero_grad()


                _, y_pred, k = self.n_phy_prob(x, self.G, self.kG)
                # calculate physics loss
                phy_loss, _, _ = self.n_phy_prob(self.train_x_f, self.G, self.kG)
                phy_loss = torch.mean(phy_loss ** 2)

                mse_loss = torch.nn.functional.mse_loss(y, y_pred)
                b_loss = self.boundary_1_loss(self.train_x_b1, self.G, self.kG) + \
                            self.boundary_2_loss(self.train_x_b2, self.G) + \
                            self.boundary_3_loss(self.train_x_b3, self.G) + \
                            self.boundary_4_loss(self.train_x_b4, self.G)

                loss = mse_loss + self.lambda_q * phy_loss + b_loss
                loss.backward(retain_graph=True)
                self.G_optimizer.step()
                self.kG_optimizer.step()

                TOT_loss[epoch] += loss.detach().cpu().numpy()
                MSE_loss[epoch] += mse_loss.detach().cpu().numpy()
                PHY_loss[epoch] += phy_loss.detach().cpu().numpy()

            TOT_loss[epoch] = TOT_loss[epoch] / len(self.train_loader)
            MSE_loss[epoch] = MSE_loss[epoch] / len(self.train_loader)
            PHY_loss[epoch] = PHY_loss[epoch] / len(self.train_loader)

            if (epoch % 100 == 0):
                print(
                    "[Epoch %d/%d] [MSE loss: %f] [Phy loss: %f] [Total loss: %f]"
                    % (epoch, self.num_epochs, MSE_loss[epoch], PHY_loss[epoch], TOT_loss[epoch])
                )


