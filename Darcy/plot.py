import time

import torch.nn as nn
import torch
import numpy as np
from torch.autograd import Variable
from pyDOE import lhs
from torch import FloatTensor
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import time
import seaborn as sns


import scipy.io
if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')


class Generator(nn.Module):
    def __init__(self, in_dim, out_dim, hid_dim=50, num_layers=4):
        super(Generator, self).__init__()

        def block(in_feat, out_feat):
            layers = [nn.Linear(in_feat, out_feat)]
            layers.append(nn.Tanh())
            return layers

        self.layers = block(in_dim, hid_dim)

        for layer_i in range(num_layers - 1):
            self.layers += block(hid_dim, hid_dim)

        self.layers.append(nn.Linear(hid_dim, out_dim))
        self.model = nn.Sequential(*self.layers)

    def forward(self, x):
        out = self.model(x)
        return out


class Discriminator(nn.Module):
    def __init__(self, in_dim, out_dim, hid_dim=50, num_layers=2):
        super(Discriminator, self).__init__()

        def block(in_feat, out_feat):
            layers = [nn.Linear(in_feat, out_feat)]
            layers.append(nn.Tanh())
            return layers

        self.layers = block(in_dim, hid_dim)

        for layer_i in range(num_layers - 1):
            self.layers += block(hid_dim, hid_dim)

        self.layers.append(nn.Linear(hid_dim, out_dim))
        self.model = nn.Sequential(*self.layers)

    def forward(self, x):
        out = self.model(x)
        return out


# 绘图
plt.rcParams['font.family'] = 'Times New Roman'
font = {'family': 'Times New Roman',
        'style': 'normal',
        'weight': 'normal',
        'color': 'black',
        'size': 20}
_font = {'family': 'Times New Roman',
        'style': 'normal',
        'weight': 'normal',
        'color': 'black',
        'size': 28}

from matplotlib import rcParams
import seaborn as sns
matplotlib.use('TkAgg')

config = {
    "font.family":'Times New Roman',  # 设置字体类型
    "axes.unicode_minus": False #解决负号无法显示的问题
}
rcParams.update(config)
# 设置中英文字体为新罗马字体
from matplotlib import rc
rc('font', family='Times New Roman')
# 设置标题和坐标轴名称字体为新罗马字体

rcParams['mathtext.fontset'] = 'stix'


df_loss = pd.read_csv('proposed_loss.csv')
# 绘制迭代曲线
fig, ax = plt.subplots(1, 1, figsize=(9, 6))
xx = np.linspace(0, 30000, 300)
yy = df_loss['g_loss'].values
ax.plot(xx, yy[::100], linewidth=1, color='#0343df', linestyle='-', zorder=2)
ax.set_xlabel('Iteration', fontdict=_font)
ax.set_ylabel('Loss', fontdict=_font)
ax.tick_params(axis='both',
               which='both',
               colors='black',
               top='on',
               bottom='on',
               left='on',
               right='on',
               direction='in',
               length=5,
               width=0.5,
               labelsize=20)
ax.set_xlim([0, 30000])
# ax.set_ylim([-1, 1])

ax.grid(linestyle='--')
bwith = 0.5

ax.spines['bottom'].set_linewidth(bwith)
ax.spines['left'].set_linewidth(bwith)
ax.spines['top'].set_linewidth(bwith)
ax.spines['right'].set_linewidth(bwith)

ax.spines['bottom'].set_color('black')
ax.spines['left'].set_color('black')
ax.spines['top'].set_color('black')
ax.spines['right'].set_color('black')
plt.tight_layout()
# plt.legend(ncol=1, loc='upper left', fontsize=14)

plt.show()
plt.savefig('../Proposed-pic/g_loss.png')

fig2, ax2 = plt.subplots(1, 1, figsize=(9, 6))
xx = np.linspace(0, 30000, 300)
yy = df_loss['d_loss'].values
ax2.plot(xx, yy[::100], linewidth=1, color='#0343df', linestyle='-', zorder=2)
ax2.set_xlabel('Iteration', fontdict=_font)
ax2.set_ylabel('Loss', fontdict=_font)
ax2.tick_params(axis='both',
               which='both',
               colors='black',
               top='on',
               bottom='on',
               left='on',
               right='on',
               direction='in',
               length=5,
               width=0.5,
               labelsize=20)
ax2.set_xlim([0, 30000])
# ax.set_ylim([-1, 1])

ax2.grid(linestyle='--')
bwith = 0.5

ax2.spines['bottom'].set_linewidth(bwith)
ax2.spines['left'].set_linewidth(bwith)
ax2.spines['top'].set_linewidth(bwith)
ax2.spines['right'].set_linewidth(bwith)

ax2.spines['bottom'].set_color('black')
ax2.spines['left'].set_color('black')
ax2.spines['top'].set_color('black')
ax2.spines['right'].set_color('black')
plt.tight_layout()
# plt.legend(ncol=1, loc='upper left', fontsize=14)

plt.show()
plt.savefig('../Proposed-pic/d_loss.png')

fig3, ax3 = plt.subplots(1, 1, figsize=(9, 6))
xx = np.linspace(0, 30000, 300)
yy = df_loss['mse_loss'].values
ax3.plot(xx, yy[::100], linewidth=1, color='#0343df', linestyle='-', zorder=2)
ax3.set_xlabel('Iteration', fontdict=font)
ax3.set_ylabel('MSE', fontdict=font)
ax3.tick_params(axis='both',
               which='both',
               colors='black',
               top='on',
               bottom='on',
               left='on',
               right='on',
               direction='in',
               length=5,
               width=0.5,
               labelsize=20)
ax3.set_xlim([0, 30000])
# ax.set_ylim([-1, 1])

ax3.grid(linestyle='--')
bwith = 0.5

ax3.spines['bottom'].set_linewidth(bwith)
ax3.spines['left'].set_linewidth(bwith)
ax3.spines['top'].set_linewidth(bwith)
ax3.spines['right'].set_linewidth(bwith)

ax3.spines['bottom'].set_color('black')
ax3.spines['left'].set_color('black')
ax3.spines['top'].set_color('black')
ax3.spines['right'].set_color('black')
plt.tight_layout()
# plt.legend(ncol=1, loc='upper left', fontsize=14)

plt.show()
plt.savefig('../Proposed-pic/mse_loss.png')



num_epochs = 30000
lambda_prob = 0.1
lambda_q = 0.5
noise = 0.1

g_hid_dim = 50
g_num_layer = 4

k_hid_dim = 50
k_num_layer = 4

d_hid_dim = 50
d_num_layer = 3

q_hid_dim = 50
q_num_layer = 4


data = np.load('../nonlinear2d_data.npz')
X = data['X']
K = data['k']
U = data['u']

N = 10000
N_f = N
N_u = 200
N_b = 100  # for one boundary
q = 1.
u_0 = - 10.
ksat = 10.

X_dim = 1
Y_dim = 1
Z_dim = 2

L1 = 10.
L2 = 10.

X_u = np.zeros((N_u, 2))
Y_u = np.zeros((N_u, 1))
X_f = np.zeros((N_f, 2))

# Boundary points
x1_b1 = np.zeros(N_b)[:, None]
x2_b1 = L2 * np.random.random(N_b)[:, None]
X_b1 = np.hstack((x1_b1, x2_b1))

x1_b2 = L1 * np.random.random(N_b)[:, None]
x2_b2 = np.zeros(N_b)[:, None]
X_b2 = np.hstack((x1_b2, x2_b2))

x1_b3 = L1 * np.ones(N_b)[:, None]
x2_b3 = L2 * np.random.random(N_b)[:, None]
X_b3 = np.hstack((x1_b3, x2_b3))

x1_b4 = L1 * np.random.random(N_b)[:, None]
x2_b4 = L2 * np.ones(N_b)[:, None]
X_b4 = np.hstack((x1_b4, x2_b4))

X_b = np.hstack((X_b1, X_b2))
X_b = np.hstack((X_b, X_b3))
X_b = np.hstack((X_b, X_b4))

# Collocation points
X1_f = L1 * np.random.random(N_f)[:, None]
X2_f = L2 * np.random.random(N_f)[:, None]
X_f = np.hstack((X1_f, X2_f))

U_data = U
X_data = X

idx_u = np.random.choice(N, N_u, replace=False)
for i in range(N_u):
    X_u[i, :] = X_data[idx_u[i], :]
    Y_u[i, :] = U_data[idx_u[i]]

# Normalize data
lb = np.array([0.0, 0.0])
ub = np.array([10.0, 10.0])
lbb = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
ubb = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
X_u = (X_u - lb) - 0.5 * (ub - lb)
X_b = (X_b - lbb) - 0.5 * (ubb - lbb)
X_f = (X_f - lb) - 0.5 * (ub - lb)

x1_u = X_u[:, 0:1]  # dimension  N_u x 1
x2_u = X_u[:, 1:2]  # dimension  N_u x 1
y_u = Y_u  # dimension N_u

x1_f = X_f[:, 0:1]  # dimension N_f x 1
x2_f = X_f[:, 1:2]  # dimension N_f x 1

# Position of the boundary
x1_b1 = X_b[:, 0:1]
x2_b1 = X_b[:, 1:2]
x1_b2 = X_b[:, 2:3]
x2_b2 = X_b[:, 3:4]
x1_b3 = X_b[:, 4:5]
x2_b3 = X_b[:, 5:6]
x1_b4 = X_b[:, 6:7]
x2_b4 = X_b[:, 7:8]

D = Discriminator(in_dim=4, out_dim=1,
                  hid_dim=d_hid_dim,
                  num_layers=d_num_layer
                  ).to(device)

G = Generator(in_dim=4, out_dim=1,
              hid_dim=g_hid_dim,
              num_layers=g_num_layer
              ).to(device)

k_G = Generator(in_dim=1, out_dim=1,
                hid_dim=k_hid_dim,
                num_layers=k_num_layer
                ).to(device)

D_pid = Discriminator(in_dim=4, out_dim=1,
                  hid_dim=d_hid_dim,
                  num_layers=d_num_layer
                  ).to(device)

G_pid = Generator(in_dim=4, out_dim=1,
              hid_dim=g_hid_dim,
              num_layers=g_num_layer
              ).to(device)

k_G_pid = Generator(in_dim=1, out_dim=1,
                hid_dim=k_hid_dim,
                num_layers=k_num_layer
                ).to(device)

X_star = X
u_star = U.T
k_star = K.T
ksat = 10.
X_star_norm = (X_star - lb) - 0.5 * (ub - lb)

# 转为tensor
X_u_train = torch.tensor(X_u, requires_grad=True).float().to(device)
X_f_train = torch.tensor(X_f, requires_grad=True).float().to(device)
X_star_norm = torch.tensor(X_star_norm, requires_grad=True).float().to(device)
u_train = torch.tensor(Y_u, requires_grad=True).float().to(device)
# u_star = torch.tensor(u_star, requires_grad=True).float().to(device)


def phy_residual(x1, x2, u, k):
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


def predict(X, G, kG):
    x1 = torch.tensor(X[:, 0:1], requires_grad=True).float().to(device)
    x2 = torch.tensor(X[:, 1:2], requires_grad=True).float().to(device)
    noise = torch.randn((x1.shape[0], 2)).float().to(device)

    G.eval()
    kG.eval()
    u = G(torch.cat([x1, x2, noise], dim=1))
    k = kG(u)
    f = phy_residual(x1, x2, u, k)
    u = u.detach().cpu().numpy()
    f = f.detach().cpu().numpy()
    k = k.detach().cpu().numpy()
    return u, f, k




D.load_state_dict(torch.load('../model/propose_D.pth'))
G.load_state_dict(torch.load('../model/propose_G.pth'))
k_G.load_state_dict(torch.load('../model/propose_k_G.pth'))

D_pid.load_state_dict(torch.load('../model/PID_D.pth'))
G_pid.load_state_dict(torch.load('../model/PID_G.pth'))
k_G_pid.load_state_dict(torch.load('../model/PID_k_G.pth'))

x1_u_train = torch.tensor(X_u_train[:, 0:1], requires_grad=True).float().to(device)
x2_u_train = torch.tensor(X_u_train[:, 1:2], requires_grad=True).float().to(device)
noise_train = torch.randn((X_u_train.shape[0], 2)).float().to(device)
u = G(torch.cat([x1_u_train, x2_u_train, noise_train], dim=1))
u_pid = G_pid(torch.cat([x1_u_train, x2_u_train, noise_train], dim=1))
k = k_G(u)
k_pid = k_G_pid(u_pid)
f = phy_residual(x1_u_train, x2_u_train, u, k)
f_pid = phy_residual(x1_u_train, x2_u_train, u_pid, k_pid)

x1_test = torch.tensor(X_star_norm[:, 0:1], requires_grad=True).float().to(device)
x2_test = torch.tensor(X_star_norm[:, 1:2], requires_grad=True).float().to(device)
noise_test = torch.randn((X_star_norm.shape[0], 2)).float().to(device)
u_star_pred = G(torch.cat([x1_test, x2_test, noise_test], dim=1))
u_star_pred_pid = G_pid(torch.cat([x1_test, x2_test, noise_test], dim=1))
k_star_pred = k_G(u_star_pred)
k_star_pred_pid = k_G_pid(u_star_pred_pid)
f_star_pred = phy_residual(x1_test, x2_test, u_star_pred, k_star_pred)
f_star_pred_pid = phy_residual(x1_test, x2_test, u_star_pred_pid, k_star_pred_pid)

real_prob = torch.ones(X_u_train.shape[0], 1).to(device)
D_input_true = torch.cat([X_u_train, u_train, real_prob], dim=1)
D_input_pred = torch.cat([X_u_train, u, torch.exp(- 0.05 * (f ** 2))], dim=1)
D_input_pred_pid = torch.cat([X_u_train, u_pid, torch.exp(- 0.05 * (f_pid ** 2))], dim=1)
D_input_test = torch.cat([X_star_norm, u_star_pred, torch.exp(- 0.05 * (f_star_pred ** 2))], dim=1)
D_input_test_pid = torch.cat([X_star_norm, u_star_pred_pid, torch.exp(- 0.05 * (f_star_pred_pid ** 2))], dim=1)


D_out_true = torch.sigmoid(D(D_input_true)).detach().cpu().numpy()
D_out_true_pid = torch.sigmoid(D_pid(D_input_true)).detach().cpu().numpy()
D_out_pred = torch.sigmoid(D(D_input_pred)).detach().cpu().numpy()
D_out_pred_pid = torch.sigmoid(D_pid(D_input_pred_pid)).detach().cpu().numpy()
D_out_test = torch.sigmoid(D(D_input_test)).detach().cpu().numpy()
D_out_test_pid = torch.sigmoid(D_pid(D_input_test_pid)).detach().cpu().numpy()

# 绘制结果
fig, ax = plt.subplots(1, 1, figsize=(6, 6))
sns.kdeplot(D_out_true.reshape(-1), color="blue", label="Real")
sns.kdeplot(D_out_pred.reshape(-1), color="red", label="Train", linestyle='--')
sns.kdeplot(D_out_test.reshape(-1), color="black", label="Test", fill=True, alpha=0.3)
# plt.title("KDE Comparison of Two Groups", fontsize=14)
plt.xlabel("Value", fontdict=font)

plt.ylabel("Density", fontdict=font)
ax.set_xlim([0.495, 0.505])
plt.legend(frameon=False, prop={'size': 18})
ax.tick_params(axis='both',
               which='both',
               colors='black',
               top='on',
               bottom='on',
               left='on',
               right='on',
               direction='in',
               length=5,
               width=0.5,
               labelsize=16)

plt.show()
plt.savefig('../Proposed-pic/proposed_discriminator_output.png')

fig2, ax2 = plt.subplots(1, 1, figsize=(6, 6))
sns.kdeplot(D_out_true_pid.reshape(-1), color="blue", label="Real")
sns.kdeplot(D_out_pred_pid.reshape(-1), color="red", label="Train", linestyle='--')
sns.kdeplot(D_out_test_pid.reshape(-1), color="black", label="Test", fill=True, alpha=0.3)
# plt.title("KDE Comparison of Two Groups", fontsize=14)
plt.xlabel("Value", fontdict=font)

plt.ylabel("Density", fontdict=font)
ax2.set_xlim([0.4, 0.6])
plt.legend(frameon=False, prop={'size': 18})
ax2.tick_params(axis='both',
               which='both',
               colors='black',
               top='on',
               bottom='on',
               left='on',
               right='on',
               direction='in',
               length=5,
               width=0.5,
               labelsize=16)

plt.show()
plt.savefig('../Proposed-pic/PID_discriminator_output.png')


X_star_norm = (X_star - lb) - 0.5 * (ub - lb)
u_pred_list = []
f_pred_list = []
k_pred_list = []
for run in range(500):
    u_pred, f_pred, k_pred =predict(X_star_norm,G_pid, k_G_pid)
    k_pred /= ksat
    u_pred_list.append(u_pred)
    f_pred_list.append(f_pred)
    k_pred_list.append(k_pred)

u_pred_arr = np.array(u_pred_list)
f_pred_arr = np.array(f_pred_list)
k_pred_arr = np.array(k_pred_list)

uuu_mu_pred = u_pred_arr.mean(axis=0)
fff_mu_pred = f_pred_arr.mean(axis=0)
uuu_Sigma_pred = u_pred_arr.var(axis=0)
fff_Sigma_pred = f_pred_arr.var(axis=0)
kkk_mu_pred = k_pred_arr.mean(axis=0)
kkk_Sigma_pred = k_pred_arr.var(axis=0)

error_u = np.linalg.norm(u_star.T - uuu_mu_pred, 2) / np.linalg.norm(u_star.T, 2)
error_k = np.linalg.norm(k_star.T - kkk_mu_pred, 2) / np.linalg.norm(k_star.T, 2)
print('Error u: %e' % (error_u))
print('Residual: %e' % (fff_mu_pred ** 2).mean())
print('Error k: %e' % (error_k))
print('Std: %e' % (np.sqrt(uuu_Sigma_pred).mean()))
print('MSE: %e' % (np.mean((u_star.T - uuu_mu_pred) ** 2)))

# 计算置信区间
lower = uuu_mu_pred - 2 * np.sqrt(uuu_Sigma_pred)
upper = uuu_mu_pred + 2 * np.sqrt(uuu_Sigma_pred)
# coverage rate
coverage_rate = np.mean((u_star.T >= lower) & (u_star.T <= upper))
print('Coverage rate: %f' % coverage_rate)



import matplotlib
matplotlib.use('TkAgg')
from matplotlib import rcParams

config = {
    "font.family":'Times New Roman',  # 设置字体类型
    "axes.unicode_minus": False #解决负号无法显示的问题
}
rcParams.update(config)
# 设置中英文字体为新罗马字体
from matplotlib import rc
rc('font', family='Times New Roman')
font = {'family': ['Times New Roman', 'SimSun'],
        'style': 'normal',
        'weight': 'normal',
        'color': 'black',
        'size': 20}
# 设置标题和坐标轴名称字体为新罗马字体

rcParams['mathtext.fontset'] = 'stix'

x1 = X_star[:, 0]
x2 = X_star[:, 1]
u_exact = u_star.T
k_exact = k_star.T

# 画图
fig, ax = plt.subplots(1, 1,figsize=(9, 6))
ax.plot(x1[5000:5100], u_exact[5000:5100, 0],  'b-', linewidth=2, label='Real value')
ax.plot(x1[5000:5100], uuu_mu_pred[5000:5100, 0], 'r--', linewidth=2, label='Predicted value')
lower = uuu_mu_pred[5000:5100, 0] - 2.0 * np.sqrt(uuu_Sigma_pred[5000:5100, 0])
upper = uuu_mu_pred[5000:5100, 0] + 2.0 * np.sqrt(uuu_Sigma_pred[5000:5100, 0])
ax.fill_between(x1[5000:5100].flatten(), lower.flatten(), upper.flatten(),
                 facecolor='orange', alpha=0.5, label="Two-SD bandwidth")
ax.set_xlabel('$x$', fontdict=font)
ax.set_ylabel('$u$', fontdict=font)
ax.axis('square')
ax.set_xlim([0, 10.5])
ax.set_ylim([-10, -3])
ax.set_title('$t = 5.05$', fontsize=20)
ax.legend(frameon=False, fontsize=20)
ax.tick_params(axis='both',
                which='both',
                colors='black',
                top='on',
                bottom='on',
                left='on',
                right='on',
                direction='in',
                length=5,
                width=0.5,
                labelsize=20)
plt.show()
# fig.savefig('../Proposed-pic/proposed-Darcy-x1-u-x2=5.05(10).png', dpi=300, bbox_inches='tight')
fig.savefig('../PID-pic/PID-Darcy-x1-u-x2=5.05(10).png', dpi=300, bbox_inches='tight')


fig, ax = plt.subplots(1, 1, figsize=(9, 6))

ax.plot(u_exact[7500:7600, 0], k_exact[7500:7600, 0], 'b-', linewidth=2, label='Real value')
ax.plot(u_exact[7500:7600, 0], kkk_mu_pred[7500:7600, 0], 'r--', linewidth=2, label='Predicted value')
lower = kkk_mu_pred[7500:7600, 0] - 2.0 * np.sqrt(kkk_Sigma_pred[7500:7600, 0])
upper = kkk_mu_pred[7500:7600, 0] + 2.0 * np.sqrt(kkk_Sigma_pred[7500:7600, 0])
ax.fill_between(u_exact[7500:7600, 0].flatten(), lower.flatten(), upper.flatten(),
                 facecolor='orange', alpha=0.5, label="Two-SD bandwidth")
ax.set_xlabel('$u$', fontdict=font)
ax.set_ylabel('$\lambda$', fontdict=font)
ax.axis('square')
ax.set_xlim([-10, -3.5])
ax.set_ylim([0.04, 0.36])
ax.set_aspect('auto')
ax.set_title('$\lambda-u$', fontsize=20)
ax.legend(frameon=False, fontsize=20)
ax.tick_params(axis='both',
                which='both',
                colors='black',
                top='on',
                bottom='on',
                left='on',
                right='on',
                direction='in',
                length=5,
                width=0.5,
                labelsize=20)
plt.show()
# fig.savefig('../Proposed-pic/proposed-Darcy-k-u(10).png', dpi=300)
fig.savefig('../PID-pic/PID-Darcy-k-u(10).png', dpi=300)

