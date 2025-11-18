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
ax3.set_xlabel('Iteration', fontdict=_font)
ax3.set_ylabel('MSE', fontdict=_font)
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
lambda_val = 0.05
lambda_q = 0.5

noise = 0.1


#architecture for the models
d_hid_dim = 50
d_num_layer = 2

g_hid_dim = 50
g_num_layer = 4

q_hid_dim = 50
q_num_layer = 4

p_hid_dim = 50
p_num_layer = 4

N_u = 100
N_i = 50
N_f = 10000
data = scipy.io.loadmat('../burgers_shock.mat')

t = data['t'].flatten()[:,None]
x = data['x'].flatten()[:,None]
Exact = np.real(data['usol']).T

X, T = np.meshgrid(x,t)


X_star = np.hstack((X.flatten()[:,None], T.flatten()[:,None]))
u_star = Exact.flatten()[:,None]

# Doman bounds
lb = X_star.min(0)
ub = X_star.max(0)

# initial conditions t = 0
xx1 = np.hstack((X[0:1,:].T, T[0:1,:].T))
uu1 = Exact[0:1,:].T

# boundary conditions x = lb
xx2 = np.hstack((X[:,0:1], T[:,0:1]))
uu2 = Exact[:,0:1]

# boundary conditions, x = ub
xx3 = np.hstack((X[:,-1:], T[:,-1:]))
uu3 = Exact[:,-1:]

X_u_train = np.vstack([xx2, xx3])
u_train = np.vstack([uu2, uu3])

X_f_train = lb + (ub-lb)*lhs(2, N_f)
X_f_train = np.vstack([X_f_train, X_u_train, xx1])

# selecting N_u boundary points for training
idx = np.random.choice(X_u_train.shape[0], N_u, replace=False)
X_u_train = X_u_train[idx, :]
u_train = u_train[idx,:]

# selecting N_i initial points for training
idx = np.random.choice(xx1.shape[0], N_i, replace=False)
X_i_train = xx1[idx, :]
u_i_train = uu1[idx, :]

# adding boundary and initial points
X_u_train_ = np.vstack([X_u_train, X_i_train])
u_train = np.vstack([u_train, u_i_train])

Xmean, Xstd = X_f_train.mean(0), X_f_train.std(0)
X_f_train = (X_f_train - Xmean) / Xstd
X_u_train = (X_u_train_ - Xmean) / Xstd
X_star_norm = (X_star - Xmean) / Xstd

# 转为tensor
X_u_train = torch.tensor(X_u_train, requires_grad=True).float().to(device)
X_f_train = torch.tensor(X_f_train, requires_grad=True).float().to(device)
X_star_norm = torch.tensor(X_star_norm, requires_grad=True).float().to(device)
u_train = torch.tensor(u_train, requires_grad=True).float().to(device)
# u_star = torch.tensor(u_star, requires_grad=True).float().to(device)


def phy_residual(x, t, u, Jacobian_T, Jacobian_X, nu=(0.01 / np.pi)):
    """ The pytorch autograd version of calculating residual """

    u_t = torch.autograd.grad(
        u, t,
        grad_outputs=torch.ones_like(u),
        retain_graph=True,
        create_graph=True
    )[0]
    u_x = torch.autograd.grad(
        u, x,
        grad_outputs=torch.ones_like(u),
        retain_graph=True,
        create_graph=True
    )[0]
    u_xx = torch.autograd.grad(
        u_x, x,
        grad_outputs=torch.ones_like(u_x),
        retain_graph=True,
        create_graph=True
    )[0]

    f = (Jacobian_T) * u_t + (Jacobian_X) * u * u_x - nu * (Jacobian_X ** 2) * u_xx
    return f


def predict(X, G):
    x = torch.tensor(X[:, 0:1], requires_grad=True).float().to(device)
    t = torch.tensor(X[:, 1:2], requires_grad=True).float().to(device)
    noise = torch.randn((x.shape[0], 1)).float().to(device)
    u = G(torch.cat([x, t, noise], dim=1))
    f = phy_residual(x, t, u, 1 / Xstd[1], 1 / Xstd[0])
    u = u.detach().cpu().numpy()
    f = f.detach().cpu().numpy()
    return u, f


D = Discriminator(in_dim=4, out_dim=1, hid_dim=50, num_layers=2).to(device)
G = Generator(in_dim=3, out_dim=1, hid_dim=50, num_layers=4).to(device)
D.load_state_dict(torch.load('../model/propose_D.pth'))
G.load_state_dict(torch.load('../model/propose_G.pth'))

D_pid = Discriminator(in_dim=4, out_dim=1, hid_dim=50, num_layers=2).to(device)
G_pid = Generator(in_dim=3, out_dim=1, hid_dim=50, num_layers=4).to(device)
D_pid.load_state_dict(torch.load('../model/PID_D.pth'))
G_pid.load_state_dict(torch.load('../model/PID_G.pth'))

x_u_train = torch.tensor(X_u_train[:, 0:1], requires_grad=True).float().to(device)
t_u_train = torch.tensor(X_u_train[:, 1:2], requires_grad=True).float().to(device)
noise_train = torch.randn((X_u_train.shape[0], 1)).float().to(device)
u = G(torch.cat([x_u_train, t_u_train, noise_train], dim=1))
u_pid = G_pid(torch.cat([x_u_train, t_u_train, noise_train], dim=1))
f = phy_residual(x_u_train, t_u_train, u, 1 / Xstd[1], 1 / Xstd[0])
f_pid = phy_residual(x_u_train, t_u_train, u_pid, 1 / Xstd[1], 1 / Xstd[0])

x_test = torch.tensor(X_star_norm[:, 0:1], requires_grad=True).float().to(device)
t_test = torch.tensor(X_star_norm[:, 1:2], requires_grad=True).float().to(device)
noise_test = torch.randn((X_star_norm.shape[0], 1)).float().to(device)
u_star_pred = G(torch.cat([x_test, t_test, noise_test], dim=1))
u_star_pred_pid = G_pid(torch.cat([x_test, t_test, noise_test], dim=1))
f_star_pred = phy_residual(x_test, t_test, u_star_pred, 1 / Xstd[1], 1 / Xstd[0])
f_star_pred_pid = phy_residual(x_test, t_test, u_star_pred_pid, 1 / Xstd[1], 1 / Xstd[0])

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
fig5, ax5 = plt.subplots(1, 1, figsize=(6, 6))
sns.kdeplot(D_out_true.reshape(-1), color="blue", label="Real")
sns.kdeplot(D_out_pred.reshape(-1), color="red", label="Train", linestyle='--')
sns.kdeplot(D_out_test.reshape(-1), color="black", label="Test", fill=True, alpha=0.3)
# plt.title("KDE Comparison of Two Groups", fontsize=14)
plt.xlabel("Value", fontdict=font)
plt.ylabel("Density", fontdict=font)
ax5.set_xlim([0.0, 1.0])
plt.legend(frameon=False, prop={'size': 18})
ax5.tick_params(axis='both',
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

fig6, ax6 = plt.subplots(1, 1, figsize=(6, 6))
sns.kdeplot(D_out_true_pid.reshape(-1), color="blue", label="Real")
sns.kdeplot(D_out_pred_pid.reshape(-1), color="red", label="Train", linestyle='--')
sns.kdeplot(D_out_test_pid.reshape(-1), color="black", label="Test", fill=True, alpha=0.3)
# plt.title("KDE Comparison of Two Groups", fontsize=14)
plt.xlabel("Value", fontdict=font)
plt.ylabel("Density", fontdict=font)
ax6.set_xlim([0.0, 1.0])
plt.legend(frameon=False, prop={'size': 18})
ax6.tick_params(axis='both',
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


from scipy.interpolate import griddata
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib.gridspec as gridspec

nsamples = 500
u_pred_list = []
f_pred_list = []
for run in range(nsamples):
    u_pred, f_pred = predict(X_star_norm, G_pid)
    u_pred_list.append(u_pred)
    f_pred_list.append(f_pred)

u_pred_arr = np.array(u_pred_list)
f_pred_arr = np.array(f_pred_list)
u_pred = u_pred_arr.mean(axis=0)
f_pred = f_pred_arr.mean(axis=0)
u_dev = u_pred_arr.var(axis=0)
f_dev = f_pred_arr.var(axis=0)
error_u = np.linalg.norm(u_star - u_pred, 2) / np.linalg.norm(u_star, 2)
print('Error u: %e' % (error_u))
print('Residual: %e' % (f_pred ** 2).mean())
print('Std: %e' % (np.sqrt(u_dev).mean()))
print('MSE: %e' % (np.mean((u_star - u_pred) ** 2)))
U_pred = griddata(X_star, u_pred.flatten(), (X, T), method='cubic')
U_dev = griddata(X_star, u_dev.flatten(), (X, T), method='cubic')
Error = np.abs(Exact - U_pred)
""" The aesthetic setting has changed. """
# 计算置信区间
lower = U_pred - 1.96 * np.sqrt(U_dev)
upper = U_pred + 1.96 * np.sqrt(U_dev)
# coverage rate
coverage_rate = np.mean((Exact >= lower) & (Exact <= upper))
print('Coverage rate: %f' % coverage_rate)

font_ = {'family': 'Times New Roman',
        'style': 'normal',
        'weight': 'normal',
        'color': 'black',
        'size': 16}

# X_u_train_ = X_u_train.detach().cpu().numpy()
u_train = u_train.detach().cpu().numpy()
t = data['t'].flatten()[:, None]
x = data['x'].flatten()[:, None]

fig = plt.figure(figsize=(9, 5))
ax = fig.add_subplot(111)

h = ax.imshow(U_dev.T, interpolation='nearest', cmap='rainbow',
              extent=[t.min(), t.max(), x.min(), x.max()],
              origin='lower', aspect='auto')
divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size="5%", pad=0.10)
cbar = fig.colorbar(h, cax=cax)
cbar.ax.tick_params(labelsize=15)

ax.plot(
    X_u_train_[:, 1],
    X_u_train_[:, 0],
    'kx', label='Data (%d points)' % (u_train.shape[0]),
    markersize=4,  # marker size doubled
    clip_on=False,
    alpha=1.0
)

line = np.linspace(x.min(), x.max(), 2)[:, None]
ax.plot(t[25] * np.ones((2, 1)), line, 'w-', linewidth=1)
ax.plot(t[50] * np.ones((2, 1)), line, 'w-', linewidth=1)
ax.plot(t[75] * np.ones((2, 1)), line, 'w-', linewidth=1)

ax.set_xlabel('$t$', size=20)
ax.set_ylabel('$x$', size=20)
ax.legend(
    loc='upper center',
    bbox_to_anchor=(0.9, -0.05),
    ncol=5,
    frameon=False,
    prop={'size': 20}
)
# ax.set_title('Variance $u(t,x)$', fontsize=20)  # font size doubled
ax.tick_params(labelsize=20)

plt.show()
# fig.savefig('../Proposed-pic/proposed-Burger-var(10).png', dpi=300, bbox_inches='tight')
fig.savefig('../PID-pic/PID-Burger-var(10).png', dpi=300, bbox_inches='tight')


fig = plt.figure(figsize=(9, 6))
ax = fig.add_subplot(111)
ax.plot(x, Exact[50, :], 'b-', linewidth=2, label='Real value')
ax.plot(x, U_pred[50, :], 'r--', linewidth=2, label='Predicted value')
lower = U_pred[50, :] - 2.0 * np.sqrt(U_dev[50, :])
upper = U_pred[50, :] + 2.0 * np.sqrt(U_dev[50, :])
plt.fill_between(x.flatten(), lower.flatten(), upper.flatten(),
                 facecolor='orange', alpha=0.5, label="Two-SD bandwidth")
ax.set_xlabel('$x$', fontdict=font)
ax.set_ylabel('$u$', fontdict=font)
ax.axis('square')
ax.set_xlim([-1.1, 1.1])
ax.set_ylim([-1.1,1.1])
ax.set_title('$t = 0.50$', fontsize=16)
ax.legend(frameon=False, prop={'size': 14})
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
# fig.savefig('../Proposed-pic/proposed-Burger-x-u-t=0_50(10).png', dpi=300, bbox_inches='tight')
fig.savefig('../PID-pic/PID-Burger-x-u-t=0_50(10).png', dpi=300, bbox_inches='tight')
