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
xx = np.linspace(0, 50000, 500)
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
ax.set_xlim([0, 50000])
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
xx = np.linspace(0, 50000, 500)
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
ax2.set_xlim([0, 50000])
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
xx = np.linspace(0, 50000, 500)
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
ax3.set_xlim([0, 50000])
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



num_epochs = 50000
lambda_val = 0.1
lambda_q = 0.5

noise = 0.1

# architecture for the models
d_hid_dim = 50
d_num_layer = 2

g_hid_dim = 50
g_num_layer = 4

q_hid_dim = 50
q_num_layer = 4


# Doman bounds
lb = np.array([-5.0, 0.0])
ub = np.array([5.0, np.pi / 2])

N0 = 50
N_b = 50
N_f = 20000
# layers = [2, 100, 100, 100, 100, 2]

data = scipy.io.loadmat('../NLS.mat')

t = data['tt'].flatten()[:, None]
x = data['x'].flatten()[:, None]
Exact = data['uu']
Exact_u = np.real(Exact)
Exact_v = np.imag(Exact)
Exact_h = np.sqrt(Exact_u ** 2 + Exact_v ** 2)

X, T = np.meshgrid(x, t)

X_star = np.hstack((X.flatten()[:, None], T.flatten()[:, None]))
u_star = Exact_u.T.flatten()[:, None]
v_star = Exact_v.T.flatten()[:, None]
h_star = Exact_h.T.flatten()[:, None]

###########################

idx_x = np.random.choice(x.shape[0], N0, replace=False)
x0 = x[idx_x, :]
u0 = Exact_u[idx_x, 0:1]
v0 = Exact_v[idx_x, 0:1]

idx_t = np.random.choice(t.shape[0], N_b, replace=False)
tb = t[idx_t, :]

X_f = lb + (ub - lb) * lhs(2, N_f)

X0 = np.concatenate((x0, 0 * x0), 1)  # (x0, 0)
Y0 = np.concatenate((u0, v0), 1)
X_lb = np.concatenate((0 * tb + lb[0], tb), 1)  # (lb[0], tb)
X_ub = np.concatenate((0 * tb + ub[0], tb), 1)  # (ub[0], tb)

D = Discriminator(in_dim=6, out_dim=1, hid_dim=d_hid_dim, num_layers=d_num_layer).to(device)
G = Generator(in_dim=3, out_dim=2, hid_dim=g_hid_dim, num_layers=g_num_layer).to(device)

D_pid = Discriminator(in_dim=6, out_dim=1, hid_dim=d_hid_dim, num_layers=d_num_layer).to(device)
G_pid = Generator(in_dim=3, out_dim=2, hid_dim=g_hid_dim, num_layers=g_num_layer).to(device)

# 转为tensor
X_u_train = torch.tensor(X0, requires_grad=True).float().to(device)
X_f_train = torch.tensor(X_f, requires_grad=True).float().to(device)
X_star_norm = torch.tensor(X_star, requires_grad=True).float().to(device)
u_train = torch.tensor(Y0, requires_grad=True).float().to(device)
# h_star = torch.tensor(h_star, requires_grad=True).float().to(device)


def phy_residual(x, t, u, v):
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

    v_t = torch.autograd.grad(
        v, t,
        grad_outputs=torch.ones_like(v),
        retain_graph=True,
        create_graph=True
    )[0]

    v_x = torch.autograd.grad(
        v, x,
        grad_outputs=torch.ones_like(v),
        retain_graph=True,
        create_graph=True
    )[0]

    v_xx = torch.autograd.grad(
        v_x, x,
        grad_outputs=torch.ones_like(v_x),
        retain_graph=True,
        create_graph=True
    )[0]

    f_u = u_t + 0.5 * v_xx + (u ** 2 + v ** 2) * v
    f_v = v_t - 0.5 * u_xx - (u ** 2 + v ** 2) * u
    return f_u, f_v

def predict(X, G):
    x = torch.tensor(X[:, 0:1], requires_grad=True).float().to(device)
    t = torch.tensor(X[:, 1:2], requires_grad=True).float().to(device)
    noise = torch.randn((x.shape[0], 1)).float().to(device)
    y_pred = G(torch.cat([x, t, noise], dim=1))
    u = y_pred[:, 0:1]
    v = y_pred[:, 1:2]

    f_u, f_v = phy_residual(x, t, u, v)
    u = u.detach().cpu().numpy()
    v = v.detach().cpu().numpy()
    f_u = f_u.detach().cpu().numpy()
    f_v = f_v.detach().cpu().numpy()
    return u, v, f_u, f_v

D.load_state_dict(torch.load('../model/propose_D.pth'))
G.load_state_dict(torch.load('../model/propose_G.pth'))

D_pid.load_state_dict(torch.load('../model/PID_D.pth'))
G_pid.load_state_dict(torch.load('../model/PID_G.pth'))

x_u_train = torch.tensor(X_u_train[:, 0:1], requires_grad=True).float().to(device)
t_u_train = torch.tensor(X_u_train[:, 1:2], requires_grad=True).float().to(device)
noise_train = torch.randn((X_u_train.shape[0], 1)).float().to(device)
y = G(torch.cat([x_u_train, t_u_train, noise_train], dim=1))
y_pid = G_pid(torch.cat([x_u_train, t_u_train, noise_train], dim=1))
u = y[:, 0:1]
v = y[:, 1:2]
u_pid = y_pid[:, 0:1]
v_pid = y_pid[:, 1:2]
h = torch.sqrt(u ** 2 + v ** 2)
h_pid = torch.sqrt(u_pid ** 2 + v_pid ** 2)
f_u, f_v = phy_residual(x_u_train, t_u_train, u, v)
f_u_pid, f_v_pid = phy_residual(x_u_train, t_u_train, u_pid, v_pid)

x_test = torch.tensor(X_star_norm[:, 0:1], requires_grad=True).float().to(device)
t_test = torch.tensor(X_star_norm[:, 1:2], requires_grad=True).float().to(device)
noise_test = torch.randn((X_star_norm.shape[0], 1)).float().to(device)
y_star_pred = G(torch.cat([x_test, t_test, noise_test], dim=1))
y_star_pred_pid = G_pid(torch.cat([x_test, t_test, noise_test], dim=1))
u_star_pred = y_star_pred[:, 0:1]
v_star_pred = y_star_pred[:, 1:2]
u_star_pred_pid = y_star_pred_pid[:, 0:1]
v_star_pred_pid = y_star_pred_pid[:, 1:2]
h_star_pred = torch.sqrt(u_star_pred ** 2 + v_star_pred ** 2)
h_star_pred_pid = torch.sqrt(u_star_pred_pid ** 2 + v_star_pred_pid ** 2)
f_star_pred_u, f_star_pred_v = phy_residual(x_test, t_test, u_star_pred, v_star_pred)
f_star_pred_u_pid, f_star_pred_v_pid = phy_residual(x_test, t_test, u_star_pred_pid, v_star_pred_pid)

real_prob = torch.ones(X_u_train.shape[0], 2).to(device)
D_input_true = torch.cat([X_u_train, u_train, real_prob], dim=1)
D_input_pred = torch.cat([X_u_train, u, v, torch.exp(- 0.05 * (f_u ** 2)), torch.exp(- 0.05 * (f_v ** 2))], dim=1)
D_input_pred_pid = torch.cat([X_u_train, u_pid, v_pid, torch.exp(- 0.05 * (f_u_pid ** 2)), torch.exp(- 0.05 * (f_v_pid ** 2))], dim=1)
D_input_test = torch.cat([X_star_norm, u_star_pred, v_star_pred, torch.exp(- 0.05 * (f_star_pred_u ** 2)), torch.exp(- 0.05 * (f_star_pred_v ** 2))], dim=1)
D_input_test_pid = torch.cat([X_star_norm, u_star_pred_pid, v_star_pred_pid, torch.exp(- 0.05 * (f_star_pred_u_pid ** 2)), torch.exp(- 0.05 * (f_star_pred_v_pid ** 2))], dim=1)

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
nsamples = 500
u_pred_list = []
v_pred_list = []
h_pred_list = []
f_u_pred_list = []
f_v_pred_list = []
for run in range(nsamples):
    u_pred, v_pred, f_u_pred, f_v_pred = predict(X_star, G)
    h_pred = np.sqrt(u_pred ** 2 + v_pred ** 2)
    u_pred_list.append(u_pred)
    v_pred_list.append(v_pred)
    f_u_pred_list.append(f_u_pred)
    f_v_pred_list.append(f_v_pred)
    h_pred_list.append(h_pred)

u_pred_arr = np.array(u_pred_list)
v_pred_arr = np.array(v_pred_list)
f_u_pred_arr = np.array(f_u_pred_list)
f_v_pred_arr = np.array(f_v_pred_list)
h_pred_arr = np.array(h_pred_list)

u_pred = u_pred_arr.mean(axis=0)
v_pred = v_pred_arr.mean(axis=0)
f_u_pred = f_u_pred_arr.mean(axis=0)
f_v_pred = f_v_pred_arr.mean(axis=0)
h_pred = h_pred_arr.mean(axis=0)

h_pred_var = h_pred_arr.var(axis=0)
residual = (f_u_pred ** 2).mean() + (f_v_pred ** 2).mean()

#     u_dev = u_pred_arr.var(axis=0)
#     f_dev = f_pred_arr.var(axis=0)

error_u = np.linalg.norm(u_star - u_pred, 2) / np.linalg.norm(u_star, 2)
error_v = np.linalg.norm(v_star - v_pred, 2) / np.linalg.norm(v_star, 2)
error_h = np.linalg.norm(h_star - h_pred, 2) / np.linalg.norm(h_star, 2)

U_pred = griddata(X_star, u_pred.flatten(), (X, T), method='cubic')
V_pred = griddata(X_star, v_pred.flatten(), (X, T), method='cubic')
H_pred = griddata(X_star, h_pred.flatten(), (X, T), method='cubic')
H_pred_var = griddata(X_star, h_pred_var.flatten(), (X, T), method='cubic')


FU_pred = griddata(X_star, f_u_pred.flatten(), (X, T), method='cubic')
FV_pred = griddata(X_star, f_v_pred.flatten(), (X, T), method='cubic')
print("Error u:", error_u)
print("Error v:", error_v)
print("Error h:", error_h)
print('Residual: %e' % (residual))
print("MSE_u:", np.mean((u_star - u_pred) ** 2))
print("MSE_v:", np.mean((v_star - v_pred) ** 2))
print("MSE_h:", np.mean((h_star - h_pred) ** 2))
print("Std_u:", np.sqrt(u_pred_arr.var(axis=0)).mean())
print("Std_v:", np.sqrt(v_pred_arr.var(axis=0)).mean())
print("Std_h:", np.sqrt(h_pred_var).mean())

# 置信区间
lower = h_pred - 2 * np.sqrt(h_pred_var)
upper = h_pred + 2 * np.sqrt(h_pred_var)
coverage = np.mean((h_star >= lower) & (h_star <= upper))
print("Coverage rate:", coverage)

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

t = data['tt'].flatten()[:, None]
x = data['x'].flatten()[:, None]

X0 = np.concatenate((x0, 0 * x0), 1)  # (x0, 0)
X_lb = np.concatenate((0 * tb + lb[0], tb), 1)  # (lb[0], tb)
X_ub = np.concatenate((0 * tb + ub[0], tb), 1)  # (ub[0], tb)
X_u_train = np.vstack([X0, X_lb, X_ub])

fig = plt.figure(figsize=(9, 5))
ax = fig.add_subplot(111)
ax.axis('off')


h = ax.imshow(H_pred_var.T, interpolation='nearest', cmap='YlGnBu',
              extent=[lb[1], ub[1], lb[0], ub[0]],
              origin='lower', aspect='auto')
divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size="5%", pad=0.05)
cbar = fig.colorbar(h, cax=cax)
cbar.ax.tick_params(labelsize=15)

ax.plot(X_u_train[:, 1], X_u_train[:, 0], 'kx', label='Data (%d points)' % (X_u_train.shape[0]), markersize=4,
        clip_on=False)

line = np.linspace(x.min(), x.max(), 2)[:, None]
ax.plot(t[75] * np.ones((2, 1)), line, 'k--', linewidth=1)
ax.plot(t[100] * np.ones((2, 1)), line, 'k--', linewidth=1)
ax.plot(t[125] * np.ones((2, 1)), line, 'k--', linewidth=1)

ax.set_xlabel('$t$', fontdict=font)
ax.set_ylabel('$x$', fontdict=font)
leg = ax.legend(frameon=False, loc='upper right', fontsize=20)
#    plt.setp(leg.get_texts(), color='w')
# ax.set_title('Variance $|h(t,x)|$', fontsize=20)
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
fig.savefig('../Proposed-pic/proposed-schrodinger-var(11).png', dpi=300, bbox_inches='tight')
# fig.savefig('../PID-pic/PID-schrodinger-var(11).png', dpi=300, bbox_inches='tight')

fig = plt.figure(figsize=(9, 6))
ax = fig.add_subplot(111)
# ax = plt.subplot(gs1[0, 1])
ax.plot(x, Exact_h[:, 100], 'b-', linewidth=2, label='Real value')
ax.plot(x, H_pred[100, :], 'r--', linewidth=2, label='Predicted value')
lower = H_pred[100, :] - 2.0 * np.sqrt(H_pred_var[100, :])
upper = H_pred[100, :] + 2.0 * np.sqrt(H_pred_var[100, :])
plt.fill_between(x.flatten(), lower.flatten(), upper.flatten(),
                 facecolor='orange', alpha=0.5, label="Two-SD bandwidth")
ax.set_xlabel('$x$', fontdict=font)
ax.set_ylabel('$|u|$', fontdict=font)
ax.axis('square')
ax.set_xlim([-5.1, 5.1])
ax.set_ylim([-0.1, 5.1])
ax.set_title('$t = %.2f$' % (t[100]), fontsize=20)
ax.legend(frameon=False, fontsize=20, loc='upper right')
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
fig.savefig('../Proposed-pic/proposed-schrodinger-x-h-t=0_79(11).png', dpi=300, bbox_inches='tight')
# fig.savefig('../PID-pic/PID-schrodinger-x-h-t=0_79(11).png', dpi=300, bbox_inches='tight')
