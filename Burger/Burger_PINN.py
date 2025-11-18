import sys

sys.path.insert(0, '../../../Utilities/')
import argparse
import os
import torch
from collections import OrderedDict
import math
import numpy as np
import matplotlib.pyplot as plt
import scipy.io
from scipy.interpolate import griddata
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib.gridspec as gridspec
import torchvision.transforms as transforms
from torchvision.utils import save_image
from torch.utils.data import TensorDataset, DataLoader
from torchvision import datasets
from torch.autograd import Variable
import torch.nn as nn
import torch.nn.functional as F
import torch
import pylab as py
import time
from pyDOE import lhs
import warnings

sys.path.insert(0, '../../../Scripts/')
from models_pde import Net
from pinn import *

# from ../Scripts/helper import *

warnings.filterwarnings('ignore')

np.random.seed(1234)
# CUDA support
if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')
num_epochs = 30000
lambda_phy = 1

noise = 0.1

start_time = time.perf_counter()
## Network Architecture
hid_dim = 50
num_layer = 4
N_u = 100
N_i = 50
N_f = 10000
data = scipy.io.loadmat('burgers_shock.mat')

t = data['t'].flatten()[:, None]
x = data['x'].flatten()[:, None]
Exact = np.real(data['usol']).T

X, T = np.meshgrid(x, t)

X_star = np.hstack((X.flatten()[:, None], T.flatten()[:, None]))
u_star = Exact.flatten()[:, None]

# Doman bounds
lb = X_star.min(0)
ub = X_star.max(0)

# initial conditions t = 0
xx1 = np.hstack((X[0:1, :].T, T[0:1, :].T))
uu1 = Exact[0:1, :].T

# boundary conditions x = lb
xx2 = np.hstack((X[:, 0:1], T[:, 0:1]))
uu2 = Exact[:, 0:1]

# boundary conditions, x = ub
xx3 = np.hstack((X[:, -1:], T[:, -1:]))
uu3 = Exact[:, -1:]

X_u_train = np.vstack([xx2, xx3])
u_train = np.vstack([uu2, uu3])

X_f_train = lb + (ub - lb) * lhs(2, N_f)
X_f_train = np.vstack([X_f_train, X_u_train, xx1])

# selecting N_u boundary points for training
idx = np.random.choice(X_u_train.shape[0], N_u, replace=False)
X_u_train = X_u_train[idx, :]
u_train = u_train[idx, :]

# selecting N_i initial points for training
idx = np.random.choice(xx1.shape[0], N_i, replace=False)
X_i_train = xx1[idx, :]
u_i_train = uu1[idx, :]

# adding boundary and initial points
X_u_train = np.vstack([X_u_train, X_i_train])
u_train = np.vstack([u_train, u_i_train])
net = Net(in_dim=2, out_dim=1, hid_dim=hid_dim, num_layers=num_layer).to(device)
burgers = Burgers_PINN(X_u_train, u_train, X_f_train, X_star, u_star, net, device, num_epochs, lambda_phy, noise)

burgers.train()

Xmean = burgers.Xmean
Xstd = burgers.Xstd
X_star_norm = (X_star - Xmean) / Xstd

u_pred_list = []
f_pred_list = []

for run in range(500):
    u_pred, f_pred = burgers.get_residual(X_star_norm)
    u_pred_list.append(u_pred.detach().cpu().numpy())
    f_pred_list.append(f_pred.detach().cpu().numpy())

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

# 计算置信区间
lower = U_pred - 1.96 * np.sqrt(U_dev)
upper = U_pred + 1.96 * np.sqrt(U_dev)
# coverage rate
coverage_rate = np.mean((Exact >= lower) & (Exact <= upper))
print('Coverage rate: %f' % coverage_rate)

end_time = time.perf_counter()
print('Time taken: %.2f seconds' % (end_time - start_time))

# 画图
import matplotlib
matplotlib.use('TkAgg')
# 设置西文字体为新罗马字体
from matplotlib import rcParams

config = {
    "font.family":'Times New Roman',  # 设置字体类型
    "axes.unicode_minus": False #解决负号无法显示的问题
}
rcParams.update(config)
# 设置中英文字体为新罗马字体
from matplotlib import rc
rc('font', family='Times New Roman')
# 设置标题和坐标轴名称字体为新罗马字体
font_ = {'family': 'Times New Roman',
        'style': 'normal',
        'weight': 'normal',
        'color': 'black',
        'size': 20}

_font = {'family': 'Times New Roman',
        'style': 'normal',
        'weight': 'normal',
        'color': 'black',
        'size': 28}
font = {'family': 'Times New Roman',
        'style': 'normal',
        'weight': 'normal',
        'color': 'black',
        'size': 16}
rcParams['mathtext.fontset'] = 'stix'
""" The aesthetic setting has changed. """

####### Row 0: u(t,x) ##################
X_u_train_ = X_u_train
fig = plt.figure(figsize=(9, 5))
ax = fig.add_subplot(111)
t = data['t'].flatten()[:, None]
x = data['x'].flatten()[:, None]

h = ax.imshow(Exact.T, interpolation='nearest', cmap='rainbow',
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
ax.set_title('Exact $u(t,x)$', fontsize=20)  # font size doubled
ax.tick_params(labelsize=20)
plt.show()
fig.savefig('PINN-pic/PINN-Burger-Exact(10).png', dpi=300, bbox_inches='tight')
####### Row 0: u(t,x) ##################

fig = plt.figure(figsize=(9, 5))
ax = fig.add_subplot(111)
t = data['t'].flatten()[:, None]
x = data['x'].flatten()[:, None]

h = ax.imshow(U_pred.T, interpolation='nearest', cmap='rainbow',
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
ax.set_title('Predicted $u(t,x)$', fontsize=20)  # font size doubled
ax.tick_params(labelsize=20)
plt.show()
fig.savefig('PINN-pic/PINN-Burger-pred(10).png', dpi=300, bbox_inches='tight')

####### Row 0: u(t,x) ##################

fig = plt.figure(figsize=(9, 5))
ax = fig.add_subplot(111)
t = data['t'].flatten()[:, None]
x = data['x'].flatten()[:, None]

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
fig.savefig('PINN-pic/PINN-Burger-var(10).png', dpi=300, bbox_inches='tight')
####### Row 1: u(t,x) slices ##################

fig = plt.figure(figsize=(9, 6))
ax = fig.add_subplot(111)

ax.plot(x, Exact[25, :], 'b-', linewidth=2, label='Real value')
ax.plot(x, U_pred[25, :], 'r--', linewidth=2, label='Predicted value')
lower = U_pred[25, :] - 2.0 * np.sqrt(U_dev[25, :])
upper = U_pred[25, :] + 2.0 * np.sqrt(U_dev[25, :])
plt.fill_between(x.flatten(), lower.flatten(), upper.flatten(),
                 facecolor='orange', alpha=0.5, label="Two-SD bandwidth")
ax.set_xlabel('$x$', fontdict=font)
ax.set_ylabel('$u$', fontdict=font)
ax.set_title('$t = 0.25$', fontsize=16)
ax.axis('square')
ax.set_xlim([-1.1, 1.1])
ax.set_ylim([-1.1,1.1])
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
fig.savefig('PINN-pic/PINN-Burger-x-u-t=0_25(10).png', dpi=300, bbox_inches='tight')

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
fig.savefig('PINN-pic/PINN-Burger-x-u-t=0_50(10).png', dpi=300, bbox_inches='tight')

fig = plt.figure(figsize=(9, 6))
ax = fig.add_subplot(111)
ax.plot(x, Exact[75, :], 'b-', linewidth=2, label='Real value')
ax.plot(x, U_pred[75, :], 'r--', linewidth=2, label='Predicted value')
lower = U_pred[75, :] - 2.0 * np.sqrt(U_dev[75, :])
upper = U_pred[75, :] + 2.0 * np.sqrt(U_dev[75, :])
plt.fill_between(x.flatten(), lower.flatten(), upper.flatten(),
                 facecolor='orange', alpha=0.5, label="Two-SD bandwidth")
ax.set_xlabel('$x$', fontdict=font)
ax.set_ylabel('$u$', fontdict=font)
ax.axis('square')
ax.set_xlim([-1.1, 1.1])
ax.set_ylim([-1.1,1.1])
ax.set_title('$t = 0.75$', fontsize=16)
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
fig.savefig('PINN-pic/PINN-Burger-x-u-t=0_75(10).png', dpi=300, bbox_inches='tight')
