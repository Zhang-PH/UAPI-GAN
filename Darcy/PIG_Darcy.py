import sys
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
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.nn.functional as F
import torch
# import seaborn as sns
import pylab as py
import time
from pyDOE import lhs
import warnings

sys.path.insert(0, '../../../Scripts/')
from models_pde import Generator, Discriminator, Q_Net

from pig import *

warnings.filterwarnings('ignore')

np.random.seed(1234)

start_time = time.perf_counter()
num_epochs = 30000
lambda_phy = 1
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
# CUDA support
if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

data = np.load('nonlinear2d_data.npz')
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

D = Discriminator(in_dim=3, out_dim=1,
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

Q = Q_Net(in_dim=3, out_dim=2,
          hid_dim=q_hid_dim,
          num_layers=q_num_layer
          ).to(device)
lambdas = [lambda_phy, lambda_q]
pig = Darcy_PIG(X_u, Y_u, X_b, X_f, N_u,
                G, k_G, D, Q, device, num_epochs,
                lambdas, noise
                )
pig.train()
X_star = X
u_star = U.T
k_star = K.T
ksat = 10.

X_star_norm = (X_star - lb) - 0.5 * (ub - lb)
u_pred_list = []
f_pred_list = []
k_pred_list = []
for run in range(500):
    u_pred, f_pred, k_pred = pig.predict(X_star_norm)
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
end_time = time.perf_counter()
print('Time taken: %.2f seconds' % (end_time - start_time))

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

# # 画图
# fig, ax = plt.subplots(1, 1,figsize=(9, 6))
# ax.plot(x1[2500:2600], u_exact[2500:2600, 0],  'b-', linewidth=2, label='Exact')
# ax.plot(x1[2500:2600], uuu_mu_pred[2500:2600, 0], 'r--', linewidth=2, label='Prediction')
# lower = uuu_mu_pred[2500:2600, 0] - 2.0 * np.sqrt(uuu_Sigma_pred[2500:2600, 0])
# upper = uuu_mu_pred[2500:2600, 0] + 2.0 * np.sqrt(uuu_Sigma_pred[2500:2600, 0])
# ax.fill_between(x1[2500:2600].flatten(), lower.flatten(), upper.flatten(),
#                  facecolor='orange', alpha=0.5, label="Two std band")
# ax.set_xlabel('$x1$')
# ax.set_ylabel('$u(x1, x2)$')
# ax.axis('square')
# ax.set_xlim([0, 10.5])
# ax.set_ylim([-10, -3])
# ax.set_title('$x2 = 2.55$', fontsize=10)
# ax.legend(frameon=False)
# plt.show()
# fig.savefig('PIG-Darcy-x1-u-x2=2.55.png', dpi=300, bbox_inches='tight')
#
# fig, ax = plt.subplots(1, 1,figsize=(9, 6))
# ax.plot(x1[5000:5100], u_exact[5000:5100, 0],  'b-', linewidth=2, label='Exact')
# ax.plot(x1[5000:5100], uuu_mu_pred[5000:5100, 0], 'r--', linewidth=2, label='Prediction')
# lower = uuu_mu_pred[5000:5100, 0] - 2.0 * np.sqrt(uuu_Sigma_pred[5000:5100, 0])
# upper = uuu_mu_pred[5000:5100, 0] + 2.0 * np.sqrt(uuu_Sigma_pred[5000:5100, 0])
# ax.fill_between(x1[5000:5100].flatten(), lower.flatten(), upper.flatten(),
#                  facecolor='orange', alpha=0.5, label="Two std band")
# ax.set_xlabel('$x1$')
# ax.set_ylabel('$u(x1, x2)$')
# ax.axis('square')
# ax.set_xlim([0, 10.5])
# ax.set_ylim([-10, -3])
# ax.set_title('$x2 = 5.05$', fontsize=10)
# ax.legend(frameon=False)
# plt.show()
# fig.savefig('PIG-Darcy-x1-u-x2=5.05.png', dpi=300, bbox_inches='tight')
#
# fig, ax = plt.subplots(1, 1,figsize=(9, 6))
# ax.plot(x1[7500:7600], u_exact[7500:7600, 0],  'b-', linewidth=2, label='Exact')
# ax.plot(x1[7500:7600], uuu_mu_pred[7500:7600, 0], 'r--', linewidth=2, label='Prediction')
# lower = uuu_mu_pred[7500:7600, 0] - 2.0 * np.sqrt(uuu_Sigma_pred[7500:7600, 0])
# upper = uuu_mu_pred[7500:7600, 0] + 2.0 * np.sqrt(uuu_Sigma_pred[7500:7600, 0])
# ax.fill_between(x1[7500:7600].flatten(), lower.flatten(), upper.flatten(),
#                  facecolor='orange', alpha=0.5, label="Two std band")
# ax.set_xlabel('$x1$')
# ax.set_ylabel('$u(x1, x2)$')
# ax.axis('square')
# ax.set_xlim([0, 10.5])
# ax.set_ylim([-10, -3])
# ax.set_title('$x2 = 7.55$', fontsize=10)
# ax.legend(frameon=False)
# plt.show()
# fig.savefig('PIG-Darcy-x1-u-x2=7.55.png', dpi=300, bbox_inches='tight')

fig, ax = plt.subplots(1, 1,figsize=(9, 6))
# 画图
ax.plot(x1, u_exact[:, 0],  'b-', linewidth=2, label='Real value')
ax.plot(x1, uuu_mu_pred[:, 0], 'r--', linewidth=2, label='Predicted value')
lower = uuu_mu_pred[:, 0] - 2.0 * np.sqrt(uuu_Sigma_pred[:, 0])
upper = uuu_mu_pred[:, 0] + 2.0 * np.sqrt(uuu_Sigma_pred[:, 0])
plt.fill_between(x1.flatten(), lower.flatten(), upper.flatten(),
                 facecolor='orange', alpha=0.5, label="Two-SD bandwidth")
ax.set_xlabel('$x_1$', fontdict=font)
ax.set_ylabel('$u(x_1, x_2)$', fontdict=font)
ax.axis('square')
ax.set_xlim([0, 10])
# ax.set_ylim([-1.1,1.1])
ax.set_title('$x_1$', fontsize=20)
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
fig.savefig('PIG-pic/PIG-Darcy-x1-u(12).png', dpi=300, bbox_inches='tight')


x1 = X_star[:, 0]
x2 = X_star[:, 1]
u_exact = u_star.T
k_exact = k_star.T

# 画图
fig, ax = plt.subplots(1, 1,figsize=(9, 6))
ax.plot(x1[2500:2600], u_exact[2500:2600, 0],  'b-', linewidth=2, label='Real value')
ax.plot(x1[2500:2600], uuu_mu_pred[2500:2600, 0], 'r--', linewidth=2, label='Predicted value')
lower = uuu_mu_pred[2500:2600, 0] - 2.0 * np.sqrt(uuu_Sigma_pred[2500:2600, 0])
upper = uuu_mu_pred[2500:2600, 0] + 2.0 * np.sqrt(uuu_Sigma_pred[2500:2600, 0])
ax.fill_between(x1[2500:2600].flatten(), lower.flatten(), upper.flatten(),
                 facecolor='orange', alpha=0.5, label="Two-SD bandwidth")
ax.set_xlabel('$x$', fontdict=font)
ax.set_ylabel('$u$', fontdict=font)
ax.axis('square')
ax.set_xlim([0, 10.5])
ax.set_ylim([-10, -3])
ax.set_title('$t = 2.55$', fontsize=20)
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
fig.savefig('PIG-pic/PIG-Darcy-x1-u-x2=2.55(12).png', dpi=300, bbox_inches='tight')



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
fig.savefig('PIG-pic/PIG-Darcy-x1-u-x2=5.05(12).png', dpi=300, bbox_inches='tight')

fig, ax = plt.subplots(1, 1,figsize=(9, 6))
ax.plot(x1[7500:7600], u_exact[7500:7600, 0],  'b-', linewidth=2, label='Real value')
ax.plot(x1[7500:7600], uuu_mu_pred[7500:7600, 0], 'r--', linewidth=2, label='Predicted value')
lower = uuu_mu_pred[7500:7600, 0] - 2.0 * np.sqrt(uuu_Sigma_pred[7500:7600, 0])
upper = uuu_mu_pred[7500:7600, 0] + 2.0 * np.sqrt(uuu_Sigma_pred[7500:7600, 0])
ax.fill_between(x1[7500:7600].flatten(), lower.flatten(), upper.flatten(),
                 facecolor='orange', alpha=0.5, label="Two-SD bandwidth")
ax.set_xlabel('$x_$', fontdict=font)
ax.set_ylabel('$u)$', fontdict=font)
ax.axis('square')
ax.set_xlim([0, 10.5])
ax.set_ylim([-10, -3])
ax.set_title('$t = 7.55$', fontsize=20)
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
fig.savefig('PIG-pic/PIG-Darcy-x1-u-x2=7.55(12).png', dpi=300, bbox_inches='tight')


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
fig.savefig('PIG-pic/PIG-Darcy-k-u(12).png', dpi=300)

torch.save(G.state_dict(), 'model/PIG_G_.pth')
torch.save(D.state_dict(), 'model/PIG_D_.pth')
torch.save(Q.state_dict(), 'model/PIG_Q_.pth')
torch.save(k_G.state_dict(), 'model/PIG_k_G_.pth')