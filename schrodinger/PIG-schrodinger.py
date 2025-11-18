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
# from plotting import newfig, savefig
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
# import seaborn as sns
import pylab as py
import time
from pyDOE import lhs
import warnings

sys.path.insert(0, '../../../Scripts/')
from models_pde import Generator, Discriminator, Q_Net
from pig import *

# from ../Scripts/helper import *

warnings.filterwarnings('ignore')

np.random.seed(1234)
# CUDA support
if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

start_time = time.perf_counter()
num_epochs = 50000
lambda_val = 2
lambda_q = 0.5

noise = 0.1

# architecture for the models
d_hid_dim = 100
d_num_layer = 3

g_hid_dim = 100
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

data = scipy.io.loadmat('NLS.mat')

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

D = Discriminator(in_dim=4, out_dim=1, hid_dim=d_hid_dim, num_layers=d_num_layer).to(device)
G = Generator(in_dim=3, out_dim=2, hid_dim=g_hid_dim, num_layers=g_num_layer).to(device)
Q = Q_Net(in_dim=4, out_dim=1, hid_dim=q_hid_dim, num_layers=q_num_layer).to(device)
PIG = Schrodinger_PIG(X0, Y0, X_f, X_lb, X_ub, X_star, h_star, G, D, Q, device, num_epochs, lambda_val, noise)

PIG.train()
nsamples = 500
u_pred_list = []
v_pred_list = []
h_pred_list = []
f_u_pred_list = []
f_v_pred_list = []
for run in range(nsamples):
    u_pred, v_pred, f_u_pred, f_v_pred = PIG.predict(X_star)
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
end_time = time.perf_counter()
print('Time taken: %.2f seconds' % (end_time - start_time))
############################# Plotting ###############################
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

# fig, ax = newfig(1.0, 0.9)
fig = plt.figure(figsize=(9, 5))
ax = fig.add_subplot(111)
ax.axis('off')

####### Row 0: h(t,x) ##################
# gs0 = gridspec.GridSpec(1, 2)
# gs0.update(top=1 - 0.06, bottom=1 - 1 / 3, left=0.15, right=0.85, wspace=0)
# ax = plt.subplot(gs0[:, :])

h = ax.imshow(H_pred.T, interpolation='nearest', cmap='YlGnBu',
              extent=[lb[1], ub[1], lb[0], ub[0]],
              origin='lower', aspect='auto')
divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size="5%", pad=0.05)
fig.colorbar(h, cax=cax)

ax.plot(X_u_train[:, 1], X_u_train[:, 0], 'kx', label='Data (%d points)' % (X_u_train.shape[0]), markersize=4,
        clip_on=False)

line = np.linspace(x.min(), x.max(), 2)[:, None]
ax.plot(t[75] * np.ones((2, 1)), line, 'k--', linewidth=1)
ax.plot(t[100] * np.ones((2, 1)), line, 'k--', linewidth=1)
ax.plot(t[125] * np.ones((2, 1)), line, 'k--', linewidth=1)

ax.set_xlabel('$t$', fontdict=font)
ax.set_ylabel('$x$', fontdict=font)
leg = ax.legend(frameon=False, loc='best', fontsize=20)
#    plt.setp(leg.get_texts(), color='w')
# ax.set_title('Predicted $|h(t,x)|$', fontsize=20)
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
fig.savefig('PIG-pic/PIG-schrodinger-pred(10).png', dpi=300, bbox_inches='tight')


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
leg = ax.legend(frameon=False, loc='best', fontsize=20)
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
fig.savefig('PIG-pic/PIG-schrodinger-var(10).png', dpi=300, bbox_inches='tight')

fig = plt.figure(figsize=(9, 5))
ax = fig.add_subplot(111)
ax.axis('off')

####### Row 0: h(t,x) ##################
# gs0 = gridspec.GridSpec(1, 2)
# gs0.update(top=1 - 0.06, bottom=1 - 1 / 3, left=0.15, right=0.85, wspace=0)
# ax = plt.subplot(gs0[:, :])

h = ax.imshow(np.abs(H_pred.T - Exact_h), interpolation='nearest', cmap='YlGnBu',
              extent=[lb[1], ub[1], lb[0], ub[0]],
              origin='lower', aspect='auto')
divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size="5%", pad=0.05)
fig.colorbar(h, cax=cax)

ax.plot(X_u_train[:, 1], X_u_train[:, 0], 'kx', label='Data (%d points)' % (X_u_train.shape[0]), markersize=4,
        clip_on=False)

line = np.linspace(x.min(), x.max(), 2)[:, None]
ax.plot(t[75] * np.ones((2, 1)), line, 'k--', linewidth=1)
ax.plot(t[100] * np.ones((2, 1)), line, 'k--', linewidth=1)
ax.plot(t[125] * np.ones((2, 1)), line, 'k--', linewidth=1)

ax.set_xlabel('$t$', fontdict=font)
ax.set_ylabel('$x$', fontdict=font)
leg = ax.legend(frameon=False, loc='best', fontsize=20)
#    plt.setp(leg.get_texts(), color='w')
# ax.set_title('Absolute Error $|h(t,x)|$', fontsize=20)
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
fig.savefig('PIG-pic/PIG-schrodinger-abs_error(10).png', dpi=300, bbox_inches='tight')


####### Row 1: h(t,x) slices ##################
fig = plt.figure(figsize=(9, 6))
ax = fig.add_subplot(111)

# gs1 = gridspec.GridSpec(1, 4)
# gs1.update(top=1 - 1 / 3, bottom=0, left=0.1, right=0.9, wspace=0.5)

# ax = plt.subplot(gs1[0, 0])
ax.plot(x, Exact_h[:, 75], 'b-', linewidth=2, label='Real value')
ax.plot(x, H_pred[75, :], 'r--', linewidth=2, label='Predicted value')
lower = H_pred[75, :] - 2.0 * np.sqrt(H_pred_var[75, :])
upper = H_pred[75, :] + 2.0 * np.sqrt(H_pred_var[75, :])
plt.fill_between(x.flatten(), lower.flatten(), upper.flatten(),
                 facecolor='orange', alpha=0.5, label="Two-SD bandwidth")
ax.set_xlabel('$x$', fontdict=font)
ax.set_ylabel('$|u|$', fontdict=font)
ax.set_title('$t = %.2f$' % (t[75]), fontsize=20)
ax.axis('square')
ax.set_xlim([-5.1, 5.1])
ax.set_ylim([-0.1, 5.1])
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
fig.savefig('PIG-pic/PIG-schrodinger-x-h-t=0_59(10).png', dpi=300, bbox_inches='tight')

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
fig.savefig('PIG-pic/PIG-schrodinger-x-h-t=0_79(10).png', dpi=300, bbox_inches='tight')

fig = plt.figure(figsize=(9, 6))
ax = fig.add_subplot(111)
# ax = plt.subplot(gs1[0, 2])
ax.plot(x, Exact_h[:, 125], 'b-', linewidth=2, label='Real value')
ax.plot(x, H_pred[125, :], 'r--', linewidth=2, label='Predicted value')
lower = H_pred[125, :] - 2.0 * np.sqrt(H_pred_var[125, :])
upper = H_pred[125, :] + 2.0 * np.sqrt(H_pred_var[125, :])
plt.fill_between(x.flatten(), lower.flatten(), upper.flatten(),
                 facecolor='orange', alpha=0.5, label="Two-SD bandwidth")
ax.set_xlabel('$x$', fontdict=font)
ax.set_ylabel('$|u|$', fontdict=font)
ax.axis('square')
ax.set_xlim([-5.1, 5.1])
ax.set_ylim([-0.1, 5.1])
ax.set_title('$t = %.2f$' % (t[125]), fontsize=20)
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
fig.savefig('PIG-pic/PIG-schrodinger-x-h-t=0_99(10).png', dpi=300, bbox_inches='tight')



# import matplotlib
# matplotlib.use('TkAgg')
#
# t = data['tt'].flatten()[:, None]
# x = data['x'].flatten()[:, None]
#
# X0 = np.concatenate((x0, 0 * x0), 1)  # (x0, 0)
# X_lb = np.concatenate((0 * tb + lb[0], tb), 1)  # (lb[0], tb)
# X_ub = np.concatenate((0 * tb + ub[0], tb), 1)  # (ub[0], tb)
# X_u_train = np.vstack([X0, X_lb, X_ub])
#
# # fig, ax = newfig(1.0, 0.9)
# fig = plt.figure(figsize=(20, 10))
# ax = fig.add_subplot(111)
# ax.axis('off')
#
# ####### Row 0: h(t,x) ##################
# gs0 = gridspec.GridSpec(1, 2)
# gs0.update(top=1 - 0.06, bottom=1 - 1 / 3, left=0.15, right=0.85, wspace=0)
# ax = plt.subplot(gs0[:, :])
#
# h = ax.imshow(H_pred.T, interpolation='nearest', cmap='YlGnBu',
#               extent=[lb[1], ub[1], lb[0], ub[0]],
#               origin='lower', aspect='auto')
# divider = make_axes_locatable(ax)
# cax = divider.append_axes("right", size="5%", pad=0.05)
# fig.colorbar(h, cax=cax)
#
# ax.plot(X_u_train[:, 1], X_u_train[:, 0], 'kx', label='Data (%d points)' % (X_u_train.shape[0]), markersize=4,
#         clip_on=False)
#
# line = np.linspace(x.min(), x.max(), 2)[:, None]
# ax.plot(t[75] * np.ones((2, 1)), line, 'k--', linewidth=1)
# ax.plot(t[100] * np.ones((2, 1)), line, 'k--', linewidth=1)
# ax.plot(t[125] * np.ones((2, 1)), line, 'k--', linewidth=1)
#
# ax.set_xlabel('$t$')
# ax.set_ylabel('$x$')
# leg = ax.legend(frameon=False, loc='best')
# #    plt.setp(leg.get_texts(), color='w')
# ax.set_title('$|h(t,x)|$', fontsize=10)
#
# fig = plt.figure(figsize=(20, 10))
# ax = fig.add_subplot(111)
# ax.axis('off')
#
# ####### Row 0: h(t,x) ##################
# gs0 = gridspec.GridSpec(1, 2)
# gs0.update(top=1 - 0.06, bottom=1 - 1 / 3, left=0.15, right=0.85, wspace=0)
# ax = plt.subplot(gs0[:, :])
#
# h = ax.imshow(H_pred_var.T, interpolation='nearest', cmap='YlGnBu',
#               extent=[lb[1], ub[1], lb[0], ub[0]],
#               origin='lower', aspect='auto')
# divider = make_axes_locatable(ax)
# cax = divider.append_axes("right", size="5%", pad=0.05)
# fig.colorbar(h, cax=cax)
#
# ax.plot(X_u_train[:, 1], X_u_train[:, 0], 'kx', label='Data (%d points)' % (X_u_train.shape[0]), markersize=4,
#         clip_on=False)
#
# line = np.linspace(x.min(), x.max(), 2)[:, None]
# ax.plot(t[75] * np.ones((2, 1)), line, 'k--', linewidth=1)
# ax.plot(t[100] * np.ones((2, 1)), line, 'k--', linewidth=1)
# ax.plot(t[125] * np.ones((2, 1)), line, 'k--', linewidth=1)
#
# ax.set_xlabel('$t$')
# ax.set_ylabel('$x$')
# leg = ax.legend(frameon=False, loc='best')
# #    plt.setp(leg.get_texts(), color='w')
# ax.set_title('$Variance |h(t,x)|$', fontsize=10)
# ####### Row 1: h(t,x) slices ##################
# fig = plt.figure(figsize=(40, 20))
# ax = fig.add_subplot(111)
#
# gs1 = gridspec.GridSpec(1, 4)
# gs1.update(top=1 - 1 / 3, bottom=0, left=0.1, right=0.9, wspace=0.5)
#
# ax = plt.subplot(gs1[0, 0])
# ax.plot(x, Exact_h[:, 75], 'b-', linewidth=2, label='Exact')
# ax.plot(x, H_pred[75, :], 'r--', linewidth=2, label='Prediction')
# lower = H_pred[75, :] - 2.0 * np.sqrt(H_pred_var[75, :])
# upper = H_pred[75, :] + 2.0 * np.sqrt(H_pred_var[75, :])
# plt.fill_between(x.flatten(), lower.flatten(), upper.flatten(),
#                  facecolor='orange', alpha=0.5, label="Two std band")
# ax.set_xlabel('$x$')
# ax.set_ylabel('$|h(t,x)|$')
# ax.set_title('$t = %.2f$' % (t[75]), fontsize=10)
# ax.axis('square')
# ax.set_xlim([-5.1, 5.1])
# ax.set_ylim([-0.1, 5.1])
#
# ax = plt.subplot(gs1[0, 1])
# ax.plot(x, Exact_h[:, 100], 'b-', linewidth=2, label='Exact')
# ax.plot(x, H_pred[100, :], 'r--', linewidth=2, label='Prediction')
# lower = H_pred[100, :] - 2.0 * np.sqrt(H_pred_var[100, :])
# upper = H_pred[100, :] + 2.0 * np.sqrt(H_pred_var[100, :])
# plt.fill_between(x.flatten(), lower.flatten(), upper.flatten(),
#                  facecolor='orange', alpha=0.5, label="Two std band")
# ax.set_xlabel('$x$')
# ax.set_ylabel('$|h(t,x)|$')
# ax.axis('square')
# ax.set_xlim([-5.1, 5.1])
# ax.set_ylim([-0.1, 5.1])
# ax.set_title('$t = %.2f$' % (t[100]), fontsize=10)
# ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.8), ncol=5, frameon=False)
#
# ax = plt.subplot(gs1[0, 2])
# ax.plot(x, Exact_h[:, 125], 'b-', linewidth=2, label='Exact')
# ax.plot(x, H_pred[125, :], 'r--', linewidth=2, label='Prediction')
# lower = H_pred[125, :] - 2.0 * np.sqrt(H_pred_var[125, :])
# upper = H_pred[125, :] + 2.0 * np.sqrt(H_pred_var[125, :])
# plt.fill_between(x.flatten(), lower.flatten(), upper.flatten(),
#                  facecolor='orange', alpha=0.5, label="Two std band")
# ax.set_xlabel('$x$')
# ax.set_ylabel('$|h(t,x)|$')
# ax.axis('square')
# ax.set_xlim([-5.1, 5.1])
# ax.set_ylim([-0.1, 5.1])
# ax.set_title('$t = %.2f$' % (t[125]), fontsize=10)

torch.save(G.state_dict(), 'model/PIG_G_.pth')
torch.save(D.state_dict(), 'model/PIG_D_.pth')
torch.save(Q.state_dict(), 'model/PIG_Q_.pth')