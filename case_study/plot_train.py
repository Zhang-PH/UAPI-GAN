#%%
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
if torch.cuda.is_available():
    device = torch.device('cuda')


class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()
        self.hidden1 = nn.Sequential(
            nn.Linear(in_features=5, out_features=50, bias=True),  # todo 此处需要修改输入维度 具体涉及噪声项的处理
            nn.Tanh())
        self.hidden2 = nn.Sequential(
            nn.Linear(in_features=50, out_features=25, bias=True),
            nn.Tanh())
        self.hidden3 = nn.Sequential(
            nn.Linear(in_features=25, out_features=25, bias=True),
            nn.Tanh())
        self.hidden4 = nn.Sequential(
            nn.Linear(in_features=25, out_features=1, bias=True))

    def forward(self, x):
        fc1 = self.hidden1(x)
        fc2 = self.hidden2(fc1)
        fc3 = self.hidden3(fc2)
        output = self.hidden4(fc3)
        return fc1, fc2, output


class FCNN(nn.Module):
    def __init__(self):
        super(FCNN, self).__init__()
        self.hidden1 = nn.Sequential(
            nn.Linear(in_features=5, out_features=50, bias=True),  # todo 此处需要修改输入维度 具体涉及噪声项的处理
            nn.Tanh())
        self.hidden2 = nn.Sequential(
            nn.Linear(in_features=50, out_features=25, bias=True),
            nn.Tanh())
        self.hidden3 = nn.Sequential(
            nn.Linear(in_features=25, out_features=25, bias=True),
            nn.Tanh())
        self.hidden4 = nn.Sequential(
            nn.Linear(in_features=25, out_features=1, bias=True))

    def forward(self, x):
        fc1 = self.hidden1(x)
        fc2 = self.hidden2(fc1)
        fc3 = self.hidden3(fc2)
        output = self.hidden4(fc3)
        return fc1, fc2, output


class Parameter(nn.Module):
    def __init__(self):
        super(Parameter, self).__init__()
        self.hidden1 = nn.Sequential(
            nn.Linear(in_features=5, out_features=50, bias=True),  # todo 此处需要修改输入维度 具体涉及噪声项的处理
            nn.Tanh())
        self.hidden2 = nn.Sequential(
            nn.Linear(in_features=50, out_features=25, bias=True),
            nn.Tanh())
        self.hidden3 = nn.Sequential(
            nn.Linear(in_features=25, out_features=25, bias=True),
            nn.Tanh())
        self.hidden4 = nn.Sequential(
            nn.Linear(in_features=25, out_features=3, bias=True))

    def forward(self, x):
        fc1 = self.hidden1(x)
        fc2 = self.hidden2(fc1)
        fc3 = self.hidden3(fc2)
        output = self.hidden4(fc3)
        return output

class Parameter_new(nn.Module):
    def __init__(self):
        super(Parameter_new, self).__init__()
        self.hidden1 = nn.Linear(in_features=5, out_features=50, bias=True)  # todo 此处需要修改输入维度 具体涉及噪声项的处理

        self.hidden2 = nn.Linear(in_features=50, out_features=3, bias=True)
        nn.init.constant_(self.hidden2.bias, -11.5)

    def forward(self, x):
        fc1 = self.hidden1(x)
        fc2 = self.hidden2(fc1)
        output = nn.Softplus()(fc2)  # 使用Softplus函数将输出限制在正数范围
        return output



class FCN(nn.Module):
    def __init__(self):
        super(FCN, self).__init__()
        self.hidden1 = nn.Sequential(
            nn.Linear(in_features=5, out_features=50, bias=True),  # todo 此处需要修改输入维度 具体涉及噪声项的处理
            nn.Tanh())
        self.hidden2 = nn.Sequential(
            nn.Linear(in_features=50, out_features=25, bias=True),
            nn.Tanh())
        self.hidden3 = nn.Sequential(
            nn.Linear(in_features=25, out_features=25, bias=True),
            nn.Tanh())
        self.hidden4 = nn.Sequential(
            nn.Linear(in_features=25, out_features=3, bias=True))

    def forward(self, x):
        fc1 = self.hidden1(x)
        fc2 = self.hidden2(fc1)
        fc3 = self.hidden3(fc2)
        output = self.hidden4(fc3)
        return output


class Generator(nn.Module):
    def __init__(self, nu, J_x, J_y, J_z, J_t, para_G):
        super(Generator, self).__init__()

        # 边界条件
        self.nu = nu
        self.Jacobian_x = J_x
        self.Jacobian_y = J_y
        self.Jacobian_z = J_z
        self.Jacobian_t = J_t

        # 神经网络 全连接神经网络
        self.model = FCNN().to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)

        self.para_G = para_G

    def forward(self, X):
        # 输入边界条件，即带标签的数据
        _, _, u = self.model(X)
        return u

    # 物理约束的一致性得分
    # 此处只有一个物理约束， 因此不考虑多个约束的情况，此时该变量维度为1
    def physics_r(self, X):
        # 输入内部点，即不带标签的数据
        u = self.forward(X)
        u_grad = torch.autograd.grad(
            u, X,
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True)[0]
        u_x = u_grad[:, 0:1]
        u_x_grad = torch.autograd.grad(
            u_x, X,
            grad_outputs=torch.ones_like(u_x),
            retain_graph=True,
            create_graph=True)[0]
        u_xx = u_x_grad[:, 0:1]
        u_y = u_grad[:, 1:2]
        u_y_grad = torch.autograd.grad(
            u_y, X,
            grad_outputs=torch.ones_like(u_y),
            retain_graph=True,
            create_graph=True)[0]
        u_yy = u_y_grad[:, 1:2]
        u_z = u_grad[:, 2:3]
        u_z_grad = torch.autograd.grad(
            u_z, X,
            grad_outputs=torch.ones_like(u_z),
            retain_graph=True,
            create_graph=True)[0]
        u_zz = u_z_grad[:, 2:3]
        u_t = u_grad[:, 3:4]

        input_para = torch.cat([X[:, :4], u], dim=1)
        lam = self.para_G(input_para)

        r = self.Jacobian_t * u_t - lam[:, 0:1] * (self.Jacobian_x ** 2) * u_xx \
             - lam[:, 1:2] * (self.Jacobian_y ** 2) * u_yy \
             - lam[:, 2:] * (self.Jacobian_z ** 2) * u_zz
        lamb = 0.05
        eta = torch.exp(- lamb * (r ** 2))
        return eta


# 鉴别器 用于判别生成器生成的数据是否符合真实数据的分布,最后输出的是判别为假的概率
class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(6, 50),
            nn.Tanh(),
            nn.Linear(50, 25),
            nn.Tanh(),
            nn.Linear(25, 1),
            nn.Sigmoid()
        )

    def forward(self, X):
        validity = self.model(X)
        return validity


# 生成器，用于生成训练后的z
class reverse_Generator(nn.Module):
    def __init__(self):
        super(reverse_Generator, self).__init__()

        self.model = Encoder().to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)

    def forward(self, X):
        _, _, z_bar = self.model(X)
        return z_bar


# 生成器，用于生成训练后的z
class parameter_Generator(nn.Module):
    def __init__(self):
        super(parameter_Generator, self).__init__()

        self.model = Parameter().to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)

    def forward(self, X):
        p_bar = self.model(X)
        return p_bar

class parameter_Generator_new(nn.Module):
    def __init__(self):
        super(parameter_Generator_new, self).__init__()

        self.model = Parameter_new().to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)

    def forward(self, X):
        p_bar = self.model(X)
        return p_bar


class Generator_constant(nn.Module):
    def __init__(self, nu, J_x, J_y, J_z, J_t):
        super(Generator_constant, self).__init__()

        # 边界条件
        self.nu = nu
        self.Jacobian_x = J_x
        self.Jacobian_y = J_y
        self.Jacobian_z = J_z
        self.Jacobian_t = J_t

        # 神经网络 全连接神经网络
        self.model = FCNN().to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)

    def forward(self, X):
        # 输入边界条件，即带标签的数据
        _, _, u = self.model(X)
        return u

    # 物理约束的一致性得分
    # 此处只有一个物理约束， 因此不考虑多个约束的情况，此时该变量维度为1
    def physics_r(self, X):
        # 输入内部点，即不带标签的数据
        u = self.forward(X)
        u_grad = torch.autograd.grad(
            u, X,
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True)[0]
        u_x = u_grad[:, 0:1]
        u_x_grad = torch.autograd.grad(
            u_x, X,
            grad_outputs=torch.ones_like(u_x),
            retain_graph=True,
            create_graph=True)[0]
        u_xx = u_x_grad[:, 0:1]
        u_y = u_grad[:, 1:2]
        u_y_grad = torch.autograd.grad(
            u_y, X,
            grad_outputs=torch.ones_like(u_y),
            retain_graph=True,
            create_graph=True)[0]
        u_yy = u_y_grad[:, 1:2]
        u_z = u_grad[:, 2:3]
        u_z_grad = torch.autograd.grad(
            u_z, X,
            grad_outputs=torch.ones_like(u_z),
            retain_graph=True,
            create_graph=True)[0]
        u_zz = u_z_grad[:, 2:3]
        u_t = u_grad[:, 3:4]

        r = self.Jacobian_t * u_t - self.nu * \
            ((self.Jacobian_x ** 2) * u_xx
             + (self.Jacobian_y ** 2) * u_yy
             + 225 / 164 * (self.Jacobian_z ** 2) * u_zz)
        lamb = 0.05
        eta = torch.exp(- lamb * (r ** 2))
        return eta


class Generator_pig(nn.Module):
    def __init__(self, nu, J_x, J_y, J_z, J_t, para_G):
        super(Generator_pig, self).__init__()

        # 边界条件
        self.nu = nu
        self.Jacobian_x = J_x
        self.Jacobian_y = J_y
        self.Jacobian_z = J_z
        self.Jacobian_t = J_t

        # 神经网络 全连接神经网络
        self.model = FCNN().to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)

        self.para_G = para_G

    def forward(self, X):
        # 输入边界条件，即带标签的数据
        _, _, u = self.model(X)
        return u

    # 物理约束的一致性得分
    # 此处只有一个物理约束， 因此不考虑多个约束的情况，此时该变量维度为1
    def physics_r(self, X):
        # 输入内部点，即不带标签的数据
        u = self.forward(X)
        u_grad = torch.autograd.grad(
            u, X,
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True)[0]
        u_x = u_grad[:, 0:1]
        u_x_grad = torch.autograd.grad(
            u_x, X,
            grad_outputs=torch.ones_like(u_x),
            retain_graph=True,
            create_graph=True)[0]
        u_xx = u_x_grad[:, 0:1]
        u_y = u_grad[:, 1:2]
        u_y_grad = torch.autograd.grad(
            u_y, X,
            grad_outputs=torch.ones_like(u_y),
            retain_graph=True,
            create_graph=True)[0]
        u_yy = u_y_grad[:, 1:2]
        u_z = u_grad[:, 2:3]
        u_z_grad = torch.autograd.grad(
            u_z, X,
            grad_outputs=torch.ones_like(u_z),
            retain_graph=True,
            create_graph=True)[0]
        u_zz = u_z_grad[:, 2:3]
        u_t = u_grad[:, 3:4]

        input_para = torch.cat([X[:, :4], u], dim=1)
        lam = self.para_G(input_para)

        r = self.Jacobian_t * u_t - lam[:, 0:1] * (self.Jacobian_x ** 2) * u_xx \
             - lam[:, 1:2] * (self.Jacobian_y ** 2) * u_yy \
             - lam[:, 2:] * (self.Jacobian_z ** 2) * u_zz
        return r


matplotlib.use('TkAgg')

# 采样点个数
N_test = 5000
N_u = 5000
N_f = 10000
# 热度系数
nu = 0.164 / (2000 * 750)
layers = [48, 48, 24, 1]
# 加载数据
# df_latter = pd.read_csv('latter.csv')
df_test = pd.read_csv('../latter_train_f.csv')  # 测试集
df_train = pd.read_csv('../latter_train_u.csv')  # 训练集
print(df_train)

input_tr = np.array(df_train.iloc[:, 1:5].values)
output_tr = np.array(df_train.iloc[:, 5].values).reshape(-1, 1)
input_ts = np.array(df_test.iloc[:, 1:5].values)
output_ts = np.array(df_test.iloc[:, 5].values).reshape(-1, 1)
# X_f_train = np.vstack((X_f_train, X_u_train))
input = np.vstack((input_tr, input_ts))
output = np.vstack((output_tr, output_ts))
idx = np.random.choice(input.shape[0], N_u + N_test, replace=False)
input = input[idx, :]
output = output[idx, :]
input_train = input[:N_u, :]
output_train = output[:N_u, :]
input_test = input[N_u:, :]
output_test = output[N_u:, :]
# input_train = np.array(df_train.iloc[:, 1:5].values)
# output_train = np.array(df_train.iloc[:, 5].values).reshape(-1, 1)
# input_test = np.array(df_test.iloc[:, 1:5].values)
# output_test = np.array(df_test.iloc[:, 5].values).reshape(-1, 1)

# 输入上下限
lb = np.array([0.4, 0.4, 0.4, 538])
ub = np.array([10.2, 24.9, 4.2, 2035])

# 划分训练集/测试
X_star = input_test
u_star = output_test
X_u_train = input_train
# 随机采样内部点并归一化
X_f_train = lb + (ub - lb) * lhs(4, N_f)
# X_f_train = np.vstack((X_f_train, X_u_train))
u_train = output_train

# idx = np.random.choice(X_u_train.shape[0], N_u, replace=False)
# X_u_train = X_u_train[idx, :]
# u_train = u_train[idx, :]

# 转化为Tensor格式
X_u_tensor = torch.from_numpy(X_u_train).float().to(device)
u_tensor = torch.from_numpy(u_train).float().to(device)
X_f_tensor = torch.from_numpy(X_f_train).float().to(device)
X_star_tensor = torch.from_numpy(X_star).float().to(device)
u_star_tensor = torch.from_numpy(u_star).float().to(device)

# 归一化
X_mean = X_f_tensor.mean(0).to(device)
X_std = X_f_tensor.std(0).to(device)
X_u_tensor = (X_u_tensor - X_mean) / X_std
X_f_tensor = (X_f_tensor - X_mean) / X_std
X_star_tensor = (X_star_tensor - X_mean) / X_std

# Jacobian
j_x = 1 / X_std[0]
j_y = 1 / X_std[1]
j_z = 1 / X_std[2]
j_t = 1 / X_std[3]

# X_star = input_tr[8840:10608, :]
# u_star = output_tr[8840:10608, :]
X_star = np.vstack((input_tr, input_ts))
u_star = np.vstack((output_tr, output_ts))
# X_star = X_star[35360:37128, :]
# u_star = u_star[35360:37128, :]
# [38896:40664, :](5.3, 5.3, 4.2) [76024:77792, :](10.2, 15.1, 4.2) [35360:37128, :](5.3, 0.4, 4.2)
# X_star = input_test[:1768, :]
# u_star = output_test[:1768, :]
X_star_tensor = torch.from_numpy(X_star).float().to(device)
u_star_tensor = torch.from_numpy(u_star).float().to(device)
X_star_tensor = (X_star_tensor - X_mean) / X_std

# k_gen = parameter_Generator().to(device)
k_gen = parameter_Generator_new().to(device)
gen = Generator(nu, j_x, j_y, j_z, j_t, k_gen).to(device)
# k_gen.load_state_dict(torch.load('../model/120000epochs_new_encoder_p_xtu.pth'))
# gen.load_state_dict(torch.load('../model/120000epochs_new_generator_xtu.pth'))
k_gen.load_state_dict(torch.load('../newnewnewnew/granary_proposed_encoder_p_xtu_plus.pth'))
gen.load_state_dict(torch.load('../newnewnewnew/granary_proposed_generator_xtu_plus.pth'))
# k_gen.load_state_dict(torch.load('../new_model/granary_proposed_encoder_p_xtu.pth'))
# gen.load_state_dict(torch.load('../new_model/granary_proposed_generator_xtu.pth'))
gen_constant = Generator_constant(nu, j_x, j_y, j_z, j_t).to(device)
gen_constant.load_state_dict(torch.load('../model/granary_constant_generator_xtu.pth'))

k_gen_pig = parameter_Generator().to(device)
k_gen_pig.load_state_dict(torch.load('../new_model/granary_pig_encoder_p_xtu.pth'))
gen_pig = Generator_pig(nu, j_x, j_y, j_z, j_t, k_gen_pig).to(device)
gen_pig.load_state_dict(torch.load('../new_model/granary_pig_generator_xtu.pth'))

k_gen_pid = parameter_Generator().to(device)
k_gen_pid.load_state_dict(torch.load('../model/granary_pid_encoder_p_xtu.pth'))
gen_pid = Generator(nu, j_x, j_y, j_z, j_t, k_gen_pid).to(device)
gen_pid.load_state_dict(torch.load('../model/granary_pid_generator_xtu.pth'))


k_gen.eval()
gen.eval()
gen_constant.eval()
k_gen_pig.eval()
gen_pig.eval()
k_gen_pid.eval()
gen_pid.eval()

X_star_tensor.requires_grad = True
u_star_tensor.requires_grad = True
X_u_tensor.requires_grad = True
u_tensor.requires_grad = True
u_pred_list = []
f_pred_list = []
p_pred_list = []
u_pred_list_constant = []
f_pred_list_constant = []
u_pred_list_pig = []
f_pred_list_pig = []
p_pred_list_pig = []
u_pred_list_pid = []
f_pred_list_pid = []
p_pred_list_pid = []

for i in range(100):
    z_test = torch.randn((X_star_tensor.shape[0], 1)).float().to(device)
    X_test = torch.cat([X_star_tensor, z_test], dim=1)
    u_test = gen(X_test)
    u_test_pig = gen_pig(X_test)
    u_test_pid = gen_pid(X_test)

    p_test_input = torch.cat([X_star_tensor, u_test], dim=1)
    p_test_input_pig = torch.cat([X_star_tensor, u_test_pig], dim=1)
    p_test_input_pid = torch.cat([X_star_tensor, u_test_pid], dim=1)

    u_test = u_test.detach().cpu().numpy()
    u_test_pig = u_test_pig.detach().cpu().numpy()
    u_test_pid = u_test_pid.detach().cpu().numpy()
    u_test_constant = gen_constant(X_test).detach().cpu().numpy()

    p_test = k_gen(p_test_input).detach().cpu().numpy()
    p_test_pig = k_gen_pig(p_test_input_pig).detach().cpu().numpy()
    p_test_pid = k_gen_pid(p_test_input_pid).detach().cpu().numpy()

    eta_test = gen.physics_r(X_test).detach().cpu().numpy()
    eta_test_pig = gen_pig.physics_r(X_test).detach().cpu().numpy()
    eta_test_pid = gen_pid.physics_r(X_test).detach().cpu().numpy()
    eta_constant = gen_constant.physics_r(X_test).detach().cpu().numpy()

    u_pred_list.append(u_test)
    f_pred_list.append(- np.log(eta_test) / 0.05)
    p_pred_list.append(p_test)
    u_pred_list_constant.append(u_test_constant)
    f_pred_list_constant.append(- np.log(eta_test) / 0.05)

    u_pred_list_pig.append(u_test_pig)
    f_pred_list_pig.append(eta_test_pig ** 2)
    p_pred_list_pig.append(p_test_pig)
    u_pred_list_pid.append(u_test_pid)
    f_pred_list_pid.append(- np.log(eta_test_pid) / 0.05)
    p_pred_list_pid.append(p_test_pid)


u_pred_arr = np.array(u_pred_list)
f_pred_arr = np.array(f_pred_list)
p_pred_arr = np.array(p_pred_list)
u_pred = u_pred_arr.mean(axis=0)
f_pred = f_pred_arr.mean(axis=0)
p_pred = p_pred_arr.mean(axis=0)
u_dev = u_pred_arr.var(axis=0)
f_dev = f_pred_arr.var(axis=0)
p_dev = p_pred_arr.var(axis=0)
error_u = np.linalg.norm(u_star - u_pred, 2) / np.linalg.norm(u_star, 2)
print('Proposed Results:')
print('mse u: %e' % ((u_star - u_pred) ** 2).mean())
print('Error u: %e' % (error_u))
print('residual: %e' % f_pred.mean())
print('Std u: %e' % (np.sqrt(u_dev).mean()))
# 置信区间覆盖率
lower_proposed = u_pred - 2.0 * np.sqrt(u_dev)
upper_proposed = u_pred + 2.0 * np.sqrt(u_dev)
coverage_proposed = np.mean((u_star >= lower_proposed) & (u_star <= upper_proposed))
print('Coverage rate proposed: %e' % (coverage_proposed))

u_pred_constant_arr = np.array(u_pred_list_constant)
f_pred_constant_arr = np.array(f_pred_list_constant)
u_pred_constant = u_pred_constant_arr.mean(axis=0)
f_pred_constant = f_pred_constant_arr.mean(axis=0)
u_dev_constant = u_pred_constant_arr.var(axis=0)
f_dev_constant = f_pred_constant_arr.var(axis=0)
error_u_constant = np.linalg.norm(u_star - u_pred_constant, 2) / np.linalg.norm(u_star, 2)
print('Proposed Constant Results:')
print('mse u constant: %e' % ((u_star - u_pred_constant) ** 2).mean())
print('Error u constant: %e' % (error_u_constant))
print('residual constant: %e' % f_pred_constant.mean())
print('Std u constant: %e' % (np.sqrt(u_dev_constant).mean()))
# 置信区间覆盖率
lower_constant = u_pred_constant - 2.0 * np.sqrt(u_dev_constant)
upper_constant = u_pred_constant + 2.0 * np.sqrt(u_dev_constant)
coverage_constant = np.mean((u_star >= lower_constant) & (u_star <= upper_constant))
print('Coverage rate constant: %e' % (coverage_constant))

u_pred_pig_arr = np.array(u_pred_list_pig)
f_pred_pig_arr = np.array(f_pred_list_pig)
p_pred_pig_arr = np.array(p_pred_list_pig)
u_pred_pig = u_pred_pig_arr.mean(axis=0)
f_pred_pig = f_pred_pig_arr.mean(axis=0)
p_pred_pig = p_pred_pig_arr.mean(axis=0)
u_dev_pig = u_pred_pig_arr.var(axis=0)
f_dev_pig = f_pred_pig_arr.var(axis=0)
error_u_pig = np.linalg.norm(u_star - u_pred_pig, 2) / np.linalg.norm(u_star, 2)
print('PIG-GAN Results:')
print('mse u pig: %e' % ((u_star - u_pred_pig) ** 2).mean())
print('Error u pig: %e' % (error_u_pig))
print('residual pig: %e' % f_pred_pig.mean())
print('Std u pig: %e' % (np.sqrt(u_dev_pig).mean()))
# 置信区间覆盖率
lower_pig = u_pred_pig - 2.0 * np.sqrt(u_dev_pig)
upper_pig = u_pred_pig + 2.0 * np.sqrt(u_dev_pig)
coverage_pig = np.mean((u_star >= lower_pig) & (u_star <= upper_pig))
print('Coverage rate pig: %e' % (coverage_pig))


u_pred_pid_arr = np.array(u_pred_list_pid)
f_pred_pid_arr = np.array(f_pred_list_pid)
p_pred_pid_arr = np.array(p_pred_list_pid)
u_pred_pid = u_pred_pid_arr.mean(axis=0)
f_pred_pid = f_pred_pid_arr.mean(axis=0)
p_pred_pid = p_pred_pid_arr.mean(axis=0)
u_dev_pid = u_pred_pid_arr.var(axis=0)
f_dev_pid = f_pred_pid_arr.var(axis=0)
error_u_pid = np.linalg.norm(u_star - u_pred_pid, 2) / np.linalg.norm(u_star, 2)
print('PID-GAN Results:')
print('mse u pid: %e' % ((u_star - u_pred_pid) ** 2).mean())
print('Error u pid: %e' % (error_u_pid))
print('residual pid: %e' % f_pred_pid.mean())
print('Std u pid: %e' % (np.sqrt(u_dev_pid).mean()))
# 置信区间覆盖率
lower_pid = u_pred_pid - 2.0 * np.sqrt(u_dev_pid)
upper_pid = u_pred_pid + 2.0 * np.sqrt(u_dev_pid)
coverage_pid = np.mean((u_star >= lower_pid) & (u_star <= upper_pid))
print('Coverage rate pid: %e' % (coverage_pid))

# 绘图
plt.rcParams['font.family'] = ['Times New Roman', 'SimSun']
font = {'family': ['Times New Roman', 'SimSun'],
        'style': 'normal',
        'weight': 'normal',
        'color': 'black',
        'size': 16}

font2 = {'family': ['Times New Roman', 'SimSun'],
        'style': 'normal',
        'weight': 'normal',
        'size': 14}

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

z_train = torch.randn((X_u_tensor.shape[0], 1)).float().to(device)
z_test = torch.randn((X_star_tensor.shape[0], 1)).float().to(device)
X_train = torch.cat([X_u_tensor, z_train], dim=1)
X_test = torch.cat([X_star_tensor, z_test], dim=1)
u_train = gen(X_train)
u_test = gen(X_test)
u_train_pid = gen_pig(X_train)
u_test_pid = gen_pid(X_test)

p_train_input = torch.cat([X_u_tensor, u_train], dim=1)
p_test_input = torch.cat([X_star_tensor, u_test], dim=1)
p_train_input_pid = torch.cat([X_u_tensor, u_train_pid], dim=1)
p_test_input_pid = torch.cat([X_star_tensor, u_test_pid], dim=1)

eta_train = gen.physics_r(X_train)
eta_test = gen.physics_r(X_test)
eta_train_pid = gen_pid.physics_r(X_train)
eta_test_pid = gen_pid.physics_r(X_test)




dis = Discriminator().to(device)
# dis.load_state_dict(torch.load('../model/120000epochs_new_discriminator_xtu.pth'))
dis.load_state_dict(torch.load('../newnewnewnew/granary_proposed_discriminator_xtu_plus.pth'))

eta_true = torch.Tensor(np.ones((X_u_tensor.shape[0], 1))).to(device)
dis_out_true = dis(torch.cat([X_u_tensor, u_tensor, eta_true], dim=1)).detach().cpu().numpy()
dis_out_train = dis(torch.cat([X_u_tensor, u_train, eta_train], dim=1)).detach().cpu().numpy()
dis_out_test = dis(torch.cat([X_star_tensor, u_test, eta_test], dim=1)).detach().cpu().numpy()
#
#
# 绘制结果
# fig5, ax5 = plt.subplots(1, 1, figsize=(6, 6))
# sns.kdeplot(dis_out_true.reshape(-1), color="blue", label="Real")
# sns.kdeplot(dis_out_train.reshape(-1), color="red", label="Train", linestyle='--')
# sns.kdeplot(dis_out_test.reshape(-1), color="black", label="Test", fill=True, alpha=0.3)
# # plt.title("KDE Comparison of Two Groups", fontsize=14)
# ax5.set_xlabel("Value", fontdict=font)
# ax5.set_ylabel("Density", fontdict=font)
# ax5.set_xlim([0.4985, 0.5015])
# plt.legend(frameon=False, prop={'size': 18})
# ax5.tick_params(axis='both',
#                which='both',
#                colors='black',
#                top='on',
#                bottom='on',
#                left='on',
#                right='on',
#                direction='in',
#                length=5,
#                width=0.5,
#                labelsize=16)
# plt.show()
# plt.savefig('pic/proposed_discriminator_output_.png')
#
#
dis_pid = Discriminator().to(device)
dis_pid.load_state_dict(torch.load('../model/granary_pid_discriminator_xtu.pth'))
eta_true = torch.Tensor(np.ones((X_u_tensor.shape[0], 1))).to(device)
dis_out_true_pid = dis_pid(torch.cat([X_u_tensor, u_tensor, eta_true], dim=1)).detach().cpu().numpy()
dis_out_train_pid = dis_pid(torch.cat([X_u_tensor, u_train_pid, eta_train_pid], dim=1)).detach().cpu().numpy()
dis_out_test_pid = dis_pid(torch.cat([X_star_tensor, u_test_pid, eta_test_pid], dim=1)).detach().cpu().numpy()
#
# # 绘制结果
# fig6, ax6 = plt.subplots(1, 1, figsize=(6, 6))
# sns.kdeplot(dis_out_true_pid.reshape(-1), color="blue", label="Real")
# sns.kdeplot(dis_out_train_pid.reshape(-1), color="red", label="Train", linestyle='--')
# sns.kdeplot(dis_out_test_pid.reshape(-1), color="black", label="Test", fill=True, alpha=0.3)
# # plt.title("PID", fontsize=14)
# ax6.set_xlabel("Value", fontdict=font)
# ax6.set_ylabel("Density", fontdict=font)
# ax6.set_xlim([0.0, 1.0])
# plt.legend(frameon=False, prop={'size': 18})
# ax6.tick_params(axis='both',
#                which='both',
#                colors='black',
#                top='on',
#                bottom='on',
#                left='on',
#                right='on',
#                direction='in',
#                length=5,
#                width=0.5,
#                labelsize=16)
# plt.show()
# plt.savefig('pic/PID_discriminator_output_.png')
# # #
df_loss = pd.read_csv('../loss/120000epochs_loss_total_new_xtu.csv')
# # 绘制迭代曲线
# fig, ax = plt.subplots(1, 1, figsize=(9, 6))
# xx = np.linspace(0, 120000, 1200)
# yy = df_loss['g_loss'].values
# ax.plot(xx, yy[::100], linewidth=1, color='#0343df', linestyle='-', zorder=2)
# ax.set_xlabel('Iteration', fontdict=font)
# ax.set_ylabel('Loss', fontdict=font)
# ax.tick_params(axis='both',
#                which='both',
#                colors='black',
#                top='on',
#                bottom='on',
#                left='on',
#                right='on',
#                direction='in',
#                length=5,
#                width=0.5,
#                labelsize=16)
# ax.set_xlim([0, 120000])
# # ax.set_ylim([-1, 1])
#
# ax.grid(linestyle='--')
# bwith = 0.5
#
# ax.spines['bottom'].set_linewidth(bwith)
# ax.spines['left'].set_linewidth(bwith)
# ax.spines['top'].set_linewidth(bwith)
# ax.spines['right'].set_linewidth(bwith)
#
# ax.spines['bottom'].set_color('black')
# ax.spines['left'].set_color('black')
# ax.spines['top'].set_color('black')
# ax.spines['right'].set_color('black')
# plt.tight_layout()
# # plt.legend(ncol=1, loc='upper left', fontsize=14)
#
# plt.show()
# plt.savefig('pic/proposed_generator_loss.png')
#
# fig2, ax2 = plt.subplots(1, 1, figsize=(9, 6))
# xx = np.linspace(0, 120000, 12000)
# yy = df_loss['d_loss'].values
# ax2.plot(xx, yy[::10], linewidth=1, color='#0343df', linestyle='-', zorder=2)
# ax2.set_xlabel('Iteration', fontdict=font)
# ax2.set_ylabel('Loss', fontdict=font)
# ax2.tick_params(axis='both',
#                which='both',
#                colors='black',
#                top='on',
#                bottom='on',
#                left='on',
#                right='on',
#                direction='in',
#                length=5,
#                width=0.5,
#                labelsize=16)
# ax2.set_xlim([0, 120000])
# # ax.set_ylim([-1, 1])
#
# ax2.grid(linestyle='--')
# bwith = 0.5
#
# ax2.spines['bottom'].set_linewidth(bwith)
# ax2.spines['left'].set_linewidth(bwith)
# ax2.spines['top'].set_linewidth(bwith)
# ax2.spines['right'].set_linewidth(bwith)
#
# ax2.spines['bottom'].set_color('black')
# ax2.spines['left'].set_color('black')
# ax2.spines['top'].set_color('black')
# ax2.spines['right'].set_color('black')
# plt.tight_layout()
# # plt.legend(ncol=1, loc='upper left', fontsize=14)
#
# plt.show()
# plt.savefig('pic/proposed_discriminator_loss.png')
#
#
fig, ax = plt.subplots(1, 1, figsize=(9, 6))
xx = np.linspace(0, 120000, 1200)
yy = df_loss['mse_loss'].values
ax.plot(xx, yy[::100], linewidth=1, color='#0343df', linestyle='-', zorder=2)
ax.set_xlabel('Iteration', fontdict=font)
ax.set_ylabel('MSE', fontdict=font)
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
ax.set_xlim([0, 120000])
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
# plt.savefig('pic/proposed_mse_loss.png')


tt = np.linspace(0, 1768, 1768)
tt2 = np.linspace(0, 1768, 442)
tt3 = np.linspace(0, 1768, 221)
tt4 = np.linspace(0, 1768, 104)
u_true = u_star[93704::17]
# 从u_true每隔四个点取一个
u_true = u_true[::]

# # gs1 = gridspec.GridSpec(1, 3)
# # gs1.update(top=1 - 1 / 3, bottom=0, left=0.1, right=0.9, wspace=0.5)
#
# fig = plt.figure(figsize=(20, 10))
fig, ax = plt.subplots(1, 1, figsize=(9, 6))

#
# ax = plt.subplot(gs1[0, 0])
ax.plot(tt4, u_true, 'o', color='#0173df', label='(5.3, 20.0, 2.3) 真实值', markersize=3, zorder=2, clip_on=False)
# ax.plot(tt2, u_true, linewidth=1, color='#0173df', linestyle='-', label='True value', zorder=2)
ax.plot(tt4, u_pred[93704::17], '^', markersize=3, linewidth=1, color='#f7022a', linestyle='-', zorder=5, label='(5.3, 20.0, 2.3) 本发明方法')
# ax.plot(tt, u_pred_constant[93704::17], linewidth=1, color='#fb7d07', linestyle='-', zorder=4, label='Constant')
ax.plot(tt4, u_pred_pig[93704::17], 'x', markersize=3, linewidth=1, color='#fb7d07', linestyle='--', zorder=3, label='(5.3, 20.0, 2.3) PIG-GAN')
ax.plot(tt4, u_pred_pid[93704::17], '+', markersize=3, linewidth=1, color='#02c14d', linestyle='--', zorder=4, label='(5.3, 20.0, 2.3) PID-GAN')
lower_1 = u_pred[93704::17] - 2.0 * np.sqrt(u_dev[93704::17])
upper_1 = u_pred[93704::17] + 2.0 * np.sqrt(u_dev[93704::17])
ax.fill_between(tt4.flatten(), lower_1.flatten(), upper_1.flatten(), facecolor='#f7022a', alpha=0.2, label='(5.3, 20.0, 2.3) 本发明方法-95%置信区间')
# lower_2 = u_pred_constant[93704::17] - 2.0 * np.sqrt(u_dev_constant[93704::17])
# upper_2 = u_pred_constant[93704::17] + 2.0 * np.sqrt(u_dev_constant[93704::17])
# ax.fill_between(tt.flatten(), lower_2.flatten(), upper_2.flatten(), facecolor='#fb7d07', alpha=0.2)
lower_3 = u_pred_pig[93704::17] - 2.0 * np.sqrt(u_dev_pig[93704::17])
upper_3 = u_pred_pig[93704::17] + 2.0 * np.sqrt(u_dev_pig[93704::17])
ax.fill_between(tt4.flatten(), lower_3.flatten(), upper_3.flatten(), facecolor='#fb7d07', alpha=0.1, label='(5.3, 20.0, 2.3) PIG-GAN-95%置信区间')
lower_4 = u_pred_pid[93704::17] - 2.0 * np.sqrt(u_dev_pid[93704::17])
upper_4 = u_pred_pid[93704::17] + 2.0 * np.sqrt(u_dev_pid[93704::17])
ax.fill_between(tt4.flatten(), lower_4.flatten(), upper_4.flatten(), facecolor='#02c14d', alpha=0.1, label='(5.3, 20.0, 2.3) PID-GAN-95%置信区间')
# ax.set_xlabel('Time/Hour', fontdict=font)
# ax.set_ylabel('Temperature/℃', fontdict=font)
ax.set_xlabel('时间/小时', fontdict=font)
ax.set_ylabel('温度/℃', fontdict=font)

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

# ax.set_yticks(family='Times New Roman')
# ax.set_title('$x=4.9, y=4.9, z=1.9$', fontdict=font)
# ax.axis('square')
ax.set_xlim([0, 1768])
ax.set_ylim([6.4, 8.4])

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
plt.legend(ncol=1, loc='upper left', prop=font2)

plt.show()
plt.savefig('pic/comparison_new_chinese(3).png')
# #
# #
# #
fig2, ax2 = plt.subplots(1, 1, figsize=(9, 6))
ax2.plot(tt, p_pred[93704:, 0], zorder=4, label='$\lambda_1$', linewidth=1, color='#f7022a', linestyle='-')
ax2.plot(tt, p_pred[93704:, 1], zorder=3, label='$\lambda_2$', linewidth=1, color='#fb7d07', linestyle='-')
ax2.plot(tt, p_pred[93704:, 2], zorder=2, label='$\lambda_3$', linewidth=1, color='#02c14d', linestyle='-')
# lower_k1 = p_pred[8840:10608, 0] - 2.0 * np.sqrt(p_dev[8840:10608, 0])
# upper_k1 = p_pred[8840:10608, 0] + 2.0 * np.sqrt(p_dev[8840:10608, 0])
# lower_k2 = p_pred[8840:10608, 1] - 2.0 * np.sqrt(p_dev[8840:10608, 1])
# upper_k2 = p_pred[8840:10608, 1] + 2.0 * np.sqrt(p_dev[8840:10608, 1])
# lower_k3 = p_pred[8840:10608, 2] - 2.0 * np.sqrt(p_dev[8840:10608, 2])
# upper_k3 = p_pred[8840:10608, 2] + 2.0 * np.sqrt(p_dev[8840:10608, 2])
# ax2.fill_between(tt.flatten(), lower_k1.flatten(), upper_k1.flatten(),
#                  facecolor='#f7022a', alpha=0.2)
# ax2.fill_between(tt.flatten(), lower_k2.flatten(), upper_k2.flatten(),
#                  facecolor='#fb7d07', alpha=0.2)
# ax2.fill_between(tt.flatten(), lower_k3.flatten(), upper_k3.flatten(),
#                  facecolor='#02c14d', alpha=0.2)
ax2.set_xlabel('Time/Hour', fontdict=font)
ax2.set_ylabel('PDE parameters', fontdict=font)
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
# ax2.set_xlim([0, 1768])
# ax2.set_ylim([6, 20])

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
plt.legend(ncol=1.5, loc='upper left', fontsize=28)

plt.show()
# plt.savefig('pic/test_k_new_141.png')
#
#
# plt.show()
# # plt.savefig('pic/test_granary_proposed_temp_k_xtu_not_hidden_para_xtu(3).png')
#
# fig2, ax2 = plt.subplots(1, 1, figsize=(9, 6))
# # ax2.plot(tt, p_pred[:, 0], label='(5.3, 5.3, 4.2) $\lambda_x$', linewidth=1, color='#f7022a', linestyle='-')
# # ax2.plot(tt, p_pred[:, 1], label='(10.2, 15.1, 4.2) $\lambda_y$', linewidth=1, color='#fb7d07', linestyle='-')
# ax2.plot(tt, np.abs(p_pred[:, 2]), label='(5.3, 0.4, 4.2) $\lambda_z$', linewidth=1, color='#02c14d', linestyle='-')
# # lower_k1 = p_pred[:, 0] - 2.0 * np.sqrt(p_dev[:, 0])
# # upper_k1 = p_pred[:, 0] + 2.0 * np.sqrt(p_dev[:, 0])
# # lower_k2 = p_pred[:, 1] - 2.0 * np.sqrt(p_dev[:, 1])
# # upper_k2 = p_pred[:, 1] + 2.0 * np.sqrt(p_dev[:, 1])
# lower_k3 = np.abs(p_pred[:, 2]) - 2.0 * np.sqrt(p_dev[:, 2])
# upper_k3 = np.abs(p_pred[:, 2]) + 2.0 * np.sqrt(p_dev[:, 2])
# # ax2.fill_between(tt.flatten(), lower_k1.flatten(), upper_k1.flatten(),
# #                  facecolor='#f7022a', alpha=0.2, label='(5.3, 5.3, 4.2) 95% C.I.')
# # ax2.fill_between(tt.flatten(), lower_k2.flatten(), upper_k2.flatten(),
# #                  facecolor='#fb7d07', alpha=0.2, label='(10.2, 15.1, 4.2) 95% C.I.')
# ax2.fill_between(tt.flatten(), lower_k3.flatten(), upper_k3.flatten(),
#                  facecolor='#02c14d', alpha=0.2, label='(5.3, 0.4, 4.2) 95% C.I.')
# ax2.set_xlabel('Time/Hour', fontdict=font)
# ax2.set_ylabel('PDE parameters', fontdict=font)
# ax2.tick_params(axis='both',
#                 which='both',
#                 colors='black',
#                 top='on',
#                 bottom='on',
#                 left='on',
#                 right='on',
#                 direction='in',
#                 length=5,
#                 width=0.5,
#                 labelsize=16)
# # ax2.set_xlim([0, 1768])
# # ax2.set_ylim([6, 20])
#
# ax2.grid(linestyle='--')
# bwith = 0.5
#
# ax2.spines['bottom'].set_linewidth(bwith)
# ax2.spines['left'].set_linewidth(bwith)
# ax2.spines['top'].set_linewidth(bwith)
# ax2.spines['right'].set_linewidth(bwith)
#
# ax2.spines['bottom'].set_color('black')
# ax2.spines['left'].set_color('black')
# ax2.spines['top'].set_color('black')
# ax2.spines['right'].set_color('black')
# plt.tight_layout()
# plt.legend(ncol=1, loc='upper left', fontsize=18)
#
#
# plt.show()
# plt.savefig('pic/lambda_z.png')
# plt.savefig('pic/test_granary_proposed_temp_k_xtu_not_hidden_para_xtu(3).png')
#
