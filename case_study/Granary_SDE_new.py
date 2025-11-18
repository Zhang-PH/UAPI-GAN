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
from fully import TCN
import time

matplotlib.use('Agg')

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
        self.hidden1 = nn.Linear(in_features=5, out_features=50, bias=True)
        self.hidden2 = nn.Linear(in_features=50, out_features=25, bias=True)
        self.hidden3 = nn.Linear(in_features=25, out_features=3, bias=True)
        nn.init.constant_(self.hidden2.bias, -11.5)

    def forward(self, x):
        fc1 = self.hidden1(x)
        fc2 = self.hidden2(fc1)
        fc3 = self.hidden3(fc2)
        output = nn.Softplus()(fc3)  # 使用Softplus函数将输出限制在正数范围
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


if __name__ == "__main__":
    # 采样点个数
    start_time = time.perf_counter()
    N_u = 5000
    N_test = 2000
    N_f = 10000
    epochs = 120000
    # 热度系数
    nu = 0.164 / (2000 * 750)
    layers = [48, 48, 24, 1]
    # 加载数据
    df_test = pd.read_csv('latter_train_f.csv')  # 测试集
    df_train = pd.read_csv('latter_train_u.csv')  # 训练集
    print(df_train)

    # input_train = np.array(df_train.iloc[:, 1:5].values)
    # output_train = np.array(df_train.iloc[:, 5].values).reshape(-1, 1)
    # input_test = np.array(df_test.iloc[:, 1:5].values)
    # output_test = np.array(df_test.iloc[:, 5].values).reshape(-1, 1)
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
    # input_test = input[N_u:, :]
    # output_test = output[N_u:, :]
    # input_train = np.array(df_train.iloc[:, 1:5].values)
    # output_train = np.array(df_train.iloc[:, 5].values).reshape(-1, 1)
    input_test = np.array(df_test.iloc[:, 1:5].values)
    output_test = np.array(df_test.iloc[:, 5].values).reshape(-1, 1)

    # 输入上下限
    # lb = np.array([0.0, 0.0, 0.0, 0.0])
    # ub = np.array([9.8, 24.5, 3.8, 999.0])
    lb = np.array([0.4, 0.4, 0.4, 538])
    ub = np.array([10.2, 24.9, 4.2, 2035])

    # 划分训练集/测试
    X_star = input_test
    u_star = output_test
    X_u_train = input_train
    # 随机采样内部点并归一化
    X_f_train = lb + (ub - lb) * lhs(4, N_f)
    u_train = output_train

    idx = np.random.choice(X_u_train.shape[0], N_u, replace=False)
    X_u_train = X_u_train[idx, :]
    u_train = u_train[idx, :]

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

    # Jacobian # todo 若为归一化而非标准化是否更加符合
    j_x = 1 / X_std[0]
    j_y = 1 / X_std[1]
    j_z = 1 / X_std[2]
    j_t = 1 / X_std[3]

    # 创建生成器、判别器
    gen_p = parameter_Generator().to(device)
    gen = Generator(nu, j_x, j_y, j_z, j_t, gen_p).to(device)
    dis = Discriminator().to(device)
    gen_z = reverse_Generator().to(device)

    # 定义三者的优化器
    optimizer_P = torch.optim.Adam(gen_p.parameters(), lr=1e-4)
    optimizer_G = torch.optim.Adam(gen.parameters(), lr=1e-4)
    optimizer_D = torch.optim.Adam(dis.parameters(), lr=1e-4)
    # optimizer_Z = torch.optim.Adam(gen_z.parameters(), lr=1e-4)


    # 记录损失曲线
    d_loss_list = []
    g_loss_list = []
    z_loss_list = []
    mse_loss_list = []
    adv_loss_list = []
    eta_u_list = []
    eta_f_list = []
    p_loss_list = []

    theta_1_loss_list = []
    theta_2_loss_list = []
    theta_3_loss_list = []

    mse_star_list = []
    eta_star_list = []

    # 预训练生成器
    for epoch in range(3000):

        X_u_tensor.requires_grad = True
        X_f_tensor.requires_grad = True
        u_tensor.requires_grad = True


        z_u = torch.randn((X_u_train.shape[0], 1)).float().to(device)
        z_f = torch.randn((X_f_train.shape[0], 1)).float().to(device)

        X_u = torch.cat([X_u_tensor, z_u], dim=1)
        X_f = torch.cat([X_f_tensor, z_f], dim=1)

        optimizer_G.zero_grad()
        y_u = gen(X_u)
        loss_pre = torch.mean(torch.square(y_u - u_tensor))
        loss_pre.backward(retain_graph=True)
        optimizer_G.step()

        if (epoch + 1) % 1000 == 0:
            print(
                "[Epoch %d] [Pre_loss: %f]"
                % (epoch, loss_pre.item())
            )

    for epoch in range(epochs):
        X_u_tensor.requires_grad = True
        X_f_tensor.requires_grad = True
        u_tensor.requires_grad = True
        X_star_tensor.requires_grad = True

        z_u = torch.randn((X_u_train.shape[0], 1)).float().to(device)
        z_f = torch.randn((X_f_train.shape[0], 1)).float().to(device)

        for i in range(5):
            X_u = torch.cat([X_u_tensor, z_u], dim=1)
            X_f = torch.cat([X_f_tensor, z_f], dim=1)

            optimizer_G.zero_grad()
            optimizer_P.zero_grad()

            y_u = gen(X_u)
            eta_u = gen.physics_r(X_u)

            y_f = gen(X_f)
            eta_f = gen.physics_r(X_f)

            re_X_u = torch.cat([X_u_tensor, y_u], dim=1)
            re_X_f = torch.cat([X_f_tensor, y_f], dim=1)

            z_u_bar = gen_z(re_X_u)
            z_f_bar = gen_z(re_X_f)

            delta_z_u = z_u - z_u_bar
            delta_z_f = z_f - z_f_bar

            X_D_U = torch.cat([X_u_tensor, y_u, eta_u], dim=1)
            X_D_F = torch.cat([X_f_tensor, y_f, eta_f], dim=1)

            u_d_sig = dis(X_D_U)
            f_d_sig = dis(X_D_F)

            mse_loss = torch.mean(torch.square(y_u - u_tensor))
            mse_loss_z = torch.mean(torch.square(delta_z_u)) + torch.mean(torch.square(delta_z_f))
            adv_loss = torch.mean(torch.mean(u_d_sig) + torch.mean(f_d_sig))
            g_loss = torch.mean(u_d_sig) + torch.mean(f_d_sig) + 0.5 * mse_loss_z
            g_loss.backward(retain_graph=True)
            optimizer_G.step()
            optimizer_P.step()

        X_u = torch.cat([X_u_tensor, z_u], dim=1)
        X_f = torch.cat([X_f_tensor, z_f], dim=1)

        y_u = gen(X_u)
        eta_u = gen.physics_r(X_u)

        y_f = gen(X_f)
        eta_f = gen.physics_r(X_f)

        # 根据真实分布中的抽样数据得到预测的u，将其与真实输出数据一起放入反向生成模型中，生成一组新的z_bar
        re_X_u = torch.cat([X_u_tensor, y_u], dim=1)
        re_X_f = torch.cat([X_f_tensor, y_f], dim=1)

        out_u = gen_z(re_X_u)
        out_f = gen_z(re_X_f)

        z_u_bar = out_u
        z_f_bar = out_f

        # 计算潜在变量生成器的损失
        delta_z_u = z_u - z_u_bar
        delta_z_f = z_f - z_f_bar

        # forward 变量合并
        X_D_U = torch.cat([X_u_tensor, y_u, eta_u], dim=1)
        X_D_F = torch.cat([X_f_tensor, y_f, eta_f], dim=1)
        # 真实数据和无标签数据且满足物理约束的数据的鉴别损失
        # forward 变量合并
        eta_t = torch.Tensor(np.ones((X_u_train.shape[0], 1))).to(device)
        eta_f_t = torch.Tensor(np.ones((X_f_train.shape[0], 1))).to(device)
        X_D_U_TRUE = torch.cat([X_u_tensor, u_tensor, eta_t], dim=1).to(device)
        X_D_F_TRUE = torch.cat([X_f_tensor, y_f, eta_f_t], dim=1).to(device)

        u_d_t = dis(X_D_U_TRUE)
        f_d_t = dis(X_D_F_TRUE)

        u_d_sig = dis(X_D_U)
        f_d_sig = dis(X_D_F)

        # 截断
        u_d_t = torch.clamp(u_d_t, min=1e-8, max=1 - 1e-8)
        f_d_t = torch.clamp(f_d_t, min=1e-8, max=1 - 1e-8)

        u_d_sig = torch.clamp(u_d_sig, min=1e-8, max=1 - 1e-8)
        f_d_sig = torch.clamp(f_d_sig, min=1e-8, max=1 - 1e-8)


        z_loss = torch.mean(torch.square(delta_z_u)) + torch.mean(torch.square(delta_z_f))
        d_loss = - torch.mean(torch.log(u_d_sig) + torch.log(1.0 - u_d_t)) \
                 - torch.mean(torch.log(f_d_sig) + torch.log(1.0 - f_d_t))

        # 清空梯度缓存
        optimizer_D.zero_grad()
        # optimizer_Z.zero_grad()

        d_loss.backward(retain_graph=True)
        z_loss.backward()

        # 更新生成器参数
        # optimizer_P.step()
        # optimizer_G.step()
        # optimizer_Z.step()
        optimizer_D.step()

        z_star = torch.randn((X_star_tensor.shape[0], 1)).float().to(device)
        X_star = torch.cat([X_star_tensor, z_star], dim=1)
        u_star_pred = gen(X_star)
        eta_star = gen.physics_r(X_star)
        X_p_star = torch.cat([X_star_tensor, u_star_pred], dim=1)
        p_star_pred = gen_p(X_p_star)
        delta_star = torch.mean(torch.square(u_star_pred - u_star_tensor))
        # 记录损失
        mse_star_list.append(delta_star.item())
        eta_star_list.append(torch.mean(- torch.log(eta_star) / 0.05).item())

        # 记录损失
        d_loss_list.append(d_loss.item())
        g_loss_list.append(g_loss.item())
        z_loss_list.append(z_loss.item())
        mse_loss_list.append(mse_loss.item())
        adv_loss_list.append(adv_loss.item())
        eta_u_list.append(torch.mean(- torch.log(eta_u) / 0.05).item())
        eta_f_list.append(torch.mean(- torch.log(eta_f) / 0.05).item())

        if (epoch + 1) % 100 == 0:
            print(
                "[Epoch %d/%d] [MSE: %f] [MSE_STAR: %F] [ETA_STAR: %F] [D loss: %f] [G loss: %f] [Z loss: %f] [ADV loss: %f] [eta_u: %f] [eta_f: %f]"
                % (epoch+1, epochs, torch.mean(torch.square(y_u - u_tensor)).item(), delta_star.item(), torch.mean(- torch.log(eta_star) / 0.05).item(), d_loss.item(), g_loss.item(), z_loss.item(), adv_loss.item(),
                   torch.mean(- torch.log(eta_u) / 0.05).item(), torch.mean(- torch.log(eta_f) / 0.05).item())
            )


    # 保存模型
    torch.save(gen.state_dict(), 'newnewnew/granary_proposed_generator_xtu_plus.pth')
    torch.save(dis.state_dict(), 'newnewnew/granary_proposed_discriminator_xtu_plus.pth')
    torch.save(gen_z.state_dict(), 'newnewnew/granary_proposed_encoder_z_xtu_plus.pth')
    torch.save(gen_p.state_dict(), 'newnewnew/granary_proposed_encoder_p_xtu_plus.pth')
    # 保存损失
    # np.save('result/d_loss_.npy', np.array(d_loss_list))
    # np.save('result/g_loss.npy', np.array(g_loss_list))
    # np.save('result/z_loss_2.npy', np.array(z_loss_list))
    # np.save('result/mse_loss_2.npy', np.array(mse_loss_list))
    # np.save('result/adv_loss_2.npy', np.array(adv_loss_list))
    # # 保存数据
    # np.save('X_u.npy', X_u_train)
    # np.save('u.npy', u_train)
    # np.save('X_f.npy', X_f_train)
    # np.save('X_star.npy', X_star)
    # np.save('u_star.npy', u_star)
    # np.save('z_u.npy', z_u)
    # np.save('z_f.npy', z_f)
    # np.save('z_u_bar.npy', z_u_bar)
    # np.save('z_f_bar.npy', z_f_bar)
    # 存为excel表格
    df = pd.DataFrame()
    df['d_loss'] = d_loss_list
    df['g_loss'] = g_loss_list
    df['z_loss'] = z_loss_list
    df['mse_loss'] = mse_loss_list
    df['adv_loss'] = adv_loss_list
    df['eta_u'] = eta_u_list
    df['eta_f'] = eta_f_list
    df['mse_star'] = mse_star_list
    df['eta_star'] = eta_star_list
    df.to_csv('newnewnew/granary_proposed_loss_total_new_xtu_plus.csv')

    # X_test = input_tr[8840:10608, :]
    # u_test = output_tr[8840:10608, :]
    # X_test_tensor = torch.from_numpy(X_test).float().to(device)
    # u_test_tensor = torch.from_numpy(u_test).float().to(device)
    # X_test_tensor = (X_test_tensor - X_mean) / X_std
    X_star_tensor.requires_grad = True
    u_star_tensor.requires_grad = True
    u_pred_list = []
    f_pred_list = []
    p_pred_list = []
    for i in range(100):
        z_test = torch.randn((X_star.shape[0], 1)).float().to(device)
        X_test = torch.cat([X_star_tensor, z_test], dim=1)
        u_test = gen(X_test)
        p_test_input = torch.cat([X_star_tensor, u_test], dim=1)
        u_test = u_test.detach().cpu().numpy()
        p_test = gen_p(p_test_input).detach().cpu().numpy()
        eta_test = gen.physics_r(X_test).detach().cpu().numpy()
        u_pred_list.append(u_test)
        f_pred_list.append(- np.log(eta_test) / 0.05)
        p_pred_list.append(p_test)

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
    print('mse u: %e' % ((u_star - u_pred) ** 2).mean())
    print('Error u: %e' % (error_u))
    print('residual: %e' % f_pred.mean())

    end_time = time.perf_counter()
    print("Time: %f" % (end_time - start_time), 's')

    plt.rcParams['font.family'] = 'Times New Roman'
    font = {'family': 'Times New Roman',
            'style': 'normal',
            'weight': 'normal',
            'color': 'black',
            'size': 25}

    tt = np.linspace(0, 1768, 1768)
    tt2 = np.linspace(0, 1768, 442)
    u_true = u_star[:1768]
    # 从u_true每隔四个点取一个
    u_true = u_true[::4]

    # gs1 = gridspec.GridSpec(1, 3)
    # gs1.update(top=1 - 1 / 3, bottom=0, left=0.1, right=0.9, wspace=0.5)

    # fig = plt.figure(figsize=(20, 10))
    fig, ax = plt.subplots(1, 1, figsize=(9, 6))

    #
    # ax = plt.subplot(gs1[0, 0])
    ax.plot(tt2, u_true, '+', color='#0343df', label='True value', markersize=4, zorder=2, clip_on=False)
    ax.plot(tt, u_pred[:1768], linewidth=1, color='#f7022a', linestyle='-', zorder=5, label='Proposed')
    lower_1 = u_pred[:1768] - 2.0 * np.sqrt(u_dev[:1768])
    upper_1 = u_pred[:1768] + 2.0 * np.sqrt(u_dev[:1768])
    ax.fill_between(tt.flatten(), lower_1.flatten(), upper_1.flatten(),
                    facecolor='#f7022a', alpha=0.2)
    ax.set_xlabel('Time/Hour', fontdict=font)
    ax.set_ylabel('Temperature/℃', fontdict=font)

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
    ax.set_ylim([6.0, 7.2])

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
    plt.legend(ncol=1, loc='upper left', fontsize=18)

    plt.show()
    plt.savefig('newnewnew/granary_proposed_Temp_new_xtu_plus(1).png')

    # 绘制u和参数的关系
    # u = np.linspace(3.9, 22.8, 189)
    # u_input = torch.from_numpy(u.reshape(-1, 1)).float().to(device)
    # k = gen_p(u_input)
    # k = k.detach().cpu().numpy()
    # # 取绝对值
    # k = np.abs(k)
    # fig2, ax2 = plt.subplots(1, 1, figsize=(9, 6))
    # ax2.plot(u, k[:, 0], label='k1', linewidth=1, color='#f7022a', linestyle='-')
    # ax2.plot(u, k[:, 1], label='k2', linewidth=1, color='#fb7d07', linestyle='-')
    # ax2.plot(u, k[:, 2], label='k3', linewidth=1, color='#02c14d', linestyle='-')
    # ax2.set_xlabel('u', fontdict=font)
    # ax2.set_ylabel('k', fontdict=font)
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
    # plt.show()
    # plt.savefig('pic/temp_k_u_not_hidden_para_xtu_plus.png')

    fig2, ax2 = plt.subplots(1, 1, figsize=(9, 6))
    ax2.plot(tt, p_pred[:1768, 0], label='k1', linewidth=1, color='#f7022a', linestyle='-')
    ax2.plot(tt, p_pred[:1768, 1], label='k2', linewidth=1, color='#fb7d07', linestyle='-')
    ax2.plot(tt, p_pred[:1768, 2], label='k3', linewidth=1, color='#02c14d', linestyle='-')
    lower_k1 = p_pred[:1768, 0] - 2.0 * np.sqrt(p_dev[:1768, 0])
    upper_k1 = p_pred[:1768, 0] + 2.0 * np.sqrt(p_dev[:1768, 0])
    lower_k2 = p_pred[:1768, 1] - 2.0 * np.sqrt(p_dev[:1768, 1])
    upper_k2 = p_pred[:1768, 1] + 2.0 * np.sqrt(p_dev[:1768, 1])
    lower_k3 = p_pred[:1768, 2] - 2.0 * np.sqrt(p_dev[:1768, 2])
    upper_k3 = p_pred[:1768, 2] + 2.0 * np.sqrt(p_dev[:1768, 2])
    ax2.fill_between(tt.flatten(), lower_k1.flatten(), upper_k1.flatten(),
                     facecolor='#f7022a', alpha=0.2)
    ax2.fill_between(tt.flatten(), lower_k2.flatten(), upper_k2.flatten(),
                     facecolor='#fb7d07', alpha=0.2)
    ax2.fill_between(tt.flatten(), lower_k3.flatten(), upper_k3.flatten(),
                     facecolor='#02c14d', alpha=0.2)
    ax2.set_xlabel('t', fontdict=font)
    ax2.set_ylabel('k', fontdict=font)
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
    plt.legend(ncol=1, loc='upper left', fontsize=18)

    plt.show()
    plt.savefig('newnewnew/granary_proposed_temp_new_k_xtu_plus(1).png')
