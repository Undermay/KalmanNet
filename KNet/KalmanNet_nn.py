"""# **Class: KalmanNet**"""

import torch
import torch.nn as nn
import torch.nn.functional as func

class KalmanNetNN(torch.nn.Module):

    ###################
    ### Constructor ###
    ###################
    def __init__(self):
        super().__init__()
    
    def NNBuild(self, SysModel, args):

        # Device
        if args.use_cuda:
            self.device = torch.device('cuda')
        else:
            self.device = torch.device('cpu')

        self.InitSystemDynamics(SysModel.f, SysModel.h, SysModel.m, SysModel.n)

        # Number of neurons in the 1st hidden layer
        #H1_KNet = (SysModel.m + SysModel.n) * (10) * 8

        # Number of neurons in the 2nd hidden layer
        #H2_KNet = (SysModel.m * SysModel.n) * 1 * (4)

        #卡尔曼增益网络初始化
        self.InitKGainNet(SysModel.prior_Q, SysModel.prior_Sigma, SysModel.prior_S, args)

    ######################################
    ### Initialize Kalman Gain Network ###
    ######################################
    def InitKGainNet(self, prior_Q, prior_Sigma, prior_S, args):

        self.seq_len_input = 1 # KNet calculates time-step by time-step
        self.batch_size = args.n_batch # Batch size

        self.prior_Q = prior_Q.to(self.device) #过程噪声协方差
        self.prior_Sigma = prior_Sigma.to(self.device)  #状态协方差矩阵
        self.prior_S = prior_S.to(self.device)  #观测噪声协方差
        

        #定义三个GRU（门控循环单元）网络，分别用于跟踪Q、Sigma和S
        # GRU to track Q
        self.d_input_Q = self.m * args.in_mult_KNet
        self.d_hidden_Q = self.m ** 2#过程噪声协方差矩阵 Q 本质上是一个 m×m 的对称矩阵，共有 m² 个独立元素
        self.GRU_Q = nn.GRU(self.d_input_Q, self.d_hidden_Q).to(self.device)#nn.GRU 类实例化了一个 GRU 网络 self.GRU_Q

        # GRU to track Sigma
        self.d_input_Sigma = self.d_hidden_Q + self.m * args.in_mult_KNet
        self.d_hidden_Sigma = self.m ** 2
        self.GRU_Sigma = nn.GRU(self.d_input_Sigma, self.d_hidden_Sigma).to(self.device)
       
        # GRU to track S
        self.d_input_S = self.n ** 2 + 2 * self.n * args.in_mult_KNet
        self.d_hidden_S = self.n ** 2#观测噪声协方差矩阵 S 本质上是一个 n×n 的对称矩阵，共有 n² 个独立元素
        self.GRU_S = nn.GRU(self.d_input_S, self.d_hidden_S).to(self.device)
        
        #定义多个全连接层（FC1-FC7）
        # Fully connected 1  将来自 Sigma-GRU 的高维状态协方差信息 (m² 维) 压缩到观测空间维度 (n² 维)，为后续的卡尔曼增益计算提供必要的特征转换
        self.d_input_FC1 = self.d_hidden_Sigma #m²
        self.d_output_FC1 = self.n ** 2 #n²
        self.FC1 = nn.Sequential( #单隐层线性变换 + ReLU 激活函数
                nn.Linear(self.d_input_FC1, self.d_output_FC1),
                nn.ReLU()).to(self.device)

        # Fully connected 2  
        self.d_input_FC2 = self.d_hidden_S + self.d_hidden_Sigma  # 输入: 状态协方差 + 观测协方差 (m² + n²)
        self.d_output_FC2 = self.n * self.m #输出维度 ： self.n * self.m (展平的卡尔曼增益向量维度)
        self.d_hidden_FC2 = self.d_input_FC2 * args.out_mult_KNet #直接输出卡尔曼增益向量 (展平为 m×n 维)
        self.FC2 = nn.Sequential(
                nn.Linear(self.d_input_FC2, self.d_hidden_FC2),
                nn.ReLU(),
                nn.Linear(self.d_hidden_FC2, self.d_output_FC2)).to(self.device)

        # Fully connected 3  
        # 处理状态协方差和卡尔曼增益信息，计算状态协方差的更新量，为网络的反向信息流提供必要的反馈路径
        self.d_input_FC3 = self.d_hidden_S + self.d_output_FC2 #self.d_hidden_S + self.d_output_FC2 (即 m² + m×n)
        self.d_output_FC3 = self.m ** 2 #状态协方差的更新量 (m² 维)
        self.FC3 = nn.Sequential(
                nn.Linear(self.d_input_FC3, self.d_output_FC3),
                nn.ReLU()).to(self.device)

        # Fully connected 4  融合状态协方差和状态更新量信息，用于更新 Sigma-GRU 的隐藏状态，实现网络内部的状态记忆和更新
        self.d_input_FC4 = self.d_hidden_Sigma + self.d_output_FC3  # 输入: 状态协方差 + 状态更新量 (m² + m²)    
        self.d_output_FC4 = self.d_hidden_Sigma #m²
        self.FC4 = nn.Sequential(
                nn.Linear(self.d_input_FC4, self.d_output_FC4),
                nn.ReLU()).to(self.device)
        
        # Fully connected 5  对状态更新的时间差分信息 (fw_update_diff) 进行特征扩展，将其映射到更高维的特征空间，为 GRU_Q 的输入做准备
        self.d_input_FC5 = self.m #m²
        self.d_output_FC5 = self.m * args.in_mult_KNet
        self.FC5 = nn.Sequential(
                nn.Linear(self.d_input_FC5, self.d_output_FC5),
                nn.ReLU()).to(self.device)

        # Fully connected 6  对状态演化的时间差分信息 (fw_evol_diff) 进行特征扩展，将其映射到更高维的特征空间，与 FC5 的输出一起作为 GRU_Sigma 的输入 
        self.d_input_FC6 = self.m #m²
        self.d_output_FC6 = self.m * args.in_mult_KNet
        self.FC6 = nn.Sequential(
                nn.Linear(self.d_input_FC6, self.d_output_FC6),
                nn.ReLU()).to(self.device)
        
        # Fully connected 7 对观测值的时间差分和创新差分信息进行特征扩展，将其映射到更高维的特征空间，为 GRU_S 的输入做准备
        self.d_input_FC7 = 2 * self.n #2 * self.n (观测维度的两倍)
        self.d_output_FC7 = 2 * self.n * args.in_mult_KNet
        self.FC7 = nn.Sequential(
                nn.Linear(self.d_input_FC7, self.d_output_FC7),
                nn.ReLU()).to(self.device)
        
        # 添加权重初始化以提高数值稳定性
        self.initialize_weights()
    
    def initialize_weights(self):
        """初始化网络权重以提高数值稳定性"""
        for module in [self.GRU_Q, self.GRU_Sigma, self.GRU_S, self.FC1, self.FC2, self.FC3, self.FC4, self.FC5, self.FC6, self.FC7]:
            for name, param in module.named_parameters():
                if 'weight' in name:
                    # 使用Xavier均匀初始化，有助于保持梯度稳定
                    nn.init.xavier_uniform_(param)
                    # 将权重限制在较小范围内
                    param.data.clamp_(-0.1, 0.1)
                elif 'bias' in name:
                    # 偏置初始化为小常数
                    nn.init.constant_(param, 0.01)

    ##################################
    ### Initialize System Dynamics ###
    ##################################
    def InitSystemDynamics(self, f, h, m, n):
        
        # Set State Evolution Function
        self.f = f
        self.m = m

        # Set Observation Function
        self.h = h
        self.n = n

    ###########################
    ### Initialize Sequence ###
    ###########################
    def InitSequence(self, M1_0, T):
        """
        input M1_0 (torch.tensor): 1st moment of x at time 0 [batch_size, m, 1]
        """
        self.T = T

        self.m1x_posterior = M1_0.to(self.device) #：后验状态均值 [batch_size, m, 1]
        self.m1x_posterior_previous = self.m1x_posterior #前一个时间步的后验状态均值 [batch_size, m, 1]
        self.m1x_prior_previous = self.m1x_posterior #前一个时间步的先验状态均值 [batch_size, m, 1]
        self.y_previous = self.h(self.m1x_posterior) #前一个时间步的观测值 [batch_size, n, 1]

    ######################
    ### Compute Priors ###
    ######################
    def step_prior(self):
        # Predict the 1-st moment of x
        self.m1x_prior = self.f(self.m1x_posterior)

        # Predict the 1-st moment of y
        self.m1y = self.h(self.m1x_prior)

    ##############################
    ### Kalman Gain Estimation ###
    ##############################
    def step_KGain_est(self, y):
        # both in size [batch_size, n]
        obs_diff = torch.squeeze(y,2) - torch.squeeze(self.y_previous,2) #y(t) - y(t-1) ，观测值的时间差分
        obs_innov_diff = torch.squeeze(y,2) - torch.squeeze(self.m1y,2) #y(t) - ŷ(t|t-1) 新息
        # both in size [batch_size, m]
        fw_evol_diff = torch.squeeze(self.m1x_posterior,2) - torch.squeeze(self.m1x_posterior_previous,2) #x(t|t-1) - x(t-1) ，当前状态与前一时刻状态的差分，表示状态演化的时间变化率
        fw_update_diff = torch.squeeze(self.m1x_posterior,2) - torch.squeeze(self.m1x_prior_previous,2) #x(t|t-1) - x(t|t-2) ，当前状态与更前一时刻先验状态的差分，捕获更长时间尺度的状态更新模式

        obs_diff = func.normalize(obs_diff, p=2, dim=1, eps=1e-12, out=None) #归一化观测值的时间差分
        obs_innov_diff = func.normalize(obs_innov_diff, p=2, dim=1, eps=1e-12, out=None) #归一化新息
        fw_evol_diff = func.normalize(fw_evol_diff, p=2, dim=1, eps=1e-12, out=None) #归一化状态演化的时间差分
        fw_update_diff = func.normalize(fw_update_diff, p=2, dim=1, eps=1e-12, out=None) #归一化状态更新的时间差分

        # Kalman Gain Network Step
        KG = self.KGain_step(obs_diff, obs_innov_diff, fw_evol_diff, fw_update_diff) #计算卡尔曼增益

        # Reshape Kalman Gain to a Matrix
        self.KGain = torch.reshape(KG, (self.batch_size, self.m, self.n)) #将卡尔曼增益重塑为矩阵形式，大小为[batch_size, m, n]

    #######################
    ### Kalman Net Step ###
    #######################
    def KNet_step(self, y):

        # Compute Priors
        self.step_prior()

        # Compute Kalman Gain
        self.step_KGain_est(y)

        # Innovation
        dy = y - self.m1y # [batch_size, n, 1]

        # Compute the 1-st posterior moment
        INOV = torch.bmm(self.KGain, dy) #状态修正项  计算卡尔曼增益矩阵与新息向量的乘积
        self.m1x_posterior_previous = self.m1x_posterior #保存当前后验状态均值，供下一时刻计算状态演化的时间差分
        self.m1x_posterior = self.m1x_prior + INOV #当前后验状态均值  先验状态均值与状态修正项的和
        #   x̂(t|t) = x̂(t|t-1) + K(t)·[y(t) - ŷ(t|t-1)]

        #self.state_process_posterior_0 = self.state_process_prior_0
        self.m1x_prior_previous = self.m1x_prior

        # update y_prev 保存当前观测，供下一时刻计算观测差异
        self.y_previous = y 

        # return
        return self.m1x_posterior
    
    #核心计算
    ########################
    ### Kalman Gain Step ###
    ########################
    def KGain_step(self, obs_diff, obs_innov_diff, fw_evol_diff, fw_update_diff): #接收四个差分特征作为输入

        def expand_dim(x): #定义了一个内部辅助函数，用于扩展输入张量的维度
            expanded = torch.empty(self.seq_len_input, self.batch_size, x.shape[-1]).to(self.device)
            expanded[0, :, :] = x #接收一个二维张量 x ，返回一个三维张量
            return expanded
        #特征预处理  统一维度 ：所有特征转换为 [1, batch_size, dim] 格式  - 为GRU准备 ：GRU需要序列维度，即使长度为1
        obs_diff = expand_dim(obs_diff)
        obs_innov_diff = expand_dim(obs_innov_diff)
        fw_evol_diff = expand_dim(fw_evol_diff)
        fw_update_diff = expand_dim(fw_update_diff)

        ####################
        ### Forward Flow ###
        ####################
        
        # FC 5  状态更新的时间差分  输入维度 [1, batch_size, m]  输出维度 [1, batch_size, d_hidden_Q]
        in_FC5 = fw_update_diff
        out_FC5 = self.FC5(in_FC5) # 线性变换和ReLU激活，将原始状态差分特征映射到更高维的特征空间，增强表达能力

        # Q-GRU ： [1, batch_size, d_hidden_Q] → [1, batch_size, d_hidden_Q]
        in_Q = out_FC5
        out_Q, self.h_Q = self.GRU_Q(in_Q, self.h_Q) #利用门控循环单元（GRU）的记忆机制，保留和更新与过程噪声相关的历史信息

        # FC 6  输入维度 [1, batch_size, m]  输出维度 [1, batch_size, d_hidden_Sigma]
        in_FC6 = fw_evol_diff
        out_FC6 = self.FC6(in_FC6) #通过线性变换和ReLU激活，将状态演化信息映射到合适的特征空间

        # Sigma_GRU 
        in_Sigma = torch.cat((out_Q, out_FC6), 2) #拼接操作 输出为[1, batch_size, d_hidden_Sigma]
        out_Sigma, self.h_Sigma = self.GRU_Sigma(in_Sigma, self.h_Sigma)

        # FC 1  输入维度 [1, batch_size, d_hidden_Sigma]  输出维度 [1, batch_size, d_hidden_Q]
        in_FC1 = out_Sigma
        out_FC1 = self.FC1(in_FC1)

        # FC 7 输入维度 [1, batch_size, n]  输出维度 [1, batch_size, d_hidden_S]
        in_FC7 = torch.cat((obs_diff, obs_innov_diff), 2)
        out_FC7 = self.FC7(in_FC7) #通过线性变换和ReLU激活，将观测空间的信息映射到隐藏特征空间


        # S-GRU 
        in_S = torch.cat((out_FC1, out_FC7), 2) #[1, batch_size, d_hidden_Q + d_hidden_S]
        out_S, self.h_S = self.GRU_S(in_S, self.h_S) #[1, batch_size, d_hidden_S]


        # FC 2  融合协方差和观测噪声信息，生成中间卡尔曼增益特征  输入维度 [1, batch_size, d_hidden_Sigma + d_hidden_S]  输出维度 [1, batch_size, d_hidden_Q]
        in_FC2 = torch.cat((out_Sigma, out_S), 2)
        out_FC2 = self.FC2(in_FC2) #[1, batch_size, d_hidden_Q]

        #####################
        ### Backward Flow ###
        #####################

        # FC 3  反向传播观测噪声和卡尔曼增益信息，更新协方差特征  输入维度 [1, batch_size, d_hidden_S + d_hidden_Q]  输出维度 [1, batch_size, d_hidden_Sigma]
        in_FC3 = torch.cat((out_S, out_FC2), 2)
        out_FC3 = self.FC3(in_FC3)

        # FC 4  状态演化的时间差分  输入维度 [1, batch_size, d_hidden_Sigma + d_hidden_S]  输出维度 [1, batch_size, d_hidden_S]
        in_FC4 = torch.cat((out_Sigma, out_FC3), 2)
        out_FC4 = self.FC4(in_FC4) #[1, batch_size, d_hidden_S]

        # updating hidden state of the Sigma-GRU  输入维度 [1, batch_size, d_hidden_Sigma]  输出维度 [1, batch_size, d_hidden_S]
        self.h_Sigma = out_FC4

        return out_FC2 #网络学习到的特征将被转换为实际的卡尔曼增益矩阵

    ###############
    ### Forward ###
    ###############
    def forward(self, y): 
        y = y.to(self.device)
        return self.KNet_step(y)

    #########################
    ### Init Hidden State ###
    #########################
    def init_hidden_KNet(self):
        weight = next(self.parameters()).data #获取模型参数的数据类型和设备 
        hidden = weight.new(self.seq_len_input, self.batch_size, self.d_hidden_S).zero_() #使用 weight.new(shape).zero_() 创建特定维度的零张量
        self.h_S = hidden.data 
        self.h_S = self.prior_S.flatten().reshape(1, 1, -1).repeat(self.seq_len_input,self.batch_size, 1) #把观测噪声先验“摊平→重塑→复印”，变成 GRU_S 想要的初始隐藏态
        hidden = weight.new(self.seq_len_input, self.batch_size, self.d_hidden_Sigma).zero_()#零张量占位
        self.h_Sigma = hidden.data
        self.h_Sigma = self.prior_Sigma.flatten().reshape(1,1, -1).repeat(self.seq_len_input,self.batch_size, 1) # batch size expansion
        hidden = weight.new(self.seq_len_input, self.batch_size, self.d_hidden_Q).zero_() #零张量占位
        self.h_Q = hidden.data #零张量直接赋值，维度不变
        self.h_Q = self.prior_Q.flatten().reshape(1,1, -1).repeat(self.seq_len_input,self.batch_size, 1) # batch size expansion



