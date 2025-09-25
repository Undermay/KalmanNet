"""# **Class: Kalman Filter**
Theoretical Linear Kalman Filter
batched version
"""
import torch

class KalmanFilter:

    def __init__(self, SystemModel, args):
        # Device
        if args.use_cuda:
            self.device = torch.device('cuda')
        else:
            self.device = torch.device('cpu')
        self.F = SystemModel.F
        self.m = SystemModel.m
        self.Q = SystemModel.Q.to(self.device)

        self.H = SystemModel.H
        self.n = SystemModel.n
        self.R = SystemModel.R.to(self.device)

        self.T = SystemModel.T
        self.T_test = SystemModel.T_test
   
    # Predict

    def Predict(self):
        # Predict the 1-st moment of x
        self.m1x_prior = torch.bmm(self.batched_F, self.m1x_posterior).to(self.device)#[batch_size, n, m] 和 [batch_size, m, p] -》 [batch_size, n, p]

        # Predict the 2-nd moment of x
        self.m2x_prior = torch.bmm(self.batched_F, self.m2x_posterior)
        self.m2x_prior = torch.bmm(self.m2x_prior, self.batched_F_T) + self.Q #(F · Pₖ₋₁|ₖ₋₁) · Fᵀ + Q

        # Predict the 1-st moment of y
        self.m1y = torch.bmm(self.batched_H, self.m1x_prior)

        # Predict the 2-nd moment of y
        self.m2y = torch.bmm(self.batched_H, self.m2x_prior) #H · Pₖ|ₖ₋₁
        self.m2y = torch.bmm(self.m2y, self.batched_H_T) + self.R #(H · Pₖ|ₖ₋₁) · Hᵀ + R

    # Compute the Kalman Gain  K = P · Hᵀ · S⁻¹
    def KGain(self):
        self.KG = torch.bmm(self.m2x_prior, self.batched_H_T) #P · Hᵀ
        self.KG = torch.bmm(self.KG, torch.inverse(self.m2y)) #(P · Hᵀ) · S⁻¹

    # Innovation 新息
    def Innovation(self, y):
        self.dy = y - self.m1y # Δy = yₖ - ŷₖ|ₖ₋₁

    # Compute Posterior
    def Correct(self):
        # Compute the 1-st posterior moment
        self.m1x_posterior = self.m1x_prior + torch.bmm(self.KG, self.dy) # xₖ|ₖ = xₖ|ₖ₋₁ + Kₖ · Δy

        # Compute the 2-nd posterior moment
        self.m2x_posterior = torch.bmm(self.m2y, torch.transpose(self.KG, 1, 2)) #中间结果 = S(k) × K(k)^T
        self.m2x_posterior = self.m2x_prior - torch.bmm(self.KG, self.m2x_posterior) # P(k|k) = P(k|k-1) - K(k) × 中间结果

    def Update(self, y): #按顺序调用卡尔曼滤波的四个关键步骤，并返回更新后的状态估计结果
        self.Predict()
        self.KGain()
        self.Innovation(y)
        self.Correct()

        return self.m1x_posterior,self.m2x_posterior #返回更新后的后验状态估计向量和协方差矩阵

    def Init_batched_sequence(self, m1x_0_batch, m2x_0_batch):

            self.m1x_0_batch = m1x_0_batch # [batch_size, m, 1]
            self.m2x_0_batch = m2x_0_batch # [batch_size, m, m]

    ######################
    ### Generate Batch ###
    ######################
    def GenerateBatch(self, y):
        """
        input y: batch of observations [batch_size, n, T]
        """
        y = y.to(self.device)
        self.batch_size = y.shape[0] # batch size
        T = y.shape[2] # sequence length (maximum length if randomLength=True)

        # Batched F and H
        self.batched_F = self.F.view(1,self.m,self.m).expand(self.batch_size,-1,-1).to(self.device)
        #self.F.view(1,self.m,self.m) ：将原始的 F 矩阵（形状为 [m,m]）重塑为 [1,m,m]，添加一个批次维度
        #.expand(self.batch_size,-1,-1) ：将矩阵扩展为 [batch_size,m,m]，复制 F 矩阵 batch_size 次
        self.batched_F_T = torch.transpose(self.batched_F, 1, 2).to(self.device)
        #torch.transpose(self.batched_F, 1, 2) ：交换矩阵的第1维和第2维，实现矩阵转置
        self.batched_H = self.H.view(1,self.n,self.m).expand(self.batch_size,-1,-1).to(self.device)
        self.batched_H_T = torch.transpose(self.batched_H, 1, 2).to(self.device)

        # Allocate Array for 1st and 2nd order moments (use zero padding)
        self.x = torch.zeros(self.batch_size, self.m, T).to(self.device)
        self.sigma = torch.zeros(self.batch_size, self.m, self.m, T).to(self.device)
            
        # Set 1st and 2nd order moments for t=0
        self.m1x_posterior = self.m1x_0_batch.to(self.device)
        self.m2x_posterior = self.m2x_0_batch.to(self.device)

        # Generate in a batched manner
        for t in range(0, T):
            yt = torch.unsqueeze(y[:, :, t],2) #将当前时间步的观测数据 y[:, :, t] （维度为[batch_size, n]）扩展为[batch_size, n, 1]，以满足Update方法对输入维度的要求
            xt,sigmat = self.Update(yt) #调用 self.Update(yt) 执行完整的卡尔曼滤波更新周期
            self.x[:, :, t] = torch.squeeze(xt,2) #torch.squeeze(xt, 2) 移除 xt 中多余的维度（从[batch_size, m, 1]变为[batch_size, m]），并存储到 self.x[:, :, t]
            self.sigma[:, :, :, t] = sigmat #直接将协方差矩阵 sigmat （维度为[batch_size, m, m]）存储到 self.sigma[:, :, :, t]
