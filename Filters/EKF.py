"""# **Class: Extended Kalman Filter**
Theoretical Non Linear Kalman
"""
import torch

from Simulations.Lorenz_Atractor.parameters import getJacobian
#KEF核心算法模块
class ExtendedKalmanFilter:

    def __init__(self, SystemModel, args):
        # Device
        if args.use_cuda:
            self.device = torch.device('cuda')
        else:
            self.device = torch.device('cpu')
        # process model
        self.f = SystemModel.f
        self.m = SystemModel.m
        self.Q = SystemModel.Q.to(self.device)
        # observation model
        self.h = SystemModel.h
        self.n = SystemModel.n
        self.R = SystemModel.R.to(self.device)
        # sequence length (use maximum length if random length case)
        self.T = SystemModel.T
        self.T_test = SystemModel.T_test
  
    # Predict
    def Predict(self):
        # Predict the 1-st moment of x
        self.m1x_prior = self.f(self.m1x_posterior).to(self.device)#[batch_size, m, 1]
        # Compute the Jacobians
        self.UpdateJacobians(getJacobian(self.m1x_posterior,self.f), getJacobian(self.m1x_prior, self.h))#线性化f，h；更新雅各比矩阵
        # Predict the 2-nd moment of x
        self.m2x_prior = torch.bmm(self.batched_F, self.m2x_posterior)
        self.m2x_prior = torch.bmm(self.m2x_prior, self.batched_F_T) + self.Q # Pₖ⁻ = Fₖ₋₁ Pₖ₋₁⁺ Fₖ₋₁ᵀ + Qₖ₋₁
#   其中：
# - Pₖ⁻ ：先验协方差矩阵（对应代码中的 self.m2x_prior ）
# - Fₖ₋₁ ：状态转移矩阵（在EKF中为雅可比矩阵，对应代码中的 self.batched_F ）
# - Pₖ₋₁⁺ ：后验协方差矩阵（对应代码中的 self.m2x_posterior ）
# - Fₖ₋₁ᵀ ：状态转移矩阵的转置（对应代码中的 self.batched_F_T ）
# - Qₖ₋₁ ：过程噪声协方差矩阵（对应代码中的 self.Q ）

        # Predict the 1-st moment of y     yₖ⁻ = h(xₖ⁻)
        self.m1y = self.h(self.m1x_prior)
        # Predict the 2-nd moment of y    Sₖ = Hₖ₋₁ Pₖ₋₁⁺ Hₖ₋₁ᵀ + Rₖ₋₁
        self.m2y = torch.bmm(self.batched_H, self.m2x_prior)
        self.m2y = torch.bmm(self.m2y, self.batched_H_T) + self.R

    # Compute the Kalman Gain
    def KGain(self):   # Kₖ = Pₖ⁻ Hₖᵀ (Hₖ Pₖ⁻ Hₖᵀ + Rₖ)⁻¹
        self.KG = torch.bmm(self.m2x_prior, self.batched_H_T)
        self.KG = torch.bmm(self.KG, torch.inverse(self.m2y))

        #Save KalmanGain
        self.KG_array[:,:,:,self.i] = self.KG #将计算得到的卡尔曼增益存储到四维数组 KG_array 的特定时间步位置
        self.i += 1

    # Innovation y    Δy = yₖ - ŷₖ|ₖ₋₁
    def Innovation(self, y):
        self.dy = y - self.m1y

    # Compute Posterior
    def Correct(self):
        # Compute the 1-st posterior moment
        self.m1x_posterior = self.m1x_prior + torch.bmm(self.KG, self.dy) # xₖ⁻ + Kₖ dyₖ

        # Compute the 2-nd posterior moment
        self.m2x_posterior = torch.bmm(self.m2y, torch.transpose(self.KG, 1, 2))
        self.m2x_posterior = self.m2x_prior - torch.bmm(self.KG, self.m2x_posterior) #Pₖ⁺ = Pₖ⁻ - Kₖ Pₖᵧ⁻ Kₖᵀ     Kₖ 即Sk

    #单步更新
    def Update(self, y):
        self.Predict()
        self.KGain()
        self.Innovation(y)
        self.Correct()

        return self.m1x_posterior, self.m2x_posterior

    #########################

    def UpdateJacobians(self, F, H):
        self.batched_F = F.to(self.device)
        self.batched_F_T = torch.transpose(F,1,2)
        self.batched_H = H.to(self.device)
        self.batched_H_T = torch.transpose(H,1,2)
    
    def Init_batched_sequence(self, m1x_0_batch, m2x_0_batch):

            self.m1x_0_batch = m1x_0_batch # [batch_size, m, 1] 每个序列的初始状态估计均值向量
            self.m2x_0_batch = m2x_0_batch # [batch_size, m, m] 每个序列的初始状态协方差矩阵

    ######################
    ### Generate Batch ###
    ######################
    def GenerateBatch(self, y):
        """
        input y: batch of observations [batch_size, n, T]
        """
        y = y.to(self.device)
        self.batch_size = y.shape[0] # batch size 从观测数据张量形状中提取批次大小
        T = y.shape[2] # sequence length (maximum length if randomLength=True) 从观测数据张量形状中提取序列长度

        # Pre allocate KG array
        self.KG_array = torch.zeros([self.batch_size,self.m,self.n,T]).to(self.device)
        self.i = 0 # Index for KG_array alocation

        # Allocate Array for 1st and 2nd order moments (use zero padding) 使用全零初始化所有位置，分配存储空间
        self.x = torch.zeros(self.batch_size, self.m, T).to(self.device)
        self.sigma = torch.zeros(self.batch_size, self.m, self.m, T).to(self.device)
            
        # Set 1st and 2nd order moments for t=0
        self.m1x_posterior = self.m1x_0_batch.to(self.device)
        self.m2x_posterior = self.m2x_0_batch.to(self.device)

        # Generate in a batched manner
        for t in range(0, T):
            yt = torch.unsqueeze(y[:, :, t],2)#在观测数据的第三个维度（时间维度）上提取当前时间步的数据，并在第二维后添加一个维度，使形状从[batch_size, n]变为[batch_size, n, 1]
            xt,sigmat = self.Update(yt)#调用Update方法执行EKF的单步更新，并接收返回的后验状态均值和协方差 x t   ; sigma t
            self.x[:, :, t] = torch.squeeze(xt,2)#将处理后的状态均值存储到预先分配的self.x数组的对应时间步位置
            self.sigma[:, :, :, t] = sigmat#将状态协方差存储到预先分配的self.sigma数组的对应时间步位置