import torch.nn as nn
import torch
import time
from Filters.EKF import ExtendedKalmanFilter

#该文件实现了对EKF算法的批处理测试、误差评估和结果统计功能
#负责整个测试流程，用于评估EKF算法在特定系统模型和数据集上的性能
def EKFTest(args, SysModel, test_input, test_target, allStates=True,\
    randomInit = False,test_init=None, test_lengthMask=None):
    #初始化阶段
    # Number of test samples
    N_T = test_target.size()[0]
    # LOSS
    loss_fn = nn.MSELoss(reduction='mean')#nn.MSELoss ，即均方误差损失函数  reduction='mean' 表示计算所有元素的平均损失值
    # MSE [Linear]
    MSE_EKF_linear_arr = torch.zeros(N_T)#形状为[args.N_T]的全零张量用于后续循环为每个序列计算存储MSE
    # Allocate empty tensor for output
    EKF_out = torch.zeros([N_T, SysModel.m, test_input.size()[2]]) # N_T x m x T
    KG_array = torch.zeros([N_T, SysModel.m, SysModel.n, test_input.size()[2]]) # N_T x m x n x T  ；时间序列长度 T（从测试输入数据的形状中获取）
    
    #状态掩码设置
    if not allStates: #当不需要计算所有状态分量的误差时，创建一个掩码来选择特定状态
        loc = torch.tensor([True,False,False]) # for position only
        if SysModel.m == 2: 
            loc = torch.tensor([True,False]) # for position only

    #EKF初始化与向前传播
    start = time.time()
    EKF = ExtendedKalmanFilter(SysModel, args)
    # Init and Forward Computation   
    if(randomInit): #根据 randomInit 布尔变量的值选择不同的初始化策略：
        EKF.Init_batched_sequence(test_init, SysModel.m2x_0.view(1,SysModel.m,SysModel.m).expand(N_T,-1,-1)) #使用 test_init 作为初始状态均值  
    else: #系统模型预定义的 SysModel.m1x_0 作为初始状态均值
        EKF.Init_batched_sequence(SysModel.m1x_0.view(1,SysModel.m,1).expand(N_T,-1,-1), SysModel.m2x_0.view(1,SysModel.m,SysModel.m).expand(N_T,-1,-1))           
    EKF.GenerateBatch(test_input)#执行批量卡尔曼滤波计算，处理输入的观测序列
     
    end = time.time()
    t = end - start

    #获取EKF输出和卡尔曼增益
    KG_array = EKF.KG_array
    EKF_out = EKF.x

    # MSE loss
    for j in range(N_T):# cannot use batch due to different length and std computation   计算每个测试样本的均方误差(MSE) ，并将结果存储在预分配的 MSE_EKF_linear_arr 数组中
        if(allStates):
            if args.randomLength:
                MSE_EKF_linear_arr[j] = loss_fn(EKF.x[j,:,test_lengthMask[j]], test_target[j,:,test_lengthMask[j]]).item()
            else:      
                MSE_EKF_linear_arr[j] = loss_fn(EKF.x[j,:,:], test_target[j,:,:]).item()
        else: # mask on state
            if args.randomLength:
                MSE_EKF_linear_arr[j] = loss_fn(EKF.x[j,loc,test_lengthMask[j]], test_target[j,loc,test_lengthMask[j]]).item()
            else:           
                MSE_EKF_linear_arr[j] = loss_fn(EKF.x[j,loc,:], test_target[j,loc,:]).item()
# 支持多种测试配置：
# - 全部状态或部分状态的误差评估
# - 固定长度或随机长度的测试序列
# - 适应不同系统模型（通过索引适配不同维度m和n）

    #计算统计指标并输出
    MSE_EKF_linear_avg = torch.mean(MSE_EKF_linear_arr)#得到平均MSE损失
    MSE_EKF_dB_avg = 10 * torch.log10(MSE_EKF_linear_avg)#将平均MSE损失转换为分贝单位

    # Standard deviation
    MSE_EKF_linear_std = torch.std(MSE_EKF_linear_arr, unbiased=True)#计算均方误差(MSE)的无偏标准差

    # Confidence interval
    EKF_std_dB = 10 * torch.log10(MSE_EKF_linear_std + MSE_EKF_linear_avg) - MSE_EKF_dB_avg#计算均方误差(MSE)的无偏标准差的分贝单位
    
    print("Extended Kalman Filter - MSE LOSS:", MSE_EKF_dB_avg, "[dB]")
    print("Extended Kalman Filter - STD:", EKF_std_dB, "[dB]")
    # Print Run Time
    print("Inference Time:", t)

    return [MSE_EKF_linear_arr, MSE_EKF_linear_avg, MSE_EKF_dB_avg, KG_array, EKF_out]
    #返回均方误差(MSE)的线性数组、平均MSE损失、平均MSE损失的分贝单位、卡尔曼增益数组和EKF输出


