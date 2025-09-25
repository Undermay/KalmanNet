import torch
import torch.nn as nn
import time
from Filters.Linear_KF import KalmanFilter

#可配置的卡尔曼滤波器测试框架
def KFTest(args, SysModel, test_input, test_target, allStates=True,\
     randomInit = False, test_init=None, test_lengthMask=None):

    # LOSS
    loss_fn = nn.MSELoss(reduction='mean')#nn.MSELoss ，即均方误差损失函数  reduction='mean' 表示计算所有元素的平均损失值

    # MSE [Linear]
    MSE_KF_linear_arr = torch.zeros(args.N_T) #形状为[args.N_T]的全零张量用于后续循环为每个序列计算存储MSE
    # allocate memory for KF output
    KF_out = torch.zeros(args.N_T, SysModel.m, args.T_test) #预分配内存
    if not allStates: #当不需要计算所有状态分量的误差时，创建一个掩码来选择特定状态
        loc = torch.tensor([True,False,False]) #默认创建一个三元素掩码 [True,False,False] ，只选择第一个状态分量（位置）
        if SysModel.m == 2: 
            loc = torch.tensor([True,False]) # m==2 使用两元素掩码 [True,False]

    #实例化KF并向前计算
    start = time.time()#记录卡尔曼滤波器实例化和前向计算的开始时间

    KF = KalmanFilter(SysModel, args)#创建kalman实例，通过构造函数将系统模型和配置参数传入滤波器
    # Init and Forward Computation 
    if(randomInit):
        KF.Init_batched_sequence(test_init, SysModel.m2x_0.view(1,SysModel.m,SysModel.m).expand(args.N_T,-1,-1))        
    else:#使用系统模型预定义的初始状态 SysModel.m1x_0作为状态均值
        KF.Init_batched_sequence(SysModel.m1x_0.view(1,SysModel.m,1).expand(args.N_T,-1,-1), SysModel.m2x_0.view(1,SysModel.m,SysModel.m).expand(args.N_T,-1,-1))           
    KF.GenerateBatch(test_input)#执行批量卡尔曼滤波计算，处理输入的观测序列
    
    #计算执行时间并获取输出
    end = time.time()
    t = end - start
    KF_out = KF.x #KF.x 是卡尔曼滤波器实例中存储批处理状态估计结果的核心数据结构

    # MSE loss 计算卡尔曼滤波器输出结果与真实目标数据之间的均方误差(MSE)损失 ，并将结果存储在 MSE_KF_linear_arr 数组中
    # 对卡尔曼滤波器输出结果的灵活评估。它支持计算所有状态分量或特定状态分量的MSE，同时能够处理固定长度和随机长度的测试序列，为全面评估滤波器性能提供了基础
    for j in range(args.N_T):# cannot use batch due to different length and std computation   
        if(allStates): #是否计算所有状态分量的MSE
            if args.randomLength:
                MSE_KF_linear_arr[j] = loss_fn(KF.x[j,:,test_lengthMask[j]], test_target[j,:,test_lengthMask[j]]).item()#使用 test_lengthMask[j] 过滤出有效时间步，计算随机长度序列的MSE
            else:      
                MSE_KF_linear_arr[j] = loss_fn(KF.x[j,:,:], test_target[j,:,:]).item()#计算完整长度序列的MSE
        else: # mask on state
            if args.randomLength:
                MSE_KF_linear_arr[j] = loss_fn(KF.x[j,loc,test_lengthMask[j]], test_target[j,loc,test_lengthMask[j]]).item()#使用 test_lengthMask[j] 过滤有效时间步，同时使用 loc 选择特定状态分量
            else:           
                MSE_KF_linear_arr[j] = loss_fn(KF.x[j,loc,:], test_target[j,loc,:]).item()#使用 loc 选择特定状态分量，计算完整长度序列的MSE

    MSE_KF_linear_avg = torch.mean(MSE_KF_linear_arr)#计算 MSE_KF_linear_arr 数组的平均值，得到平均MSE损失
    MSE_KF_dB_avg = 10 * torch.log10(MSE_KF_linear_avg)#将平均MSE损失转换为分贝单位，用于更直观地评估滤波器性能

    # Standard deviation
    MSE_KF_linear_std = torch.std(MSE_KF_linear_arr, unbiased=True)#std() 函数计算标准差， unbiased=True 表示使用无偏估计

    # Confidence interval
    KF_std_dB = 10 * torch.log10(MSE_KF_linear_std + MSE_KF_linear_avg) - MSE_KF_dB_avg#计算置信区间，先计算平均MSE加上标准差的值，转换为dB后，再减去平均MSE的dB值

    print("Kalman Filter - MSE LOSS:", MSE_KF_dB_avg, "[dB]")
    print("Kalman Filter - STD:", KF_std_dB, "[dB]")
    # Print Run Time
    print("Inference Time:", t)
    return [MSE_KF_linear_arr, MSE_KF_linear_avg, MSE_KF_dB_avg, KF_out] #返回的数据包括原始MSE数组、平均MSE（线性和dB单位）以及完整的状态估计输出



