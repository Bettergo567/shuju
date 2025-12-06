import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.cuda.amp import autocast, GradScaler
import time
import os

# 设置随机种子保证结果大致可复现
torch.manual_seed(42)

def get_dataloader(batch_size, num_workers, pin_memory):
    """
    构建数据加载器
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    # 下载并加载 CIFAR-10 训练集
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True,
                                            download=True, transform=transform)
    
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size,
                                              shuffle=True, num_workers=num_workers,
                                              pin_memory=pin_memory)
    return trainloader

def run_training(mode_name, batch_size, num_workers, pin_memory, use_amp):
    """
    执行一个 Epoch 的训练并计时
    """
    print(f"\n--- 开始运行: {mode_name} ---")
    print(f"配置: Batch={batch_size}, Workers={num_workers}, Pin_Mem={pin_memory}, AMP={use_amp}")
    
    # 检查 GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == 'cpu':
        print("警告: 未检测到 GPU，优化效果将不明显！")

    # 准备数据
    trainloader = get_dataloader(batch_size, num_workers, pin_memory)
    
    # 定义简单的 ResNet18 模型
    model = torchvision.models.resnet18(num_classes=10).to(device)
    model.train()
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    scaler = GradScaler(enabled=use_amp) # 混合精度缩放器

    # 预热 (Warm-up): 避免第一次加载模型的初始化时间影响计时
    # 这里不做真正的预热，直接开始计时，但会忽略打印过程中的损耗
    
    start_time = time.time()
    total_images = 0
    
    for i, (inputs, labels) in enumerate(trainloader):
        # 数据移动到 GPU
        # non_blocking=True 配合 pin_memory 使用效果最佳
        inputs, labels = inputs.to(device, non_blocking=pin_memory), labels.to(device, non_blocking=pin_memory)

        optimizer.zero_grad()

        # 前向传播 (开启或关闭混合精度)
        with autocast(enabled=use_amp):
            outputs = model(inputs)
            loss = criterion(outputs, labels)

        # 反向传播
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_images += labels.size(0)
        
        # 简单进度打印
        if i % 50 == 0:
            print(f"\r处理 Batch {i}/{len(trainloader)}...", end="")

    torch.cuda.synchronize() # 等待 GPU 所有任务完成，保证计时准确
    end_time = time.time()
    duration = end_time - start_time
    throughput = total_images / duration
    
    print(f"\n{mode_name} 完成!")
    print(f"耗时: {duration:.2f} 秒")
    print(f"吞吐量: {throughput:.2f} 图片/秒")
    
    return duration, throughput

if __name__ == '__main__':
    # 1. 基准组 (Baseline): 单进程，无锁页，无混合精度，小 Batch
    t_base, fps_base = run_training(
        mode_name="基准组 (Baseline)",
        batch_size=64,
        num_workers=0,      # 瓶颈：主进程加载
        pin_memory=False,   # 瓶颈：普通分页内存
        use_amp=False       # 瓶颈：FP32 全精度
    )

    # 2. 优化组 (Optimized): 多进程，锁页内存，混合精度，大 Batch
    # 注意：num_workers 设置通常取决于你的 CPU 核心数，设置为 2-4 是保守且通用的选择
    t_opt, fps_opt = run_training(
        mode_name="优化组 (Optimized)",
        batch_size=128,     # 优化：更大的 Batch 填充 GPU
        num_workers=4,      # 优化：多进程预取
        pin_memory=True,    # 优化：锁页内存加速传输
        use_amp=True        # 优化：FP16 混合精度计算
    )

    # 3. 结果汇总
    print("\n" + "="*30)
    print("实验结果汇总")
    print("="*30)
    print(f"基准耗时: {t_base:.2f}s | 吞吐量: {fps_base:.0f} img/s")
    print(f"优化耗时: {t_opt:.2f}s  | 吞吐量: {fps_opt:.0f} img/s")
    print(f"性能提升: {fps_opt / fps_base:.2f} 倍 (Speedup)")
    print("="*30)