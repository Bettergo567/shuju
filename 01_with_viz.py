import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.cuda.amp import autocast, GradScaler
import time
import os
import matplotlib
matplotlib.use('Agg')  # 无头模式，不需要显示窗口
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime

# 设置随机种子保证结果大致可复现
torch.manual_seed(42)

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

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

def create_visualizations(t_base, fps_base, t_opt, fps_opt, output_dir='./visualization_results'):
    """
    创建可视化图表，对比优化前后的性能
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 设置全局字体大小
    plt.rcParams.update({'font.size': 12})
    
    # 1. 训练耗时对比柱状图
    fig, ax = plt.subplots(figsize=(10, 6))
    categories = ['Baseline', 'Optimized']
    times = [t_base, t_opt]
    colors = ['#ff6b6b', '#51cf66']
    
    bars = ax.bar(categories, times, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax.set_ylabel('Training Time (seconds)', fontsize=14, fontweight='bold')
    ax.set_title('Training Time Comparison: Baseline vs Optimized', fontsize=16, fontweight='bold', pad=20)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # 在柱子上添加数值标签
    for i, (bar, val) in enumerate(zip(bars, times)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.2f}s',
                ha='center', va='bottom', fontsize=13, fontweight='bold')
    
    # 添加改进百分比
    improvement_pct = (t_base - t_opt) / t_base * 100
    ax.text(0.5, max(times) * 0.5, f'Time Reduced: {improvement_pct:.1f}%',
            ha='center', fontsize=14, bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5),
            transform=ax.transData)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/training_time_comparison_{timestamp}.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ 保存: training_time_comparison_{timestamp}.png")
    
    # 2. 吞吐量对比柱状图
    fig, ax = plt.subplots(figsize=(10, 6))
    throughputs = [fps_base, fps_opt]
    colors = ['#ff6b6b', '#51cf66']
    
    bars = ax.bar(categories, throughputs, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax.set_ylabel('Throughput (images/second)', fontsize=14, fontweight='bold')
    ax.set_title('Throughput Comparison: Baseline vs Optimized', fontsize=16, fontweight='bold', pad=20)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # 在柱子上添加数值标签
    for bar, val in zip(bars, throughputs):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.0f} img/s',
                ha='center', va='bottom', fontsize=13, fontweight='bold')
    
    # 添加加速比
    speedup = fps_opt / fps_base
    ax.text(0.5, max(throughputs) * 0.5, f'{speedup:.2f}x Speedup',
            ha='center', fontsize=14, bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5),
            transform=ax.transData)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/throughput_comparison_{timestamp}.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ 保存: throughput_comparison_{timestamp}.png")
    
    # 3. 综合对比图（2x2子图）
    fig = plt.figure(figsize=(16, 12))
    
    # 子图1: 耗时对比
    ax1 = plt.subplot(2, 2, 1)
    bars1 = ax1.bar(categories, times, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('Time (seconds)', fontsize=12, fontweight='bold')
    ax1.set_title('Training Time', fontsize=14, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    for bar, val in zip(bars1, times):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.2f}s', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # 子图2: 吞吐量对比
    ax2 = plt.subplot(2, 2, 2)
    bars2 = ax2.bar(categories, throughputs, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax2.set_ylabel('Throughput (img/s)', fontsize=12, fontweight='bold')
    ax2.set_title('Throughput', fontsize=14, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    for bar, val in zip(bars2, throughputs):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.0f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # 子图3: 性能提升倍数
    ax3 = plt.subplot(2, 2, 3)
    metrics = ['Speedup']
    speedup_val = [speedup]
    bars3 = ax3.bar(metrics, speedup_val, color='#4dabf7', alpha=0.8, 
                    edgecolor='black', linewidth=1.5, width=0.5)
    ax3.set_ylabel('Speedup Factor', fontsize=12, fontweight='bold')
    ax3.set_title('Overall Performance Improvement', fontsize=14, fontweight='bold')
    ax3.axhline(y=1, color='red', linestyle='--', linewidth=2, label='Baseline (1x)')
    ax3.grid(axis='y', alpha=0.3, linestyle='--')
    ax3.legend()
    for bar, val in zip(bars3, speedup_val):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.2f}x', ha='center', va='bottom', fontsize=13, fontweight='bold')
    
    # 子图4: 配置对比表格
    ax4 = plt.subplot(2, 2, 4)
    ax4.axis('off')
    
    config_data = [
        ['Configuration', 'Baseline', 'Optimized'],
        ['Batch Size', '64', '128'],
        ['Num Workers', '0', '4'],
        ['Pin Memory', 'False', 'True'],
        ['Mixed Precision', 'False', 'True'],
        ['', '', ''],
        ['Results', '', ''],
        ['Training Time', f'{t_base:.2f}s', f'{t_opt:.2f}s'],
        ['Throughput', f'{fps_base:.0f} img/s', f'{fps_opt:.0f} img/s'],
        ['Speedup', '1.00x', f'{speedup:.2f}x']
    ]
    
    table = ax4.table(cellText=config_data, cellLoc='center', loc='center',
                      colWidths=[0.4, 0.3, 0.3])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2.5)
    
    # 设置表格样式
    for i in range(len(config_data)):
        for j in range(len(config_data[0])):
            cell = table[(i, j)]
            if i == 0 or i == 6:  # 标题行
                cell.set_facecolor('#4dabf7')
                cell.set_text_props(weight='bold', color='white')
            elif i == 5:  # 空行
                cell.set_facecolor('#f8f9fa')
            elif j == 0:  # 第一列
                cell.set_facecolor('#e9ecef')
                cell.set_text_props(weight='bold')
            else:
                if j == 1:
                    cell.set_facecolor('#ffe0e0')
                else:
                    cell.set_facecolor('#e0ffe0')
    
    plt.suptitle('Comprehensive Performance Analysis: Baseline vs Optimized', 
                 fontsize=18, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(f'{output_dir}/comprehensive_comparison_{timestamp}.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ 保存: comprehensive_comparison_{timestamp}.png")
    
    # 4. 创建性能指标雷达图
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    # 归一化指标（相对于baseline）
    categories_radar = ['Throughput\nImprovement', 'Time\nReduction', 
                        'Overall\nSpeedup', 'Efficiency\nGain']
    
    baseline_normalized = [1.0, 1.0, 1.0, 1.0]
    optimized_normalized = [
        fps_opt / fps_base,
        t_base / t_opt,
        fps_opt / fps_base,
        (fps_opt / fps_base + t_base / t_opt) / 2
    ]
    
    angles = np.linspace(0, 2 * np.pi, len(categories_radar), endpoint=False).tolist()
    baseline_normalized += baseline_normalized[:1]
    optimized_normalized += optimized_normalized[:1]
    angles += angles[:1]
    
    ax.plot(angles, baseline_normalized, 'o-', linewidth=2, label='Baseline', color='#ff6b6b')
    ax.fill(angles, baseline_normalized, alpha=0.25, color='#ff6b6b')
    ax.plot(angles, optimized_normalized, 'o-', linewidth=2, label='Optimized', color='#51cf66')
    ax.fill(angles, optimized_normalized, alpha=0.25, color='#51cf66')
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories_radar, fontsize=11, fontweight='bold')
    ax.set_ylim(0, max(optimized_normalized) * 1.1)
    ax.set_title('Performance Metrics Radar Chart', fontsize=16, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=12)
    ax.grid(True)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/performance_radar_{timestamp}.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ 保存: performance_radar_{timestamp}.png")
    
    # 5. 生成文本报告
    report_path = f'{output_dir}/performance_report_{timestamp}.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write("PyTorch Training Performance Analysis Report\n")
        f.write("="*60 + "\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("BASELINE CONFIGURATION:\n")
        f.write("-" * 40 + "\n")
        f.write("  Batch Size:       64\n")
        f.write("  Num Workers:      0\n")
        f.write("  Pin Memory:       False\n")
        f.write("  Mixed Precision:  False (FP32)\n\n")
        
        f.write("OPTIMIZED CONFIGURATION:\n")
        f.write("-" * 40 + "\n")
        f.write("  Batch Size:       128\n")
        f.write("  Num Workers:      4\n")
        f.write("  Pin Memory:       True\n")
        f.write("  Mixed Precision:  True (FP16)\n\n")
        
        f.write("PERFORMANCE RESULTS:\n")
        f.write("-" * 40 + "\n")
        f.write(f"  Baseline Time:     {t_base:.2f} seconds\n")
        f.write(f"  Optimized Time:    {t_opt:.2f} seconds\n")
        f.write(f"  Time Reduction:    {improvement_pct:.1f}%\n\n")
        f.write(f"  Baseline Throughput:   {fps_base:.0f} images/second\n")
        f.write(f"  Optimized Throughput:  {fps_opt:.0f} images/second\n")
        f.write(f"  Overall Speedup:       {speedup:.2f}x\n\n")
        
        f.write("KEY OPTIMIZATIONS:\n")
        f.write("-" * 40 + "\n")
        f.write("  1. Increased batch size for better GPU utilization\n")
        f.write("  2. Multi-process data loading (num_workers=4)\n")
        f.write("  3. Pinned memory for faster CPU-GPU transfer\n")
        f.write("  4. Mixed precision training (FP16) for speedup\n\n")
        
        f.write("="*60 + "\n")
    
    print(f"✓ 保存: performance_report_{timestamp}.txt")
    print(f"\n所有可视化结果已保存到目录: {output_dir}/")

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
    
    # 4. 生成可视化
    print("\n" + "="*30)
    print("生成可视化图表...")
    print("="*30)
    create_visualizations(t_base, fps_base, t_opt, fps_opt)
