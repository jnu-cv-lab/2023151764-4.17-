import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft2, fftshift, ifftshift
from scipy.ndimage import convolve
import matplotlib
from PIL import Image
import os

# 设置matplotlib参数
matplotlib.rcParams['font.size'] = 10
matplotlib.rcParams['figure.dpi'] = 100

def load_image(image_path, target_size=(512, 512)):
    """加载并预处理图像"""
    if not os.path.exists(image_path):
        # 如果没有提供图像，生成一个测试图像
        print(f"未找到图片 {image_path}，生成测试图像...")
        x = np.linspace(0, 4*np.pi, target_size[0])
        y = np.linspace(0, 4*np.pi, target_size[1])
        X, Y = np.meshgrid(x, y)
        test_image = np.sin(X) * np.cos(Y) + 0.5*np.random.randn(*target_size)
        test_image = (test_image - test_image.min()) / (test_image.max() - test_image.min()) * 255
        return test_image.astype(np.float32)
    
    img = Image.open(image_path).convert('L')  # 转为灰度
    img = img.resize(target_size)
    return np.array(img, dtype=np.float32)

def compute_gradient_magnitude(image, method='central'):
    """计算图像梯度幅度"""
    h, w = image.shape
    
    if method == 'central':
        # 中心差分
        grad_x = np.zeros_like(image)
        grad_y = np.zeros_like(image)
        
        # x方向梯度 (I(x+1,y) - I(x-1,y))/2
        grad_x[:, 1:-1] = (image[:, 2:] - image[:, :-2]) / 2.0
        # 边界处理
        grad_x[:, 0] = image[:, 1] - image[:, 0]
        grad_x[:, -1] = image[:, -1] - image[:, -2]
        
        # y方向梯度 (I(x,y+1) - I(x,y-1))/2
        grad_y[1:-1, :] = (image[2:, :] - image[:-2, :]) / 2.0
        # 边界处理
        grad_y[0, :] = image[1, :] - image[0, :]
        grad_y[-1, :] = image[-1, :] - image[-2, :]
        
    elif method == 'sobel':
        # Sobel算子
        sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
        sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
        grad_x = convolve(image, sobel_x, mode='reflect')
        grad_y = convolve(image, sobel_y, mode='reflect')
    
    # 计算梯度幅度
    grad_mag = np.sqrt(grad_x**2 + grad_y**2)
    return grad_mag, grad_x, grad_y

def fft_energy_analysis(block, energy_threshold=0.95):
    """
    对图像块进行FFT分析，找到包含指定能量比例的最高频率
    返回: 包含能量比例的最高频率索引、功率谱、频率坐标
    """
    h, w = block.shape
    
    # 计算FFT
    fft_block = fft2(block)
    fft_shifted = fftshift(fft_block)  # 零频移到中心
    
    # 计算功率谱
    power_spectrum = np.abs(fft_shifted)**2
    
    # 总能量
    total_energy = np.sum(power_spectrum)
    
    # 生成频率坐标 (从负频率到正频率)
    freq_y = np.fft.fftshift(np.fft.fftfreq(h, 1.0/h))
    freq_x = np.fft.fftshift(np.fft.fftfreq(w, 1.0/w))
    
    # 计算每个频率点的径向频率
    freq_grid_y, freq_grid_x = np.meshgrid(freq_y, freq_x, indexing='ij')
    radial_freq = np.sqrt(freq_grid_x**2 + freq_grid_y**2)
    
    # 将功率谱按径向频率排序
    freq_values = radial_freq.flatten()
    power_values = power_spectrum.flatten()
    
    # 按频率大小排序
    sort_idx = np.argsort(freq_values)
    sorted_freq = freq_values[sort_idx]
    sorted_power = power_values[sort_idx]
    
    # 计算累积能量
    cumulative_energy = np.cumsum(sorted_power)
    cumulative_energy_ratio = cumulative_energy / total_energy
    
    # 找到包含指定能量比例的最高频率
    target_idx = np.searchsorted(cumulative_energy_ratio, energy_threshold)
    
    if target_idx >= len(sorted_freq):
        target_idx = len(sorted_freq) - 1
    
    max_freq_fft = sorted_freq[target_idx]
    
    return max_freq_fft, power_spectrum, freq_x, freq_y

def gradient_method_analysis(block):
    """
    使用梯度近似法估计局部最高频率
    返回: 梯度法估计的最高频率、梯度幅度
    """
    h, w = block.shape
    
    # 计算梯度幅度
    grad_mag, grad_x, grad_y = compute_gradient_magnitude(block, method='central')
    
    # 计算E[|∇I|²] (平均梯度能量)
    E_grad_sq = np.mean(grad_mag**2)
    
    # 计算图像局部方差 Var(I)
    var_I = np.var(block)
    
    # 避免除零
    if var_I < 1e-10:
        return 0.0, grad_mag
    
    # 根据公式: E[|∇I|²] = 4π² * Var(I) * f_rms²
    # 所以 f_rms² = E[|∇I|²] / (4π² * Var(I))
    f_rms_sq = E_grad_sq / (4 * np.pi**2 * var_I)
    f_rms = np.sqrt(f_rms_sq)
    
    # 从f_rms估计最高频率
    # 假设功率谱是均匀的，最高频率 f_max ≈ √3 * f_rms
    f_max_grad = np.sqrt(3) * f_rms
    
    return f_max_grad, grad_mag

def process_image_blocks(image_path, block_size=32, energy_threshold=0.95):
    """主函数：处理图像分块，对比两种方法"""
    
    # 加载图像
    image = load_image(image_path)
    h, w = image.shape
    
    print(f"图像尺寸: {w} x {h}")
    print(f"分块大小: {block_size} x {block_size}")
    print(f"能量阈值: {energy_threshold*100:.1f}%")
    
    # 计算分块数量
    n_blocks_h = h // block_size
    n_blocks_w = w // block_size
    
    print(f"分块网格: {n_blocks_h} x {n_blocks_w} = {n_blocks_h*n_blocks_w} 个块")
    
    # 存储结果
    fft_freqs = []
    grad_freqs = []
    positions = []
    
    # 处理每个块
    for i in range(n_blocks_h):
        for j in range(n_blocks_w):
            # 提取块
            y_start = i * block_size
            y_end = (i + 1) * block_size
            x_start = j * block_size
            x_end = (j + 1) * block_size
            
            block = image[y_start:y_end, x_start:x_end]
            
            # 方法1: FFT方法
            max_freq_fft, power_spectrum, _, _ = fft_energy_analysis(block, energy_threshold)
            
            # 方法2: 梯度方法
            max_freq_grad, grad_mag = gradient_method_analysis(block)
            
            # 存储结果
            fft_freqs.append(max_freq_fft)
            grad_freqs.append(max_freq_grad)
            positions.append((i, j))
    
    # 转换为数组
    fft_freqs = np.array(fft_freqs)
    grad_freqs = np.array(grad_freqs)
    
    return fft_freqs, grad_freqs, positions, image, n_blocks_h, n_blocks_w

def plot_results(fft_freqs, grad_freqs, positions, image, n_blocks_h, n_blocks_w, block_size):
    """绘制对比结果图"""
    
    # 将频率结果重塑为网格
    fft_grid = np.zeros((n_blocks_h, n_blocks_w))
    grad_grid = np.zeros((n_blocks_h, n_blocks_w))
    
    for idx, (i, j) in enumerate(positions):
        fft_grid[i, j] = fft_freqs[idx]
        grad_grid[i, j] = grad_freqs[idx]
    
    # 创建可视化
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 1. 原始图像
    axes[0, 0].imshow(image, cmap='gray')
    axes[0, 0].set_title('原始图像')
    axes[0, 0].axis('off')
    
    # 2. 分块叠加在图像上
    axes[0, 1].imshow(image, cmap='gray')
    for i in range(n_blocks_h + 1):
        axes[0, 1].axhline(y=i*block_size, color='r', alpha=0.3, linewidth=0.5)
    for j in range(n_blocks_w + 1):
        axes[0, 1].axvline(x=j*block_size, color='r', alpha=0.3, linewidth=0.5)
    axes[0, 1].set_title(f'分块 ({block_size}x{block_size})')
    axes[0, 1].axis('off')
    
    # 3. FFT法得到的最高频率分布
    im1 = axes[0, 2].imshow(fft_grid, cmap='hot', aspect='auto')
    axes[0, 2].set_title('FFT法: 包含95%能量的最高频率')
    axes[0, 2].set_xlabel('X块索引')
    axes[0, 2].set_ylabel('Y块索引')
    plt.colorbar(im1, ax=axes[0, 2], label='频率')
    
    # 4. 梯度法得到的最高频率分布
    im2 = axes[1, 0].imshow(grad_grid, cmap='hot', aspect='auto')
    axes[1, 0].set_title('梯度近似法: 估计的最高频率')
    axes[1, 0].set_xlabel('X块索引')
    axes[1, 0].set_ylabel('Y块索引')
    plt.colorbar(im2, ax=axes[1, 0], label='频率')
    
    # 5. 两种方法对比散点图
    valid_idx = (fft_freqs > 0) & (grad_freqs > 0)
    if np.sum(valid_idx) > 0:
        axes[1, 1].scatter(grad_freqs[valid_idx], fft_freqs[valid_idx], alpha=0.5, s=20)
        # 绘制y=x参考线
        min_val = min(np.min(fft_freqs[valid_idx]), np.min(grad_freqs[valid_idx]))
        max_val = max(np.max(fft_freqs[valid_idx]), np.max(grad_freqs[valid_idx]))
        axes[1, 1].plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.5, label='y=x')
        
        # 计算相关系数
        correlation = np.corrcoef(grad_freqs[valid_idx], fft_freqs[valid_idx])[0, 1]
        axes[1, 1].text(0.05, 0.95, f'相关系数: {correlation:.3f}', 
                       transform=axes[1, 1].transAxes, fontsize=10,
                       verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
    axes[1, 1].set_xlabel('梯度法估计频率')
    axes[1, 1].set_ylabel('FFT法测量频率')
    axes[1, 1].set_title('两种方法对比')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # 6. 两种方法的频率差值分布
    if np.sum(valid_idx) > 0:
        freq_diff = fft_freqs[valid_idx] - grad_freqs[valid_idx]
        axes[1, 2].hist(freq_diff, bins=20, alpha=0.7, edgecolor='black')
        mean_diff = np.mean(freq_diff)
        std_diff = np.std(freq_diff)
        axes[1, 2].axvline(mean_diff, color='red', linestyle='--', label=f'均值: {mean_diff:.3f}')
        axes[1, 2].axvline(mean_diff + std_diff, color='orange', linestyle=':', alpha=0.7, label=f'±1标准差')
        axes[1, 2].axvline(mean_diff - std_diff, color='orange', linestyle=':', alpha=0.7)
        axes[1, 2].set_xlabel('频率差值 (FFT - 梯度)')
        axes[1, 2].set_ylabel('频数')
        axes[1, 2].set_title('频率差值分布')
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('frequency_analysis_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 打印统计信息
    print("\n" + "="*60)
    print("统计分析结果:")
    print("="*60)
    print(f"FFT法平均频率: {np.mean(fft_freqs[fft_freqs>0]):.3f}")
    print(f"梯度法平均频率: {np.mean(grad_freqs[grad_freqs>0]):.3f}")
    print(f"平均绝对差值: {np.mean(np.abs(fft_freqs[fft_freqs>0] - grad_freqs[fft_freqs>0])):.3f}")
    print(f"相对误差均值: {np.mean(np.abs(fft_freqs[fft_freqs>0] - grad_freqs[fft_freqs>0]) / (fft_freqs[fft_freqs>0] + 1e-10)):.3%}")
    
    if np.sum(valid_idx) > 0:
        correlation = np.corrcoef(grad_freqs[valid_idx], fft_freqs[valid_idx])[0, 1]
        print(f"两种方法相关系数: {correlation:.3f}")
        
        if correlation > 0.7:
            print("结论: 两种方法一致性较好")
        elif correlation > 0.4:
            print("结论: 两种方法有一定相关性")
        else:
            print("结论: 两种方法一致性较差")

def visualize_single_block_analysis(image_path, block_idx=0, block_size=32):
    """可视化单个图像块的分析过程"""
    # 加载图像
    image = load_image(image_path)
    h, w = image.shape
    
    n_blocks_h = h // block_size
    n_blocks_w = w // block_size
    
    # 选择指定块
    i = block_idx // n_blocks_w
    j = block_idx % n_blocks_w
    
    y_start = i * block_size
    y_end = (i + 1) * block_size
    x_start = j * block_size
    x_end = (j + 1) * block_size
    
    block = image[y_start:y_end, x_start:x_end]
    
    # 方法1: FFT分析
    max_freq_fft, power_spectrum, freq_x, freq_y = fft_energy_analysis(block, energy_threshold=0.95)
    
    # 方法2: 梯度分析
    max_freq_grad, grad_mag = gradient_method_analysis(block)
    
    # 创建可视化
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    
    # 1. 原始块
    axes[0, 0].imshow(block, cmap='gray')
    axes[0, 0].set_title(f'图像块 {block_idx} ({block_size}x{block_size})')
    axes[0, 0].axis('off')
    
    # 2. 梯度幅度
    axes[0, 1].imshow(grad_mag, cmap='hot')
    axes[0, 1].set_title(f'梯度幅度 (E[|∇I|²]={np.mean(grad_mag**2):.2f})')
    axes[0, 1].axis('off')
    
    # 3. 功率谱
    im = axes[0, 2].imshow(np.log1p(power_spectrum), cmap='hot', 
                          extent=[freq_x[0], freq_x[-1], freq_y[0], freq_y[-1]])
    axes[0, 2].set_title('功率谱 (对数尺度)')
    axes[0, 2].set_xlabel('水平频率')
    axes[0, 2].set_ylabel('垂直频率')
    plt.colorbar(im, ax=axes[0, 2])
    
    # 4. 径向能量累积
    h, w = block.shape
    freq_y = np.fft.fftshift(np.fft.fftfreq(h, 1.0/h))
    freq_x = np.fft.fftshift(np.fft.fftfreq(w, 1.0/w))
    freq_grid_y, freq_grid_x = np.meshgrid(freq_y, freq_x, indexing='ij')
    radial_freq = np.sqrt(freq_grid_x**2 + freq_grid_y**2)
    
    # 按径向频率分组计算累积能量
    max_r = np.max(radial_freq)
    radial_bins = np.linspace(0, max_r, 100)
    energy_in_bins = []
    
    for k in range(len(radial_bins)-1):
        mask = (radial_freq >= radial_bins[k]) & (radial_freq < radial_bins[k+1])
        energy_in_bins.append(np.sum(power_spectrum[mask]))
    
    energy_in_bins = np.array(energy_in_bins)
    cumulative_energy = np.cumsum(energy_in_bins)
    total_energy = np.sum(power_spectrum)
    cumulative_ratio = cumulative_energy / total_energy
    
    axes[1, 0].plot(radial_bins[1:], cumulative_ratio, 'b-', linewidth=2)
    axes[1, 0].axhline(y=0.95, color='r', linestyle='--', alpha=0.7, label='95%能量线')
    axes[1, 0].axvline(x=max_freq_fft, color='g', linestyle=':', linewidth=2, label=f'f_max_fft={max_freq_fft:.2f}')
    axes[1, 0].set_xlabel('径向频率')
    axes[1, 0].set_ylabel('累积能量比例')
    axes[1, 0].set_title('径向能量累积曲线')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 5. 两种方法对比
    bar_width = 0.4
    x_pos = [0, 1]
    methods = ['梯度法', 'FFT法']
    freq_values = [max_freq_grad, max_freq_fft]
    
    bars = axes[1, 1].bar(x_pos, freq_values, width=bar_width, color=['skyblue', 'lightgreen'])
    axes[1, 1].set_xticks(x_pos)
    axes[1, 1].set_xticklabels(methods)
    axes[1, 1].set_ylabel('估计的最高频率')
    axes[1, 1].set_title('两种方法对比')
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    # 在柱子上添加数值
    for bar, val in zip(bars, freq_values):
        axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                       f'{val:.2f}', ha='center', va='bottom')
    
    # 6. 公式展示
    axes[1, 2].axis('off')
    formula_text = (
        "梯度法公式:\n"
        r"$E[|\nabla I|^{2}] = 4\pi^{2} \cdot \mathrm{Var}(I) \cdot f_{rms}^{2}$" "\n\n"
        r"$f_{rms}^{2} = \frac{E[|\nabla I|^{2}]}{4\pi^{2} \cdot \mathrm{Var}(I)}$" "\n\n"
        r"假设均匀谱: $f_{max} = \sqrt{3} \cdot f_{rms}$" "\n\n"
        f"计算结果:" "\n"
        f"E[|∇I|²] = {np.mean(grad_mag**2):.2f}" "\n"
        f"Var(I) = {np.var(block):.2f}" "\n"
        f"f_rms = {np.sqrt(np.mean(grad_mag**2)/(4*np.pi**2*np.var(block))):.3f}" "\n"
        f"f_max_grad = {max_freq_grad:.3f}" "\n"
        f"f_max_fft = {max_freq_fft:.3f}"
    )
    axes[1, 2].text(0.1, 0.5, formula_text, fontsize=10, 
                   verticalalignment='center', transform=axes[1, 2].transAxes)
    
    plt.tight_layout()
    plt.savefig(f'single_block_analysis_{block_idx}.png', dpi=300, bbox_inches='tight')
    plt.show()

# 主程序
if __name__ == "__main__":
    # 可以修改这些参数
    IMAGE_PATH = "test_image.jpg"  # 替换为您的图片路径，或使用测试图像
    BLOCK_SIZE = 32  # 分块大小
    ENERGY_THRESHOLD = 0.95  # 能量阈值 (95%)
    
    print("开始图像分块频率分析...")
    print("="*60)
    
    # 处理图像
    fft_freqs, grad_freqs, positions, image, n_blocks_h, n_blocks_w = process_image_blocks(
        IMAGE_PATH, BLOCK_SIZE, ENERGY_THRESHOLD
    )
    
    # 绘制对比结果
    plot_results(fft_freqs, grad_freqs, positions, image, n_blocks_h, n_blocks_w, BLOCK_SIZE)
    
    # 可视化单个块的分析过程
    print("\n正在可视化单个图像块的分析过程...")
    visualize_single_block_analysis(IMAGE_PATH, block_idx=0, block_size=BLOCK_SIZE)
    
    print("\n" + "="*60)
    print("分析完成！结果已保存为图片文件:")
    print("1. frequency_analysis_comparison.png - 全局对比图")
    print("2. single_block_analysis_0.png - 单个块详细分析")
    print("="*60)