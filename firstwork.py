import numpy as np
import matplotlib.pyplot as plt
# --- 增加这行，用于绘制 3D 图像 ---
from mpl_toolkits.mplot3d import Axes3D

# --- 你的原始代码开始 (逻辑未变) ---
x_data = [1.0, 2.0, 3.0, 4.0, 5.0]  # y=2x+3
y_data = [5.0, 7.0, 9.0, 11.0, 13.0]


def forward(x, w, b):
    return x * w + b


def loss(x, y, w, b):
    y_pred = forward(x, w, b)
    return (y_pred - y) ** 2


w_list = []
b_list = []
mse_list = []

# 定义 w 和 b 的范围，方便绘图时复用
w_range = np.arange(0.0, 4.1, 0.1)  # 修正：使用 4.1 来包含 4.0
b_range = np.arange(0.0, 4.1, 0.1)  # 修正：使用 4.1 来包含 4.0

for w in w_range:
    # print(f'---正在计算 w ={w:.1f}---') # 注释掉，否则输出太多

    for b in b_range:  # 修正：你的代码是 np.arange(0.0,4.0,0.1)
        l_sum = 0
        for x_val, y_val in zip(x_data, y_data):
            y_pre_val = forward(x_val, w, b)
            loss_val = loss(x_val, y_val, w, b)
            l_sum += loss_val

            # --- 关键修正 (1) ---
            # 下面这两行 *必须* 移出 zip 循环
            # print(f'\t x:{x_val},y:{y_val},y_pred:{y_pre_val:.2f},loss:{loss_val:.2f}')
            # mse = l_sum/len(x_data) # 必须在 zip 循环结束后算
            # print(f'==>w={w:.1f}时，总体MSE={mse:.2f}\n') # 必须在 zip 循环结束后打印

        # --- 关键修正 (1) ---
        # mse 必须在 zip 循环结束后、b 循环内部计算
        mse = l_sum / len(x_data)
        # print(f'==>w={w:.1f}, b={b:.1f} 时，总体MSE={mse:.2f}\n') # (可选)

        # --- 关键修正 (2) ---
        # append 必须放在 b 循环内部, 才能保存 *所有* 的 (w, b, mse) 组合
        w_list.append(w)
        b_list.append(b)
        mse_list.append(mse)

    # --- 关键修正 (2) ---
    # 你的 append 代码原先在这里 (w 循环内, b 循环外)，
    # 这会导致只保存 b=3.9 的数据，无法绘制三维曲面
    # w_list.append(w)
    # b_list.append(b)
    # mse_list.append(mse)

# --- 你的原始代码结束 ---


# vvvvvvvvvvvvvvvv  【以下是新增的 3D 绘图代码】  vvvvvvvvvvvvvvvv

print("数据计算完毕，开始准备绘图...")

# 1. 准备数据网格 (Meshgrid)
#    绘图函数需要 w 和 b 以"网格"形式存在
#    W, B 将是二维数组 (矩阵)
W, B = np.meshgrid(w_range, b_range)

# 2. 重塑 MSE 数据
#    我们计算得到的 mse_list 是一维长列表 (1681个元素)
#    需要把它变成和 W、B 形状相同的二维矩阵 (41x41)
#    np.array(mse_list) 先将其转为 numpy 数组
#    .reshape(len(w_range), len(b_range)) 将其重塑
#    注意: shape 的顺序 (w, b) 必须和你循环的内外顺序匹配
MSE = np.array(mse_list).reshape(len(w_range), len(b_range))

# 3. 创建 3D 图形
fig = plt.figure(figsize=(12, 8))  # 创建一个图形窗口
ax = fig.add_subplot(111, projection='3d')  # 添加一个三维坐标系

# 4. 绘制 3D 曲面
#    W, B, MSE 分别是 X, Y, Z 轴的数据
#    cmap='viridis' 是一个流行的配色方案 (深色代表低, 亮色代表高)
surf = ax.plot_surface(W, B, MSE, cmap='viridis', edgecolor='none', alpha=0.8)

# 5. 添加坐标轴标签和标题
ax.set_xlabel('Weight (w)')
ax.set_ylabel('Bias (b)')
ax.set_zlabel('Cost (MSE)')
ax.set_title('Cost Function Surface (MSE vs. w and b)')

# 6. (可选) 添加颜色条
fig.colorbar(surf, shrink=0.5, aspect=5, label='MSE Value')

# 7. (可选) 找到并标记最低点
#    我们知道 y=2x+3 是答案, 所以 w=2, b=3 是最低点
#    我们可以在图上标记出来
min_w_val = 2.0
min_b_val = 3.0
# 计算在 w=2, b=3 时的 MSE
min_mse_val = 0.0  # (因为数据是完美的 y=2x+3)
ax.scatter(min_w_val, min_b_val, min_mse_val, color='red', s=100, label=f'True Minimum at w=2.0, b=3.0')
ax.legend()  # 显示图例

# 8. (可选) 调整视角
# ax.view_init(elev=30, azim=120) # elev 调整仰角, azim 调整方位角

# 9. 显示图像
plt.show()

# ^^^^^^^^^^^^^^^^  【新增代码结束】  ^^^^^^^^^^^^^^^^