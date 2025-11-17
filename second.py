import torch

# --- 1. 准备数据 ---
# 目标：y =x^^2+3x+4  (即 w1=1, w2=3, b=4)
x_data = torch.tensor([1.0, 2.0, 3.0])
y_data = torch.tensor([8.0, 14.0, 22.0])

# --- 2. 初始化参数 ---
w1 = torch.tensor([1.0], requires_grad=True)
w2 = torch.tensor([1.0], requires_grad=True)
b = torch.tensor([1.0], requires_grad=True)

# --- 3. 定义模型和损失函数 ---
def forward(x):
    """y_hat = w1*x^2 + w2*x + b"""
    return w1 * (x**2) + w2 * x + b

def loss(y_pred, y):
    """(y_pred - y)^2"""
    return (y_pred - y) ** 2

# --- 4. 超参数 (Hyperparameters) ---
# 【【【修正点 1】】】
# 学习率从 0.01 调低到 0.001，因为 x^2 导致的梯度很大
learning_rate = 0.01

# 【【【修正点 2】】】
# 训练次数从 100 增加到 10000，因为学习率降低了，需要更多次迭代
n_epochs = 100000

print(f"--- 训练前预测 (x=4) ---")
print(f"y_hat = 1*(4^2) + 1*4 + 1 = 21.0")
print(f"预测值: {forward(4.0).item():.4f}\n")

# --- 5. 开始训练循环 ---
for epoch in range(n_epochs):
    
    # 我们要计算整个数据集的“总损失”，而不是一个一个算
    total_loss = 0
    
    # 遍历所有数据
    for x, y in zip(x_data, y_data):
        # 1. 正向传播
        y_pred = forward(x)
        # 2. 计算损失
        l = loss(y_pred, y)
        total_loss += l.item() # 累加 loss 的"纯数字"
        
        # 3. 反向传播：计算梯度
        l.backward()
    
    # 【【【重要优化】】】
    # 我们在 "for x, y" 循环 *内部* 累积梯度
    # 在循环 *外部* (处理完所有数据后) 才更新权重
    # 这叫 "Batch Gradient Descent" (批量梯度下降)，比你之前的 SGD 更稳定
    
    # 4. 更新权重 (使用 torch.no_grad() 是现代、安全的做法)
    with torch.no_grad():
        # w1.grad 里现在存的是 x=1, x=2, x=3 三个数据点的“梯度之和”
        # 我们除以 3 (数据点个数) 来取个平均，更稳定
        w1 -= learning_rate * (w1.grad / len(x_data))
        w2 -= learning_rate * (w2.grad / len(x_data))
        b -= learning_rate * (b.grad / len(x_data))

        # 5. 清空梯度：
        # 在更新完毕后，清空“背包”，为下一个 epoch 做准备
        w1.grad.zero_()
        w2.grad.zero_()
        b.grad.zero_()
        
    # 【【【修正点 3】】】
    # 不要每一步都打印，只在特定 epoch 打印摘要
    if (epoch + 1) % 10000 == 0:
        avg_loss = total_loss / len(x_data)
        print(f"[Epoch {epoch + 1:5d}/{n_epochs}] 平均损失: {avg_loss:.6f}")

# --- 6. 训练后预测 ---
print(f"\n--- 训练后预测 (x=4) ---")
# 理想值: w1=0, w2=2, b=0  => y_hat = 0*16 + 2*4 + 0 = 8.0
print(f"预测值: {forward(4.0).item():.4f}")
print(f"--- 最终学到的参数 ---")
print(f"w1 = {w1.item():.4f} (理想值 ≈ 1.0)")
print(f"w2 = {w2.item():.4f} (理想值 ≈ 3.0)")
print(f"b  = {b.item():.4f} (理想值 ≈ 4.0)")



