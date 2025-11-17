import torch

x_data=torch.tensor([1.0,2.0,3.0])
y_data=torch.tensor([8.0,14.0,22.0])

w1=torch.tensor([1.0],requires_grad=True)
w2=torch.tensor([1.0],requires_grad=True)
b=torch.tensor([1.0],requires_grad=True)

def forward(x):
    return w1*(x**2)+w2*x+b

def loss(y_pred,y):
    return (y_pred-y)**2

learning_rate=0.01

n_epochs=50000

print(f"---预测前预测(x=4)---")
print(f"y_hat=27")
print(f"预测值：{forward(4.0).item():.4f}")

for epoch in range(n_epochs):#最大9999
    total_loss=0
    for x,y in zip(x_data,y_data):
        y_pred=forward(x)
        l=loss(y_pred,y)
        total_loss+=l.item()
        l.backward()
    with torch.no_grad():
        w1-=learning_rate*(w1.grad/len(x_data))
        w2-=learning_rate*(w2.grad/len(x_data))
        b-=learning_rate*(b.grad/len(x_data))
    w1.grad.zero_()
    w2.grad.zero_()
    b.grad.zero_()
    if(epoch+1)%1000==0:
        avg_loss=total_loss/len(x_data)
        print(f"Epoch {epoch+1}/{n_epochs}平均损失为{avg_loss:.4f}")

print(f"预测值：{forward(4.0).item():.2f}(理想值为27)")
print(f"----最中学到的参数---")
print(f"w1 = {w1.item():.2f}(理想值为1)")
print(f"w2={w2.item():.2f}(理想值为3)")
print(f"b={b.item():.2f}(理想值为4)")

