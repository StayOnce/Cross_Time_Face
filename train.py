import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
import json

# 数据准备
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.2),  # 增强色彩扰动
    transforms.RandomRotation(15),  # 扩大旋转范围，覆盖更多非正脸角度
    transforms.RandomAffine(degrees=0, translate=(0.15, 0.15)),  # 随机平移，模拟非中心人脸
    transforms.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 2.0)),  # 高斯模糊，模拟低清场景
    transforms.ToTensor(),  # ToTensor移到最后（避免增强操作报错）
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 1.0)),  # 匹配训练集的模糊特征
    transforms.ToTensor(),
])

train_dataset = datasets.ImageFolder("dataset/human/train", transform=train_transform)
test_dataset = datasets.ImageFolder("dataset/human/test", transform=test_transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32)

from model import ResNet50Backbone

# ArcFace 损失
class ArcFaceLoss(nn.Module):
    def __init__(self, s=35.0, m=0.3):
        super().__init__()
        self.s = s
        self.m = m

    def forward(self, logits, labels):
        one_hot = F.one_hot(labels, num_classes=logits.size(1)).float()
        logits = logits * (1 - one_hot) + (logits - self.m) * one_hot
        return F.cross_entropy(self.s * logits, labels)

# 训练
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

num_classes = len(train_dataset.classes)
model = ResNet50Backbone(num_classes).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=5e-5, weight_decay=1e-4)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30, eta_min=1e-6)   #新增

criterion = ArcFaceLoss()

#初始化最佳指标
best_rank1 = 0.0  # 记录最佳Rank-1
save_path = "best_model.pth"  # 保存路径

# 初始化损失记录
loss_history = []

for epoch in range(30):
    model.train()
    total_loss = 0

    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        embedding, logits = model(imgs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    loss_history.append(total_loss)  # 记录每个 epoch 的总损失
    scheduler.step()  # 每个epoch更新学习率 新增
    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

    #每个epoch计算Rank-1并保存最佳模型
    model.eval()
    with torch.no_grad():
        # 快速计算当前Rank-1
        # 提取train特征（仅首次epoch计算，避免重复）
        if epoch == 0:
            global train_embeddings, train_labels, center_embeddings, center_labels
            train_embeddings = []
            train_labels = []
            for imgs, labels in train_loader:
                imgs = imgs.to(device)
                emb, _ = model(imgs)
                emb = F.normalize(emb, dim=1)
                train_embeddings.append(emb.cpu())
                train_labels.append(labels)
            train_embeddings = torch.cat(train_embeddings)
            train_labels = torch.cat(train_labels)

            # 计算中心向量
            unique_labels = torch.unique(train_labels)
            center_embeddings = []
            center_labels = []
            for label in unique_labels:
                idx = train_labels == label
                center = train_embeddings[idx].mean(dim=0)
                center = F.normalize(center, dim=0)
                center_embeddings.append(center)
                center_labels.append(label)
            center_embeddings = torch.stack(center_embeddings)
            center_labels = torch.tensor(center_labels)

        # 提取test特征
        test_embeddings = []
        test_labels = []
        for imgs, labels in test_loader:
            imgs = imgs.to(device)
            emb, _ = model(imgs)
            emb = F.normalize(emb, dim=1)
            test_embeddings.append(emb.cpu())
            test_labels.append(labels)
        test_embeddings = torch.cat(test_embeddings)
        test_labels = torch.cat(test_labels)

        # 计算当前Rank-1
        similarity = torch.mm(test_embeddings, center_embeddings.T)
        pred_index = similarity.argmax(dim=1)
        pred_labels = center_labels[pred_index]
        current_rank1 = (pred_labels == test_labels).float().mean().item()

        # 保存最佳模型
        if current_rank1 > best_rank1:
            best_rank1 = current_rank1
            # 仅保存模型权重
            torch.save(model.state_dict(), save_path)
            print(f"保存最佳模型！Epoch {epoch + 1}, Best Rank-1: {best_rank1:.4f}")
        else:
            print(f"当前Rank-1: {current_rank1:.4f}, 最佳Rank-1: {best_rank1:.4f}")

# 训练结束后保存损失历史
with open('loss_history_human.json', 'w') as f:
    json.dump(loss_history, f)

# 测试
model.eval()

# ===== 提取 train 特征 =====
train_embeddings = []
train_labels = []

with torch.no_grad():
    for imgs, labels in train_loader:
        imgs = imgs.to(device)
        emb, _ = model(imgs)
        emb = F.normalize(emb, dim=1)
        train_embeddings.append(emb.cpu())
        train_labels.append(labels)

train_embeddings = torch.cat(train_embeddings)
train_labels = torch.cat(train_labels)

# ===== 计算身份中心向量 =====
unique_labels = torch.unique(train_labels)
center_embeddings = []
center_labels = []

for label in unique_labels:
    idx = train_labels == label
    center = train_embeddings[idx].mean(dim=0)
    center = F.normalize(center, dim=0)
    center_embeddings.append(center)
    center_labels.append(label)

center_embeddings = torch.stack(center_embeddings)
center_labels = torch.tensor(center_labels)

# ===== 提取 test 特征 =====
test_embeddings = []
test_labels = []

with torch.no_grad():
    for imgs, labels in test_loader:
        imgs = imgs.to(device)
        emb, _ = model(imgs)
        emb = F.normalize(emb, dim=1)
        test_embeddings.append(emb.cpu())
        test_labels.append(labels)

test_embeddings = torch.cat(test_embeddings)
test_labels = torch.cat(test_labels)

# ================= Accuracy & Rank-1 =================
similarity = torch.mm(test_embeddings, center_embeddings.T)

pred_index = similarity.argmax(dim=1)
pred_labels = center_labels[pred_index]

accuracy = (pred_labels == test_labels).float().mean().item()
rank1 = accuracy   # 在身份级匹配下 Rank-1 = accuracy

print("Accuracy:", accuracy)
print("Rank-1:", rank1)

# ================= TAR@FAR=0.1 =================
scores = []
pair_labels = []

N = len(test_embeddings)

for i in range(N):
    for j in range(i + 1, N):
        score = torch.dot(test_embeddings[i], test_embeddings[j]).item()
        same = int(test_labels[i] == test_labels[j])
        scores.append(score)
        pair_labels.append(same)

scores = torch.tensor(scores)
pair_labels = torch.tensor(pair_labels)

def tar_at_far(scores, labels, far_target=0.1):
    sorted_idx = torch.argsort(scores, descending=True)
    scores = scores[sorted_idx]
    labels = labels[sorted_idx]

    num_pos = (labels == 1).sum().item()
    num_neg = (labels == 0).sum().item()

    ta = 0
    fa = 0
    best_tar = 0.0

    for i in range(len(scores)):
        if labels[i] == 1:
            ta += 1
        else:
            fa += 1

        far = fa / num_neg
        tar = ta / num_pos

        if far > far_target:
            break

        best_tar = tar

    return best_tar

tar_01 = tar_at_far(scores, pair_labels, 0.1)

print("TAR@FAR=0.1:", tar_01)

# 保存性能指标
metrics = {
    'accuracy': accuracy,
    'rank1': rank1,
    'tar@far0.1': tar_01
}
with open('metrics_human.json', 'w') as f:
    json.dump(metrics, f)