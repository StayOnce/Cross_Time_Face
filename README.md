# 🧬 跨时间域生物脸识别系统 · 双模态特征匹配平台

![Flask](https://img.shields.io/badge/Flask-2.3.3-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-red.svg)
![ResNet50](https://img.shields.io/badge/Backbone-ResNet50-orange.svg)
![ArcFace](https://img.shields.io/badge/Loss-ArcFace-yellow.svg)

**2026年中国大学生服务外包创新创业大赛 · 中部赛区省级二等奖**  
团队：我说的都队

---

## 📖 项目简介

“跨时间域生物脸识别系统”是一套面向**人类与非人类灵长类动物**的双模态个体识别平台。针对传统生物识别跨物种、跨年龄、跨环境适应性差的问题，本研究基于 **ResNet50 + ArcFace** 构建鲁棒的特征提取器，融合**图像纹理特征**与**文件名元信息（年龄/年份）**，实现了跨时间域的个体匹配与溯源。系统提供**身份库管理、历史溯源、模型性能监控、跨时间差分析**等功能，可服务于生态保护、动物行为研究、失踪人口辅助识别等场景。

系统采用 **Flask** 后端 + 原生前端，内置**双模型独立推理**，支持从文件名自动解析物种、年龄/年份，并基于余弦相似度返回 Top‑K 匹配结果。管理员可动态增删个体，实时重建特征库；用户可上传图片并获得跨时间匹配结果。

---

## ✨ 核心特色

- 🧬 **双物种双模型**：人类与动物（如猕猴、山魈）独立训练，自动根据文件名前缀切换模型，避免特征混淆。
- ⏳ **跨时间差匹配**：从文件名提取年龄/年份，计算匹配库图片与测试图片的时间差，辅助判断身份变迁。
- 🛠️ **动态身份库管理**：管理员可在线添加/删除个体及图片，系统立即重新计算特征向量，无需重启服务。
- 📊 **全流程性能监控**：记录训练损失曲线、准确率、Rank‑1、TAR@FAR 指标，支持图表可视化。
- 🧩 **文件名智能解析**：内置多种正则规则，自动识别“动物日期_id”和“人类年龄_姓名_序号”等格式，提取展示 ID、年龄、年份。
- 🖥️ **双角色权限控制**：普通用户仅能识别和查看历史，管理员拥有全部管理权限，登录状态基于 SessionStorage。

---

## 🛠 技术栈

| 层面         | 技术                                                         |
| ------------ | ------------------------------------------------------------ |
| 后端框架     | Flask 2.3.3                                                  |
| 深度学习     | PyTorch 1.9+、Torchvision、ResNet50（ImageNet 预训练）       |
| 损失函数     | ArcFace（附加角边距损失）                                    |
| 特征提取     | 512 维归一化嵌入向量，余弦相似度检索                         |
| 前端         | 原生 HTML5/CSS3/JS、Chart.js 图表、FontAwesome 图标          |
| 数据存储     | JSON（历史记录、性能指标、损失曲线）、本地文件系统（图片）   |
| 开发环境     | Python 3.8+、CUDA（可选）                                    |

> 📌 本仓库聚焦于 Web 推理系统与管理平台的工程实现。模型训练脚本 `train.py` 已包含完整 ArcFace 训练流程，训练后生成 `.pth` 权重及指标文件。

---

## 📂 项目结构

```
Cross_Time_Face/
├── app.py                     # Flask 主程序（推理、库管理、API）
├── model.py                   # ResNet50Backbone 定义（embedding + classifier）
├── train.py                   # 训练脚本（支持人类/动物数据集）
├── requirements.txt           # Python 依赖
├── .gitignore                 # 忽略 dataset/、*.pth、uploads/
├── static/                    # 前端静态资源
│   ├── admin.html / admin.js  # 管理员仪表板
│   ├── user.html / user.js    # 普通用户界面
│   ├── login.html / login.js  # 登录页
│   └── style.css              # 全局样式
├── dataset/                   # 训练图片（不纳入 Git，需自行准备）
│   ├── human/train/           # 人类训练集（子文件夹名 = 身份ID）
│   ├── human/test/            # 人类测试集
│   ├── animals/train/         # 动物训练集
│   └── animals/test/          # 动物测试集
├── best_model.pth             # 人类模型权重（不纳入 Git）
├── best_model_original.pth    # 动物模型权重（不纳入 Git）
├── metrics_human.json         # 人类模型指标（accuracy, rank1, tar@far0.1）
├── metrics_animal.json        # 动物模型指标
├── loss_history_human.json    # 人类训练损失
├── loss_history_animal.json   # 动物训练损失
├── history.json               # 识别历史（运行时生成）
└── uploads/                   # 临时上传图片（运行时生成）
```

---

## 🚀 快速开始

### 1. 克隆仓库

```bash
git clone https://github.com/StayOnce/Cross_Time_Face.git
cd Cross_Time_Face
```

### 2. 创建虚拟环境（推荐）

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. 安装依赖

创建 `requirements.txt` 并写入：

```
flask>=2.0.0
flask-cors>=3.0.10
torch>=1.9.0
torchvision>=0.10.0
numpy>=1.21.0
pillow>=8.3.0
```

然后安装：

```bash
pip install -r requirements.txt
```

> 💡 若使用 GPU，请按 [PyTorch 官网](https://pytorch.org/get-started/locally/) 安装 CUDA 版本。

### 4. 准备数据和模型权重

由于数据集和模型文件较大，请从以下网盘下载（或自行训练）：

- **百度网盘链接**：`https://pan.baidu.com/s/1rJwsPSubE_BtCjdqM4jiOA`
- **提取码**：`1234`

下载后放置于项目根目录，确保存在：
- `best_model.pth`
- `best_model_original.pth`
- `dataset/human/train/` 及 `test/`
- `dataset/animals/train/` 及 `test/`

> 🧠 你也可以运行 `python train.py` 自己训练（需先准备好数据集并修改 `train.py` 中的路径）。

### 5. 运行应用

```bash
python app.py
```

访问 `http://127.0.0.1:5000` 即可。

**默认账户**：
| 角色     | 用户名 | 密码   |
| -------- | ------ | ------ |
| 管理员   | admin  | 123456 |
| 普通用户 | user   | 123456 |

---

## 📊 数据说明

### 训练数据集结构

```
dataset/
├── human/
│   ├── train/
│   │   ├── person_001/    # 图片 1.jpg, 2.jpg...
│   │   ├── person_002/
│   │   └── ...
│   └── test/
│       └── (同 train 结构)
└── animals/
    ├── train/
    │   ├── id5/            # 图片 20180730_id5_10.jpg 等
    │   └── ...
    └── test/
```

### 文件名解析规则

系统支持以下命名格式，自动提取物种、ID、年龄/年份：

- **动物**：`20180730_id5_10.jpg` → 物种=动物，ID=id5，年份=2018
- **人类格式1**：`784_akistsoxatzopoulos_24_m.jpg` → 物种=人类，ID=akistsoxatzopoulos，年龄=24
- **人类格式2**：`013A08.JPG` → ID=013，年龄=08
- **人类格式3**：`48_Adam_Arkin_0003.jpg` → 年龄=48，ID=Adam_Arkin

> 若不符合上述规则，仍可基于图像特征匹配，但元信息（年龄/年份）为空。

### 性能指标文件

- `metrics_*.json`：包含 `accuracy`（身份级准确率）、`rank1`（等价于 accuracy）、`tar@far0.1`（在误识率 0.1 时的真正率）
- `loss_history_*.json`：每个 epoch 的训练总损失（用于绘制损失曲线）

---

## 🗺 功能模块与 API

### 前端交互模块（管理员）

| 模块         | 功能描述                                                     |
| ------------ | ------------------------------------------------------------ |
| 模型性能     | 展示人类/动物模型的准确率、Rank‑1、TAR@FAR，以及训练损失曲线 |
| 生物管理     | 搜索/筛选/删除个体；上传图片添加新个体，自动重建特征库       |
| 历史记录     | 查看所有识别记录（时间、图片、匹配结果、相似度、年份差等），支持导出 CSV 和清空 |
| 系统统计     | 总人数/动物数、识别次数、今日识别、平均相似度、匹配率、近7天趋势、年份跨度分布 |

### 普通用户模块

| 模块         | 功能描述                                                     |
| ------------ | ------------------------------------------------------------ |
| 面部识别     | 多图上传，自动识别物种，返回 Top‑3 匹配结果，展示匹配图片、相似度、年份差 |
| 历史记录     | 仅查看自己的识别历史（操作员为本人），可导出 CSV             |

### 后端 API 接口

| 端点                         | 方法 | 说明                                   |
| ---------------------------- | ---- | -------------------------------------- |
| `/login`                     | POST | 登录验证，返回角色                     |
| `/ping`                      | GET  | 健康检查，返回模型就绪状态和库大小     |
| `/infer`                     | POST | 图片推理，返回匹配结果                 |
| `/get_history`               | GET  | 获取历史记录                           |
| `/clear_history`             | POST | 清空历史                               |
| `/export_csv`                | GET  | 导出历史为 CSV                         |
| `/get_persons`               | GET  | 获取所有个体列表（含图片数量）         |
| `/add_person`                | POST | 添加新个体及图片                       |
| `/delete_person`             | POST | 删除个体及其所有图片                   |
| `/api/metrics`               | GET  | 获取人类/动物性能指标                  |
| `/api/loss_history/<species>`| GET  | 获取指定物种的损失历史                 |
| `/stats`                     | GET  | 获取系统统计（识别次数、匹配率等）     |
| `/train_img/<species>/<id>/<filename>` | GET | 返回训练图片（用于前端展示） |
| `/uploads/<filename>`        | GET  | 返回上传的临时图片                     |

---

## 🎯 使用示例

1. **管理员查看模型性能**：登录 admin → 点击“模型性能”，可看到两个物种的 accuracy（例如人类 83.4%，动物 80.2%）及损失曲线下降趋势。

2. **添加新个体**：在“生物管理”中点击“添加生物”，输入 ID（如 `person_999`），选择物种（人类/动物），上传若干张照片 → 保存。系统立即重建特征库，新增个体即可被识别。

3. **普通用户识别**：上传一张命名符合规则的照片（如 `25_LiMing_001.jpg`），系统自动显示物种=人类、年龄=25、ID=LiMing，并返回 Top‑3 匹配结果，展示匹配个体的训练照片及年份差。

4. **历史追溯**：在历史记录中可查看每一次识别的相似度、是否匹配、年份差，支持导出为 CSV 做进一步分析。

---

## 🔬 研究支撑简述

本系统对应服务外包创新创业大赛获奖作品的核心技术点：

- **双模型解耦**：人类与动物分别训练，避免特征空间混叠，动物模型在非人灵长类数据集上达到 **80.2% Rank‑1**。
- **跨时间域检索**：通过文件名解析引入时间维度，匹配时计算年份差，为跨时相人脸/个体识别提供额外判断依据。
- **动态库更新机制**：使用 `shutil.rmtree` + 全量重建策略，保证增删操作后库的一致性，实现无重启管理。
- **可视化监控**：集成 Chart.js，实时展示损失曲线及系统统计，便于非专业用户理解模型状态。

---

## 🤝 致谢

- 中国大学生服务外包创新创业大赛组委会
- 项目所使用的人类/非人灵长类动物数据集（来源于公开学术资源）
- 团队指导老师及所有队员

---

**🐾 团队**：我说的都队  
**🏆 获奖**：2026 年中国大学生服务外包创新创业大赛 · 中部赛区省级二等奖  
**📅 最后更新**：2026年6月
