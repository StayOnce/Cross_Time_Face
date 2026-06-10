import os
import re
import csv
import time
import json
import datetime
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

from flask import Flask, request, jsonify, send_file, send_from_directory
from flask_cors import CORS

# 路径配置
BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "dataset"

HUMAN_TRAIN_DIR = DATASET_DIR / "human" / "train"
HUMAN_TEST_DIR = DATASET_DIR / "human" / "test"
ANIMAL_TRAIN_DIR = DATASET_DIR / "animals" / "train"
ANIMAL_TEST_DIR = DATASET_DIR / "animals" / "test"

HISTORY_FILE = BASE_DIR / "history.json"
UPLOAD_DIR = BASE_DIR / "uploads"

HUMAN_MODEL_PATH = BASE_DIR / "best_model.pth"           # 人类模型
ANIMAL_MODEL_PATH = BASE_DIR / "best_model_original.pth" # 动物模型

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
HUMAN_TRAIN_DIR.parent.mkdir(parents=True, exist_ok=True)
ANIMAL_TRAIN_DIR.parent.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
CORS(app)

# 用户配置
USERS = {
    "admin": {"password": "123456", "role": "admin"},
    "user": {"password": "123456", "role": "user"},
}

# 图像预处理
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 1.0)),
    transforms.ToTensor(),
])

# 全局变量
_human_model = None
_animal_model = None
_human_library = {}
_animal_library = {}
HUMAN_MODEL_READY = False
ANIMAL_MODEL_READY = False
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------ 历史记录 ------------------
def load_history() -> list:
    if not HISTORY_FILE.exists():
        return []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []

def save_history(data: list) -> None:
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def append_history(record: dict) -> None:
    history = load_history()
    history.insert(0, record)
    history = history[:500]
    save_history(history)


# ------------------ 模型加载 ------------------
def load_model(model_path: Path, train_dir: Path):
    """加载模型，忽略分类器层的权重（只使用特征提取部分）"""
    try:
        from model import ResNet50Backbone
        # 根据训练目录获取类别数（仅用于初始化模型结构）
        if train_dir.exists():
            num_classes = len([d for d in train_dir.iterdir() if d.is_dir()])
        else:
            num_classes = 1
            print(f"警告：训练目录不存在 {train_dir}，使用默认类别数 1")

        model = ResNet50Backbone(num_classes=num_classes)
        state = torch.load(str(model_path), map_location=DEVICE)

        # 兼容 DataParallel 权重
        if any(k.startswith("module.") for k in state.keys()):
            state = {k.replace("module.", ""): v for k, v in state.items()}

        # 移除分类器层的键（因为类别数可能不匹配，且我们不需要分类器）
        keys_to_remove = [k for k in state if k.startswith("classifier.")]
        for k in keys_to_remove:
            del state[k]
            print(f"移除分类器层键: {k}")

        # 加载剩余参数（特征提取部分）
        model.load_state_dict(state, strict=False)
        model.eval()
        model.to(DEVICE)
        print(f"模型加载成功: {model_path} (特征提取部分)")
        return model, True
    except FileNotFoundError:
        print(f"未找到权重文件: {model_path}")
        return None, False
    except Exception as e:
        print(f"模型加载失败 {model_path}: {e}")
        return None, False

def load_all_models():
    global _human_model, HUMAN_MODEL_READY, _animal_model, ANIMAL_MODEL_READY
    _human_model, HUMAN_MODEL_READY = load_model(HUMAN_MODEL_PATH, HUMAN_TRAIN_DIR)
    _animal_model, ANIMAL_MODEL_READY = load_model(ANIMAL_MODEL_PATH, ANIMAL_TRAIN_DIR)


# ------------------ 特征提取 ------------------
def get_embedding(img_path: Path, model) -> np.ndarray:
    img = Image.open(str(img_path)).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        embedding, _ = model(tensor)
        embedding = F.normalize(embedding, dim=1)
    return embedding.squeeze(0).cpu().numpy()

def demo_embedding(dim: int = 512) -> np.ndarray:
    v = np.random.randn(dim).astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-10)


# ------------------ 库构建 ------------------
def build_library(train_dir: Path, model, species_name: str):
    """构建特征库，存储年龄和年份"""
    library = {}
    if not train_dir.exists():
        print(f"训练目录不存在: {train_dir}")
        return library

    for person_dir in sorted(train_dir.iterdir()):
        if not person_dir.is_dir():
            continue
        person_id = person_dir.name
        entries = []
        for img_file in sorted(person_dir.iterdir()):
            if img_file.suffix.lower() not in IMG_EXTS:
                continue
            try:
                emb = get_embedding(img_file, model) if model else demo_embedding()
                # 解析文件名信息
                file_info = parse_filename_info(img_file.name)
                original_id = file_info.get("display_id")
                if original_id is None:
                    original_id = person_id  # 解析失败时回退到文件夹名
                # 存储年龄和年份（转换为整数，无效则为 None）
                age = file_info.get("age")
                year = file_info.get("year")
                entries.append({
                    "path": img_file,
                    "emb": emb,
                    "original_id": original_id,
                    "age": int(age) if age and str(age).isdigit() else None,
                    "year": int(year) if year and str(year).isdigit() else None
                })
            except Exception as ex:
                print(f"跳过 [{person_id}] {img_file.name}: {ex}")
        if entries:
            library[person_id] = entries

    total_imgs = sum(len(v) for v in library.values())
    print(f"{species_name}库构建完成 | 个体数: {len(library)} | 图片数: {total_imgs}")
    return library

def build_all_libraries():
    global _human_library, _animal_library
    _human_library = build_library(HUMAN_TRAIN_DIR, _human_model, "人类")
    _animal_library = build_library(ANIMAL_TRAIN_DIR, _animal_model, "动物")

# ------------------ 年份解析 ------------------
def parse_year(filename: str) -> int | None:
    m = re.search(r"(19|20)\d{2}", filename)
    return int(m.group()) if m else None

# ------------------ 文件名信息解析 ------------------
def parse_filename_info(filename: str) -> dict:
    """
    根据文件名解析物种、ID、年龄、年份等信息。
    返回字典包含：
        species: "human" 或 "animal"
        display_id: 要显示的ID（对于人是人名或序号，对于动物是idxx）
        age: 年龄（字符串，若无则为 None）
        year: 年份（字符串，若无则为 None，仅动物可能从时间中提取）
        remark: 额外备注
    """
    info = {
        "species": "unknown",
        "display_id": None,
        "age": None,
        "year": None,
        "remark": ""
    }

    # 格式1（山魈动物）：20180730_id5_10.jpg
    # 正则：数字序列 + "_id" + 数字 + 可能的下划线数字 + 扩展名
    m1 = re.match(r'^(\d+)_(id\d+)(?:_\d+)?\..+$', filename)
    if m1:
        info["species"] = "animal"
        info["display_id"] = m1.group(2)          # 例如 "id5"
        time_part = m1.group(1)                    # 例如 "20180730"
        if len(time_part) >= 4 and time_part[:4].isdigit():
            info["year"] = time_part[:4]            # 取前四位作为年份
            info["remark"] = f"完整时间:{time_part}"
        else:
            info["remark"] = f"时间:{time_part}"
        return info

    # 格式2（人）：784_akistsoxatzopoulos_24_m.jpg
    # 正则：数字_纯字母人名_数字_性别.扩展名
    m2 = re.match(r'^(\d+)_([a-zA-Z]+)_(\d+)_[fm]\..+$', filename)
    if m2:
        info["species"] = "human"
        info["display_id"] = m2.group(2)          # 人名
        info["age"] = m2.group(3)                  # 年龄
        return info

    # 格式3（人）：013A08.JPG
    # 正则：三位数字 + 'A' + 两位数字.扩展名
    m3 = re.match(r'^(\d{3})[A](\d{2})\..+$', filename, re.IGNORECASE)
    if m3:
        info["species"] = "human"
        info["display_id"] = m3.group(1)          # 序号 013
        info["age"] = m3.group(2)                  # 年龄 08
        return info

    # 格式4（人）：48_Adam_Arkin_0003.jpg
    # 正则：数字_任意内容(可含下划线)_数字.扩展名
    m4 = re.match(r'^(\d+)_(.+)_(\d+)\..+$', filename)
    if m4:
        info["species"] = "human"
        info["display_id"] = m4.group(2)          # 人名（可能带下划线）
        info["age"] = m4.group(1)                  # 开头年龄
        return info

    return info

# ------------------ 库检索 ------------------
def search_library(
        test_emb: np.ndarray,
        test_year: int | None,
        library: dict,
        species: str,
        test_info: dict,               # 新增：测试图片的文件信息
        top_k: int = 5,
        threshold: float = 60.0
) -> list:
    results = []
    # 获取测试图片的年龄（如果有）
    test_age = test_info.get("age")
    test_age = int(test_age) if test_age and str(test_age).isdigit() else None

    for person_id, entries in library.items():
        best_score = 0.0
        best_img_info = entries[0]

        for img_info in entries:
            s = cosine_sim(test_emb, img_info["emb"])
            if s > best_score:
                best_score = s
                best_img_info = img_info

        best_img_path = best_img_info["path"]
        original_id = best_img_info["original_id"]

        # 获取训练图片的年龄和年份
        train_age = best_img_info.get("age")
        train_year = best_img_info.get("year") or parse_year(best_img_path.name)  # 备选年份

        # 计算年龄差（优先年龄，次选年份）
        age_diff = None
        if test_age is not None and train_age is not None:
            age_diff = abs(test_age - train_age)
        elif test_year is not None and train_year is not None:
            age_diff = abs(test_year - train_year)

        train_url = f"/train_img/{species}/{person_id}/{best_img_path.name}"

        results.append({
            "train_id": person_id,
            "original_id": original_id,
            "train_url": train_url,
            "score": round(best_score, 2),
            "is_same": best_score >= threshold,
            "age_diff": age_diff,          # 新增：年龄差
            "year_diff": abs(test_year - train_year) if (test_year and train_year) else None  # 保留年份差备用
        })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]

# ------------------ 余弦相似度 ------------------
def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom < 1e-10:
        return 0.0
    return float(np.clip(np.dot(a, b) / denom * 100, 0, 100))


# ------------------ 路由：登录 ------------------
@app.route("/login", methods=["POST", "OPTIONS"])
def login():
    if request.method == "OPTIONS":
        return jsonify({}), 200

    data = request.get_json(force=True)
    username = data.get("username", "").strip()
    password = data.get("password", "")

    user = USERS.get(username)
    if not user or user["password"] != password:
        return jsonify({"code": 401, "msg": "用户名或密码错误", "success": False})

    return jsonify({
        "code": 200,
        "success": True,
        "ok": True,
        "msg": "登录成功",
        "name": username,
        "role": user["role"],
    })


# ------------------ 路由：健康检查 ------------------
@app.route("/ping")
def ping():
    return jsonify({
        "code": 200,
        "status": "ok",
        "human_model_ready": HUMAN_MODEL_READY,
        "animal_model_ready": ANIMAL_MODEL_READY,
        "device": str(DEVICE),
        "human_persons": len(_human_library),
        "animal_persons": len(_animal_library),
        "time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })


# ------------------ 路由：推理 ------------------
@app.route("/infer", methods=["POST", "OPTIONS"])
def infer():
    if request.method == "OPTIONS":
        return jsonify({}), 200

    files = request.files.getlist("images")
    threshold = float(request.form.get("threshold", 50.0))
    top_k = int(request.form.get("top_k", 5))
    operator = request.form.get("operator", "unknown")

    if not files:
        return jsonify({"code": 400, "msg": "请上传至少一张图片"})

    t_start = time.time()
    results = []

    for f in files:
        if not f or f.filename == "":
            continue
        ext = Path(f.filename).suffix.lower()
        if ext not in IMG_EXTS:
            continue

        fname = f"{int(time.time() * 1000)}_{f.filename}"
        save_path = UPLOAD_DIR / fname
        f.save(str(save_path))
        test_url = f"/uploads/{fname}"

        file_info = parse_filename_info(f.filename)
        species = file_info.get("species", "unknown")

        if species == "human":
            model = _human_model
            library = _human_library
            model_ready = HUMAN_MODEL_READY
        elif species == "animal":
            model = _animal_model
            library = _animal_library
            model_ready = ANIMAL_MODEL_READY
        else:
            results.append({
                "test_url": test_url,
                "test_id": Path(f.filename).stem,
                "file_info": file_info,
                "error": "无法从文件名确定物种（human/animal）",
                "matches": []
            })
            continue

        if not library:
            results.append({
                "test_url": test_url,
                "test_id": Path(f.filename).stem,
                "file_info": file_info,
                "error": f"{species} 库为空，请先添加训练数据",
                "matches": []
            })
            continue
        if not model_ready:
            results.append({
                "test_url": test_url,
                "test_id": Path(f.filename).stem,
                "file_info": file_info,
                "error": f"{species} 模型未加载",
                "matches": []
            })
            continue

        try:
            test_emb = get_embedding(save_path, model)
            test_year = parse_year(f.filename)
        except Exception as ex:
            results.append({
                "test_url": test_url,
                "test_id": Path(f.filename).stem,
                "file_info": file_info,
                "error": f"特征提取失败: {ex}",
                "matches": []
            })
            continue


        # 在 infer 函数中，检索库之前已有 file_info
        matches = search_library(test_emb, test_year, library, species, file_info, top_k=top_k, threshold=threshold)

        item = {
            "test_url": test_url,
            "test_id": Path(f.filename).stem,
            "file_info": file_info,
            "test_year": test_year,
            "matches": matches,
            "elapsed": round(time.time() - t_start, 3),
        }
        results.append(item)

        best = matches[0] if matches else {}
        append_history({
            "time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "test_url": test_url,
            "test_id": Path(f.filename).stem,
            "species": species,
            "matched_id": best.get("train_id", "—"),
            "score": best.get("score", 0),
            "is_same": best.get("is_same", False),
            "year_diff": best.get("year_diff"),
            "operator": operator,
        })

    elapsed = round(time.time() - t_start, 3)
    return jsonify({"code": 200, "data": results, "elapsed": elapsed})


# ------------------ 路由：历史记录 ------------------
@app.route("/get_history")
def get_history():
    return jsonify({"code": 200, "data": load_history()})

@app.route("/clear_history", methods=["POST", "OPTIONS"])
def clear_history():
    if request.method == "OPTIONS":
        return jsonify({}), 200
    save_history([])
    return jsonify({"code": 200, "msg": "历史记录已清空"})


# ------------------ 路由：导出CSV ------------------
@app.route("/export_csv")
def export_csv():
    history = load_history()
    csv_path = BASE_DIR / "history_export.csv"

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.writer(fp)
        writer.writerow([
            "时间", "测试图片", "测试ID", "物种",
            "匹配人员ID", "相似度(%)", "是否匹配",
            "年份差(年)", "操作员"
        ])
        for r in history:
            writer.writerow([
                r.get("time", ""),
                r.get("test_url", ""),
                r.get("test_id", ""),
                r.get("species", ""),
                r.get("matched_id", ""),
                r.get("score", ""),
                "是" if r.get("is_same") else "否",
                r.get("year_diff", ""),
                r.get("operator", ""),
            ])

    return send_file(
        str(csv_path),
        as_attachment=True,
        download_name="history_export.csv",
        mimetype="text/csv"
    )


# ------------------ 路由：删除人员 ------------------
@app.route("/delete_person", methods=["POST", "OPTIONS"])
def delete_person():
    if request.method == "OPTIONS":
        return jsonify({}), 200

    data = request.get_json(force=True)
    person_id = data.get("person_id", "").strip()
    species = data.get("species", "human")

    if not person_id:
        return jsonify({"code": 400, "msg": "缺少 person_id"})

    # 声明全局变量，因为后面要修改它们
    global _human_library, _animal_library

    if species == "human":
        person_dir = HUMAN_TRAIN_DIR / person_id
        if not person_dir.exists():
            return jsonify({"code": 404, "msg": f"人类人员 {person_id} 不存在"})
        shutil.rmtree(str(person_dir))
        _human_library = build_library(HUMAN_TRAIN_DIR, _human_model, "人类")
    elif species == "animal":
        person_dir = ANIMAL_TRAIN_DIR / person_id
        if not person_dir.exists():
            return jsonify({"code": 404, "msg": f"动物个体 {person_id} 不存在"})
        shutil.rmtree(str(person_dir))
        _animal_library = build_library(ANIMAL_TRAIN_DIR, _animal_model, "动物")
    else:
        return jsonify({"code": 400, "msg": "物种必须为 human 或 animal"})

    return jsonify({"code": 200, "msg": f"已删除 {species} 人员 {person_id}，库已更新"})


# ------------------ 路由：获取人员列表 ------------------
@app.route("/get_persons")
def get_persons():
    humans = []
    if HUMAN_TRAIN_DIR.exists():
        for person_dir in sorted(HUMAN_TRAIN_DIR.iterdir()):
            if not person_dir.is_dir():
                continue
            imgs = [f.name for f in person_dir.iterdir() if f.suffix.lower() in IMG_EXTS]
            humans.append({
                "person_id": person_dir.name,
                "face_count": len(imgs),
                "images": imgs,
                "species": "human"
            })

    animals = []
    if ANIMAL_TRAIN_DIR.exists():
        for person_dir in sorted(ANIMAL_TRAIN_DIR.iterdir()):
            if not person_dir.is_dir():
                continue
            imgs = [f.name for f in person_dir.iterdir() if f.suffix.lower() in IMG_EXTS]
            animals.append({
                "person_id": person_dir.name,
                "face_count": len(imgs),
                "images": imgs,
                "species": "animal"
            })

    all_persons = humans + animals
    return jsonify({"code": 200, "data": all_persons, "total": len(all_persons)})


# ------------------ 路由：添加人员 ------------------
@app.route("/add_person", methods=["POST", "OPTIONS"])
def add_person():
    if request.method == "OPTIONS":
        return jsonify({}), 200

    person_id = request.form.get("person_id", "").strip()
    species = request.form.get("species", "human")
    files = request.files.getlist("images")

    if not person_id:
        return jsonify({"code": 400, "msg": "缺少 person_id"})
    if not files:
        return jsonify({"code": 400, "msg": "请上传至少一张图片"})

    global _human_library, _animal_library

    if species == "human":
        person_dir = HUMAN_TRAIN_DIR / person_id
    elif species == "animal":
        person_dir = ANIMAL_TRAIN_DIR / person_id
    else:
        return jsonify({"code": 400, "msg": "物种必须为 human 或 animal"})

    person_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for f in files:
        if not f or f.filename == "":
            continue
        ext = Path(f.filename).suffix.lower()
        if ext not in IMG_EXTS:
            continue
        fname = f"{int(time.time() * 1000)}_{saved}{ext}"
        f.save(str(person_dir / fname))
        saved += 1

    if saved == 0:
        return jsonify({"code": 400, "msg": "没有有效图片文件"})

    if species == "human":
        _human_library = build_library(HUMAN_TRAIN_DIR, _human_model, "人类")
    else:
        _animal_library = build_library(ANIMAL_TRAIN_DIR, _animal_model, "动物")

    return jsonify({
        "code": 200,
        "msg": f"已为 {species} 人员 {person_id} 新增 {saved} 张图片，库已更新",
        "person_id": person_id,
        "saved": saved,
    })


# ------------------ 路由：模型性能指标 ------------------
@app.route("/api/metrics")
def get_metrics():
    """返回两个物种的性能指标"""
    metrics = {}
    # 人类指标
    human_file = BASE_DIR / "metrics_human.json"
    if human_file.exists():
        with open(human_file, "r") as f:
            metrics["human"] = json.load(f)
    else:
        metrics["human"] = None

    # 动物指标
    animal_file = BASE_DIR / "metrics_animal.json"
    if animal_file.exists():
        with open(animal_file, "r") as f:
            metrics["animal"] = json.load(f)
    else:
        metrics["animal"] = None

    return jsonify({"code": 200, "data": metrics})


@app.route("/api/loss_history/<species>")
def get_loss_history(species):
    """返回指定物种的损失历史"""
    if species not in ["human", "animal"]:
        return jsonify({"code": 400, "msg": "物种必须为 human 或 animal"})
    loss_file = BASE_DIR / f"loss_history_{species}.json"
    if not loss_file.exists():
        return jsonify({"code": 404, "msg": f"{species} 损失历史不存在"})
    with open(loss_file, "r") as f:
        data = json.load(f)
    return jsonify({"code": 200, "data": data})


# ------------------ 路由：静态文件服务 ------------------
@app.route("/train_img/<species>/<person_id>/<filename>")
def serve_train_img(species, person_id, filename):
    if species == "human":
        return send_from_directory(str(HUMAN_TRAIN_DIR / person_id), filename)
    else:
        return send_from_directory(str(ANIMAL_TRAIN_DIR / person_id), filename)

@app.route("/uploads/<filename>")
def serve_upload(filename):
    return send_from_directory(str(UPLOAD_DIR), filename)


# ------------------ 路由：系统统计 ------------------
@app.route("/stats")
def stats():
    history = load_history()
    total = len(history)
    matched = sum(1 for r in history if r.get("is_same"))
    match_rate = round(matched / total * 100, 1) if total else 0

    scores = [r["score"] for r in history if isinstance(r.get("score"), (int, float))]
    avg_score = round(sum(scores) / len(scores), 1) if scores else 0

    today = datetime.date.today().strftime("%Y-%m-%d")
    today_count = sum(1 for r in history if r.get("time", "").startswith(today))

    weekly = {}
    for r in history:
        day = r.get("time", "")[:10]
        if day:
            weekly[day] = weekly.get(day, 0) + 1
    weekly_list = [{"day": d, "count": c} for d, c in sorted(weekly.items())[-7:]]

    diffs = [r["year_diff"] for r in history if isinstance(r.get("year_diff"), int)]
    spans = {"5年内": 0, "10年内": 0, "20年内": 0, "20年+": 0}
    for d in diffs:
        if d <= 5:
            spans["5年内"] += 1
        elif d <= 10:
            spans["10年内"] += 1
        elif d <= 20:
            spans["20年内"] += 1
        else:
            spans["20年+"] += 1

    return jsonify({
        "code": 200,
        "data": {
            "total_human": len(_human_library),
            "total_animal": len(_animal_library),
            "total_infers": total,
            "today_infers": today_count,
            "avg_score": avg_score,
            "match_rate": match_rate,
            "human_model_ready": HUMAN_MODEL_READY,
            "animal_model_ready": ANIMAL_MODEL_READY,
            "weekly": weekly_list,
            "span_dist": spans,
        }
    })


# ------------------ 路由：前端页面 ------------------
@app.route('/')
def serve_login():
    return send_from_directory('static', 'login.html')

@app.route('/user')
def serve_user():
    return send_from_directory('static', 'user.html')

@app.route('/admin')
def serve_admin():
    return send_from_directory('static', 'admin.html')

@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory('static', path)


# ------------------ 启动 ------------------
if __name__ == "__main__":
    print("=" * 56)
    print("跨物种生物脸识别系统后端启动")
    print(f"人类训练集：{HUMAN_TRAIN_DIR}")
    print(f"动物训练集：{ANIMAL_TRAIN_DIR}")
    print(f"人类模型   ：{HUMAN_MODEL_PATH}")
    print(f"动物模型   ：{ANIMAL_MODEL_PATH}")
    print("=" * 56)

    load_all_models()
    build_all_libraries()

    print("=" * 56)
    print("访问地址：http://127.0.0.1:5000")
    print("健康检查：http://127.0.0.1:5000/ping")
    print("人类模型就绪" if HUMAN_MODEL_READY else "人类模型未加载")
    print("动物模型就绪" if ANIMAL_MODEL_READY else "动物模型未加载")
    print("=" * 56)

    app.run(host="0.0.0.0", port=5000, debug=False)