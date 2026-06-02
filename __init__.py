"""
ComfyUI 图像质量评估节点
支持 FID / IS / CLIP-Score / LPIPS 四大指标
输出表格形式展示结果
"""

import os
import torch
import numpy as np
from PIL import Image as PILImage
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset

# ========== 依赖检查 ==========
missing = []
try:
    import scipy
except ImportError:
    missing.append("scipy")
try:
    from clip_score import clip_score as clip_score_fn
except ImportError:
    missing.append("clip-score")
try:
    from lpips import LPIPS as LPIPSModel
except ImportError:
    missing.append("lpips")

DEPS_OK = len(missing) == 0
DEPS_MSG = "" if DEPS_OK else f"缺少依赖: {', '.join(missing)}，请运行: pip install {' '.join(missing)}"


# ========== 数据集类 ==========
# 推荐图片数量（学术研究标准）
MIN_IMAGES = {
    "FID": 500,      # FID 稳定需要 ≥500 张，理想 2000-5000+
    "IS": 100,       # IS 稳定需要 ≥100 张
    "CLIP-Score": 100, # CLIP-Score 推荐 ≥100 张
    "LPIPS": 50,     # LPIPS 推荐 ≥50 对
}
WARN_IMAGES = {
    "FID": 100,      # 低于此数量发出警告
    "IS": 50,
    "CLIP-Score": 50,
    "LPIPS": 20,
}

IN_NORM = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)

class ImageFolderDataset(Dataset):
    """读取文件夹内图像，统一 resize 到 299x299 并做 ImageNet 归一化"""
    def __init__(self, folder, exts=(".png", ".jpg", ".jpeg", ".webp", ".bmp")):
        self.paths = sorted([
            os.path.join(folder, f) for f in os.listdir(folder)
            if f.lower().endswith(exts)
        ])
        self.tf = transforms.Compose([
            transforms.Resize((299, 299)),
            transforms.ToTensor(),
            IN_NORM,
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = PILImage.open(self.paths[idx]).convert("RGB")
        return self.tf(img), self.paths[idx]


class ImagePairDataset(Dataset):
    """读取两个文件夹的图像对，用于 LPIPS 计算"""
    def __init__(self, folder_a, folder_b, exts=(".png", ".jpg", ".jpeg", ".webp")):
        self.paths_a = sorted([
            os.path.join(folder_a, f) for f in os.listdir(folder_a)
            if f.lower().endswith(exts)
        ])
        self.paths_b = sorted([
            os.path.join(folder_b, f) for f in os.listdir(folder_b)
            if f.lower().endswith(exts)
        ])
        self.len = min(len(self.paths_a), len(self.paths_b))
        self.tf = transforms.Compose([
            transforms.Resize((299, 299)),
            transforms.ToTensor(),
            IN_NORM,
        ])

    def __len__(self):
        return self.len

    def __getitem__(self, idx):
        img_a = PILImage.open(self.paths_a[idx]).convert("RGB")
        img_b = PILImage.open(self.paths_b[idx]).convert("RGB")
        return self.tf(img_a), self.tf(img_b)


def _count_images(folder, exts=(".png", ".jpg", ".jpeg", ".webp", ".bmp")):
    """统计文件夹中有效图像数量"""
    if not os.path.isdir(folder):
        return 0
    return sum(1 for f in os.listdir(folder) if f.lower().endswith(exts))


# ========== Inception V3 特征提取 ==========
@torch.no_grad()
def _extract_inception_features(data_dir, device, batch_size=32):
    """用 torchvision 的 Inception V3 提取图像特征 (2048维)"""
    from torchvision.models import inception_v3
    model = inception_v3(weights="DEFAULT", transform_input=False).to(device)
    model.fc = torch.nn.Identity()
    model.eval()

    dataset = ImageFolderDataset(data_dir)
    if len(dataset) == 0:
        raise ValueError(f"文件夹无有效图像: {data_dir}")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    features = []
    for imgs, _ in loader:
        imgs = imgs.to(device)
        feat = model(imgs)
        features.append(feat.cpu().numpy())
    return np.concatenate(features, axis=0)


@torch.no_grad()
def _extract_inception_probs(data_dir, device, batch_size=32):
    """用 torchvision 的 Inception V3 提取预测概率 (1000类)"""
    from torchvision.models import inception_v3
    model = inception_v3(weights="DEFAULT", transform_input=False).to(device)
    model.eval()

    dataset = ImageFolderDataset(data_dir)
    if len(dataset) == 0:
        raise ValueError(f"文件夹无有效图像: {data_dir}")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    probs = []
    for imgs, _ in loader:
        imgs = imgs.to(device)
        logits = model(imgs)
        p = torch.nn.functional.softmax(logits, dim=1)
        probs.append(p.cpu().numpy())
    return np.concatenate(probs, axis=0)


# ========== 核心计算函数 ==========
def compute_fid(real_dir, gen_dir, device, batch_size=32):
    """
    手动实现 FID 计算，避免 clean-fid 的"Imaginary component"错误。
    使用 torchvision Inception V3 + 自定义 Dataset（已统一 299x299 + ImageNet 归一化）。
    """
    from scipy import linalg

    feat_real = _extract_inception_features(real_dir, device, batch_size)
    feat_gen  = _extract_inception_features(gen_dir, device, batch_size)

    mu_real, sigma_real = np.mean(feat_real, axis=0), np.cov(feat_real, rowvar=False)
    mu_gen,  sigma_gen  = np.mean(feat_gen,  axis=0), np.cov(feat_gen,  rowvar=False)

    # 协方差矩阵正则化：加微小扰动到对角线，防止矩阵奇异
    eps = 1e-6
    sigma_real = sigma_real + eps * np.eye(sigma_real.shape[0])
    sigma_gen  = sigma_gen  + eps * np.eye(sigma_gen.shape[0])

    diff = mu_real - mu_gen
    covmean, _ = linalg.sqrtm(sigma_real.dot(sigma_gen), disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    # 数值稳定：钳制到非负
    fid = max(0.0, float(diff.dot(diff) + np.trace(sigma_real + sigma_gen - 2 * covmean)))
    return fid


def compute_is(gen_dir, device, batch_size=32):
    """
    手动实现 Inception Score 计算，避免 torch-fidelity 的 size mismatch 错误。
    使用 torchvision Inception V3 + 自定义 Dataset（已统一 299x299 + ImageNet 归一化）。
    """
    probs = _extract_inception_probs(gen_dir, device, batch_size)

    py_given_x = probs  # shape: (N, 1000)

    # p(y) = 所有图像的平均
    py = np.mean(py_given_x, axis=0, keepdims=True)  # shape: (1, 1000)

    eps = 1e-10
    kl = py_given_x * (np.log(py_given_x + eps) - np.log(py + eps))
    kl = np.sum(kl, axis=1)

    is_mean = float(np.exp(np.mean(kl)))
    is_std  = float(np.exp(np.std(kl)))
    return is_mean, is_std


def compute_clip_score(gen_dir, prompts, device):
    from clip_score import clip_score as cs_fn
    import glob
    img_files = sorted([
        os.path.join(gen_dir, f) for f in os.listdir(gen_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
    ])
    if not img_files:
        img_files = sorted(glob.glob(os.path.join(gen_dir, "*")))
        img_files = [f for f in img_files if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))]
    total = 0.0
    count = 0
    for i, img_path in enumerate(img_files):
        prompt = prompts[i] if i < len(prompts) else prompts[-1]
        try:
            s = cs_fn.score(img_path, prompt, device=device)
            total += s
            count += 1
        except Exception:
            continue
    return (total / count) if count > 0 else 0.0


def compute_lpips_dir(dir_a, dir_b, device, batch_size=32):
    from lpips import LPIPS as LP
    model = LP(net="alex").eval().to(device)
    dataset = ImagePairDataset(dir_a, dir_b)
    if len(dataset) == 0:
        raise ValueError("LPIPS: 两个文件夹均无有效图像")
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=0)
    scores = []
    with torch.no_grad():
        for imgs_a, imgs_b in loader:
            imgs_a = imgs_a.to(device)
            imgs_b = imgs_b.to(device)
            imgs_a = imgs_a * 2 - 1
            imgs_b = imgs_b * 2 - 1
            s = model(imgs_a, imgs_b)
            scores.extend(s.flatten().tolist())
    return float(np.mean(scores))


# ========== ComfyUI 节点类 ==========
class ImageQualityEvaluator:
    """
    ComfyUI 图像质量评估节点
    输入: 真实图文件夹 / 生成图文件夹 / 对比图文件夹(可选) / prompts
    输出: 表格形式的评估结果字符串
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "real_images_dir": ("STRING", {"default": "", "multiline": False}),
                "generated_images_dir": ("STRING", {"default": "", "multiline": False}),
                "device": (["cuda", "cpu"],),
                "batch_size": ("INT", {"default": 32, "min": 1, "max": 128, "step": 1}),
            },
            "optional": {
                "compare_images_dir": ("STRING", {"default": "", "multiline": False}),
                "prompts": ("STRING", {"default": "", "multiline": True, "placeholder": "每行一个 prompt，与生成图像按顺序对应"}),
                "save_path": ("STRING", {"default": "", "multiline": False, "placeholder": "留空不保存，填写完整路径如 D:/eval_report.txt"}),
                "enable_fid": ("BOOLEAN", {"default": True}),
                "enable_is": ("BOOLEAN", {"default": True}),
                "enable_clip": ("BOOLEAN", {"default": True}),
                "enable_lpips": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("evaluation_result",)
    FUNCTION = "evaluate"
    CATEGORY = "image_evaluation"
    OUTPUT_NODE = True

    def evaluate(self, real_images_dir, generated_images_dir, device,
                 batch_size, compare_images_dir="", prompts="",
                 save_path="",
                 enable_fid=True, enable_is=True,
                 enable_clip=True, enable_lpips=True):

        import time
        start_t = time.time()

        # 调试日志
        debug_path = os.path.join(os.path.dirname(__file__), "eval_debug.log")
        def _log(msg):
            line = f"[EVAL] {msg}"
            print(line)
            try:
                with open(debug_path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except Exception:
                pass

        def _save(text):
            _log(f"_save called, save_path='{save_path}'")
            if save_path and save_path.strip():
                try:
                    with open(save_path.strip(), "w", encoding="utf-8") as f:
                        f.write(text)
                    _log(f"✅ 文件保存成功: {save_path.strip()}")
                except Exception as e:
                    text += f"\n\n⚠️ 保存失败: {e}"
                    _log(f"❌ 文件保存失败: {e}")
            else:
                _log("⚠️ save_path 为空，跳过文件保存")
            return text

        _log("=" * 50)
        _log(f"evaluate() 开始执行")
        _log(f"real_images_dir='{real_images_dir}', exists={os.path.isdir(real_images_dir)}")
        _log(f"generated_images_dir='{generated_images_dir}', exists={os.path.isdir(generated_images_dir)}")
        _log(f"compare_images_dir='{compare_images_dir}', exists={os.path.isdir(compare_images_dir)}")
        _log(f"device={device}, batch_size={batch_size}")
        _log(f"enable_fid={enable_fid}, enable_is={enable_is}, enable_clip={enable_clip}, enable_lpips={enable_lpips}")
        _log(f"DEPS_OK={DEPS_OK}, missing={missing}")

        if not DEPS_OK:
            msg = f"❌ 依赖缺失，请先安装:\npip install {' '.join(missing)}"
            _log("依赖缺失，提前返回")
            return (_save(msg),)

        # 参数校验（只对必填的 generated_images_dir 做硬错误，其余指标路径无效则跳过该指标）
        errors = []
        if not generated_images_dir or not os.path.isdir(generated_images_dir):
            errors.append(f"generated_images_dir 路径无效，当前: '{generated_images_dir}'")

        if errors:
            msg = "❌ 参数错误:\n  - " + "\n  - ".join(errors)
            _log(f"参数校验失败: {errors}")
            return (_save(msg),)

        # FID 路径检查（软提示，不硬中断）
        if enable_fid and (not real_images_dir or not os.path.isdir(real_images_dir)):
            _log(f"⚠️ FID: real_images_dir 路径无效，自动跳过")
            enable_fid = False

        # LPIPS 路径检查（软提示，不硬中断；结果写入在 results/logs 初始化后进行）
        if enable_lpips and (not compare_images_dir or not os.path.isdir(compare_images_dir)):
            _log(f"⚠️ LPIPS: compare_images_dir 路径无效，自动跳过")
            enable_lpips = False

        _log("✅ 参数校验通过")

        # 图像数量检查
        results = {}
        logs = []
        warnings = []
        real_count = _count_images(real_images_dir)
        gen_count  = _count_images(generated_images_dir)
        comp_count = _count_images(compare_images_dir) if compare_images_dir and os.path.isdir(compare_images_dir) else 0
        _log(f"real_images 数量: {real_count}, generated_images 数量: {gen_count}")
        if compare_images_dir and os.path.isdir(compare_images_dir):
            _log(f"compare_images 数量: {comp_count}")

        # LPIPS 路径无效时写入结果（在 results/logs 初始化之后）
        if not enable_lpips and (not compare_images_dir or not os.path.isdir(compare_images_dir)):
            results["LPIPS"] = "⚠️ 跳过 (compare_images_dir 路径无效)"
            logs.append(f"⚠️ LPIPS 跳过: compare_images_dir 路径无效 ('{compare_images_dir}')")

        # FID 路径无效时写入结果
        if not enable_fid and (not real_images_dir or not os.path.isdir(real_images_dir)):
            results["FID"] = "⚠️ 跳过 (real_images_dir 路径无效)"
            logs.append(f"⚠️ FID 跳过: real_images_dir 路径无效 ('{real_images_dir}')")

        # FID 检查
        if enable_fid:
            if real_count < 2 or gen_count < 2:
                _log("⚠️ 图像数量不足 (FID 需要 ≥2 张)")
                results["FID"] = "⚠️ 图像不足 (需要≥2张)"
                logs.append("⚠️ FID 跳过: 图像不足")
                enable_fid = False
            elif real_count < WARN_IMAGES["FID"] or gen_count < WARN_IMAGES["FID"]:
                warnings.append(f"⚠️ FID: 真实图({real_count}张)/生成图({gen_count}张) 偏少，推荐 ≥{MIN_IMAGES['FID']} 张以获得稳定结果")
                _log(f"⚠️ FID 图像数量警告: real={real_count}, gen={gen_count}, 推荐≥{MIN_IMAGES['FID']}")

        # IS 检查
        if enable_is:
            if gen_count < 2:
                _log("⚠️ 生成图像数量不足 (IS 需要 ≥2 张)")
                results["IS"] = "⚠️ 图像不足 (需要≥2张)"
                logs.append("⚠️ IS 跳过: 生成图像不足")
                enable_is = False
            elif gen_count < WARN_IMAGES["IS"]:
                warnings.append(f"⚠️ IS: 生成图({gen_count}张) 偏少，推荐 ≥{MIN_IMAGES['IS']} 张以获得稳定结果")
                _log(f"⚠️ IS 图像数量警告: gen={gen_count}, 推荐≥{MIN_IMAGES['IS']}")

        # CLIP-Score 检查
        if enable_clip:
            if gen_count < 2:
                _log("⚠️ 生成图像数量不足 (CLIP-Score 需要 ≥2 张)")
                results["CLIP-Score"] = "⚠️ 图像不足 (需要≥2张)"
                logs.append("⚠️ CLIP-Score 跳过: 生成图像不足")
                enable_clip = False
            elif gen_count < WARN_IMAGES["CLIP-Score"]:
                warnings.append(f"⚠️ CLIP-Score: 生成图({gen_count}张) 偏少，推荐 ≥{MIN_IMAGES['CLIP-Score']} 张")
                _log(f"⚠️ CLIP-Score 图像数量警告: gen={gen_count}, 推荐≥{MIN_IMAGES['CLIP-Score']}")

        # LPIPS 检查（路径已在上方软校验中处理，这里只检查数量）
        if enable_lpips:
            if gen_count < 2 or comp_count < 2:
                _log("⚠️ 图像数量不足 (LPIPS 需要 ≥2 对)")
                results["LPIPS"] = "⚠️ 图像不足 (需要≥2对)"
                logs.append("⚠️ LPIPS 跳过: 图像不足")
                enable_lpips = False
            elif gen_count < WARN_IMAGES["LPIPS"] or comp_count < WARN_IMAGES["LPIPS"]:
                warnings.append(f"⚠️ LPIPS: 生成图({gen_count}张)/对比图({comp_count}张) 偏少，推荐 ≥{MIN_IMAGES['LPIPS']} 对")
                _log(f"⚠️ LPIPS 图像数量警告: gen={gen_count}, comp={comp_count}, 推荐≥{MIN_IMAGES['LPIPS']}")

        # 设备自动降级
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
            _log("CUDA 不可用，降级到 CPU")
        _log(f"最终设备: {device}")

        prompt_list = [p.strip() for p in prompts.strip().split("\n") if p.strip()] if prompts.strip() else []
        _log(f"prompts 数量: {len(prompt_list)}")

        # ---- FID ----
        if enable_fid:
            _log("开始计算 FID...")
            logs.append("⏳ 正在计算 FID...")
            try:
                fid_score = compute_fid(real_images_dir, generated_images_dir, device, batch_size)
                results["FID"] = f"{fid_score:.2f}"
                logs.append(f"  ✅ FID: {fid_score:.2f}")
                _log(f"FID 计算完成: {fid_score:.2f}")
            except Exception as e:
                results["FID"] = f"❌ 错误: {str(e)[:50]}"
                logs.append(f"  ❌ FID 失败: {e}")
                _log(f"FID 计算失败: {e}")

        # ---- IS ----
        if enable_is:
            _log("开始计算 IS...")
            logs.append("⏳ 正在计算 IS...")
            try:
                is_mean, is_std = compute_is(generated_images_dir, device, batch_size)
                results["IS"] = f"{is_mean:.2f} ± {is_std:.2f}"
                logs.append(f"  ✅ IS: {is_mean:.2f} ± {is_std:.2f}")
                _log(f"IS 计算完成: {is_mean:.2f} ± {is_std:.2f}")
            except Exception as e:
                results["IS"] = f"❌ 错误: {str(e)[:50]}"
                logs.append(f"  ❌ IS 失败: {e}")
                _log(f"IS 计算失败: {e}")

        # ---- CLIP-Score ----
        if enable_clip:
            _log("开始计算 CLIP-Score...")
            logs.append("⏳ 正在计算 CLIP-Score...")
            try:
                if prompt_list:
                    clip_s = compute_clip_score(generated_images_dir, prompt_list, device)
                    results["CLIP-Score"] = f"{clip_s:.4f}"
                    logs.append(f"  ✅ CLIP-Score: {clip_s:.4f}")
                    _log(f"CLIP-Score 计算完成: {clip_s:.4f}")
                else:
                    results["CLIP-Score"] = "⚠️ 未提供 prompts"
                    logs.append("  ⚠️ CLIP-Score 跳过: 未提供 prompts")
                    _log("CLIP-Score 跳过: 未提供 prompts")
            except Exception as e:
                results["CLIP-Score"] = f"❌ 错误: {str(e)[:50]}"
                logs.append(f"  ❌ CLIP-Score 失败: {e}")
                _log(f"CLIP-Score 计算失败: {e}")

        # ---- LPIPS ----
        if enable_lpips:
            _log("开始计算 LPIPS...")
            logs.append("⏳ 正在计算 LPIPS...")
            try:
                lpips_s = compute_lpips_dir(generated_images_dir, compare_images_dir, device, batch_size)
                results["LPIPS"] = f"{lpips_s:.4f}"
                logs.append(f"  ✅ LPIPS: {lpips_s:.4f}")
                _log(f"LPIPS 计算完成: {lpips_s:.4f}")
            except Exception as e:
                results["LPIPS"] = f"❌ 错误: {str(e)[:50]}"
                logs.append(f"  ❌ LPIPS 失败: {e}")
                _log(f"LPIPS 计算失败: {e}")

        # ---- 组装表格输出 ----
        header = f"{'指标':<16} | {'结果':<20} | {'说明'}"
        sep = "-" * 75
        lines = [
            "╔══════════════════════════════════════════════════════════════════╗",
            "║            AI 图像生成质量评估报告                        ║",
            "╚══════════════════════════════════════════════════════════════════╝",
            "",
            header,
            sep,
        ]

        metric_desc = {
            "FID":        "越低越好 (好:<30, 一般:30~100, 差:>100)",
            "IS":         "越高越好 (好:>100, 一般:30~100, 差:<20)",
            "CLIP-Score": "越高越好 (好:>0.30, 一般:0.25~0.30, 差:<0.20)",
            "LPIPS":      "越低越相似 (好:<0.10, 一般:0.10~0.30, 差:>0.50)",
        }

        order = ["FID", "IS", "CLIP-Score", "LPIPS"]
        for k in order:
            if k in results:
                desc = metric_desc.get(k, "")
                lines.append(f"  {k:<14} | {results[k]:<20} | {desc}")

        lines += ["", sep, "📋 运行日志:", "┌" + "─" * 60 + "┐"]
        for log in logs:
            lines.append(f"│ {log:<58} │")
        lines.append("└" + "─" * 60 + "┘")

        # 添加图片数量警告
        if warnings:
            lines += ["", "⚠️  图片数量建议（提升结果可靠性）:", "┌" + "─" * 60 + "┐"]
            for w in warnings:
                lines.append(f"│ {w:<58} │")
            lines.append("└" + "─" * 60 + "┘")
            lines += ["", "📊 推荐图片数量（学术研究标准）:", "┌" + "─" * 60 + "┐"]
            lines.append(f"│  • FID:         ≥{MIN_IMAGES['FID']} 张 (理想 {MIN_IMAGES['FID']*4}+ 张) {'':<20}│")
            lines.append(f"│  • IS:          ≥{MIN_IMAGES['IS']} 张 {'':<33}│")
            lines.append(f"│  • CLIP-Score: ≥{MIN_IMAGES['CLIP-Score']} 张 {'':<33}│")
            lines.append(f"│  • LPIPS:       ≥{MIN_IMAGES['LPIPS']} 对 {'':<33}│")
            lines.append("└" + "─" * 60 + "┘")

        # 综合判断
        lines += ["", "📊 综合判断:"]
        if "FID" in results and "±" not in results["FID"] and "❌" not in results["FID"] and "⚠️" not in results["FID"]:
            fid_v = float(results["FID"])
            if fid_v < 10:
                lines.append(f"  ✅ FID={fid_v:.2f} 优秀 (分布接近真实图)")
            elif fid_v < 50:
                lines.append(f"  ⚠️ FID={fid_v:.2f} 一般 (分布有差距)")
            else:
                lines.append(f"  ❌ FID={fid_v:.2f} 较差 (分布偏离较大)")
        if "CLIP-Score" in results and "❌" not in results["CLIP-Score"] and "⚠️" not in results["CLIP-Score"]:
            clip_v = float(results["CLIP-Score"])
            if clip_v > 0.30:
                lines.append(f"  ✅ CLIP-Score={clip_v:.4f} 优秀 (图文匹配度高)")
            elif clip_v > 0.25:
                lines.append(f"  ⚠️ CLIP-Score={clip_v:.4f} 一般")
            else:
                lines.append(f"  ❌ CLIP-Score={clip_v:.4f} 较差 (图文匹配度低)")

        output = "\n".join(lines)
        elapsed = time.time() - start_t
        _log(f"总耗时: {elapsed:.2f}s, 返回结果长度: {len(output)}")
        return (_save(output),)


# ========== 节点注册 ==========
NODE_CLASS_MAPPINGS = {
    "ImageQualityEvaluator": ImageQualityEvaluator,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ImageQualityEvaluator": "图像质量评估器 (FID/IS/CLIP/LPIPS)",
}


if __name__ == "__main__":
    print("=== Image Quality Evaluator Standalone Test ===")
    print(DEPS_MSG if not DEPS_OK else "✅ 所有依赖已安装")
