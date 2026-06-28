"""
EPGSR 数据加载与 badcase 判定。
"""
import json
import os

# 项目 VQA 评估标准
_vqa_scorer = None


def _get_vqa_scorer():
    global _vqa_scorer
    if _vqa_scorer is None:
        from medpe_vqa.common.vqa_tools.vqa_eval import VQAEval
        _vqa_scorer = VQAEval(vqa=None, vqaRes=None)
    return _vqa_scorer


# ── Badcase 判定 ─────────────────────────────────────────────
def is_badcase(pred, gt, answer_type="CLOSED"):
    """按项目 VQA 评估标准判断预测是否正确。返回 True 表示错误（badcase）。"""
    return not _get_vqa_scorer().is_single_answer_correct(pred or "", gt or "", answer_type)


# ── VQA-RAD ──────────────────────────────────────────────────
def _load_rad(split):
    """VQA-RAD 加载：train / val / test"""
    paths = {
        "train": ("/hy-tmp/MedVQA/data/vqa_rad/trainset.json", "/hy-tmp/MedVQA/data/vqa_rad/images"),
        "val":   ("/hy-tmp/MedVQA/data/vqa_rad/validation.json", "/hy-tmp/MedVQA/data/vqa_rad/images"),
        "test":  ("/hy-tmp/MedVQA/data/vqa_rad/testset.json", "/hy-tmp/MedVQA/data/vqa_rad/images"),
    }
    ann_file, vis_root = paths[split]
    with open(ann_file, "r", encoding="utf-8") as f:
        anns = json.load(f)
    return [
        {"question": a["question"], "answer": a["answer"],
         "answer_type": a.get("answer_type", "CLOSED"),
         "image": os.path.join(vis_root, a["image_name"])}
        for a in anns
    ]


# ── SLAKE ────────────────────────────────────────────────────
def _load_slake(split):
    paths = {
        "train": ("/hy-tmp/MedVQA/data/slake/train.json", "/hy-tmp/MedVQA/data/slake/imgs"),
        "val":   ("/hy-tmp/MedVQA/data/slake/validation.json", "/hy-tmp/MedVQA/data/slake/imgs"),
        "test":  ("/hy-tmp/MedVQA/data/slake/test.json", "/hy-tmp/MedVQA/data/slake/imgs"),
    }
    ann_file, vis_root = paths[split]
    with open(ann_file, "r", encoding="utf-8") as f:
        anns = json.load(f)
    return [
        {"question": a["question"], "answer": a["answer"],
         "answer_type": a.get("answer_type", "CLOSED"),
         "image": os.path.join(vis_root, a.get("img_name", a.get("image_name", "")))}
        for a in anns
    ]


# ── 统一接口 ─────────────────────────────────────────────────
_LOADERS = {"rad": _load_rad, "slake": _load_slake}

def load_train_data(task):
    """加载训练集（仅 question + answer，不含 image 路径）"""
    data = _LOADERS[task]("train")
    return [{"question": d["question"], "answer": d["answer"]} for d in data]

def load_val_data(task):
    """加载验证集（含 image 路径，用于推理收集 badcases）"""
    return _LOADERS[task]("val")

def load_test_data(task):
    """加载测试集"""
    return _LOADERS[task]("test")


# ── 从 val_vqa_result.json 加载 badcases ─────────────────────
def load_badcases_from_result(result_path, anno_path, task="rad"):
    """从已有推理结果 + 标注构造 badcases"""
    with open(result_path, "r", encoding="utf-8") as f:
        results = json.load(f)
    with open(anno_path, "r", encoding="utf-8") as f:
        anns = json.load(f)

    # 建立 qid → annotation 映射（VQA-RAD qid 为字符串如 "31", "31_rephrase"）
    by_qid = {}
    for a in anns:
        by_qid[str(a["qid"])] = a

    badcases = []
    for item in results:
        qid = str(item.get("qid", ""))
        ann = by_qid.get(qid)
        if ann is None:
            continue
        if is_badcase(item.get("answer", ""), ann["answer"], ann.get("answer_type", "CLOSED")):
            badcases.append((ann["question"], item.get("answer", ""), ann["answer"]))
    return badcases
