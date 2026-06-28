#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
评估SLAKE VQA推理结果
使用方法: python evaluate_slake_results.py <result_file> <validation_file>
"""

import sys
import os
import json
import re
import collections
from nltk.translate.bleu_score import sentence_bleu

# 添加项目路径以便导入评估工具
project_root = os.path.dirname(os.path.abspath(__file__))
vqa_tools_path = os.path.join(project_root, 'medpe_vqa', 'common', 'vqa_tools')
sys.path.insert(0, vqa_tools_path)

# 导入必要的工具函数
try:
    from evaluate_metrics import calculate_f1score
except ImportError:
    # 如果导入失败，定义简化版本
    def calculate_f1score(candidate, reference):
        """计算F1分数"""
        def split_sentence(sentence, n):
            words = sentence.lower().split()
            ngrams = {}
            for i in range(len(words) - n + 1):
                ngram = tuple(words[i:i+n])
                ngrams[ngram] = ngrams.get(ngram, 0) + 1
            return ngrams
        
        candidate_words = split_sentence(candidate, 1)
        reference_words = split_sentence(reference, 1)
        word_set = set()
        for word in candidate_words:
            word_set.add(word)
        for word in reference_words:
            word_set.add(word)
        
        tp = fp = fn = 0
        for word in word_set:
            c_count = candidate_words.get(word, 0)
            r_count = reference_words.get(word, 0)
            if c_count > 0 and r_count > 0:
                tp += min(c_count, r_count)
            elif c_count > 0:
                fp += c_count
            elif r_count > 0:
                fn += r_count
        
        if len(candidate_words) == 0 or len(reference_words) == 0:
            return 0, 0, 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        if tp == 0:
            return 0, 0, 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        return f1, precision, recall


# VQA评估器的预处理配置
CONTRACTIONS = {
    "aint": "ain't", "arent": "aren't", "cant": "can't", "couldve": "could've",
    "couldnt": "couldn't", "couldn'tve": "couldn't've", "couldnt've": "couldn't've",
    "didnt": "didn't", "doesnt": "doesn't", "dont": "don't", "hadnt": "hadn't",
    "hadnt've": "hadn't've", "hadn'tve": "hadn't've", "hasnt": "hasn't",
    "havent": "haven't", "hed": "he'd", "hed've": "he'd've", "he'dve": "he'd've",
    "hes": "he's", "howd": "how'd", "howll": "how'll", "hows": "how's",
    "Id've": "I'd've", "I'dve": "I'd've", "Im": "I'm", "Ive": "I've",
    "isnt": "isn't", "itd": "it'd", "itd've": "it'd've", "it'dve": "it'd've",
    "itll": "it'll", "let's": "let's", "maam": "ma'am", "mightnt": "mightn't",
    "mightnt've": "mightn't've", "mightn'tve": "mightn't've", "mightve": "might've",
    "mustnt": "mustn't", "mustve": "must've", "neednt": "needn't", "notve": "not've",
    "oclock": "o'clock", "oughtnt": "oughtn't", "ow's'at": "'ow's'at",
    "'ows'at": "'ow's'at", "'ow'sat": "'ow's'at", "shant": "shan't",
    "shed've": "she'd've", "she'dve": "she'd've", "she's": "she's",
    "shouldve": "should've", "shouldnt": "shouldn't", "shouldnt've": "shouldn't've",
    "shouldn'tve": "shouldn't've", "somebody'd": "somebodyd", "somebodyd've": "somebody'd've",
    "somebody'dve": "somebody'd've", "somebodyll": "somebody'll", "somebodys": "somebody's",
    "someoned": "someone'd", "someoned've": "someone'd've", "someone'dve": "someone'd've",
    "someonell": "someone'll", "someones": "someone's", "somethingd": "something'd",
    "somethingd've": "something'd've", "something'dve": "something'd've", "somethingll": "something'll",
    "thats": "that's", "thered": "there'd", "thered've": "there'd've", "there'dve": "there'd've",
    "therere": "there're", "theres": "there's", "theyd": "they'd", "theyd've": "they'd've",
    "they'dve": "they'd've", "theyll": "they'll", "theyre": "they're", "theyve": "they've",
    "twas": "'twas", "wasnt": "wasn't", "wed've": "we'd've", "we'dve": "we'd've",
    "weve": "we've", "werent": "weren't", "whatll": "what'll", "whatre": "what're",
    "whats": "what's", "whatve": "what've", "whens": "when's", "whered": "where'd",
    "wheres": "where's", "whereve": "where've", "whod": "who'd", "whod've": "who'd've",
    "who'dve": "who'd've", "wholl": "who'll", "whos": "who's", "whove": "who've",
    "whyll": "why'll", "whyre": "why're", "whys": "why's", "wont": "won't",
    "wouldve": "would've", "wouldnt": "wouldn't", "wouldnt've": "wouldn't've",
    "wouldn'tve": "wouldn't've", "yall": "y'all", "yall'll": "y'all'll",
    "y'allll": "y'all'll", "yall'd've": "y'all'd've", "y'alld've": "y'all'd've",
    "y'all'dve": "y'all'd've", "youd": "you'd", "youd've": "you'd've",
    "you'dve": "you'd've", "youll": "you'll", "youre": "you're", "youve": "you've",
}

MANUAL_MAP = {
    "none": "0", "zero": "0", "one": "1", "two": "2", "three": "3",
    "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
    "nine": "9", "ten": "10",
}

ARTICLES = ["a", "an", "the"]

PUNCT = [
    ";", r"/", "[", "]", '"', "{", "}", "(", ")", "=", "+", "\\", "_", "-",
    ">", "<", "@", "`", ",", "?", "!",
]

PERIOD_STRIP = re.compile("(?!<=\d)(\.)(?!\d)")
COMMA_STRIP = re.compile("(\d)(,)(\d)")


def process_punctuation(inText):
    """VQA评估器的标点处理逻辑"""
    outText = inText
    for p in PUNCT:
        if (p + " " in inText or " " + p in inText) or (
            re.search(COMMA_STRIP, inText) != None
        ):
            outText = outText.replace(p, "")
        else:
            outText = outText.replace(p, " ")
    outText = PERIOD_STRIP.sub("", outText, re.UNICODE)
    return outText


def process_digit_article(inText):
    """VQA评估器的数字和冠词处理逻辑"""
    outText = []
    tempText = inText.lower().split()
    for word in tempText:
        word = MANUAL_MAP.get(word, word)
        if word not in ARTICLES:
            outText.append(word)
    for wordId, word in enumerate(outText):
        if word in CONTRACTIONS:
            outText[wordId] = CONTRACTIONS[word]
    outText = " ".join(outText)
    return outText


def process_text(text):
    """VQA评估器的完整文本预处理流程"""
    text = str(text)
    text = text.replace("\n", " ")
    text = text.replace("\t", " ")
    text = text.strip()
    text = process_punctuation(text)
    text = process_digit_article(text)
    return text


def extract_questions(annotation_file):
    """从annotation文件中提取问题信息"""
    with open(annotation_file, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    
    questions = []
    for ann in dataset:
        questions.append({
            "qid": ann["qid"],
            "question": ann.get("question", "")
        })
    return questions


def main():
    # 交互模式：让用户输入文件路径
    print("=" * 60)
    print("SLAKE VQA 评估工具（交互模式）")
    print("=" * 60)
    
    # 获取结果文件路径
    if len(sys.argv) >= 2:
        result_file = sys.argv[1]
        print(f"\n使用命令行参数的结果文件: {result_file}")
    else:
        result_file = input("\n请输入结果文件路径（JSON格式）: ").strip()
        # 移除可能的引号
        result_file = result_file.strip('"').strip("'")
    
    # 检查结果文件是否存在
    while not os.path.exists(result_file):
        print(f"\n错误: 结果文件不存在: {result_file}")
        result_file = input("请重新输入结果文件路径（或输入 'q' 退出）: ").strip()
        result_file = result_file.strip('"').strip("'")
        if result_file.lower() == 'q':
            print("已退出")
            sys.exit(0)
    
    # 获取验证集文件路径
    if len(sys.argv) >= 3:
        validation_file = sys.argv[2]
        print(f"使用命令行参数的验证集文件: {validation_file}")
    else:
        # 尝试自动推断验证集文件路径
        default_validation_files = [
            "/hy-tmp/MedVQA/data/slake/validation.json",
            "/hy-tmp/MedVQA/data/slake/test.json",
            "data/slake/validation.json",
            "data/slake/test.json"
        ]
        
        print("\n请选择验证集文件:")
        print("  1. 自动检测（推荐）")
        print("  2. 手动输入路径")
        choice = input("请输入选择 (1/2，默认1): ").strip() or "1"
        
        if choice == "1":
            # 自动检测
            validation_file = None
            for default_file in default_validation_files:
                if os.path.exists(default_file):
                    validation_file = default_file
                    print(f"  自动检测到: {validation_file}")
                    break
            
            if validation_file is None:
                print("  未找到默认验证集文件，请手动输入")
                validation_file = input("请输入验证集文件路径（JSON格式）: ").strip()
                validation_file = validation_file.strip('"').strip("'")
        else:
            validation_file = input("请输入验证集文件路径（JSON格式）: ").strip()
            validation_file = validation_file.strip('"').strip("'")
    
    # 检查验证集文件是否存在
    while not os.path.exists(validation_file):
        print(f"\n错误: 验证集文件不存在: {validation_file}")
        validation_file = input("请重新输入验证集文件路径（或输入 'q' 退出）: ").strip()
        validation_file = validation_file.strip('"').strip("'")
        if validation_file.lower() == 'q':
            print("已退出")
            sys.exit(0)
    
    # 显示文件信息
    print("\n" + "=" * 60)
    print("文件信息确认")
    print("=" * 60)
    print(f"结果文件: {result_file}")
    print(f"验证集文件: {validation_file}")
    print("=" * 60)
    
    # 加载数据
    print("\n加载数据...")
    with open(result_file, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    with open(validation_file, 'r', encoding='utf-8') as f:
        ground_truth = json.load(f)
    
    # 创建索引
    gt_dict = {item["qid"]: item for item in ground_truth}
    result_dict = {item["qid"]: item for item in results}
    
    # 检查qid是否匹配
    gt_qids = set(gt_dict.keys())
    result_qids = set(result_dict.keys())
    if gt_qids != result_qids:
        print(f"警告: qid不匹配!")
        print(f"  验证集qid数量: {len(gt_qids)}")
        print(f"  结果qid数量: {len(result_qids)}")
        print(f"  共同qid数量: {len(gt_qids & result_qids)}")
        common_qids = gt_qids & result_qids
    else:
        common_qids = gt_qids
    
    print(f"\n评估样本数量: {len(common_qids)}")
    
    # CLOSED: substring match; OPEN: F1 recall == 1
    closed_scores = []
    open_recalls = []  # 只使用Recall作为OPEN问题主指标
    bleu_scores_1 = []
    bleu_scores_2 = []
    
    # 存储每个样本的详细对比结果
    sample_comparisons = []
    
    print("\n开始评估...")
    for qid in sorted(common_qids):
        gt = gt_dict[qid]
        res = result_dict[qid]
        
        # 原始答案
        res_ans_raw = res["answer"]
        gt_ans_raw = gt["answer"]
        
        # 预处理后的答案
        res_ans = process_text(res_ans_raw)
        gt_ans = process_text(gt_ans_raw)
        ans_type = gt.get("answer_type", "OPEN")
        
        # 获取图片名称（适配两种字段名：img_name 和 image_name）
        img_name = gt.get("img_name") or gt.get("image_name", "")
        
        # 初始化样本对比信息
        sample_info = {
            "qid": qid,
            "img_name": img_name,
            "question": gt.get("question", ""),
            "answer_type": ans_type,
            "ground_truth": {
                "raw": gt_ans_raw,
                "processed": gt_ans
            },
            "predicted": {
                "raw": res_ans_raw,
                "processed": res_ans
            }
        }
        
        if ans_type == "OPEN":
            # OPEN问题：新版逻辑 - 只使用Recall（移除粗匹配评估）
            # 计算F1的Recall
            f1, precision, recall = calculate_f1score(res_ans, gt_ans)
            open_recalls.append(recall)
            
            # BLEU分数
            try:
                bleu_1 = sentence_bleu(
                    references=[gt_ans.lower().split()],
                    hypothesis=res_ans.lower().split(),
                    weights=(1, 0, 0, 0)
                )
                bleu_2 = sentence_bleu(
                    references=[gt_ans.lower().split()],
                    hypothesis=res_ans.lower().split(),
                    weights=(0, 1, 0, 0)
                )
                bleu_scores_1.append(bleu_1)
                bleu_scores_2.append(bleu_2)
            except:
                bleu_1 = 0
                bleu_2 = 0
                bleu_scores_1.append(0)
                bleu_scores_2.append(0)
            
            # 判断是否正确：recall等于1为true，小于1为false
            is_correct = (recall == 1.0)
            
            # 添加OPEN问题的评估指标
            sample_info["metrics"] = {
                "recall": round(recall, 4),
                "precision": round(precision, 4),
                "f1": round(f1, 4),
                "bleu_1": round(bleu_1, 4),
                "bleu_2": round(bleu_2, 4),
                "is_correct": is_correct
            }
        else:
            # CLOSED问题：使用VQA评估器的逻辑
            is_correct = 0
            if 'yes' in res_ans or 'no' in res_ans:
                if gt_ans in res_ans:
                    is_correct = 1
                    closed_scores.append(1)
                else:
                    closed_scores.append(0)
            elif gt_ans in res_ans:
                is_correct = 1
                closed_scores.append(1)
            else:
                closed_scores.append(0)
            
            # 判断是否正确：accuracy等于1为true，小于1为false
            # is_correct已经是0或1，直接转换为bool
            is_correct_bool = (is_correct == 1)
            
            # 添加CLOSED问题的评估指标
            sample_info["metrics"] = {
                "is_correct": is_correct_bool,
                "accuracy": is_correct
            }
        
        sample_comparisons.append(sample_info)
    
    # 计算总体指标（新版逻辑）
    open_count = len(open_recalls)
    closed_count = len(closed_scores)
    total_count = open_count + closed_count
    
    # 新版：只使用Recall
    open_recall = sum(open_recalls) / open_count if open_count > 0 else 0
    closed_acc = sum(closed_scores) / closed_count if closed_count > 0 else 0
    bleu_1 = sum(bleu_scores_1) / len(bleu_scores_1) if len(bleu_scores_1) > 0 else 0
    bleu_2 = sum(bleu_scores_2) / len(bleu_scores_2) if len(bleu_scores_2) > 0 else 0
    
    # Overall accuracy: 新版使用Recall加权平均
    overall = ((open_recall * open_count) + (closed_acc * closed_count)) / total_count if total_count > 0 else 0
    
    # 打印结果（新版格式）
    print("\n" + "=" * 60)
    print("评估结果")
    print("=" * 60)
    print(f"\n总体准确率 (Overall Accuracy): {overall * 100:.4f}%")
    print(f"\n开放问题 (OPEN):")
    print(f"  数量: {open_count}")
    print(f"  召回率 (Recall): {open_recall * 100:.4f}%")
    print(f"  BLEU-1: {bleu_1 * 100:.4f}%")
    print(f"  BLEU-2: {bleu_2 * 100:.4f}%")
    print(f"\n封闭问题 (CLOSED):")
    print(f"  数量: {closed_count}")
    print(f"  准确率 (Accuracy): {closed_acc * 100:.4f}%")
    print("\n" + "=" * 60)
    
    # 保存合并后的结果（包含总体指标和每个样本的详细对比）
    output_dir = os.path.dirname(result_file)
    
    # 合并后的数据结构
    merged_result = {
        "summary": {
            "total_samples": len(sample_comparisons),
            "open_samples": open_count,
            "closed_samples": closed_count,
            "evaluation_method": "slake_open_recall_closed_substring"
        },
        "overall_metrics": {
            "overall": round(overall * 100, 4),
            "open": {
                "count": open_count,
                "recall": round(open_recall * 100, 4),
                "bleu_score_1": round(bleu_1 * 100, 4),
                "bleu_score_2": round(bleu_2 * 100, 4)
            },
            "close": {
                "count": closed_count,
                "accuracy": round(closed_acc * 100, 4)
            }
        },
        "samples": sample_comparisons
    }
    
    # 保存合并后的结果文件
    merged_result_file = os.path.join(output_dir, "evaluation_results.json")
    with open(merged_result_file, 'w', encoding='utf-8') as f:
        json.dump(merged_result, f, indent=2, ensure_ascii=False)
    print(f"\n评估结果（合并）已保存到: {merged_result_file}")
    print(f"  包含总体指标和 {len(sample_comparisons)} 个样本的详细对比")


if __name__ == "__main__":
    main()
