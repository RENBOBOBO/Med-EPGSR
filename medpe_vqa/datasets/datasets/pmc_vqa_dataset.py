import os
import json
import random
import pandas as pd

from PIL import Image

from medpe_vqa.datasets.datasets.vqa_datasets import VQADataset

from collections import OrderedDict


class __DisplMixin:
    def displ_item(self, index):
        sample, ann = self.__getitem__(index), self.annotation[index]

        return OrderedDict(
            {
                "file": ann["Figure_path"],
                "question": ann["Question"],
               # "question_id": ann["question_id"],
                "answers": ann["Answer"],
                "image": sample["image"],
            }
        )


class PMCVQADataset(VQADataset, __DisplMixin):
    def __init__(self, vis_processor, text_processor, vis_root, ann_paths):
        # 重写父类的初始化方法以处理CSV文件
        self.vis_root = vis_root
        self.vis_processor = vis_processor
        self.text_processor = text_processor
        
        self.annotation = []
        for ann_path in ann_paths:
            # 读取CSV文件
            df = pd.read_csv(ann_path)
            # 将DataFrame转换为字典列表
            annotations = df.to_dict('records')
            self.annotation.extend(annotations)
        
        self._add_instance_ids()

        self.instruction_pool =[
            "[vqa] {}",
            "[vqa] Based on the image, respond to this question with a short answer: {}"
        ]

        exist_annotation = []
        for ann in self.annotation:
            image_path = os.path.join(self.vis_root, ann["Figure_path"])
            if os.path.exists(image_path):
                exist_annotation.append(ann)
        self.annotation = exist_annotation

    def get_data(self, index):
        ann = self.annotation[index]

        image_path = os.path.join(self.vis_root, ann["Figure_path"])
        image = Image.open(image_path).convert("RGB")
        image = self.vis_processor(image)

        question = self.text_processor(ann["Question"])
        # question_id = ann["question_id"]
        answer = self.text_processor(ann["Answer"])

        return {
            "image": image,
            "question": question,
            # "question_id": question_id,
            "answer": answer,
        }

    def __getitem__(self, index):
        data = self.get_data(index)
        instruction = random.choice(self.instruction_pool).format(data['question'])
        instruction = "<Img><ImageHere></Img> {} ".format(instruction)

        return {
            "question_id": str(index),
            "image": data['image'],
            "instruction_input": instruction,
            "answer": data['answer'],
        }
    
    def _add_instance_ids(self, key="instance_id"):
        for idx, ann in enumerate(self.annotation):
            ann[key] = str(idx)
