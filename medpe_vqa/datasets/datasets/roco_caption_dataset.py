import os
from collections import OrderedDict
import cv2
import torch

from medpe_vqa.datasets.datasets.base_dataset import BaseDataset
from PIL import Image
import random

class __DisplMixin:
    def displ_item(self, index):
        sample, ann = self.__getitem__(index), self.annotation[index]

        return OrderedDict(
            {
                "file": ann["image"],
                "caption": ann["caption"],
                "image": sample["image"],
            }
        )

class RocoCaptionDataset(BaseDataset, __DisplMixin):
    def __init__(self, vis_processor, text_processor, vis_root, ann_paths):
        # 兼容 JSON 与 CSV 两种标注格式
        self.vis_root = vis_root
        self.vis_processor = vis_processor
        self.text_processor = text_processor

        import json, csv
        self.annotation = []
        if isinstance(ann_paths, str):
            ann_paths = [ann_paths]
        for ann_path in ann_paths:
            if ann_path.lower().endswith('.json'):
                with open(ann_path, 'r') as f:
                    anns = json.load(f)
                # 期望字段：PMC_ID, caption
                self.annotation.extend(anns)
            elif ann_path.lower().endswith('.csv'):
                with open(ann_path, 'r', newline='') as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        # CSV字段：id,name,caption -> 映射为 PMC_ID, caption
                        name = row.get('name') or row.get('PMC_ID') or row.get('image')
                        cap = row.get('caption') or row.get('Caption')
                        if name and cap:
                            self.annotation.append({'PMC_ID': name.strip(), 'caption': cap.strip()})
            else:
                # 回退：尝试按 JSON 读取
                with open(ann_path, 'r') as f:
                    anns = json.load(f)
                self.annotation.extend(anns)

        # 过滤存在的图像
        exist_annotation = []
        for ann in self.annotation:
            image_path = os.path.join(self.vis_root, ann['PMC_ID'])
            if os.path.exists(image_path) and image_path.lower().endswith('.jpg'):
                exist_annotation.append(ann)
        self.annotation = exist_annotation

        # 添加实例ID
        self._add_instance_ids()

        self.instruction_pool = [
            'describe this image.',
            'Provide a depiction of this image.',
            'Summarize this image .',
            'A image caption:',
            'A image description:',
            'An image that shows ',
            'Write a description for the image.',
        ]

    def __getitem__(self, index):

        # TODO this assumes image input, not general enough
        ann = self.annotation[index]
        image_path = os.path.join(self.vis_root, ann["PMC_ID"])
        image = Image.open(image_path).convert("RGB")
        image = self.vis_processor(image)
        caption = self.text_processor(ann["caption"])
        instruction = random.choice(self.instruction_pool)
        instruction = "<Img><ImageHere></Img> [caption] {} ".format(instruction)

        return {
            # "image_path": image_path,
            "image": image,
            "answer": caption,
            "instruction_input": instruction,
        }
