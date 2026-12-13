import math
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from split_manifest import SOURCE_TYPES, resolve_sources
from util.keyword_bank import KeywordBank


class EvaluateDataSet(Dataset):
    def __init__(self, records, config):

        self.upsample = config['upsample']
        self.hasWindows = config['hasWindows']
        self.window_size = int(config.get("window_size", 448))
        self.window_overlap = int(config.get("window_overlap", 64))
        self.window_overlap = max(0, min(self.window_overlap, self.window_size - 1))
        self.window_stride = int(config.get("window_stride", self.window_size - self.window_overlap))
        self.window_stride = max(1, min(self.window_stride, self.window_size))
        self.keyword_bank = KeywordBank(config["keyword_json"])
        self.dataset_dict = {"VIF": 0, "MEF": 1, "MFF": 2}
        self.records = records
        self.rgb_list, self.t_list = zip(
            *(resolve_sources(record, config["data_root"]) for record in records)
        )
        self.transform = None

        if self.upsample:
            self.win_HW = 112
        else:
            self.win_HW = 224


    def __len__(self):
        return len(self.rgb_list)

    def __getitem__(self, idx):


        rgb = Image.open(self.rgb_list[idx]).convert('RGB')
        t = Image.open(self.t_list[idx]).convert('RGB')
        record = self.records[idx]

        W,H = rgb.size

        H_len = math.ceil(H/self.win_HW)
        W_len = math.ceil(W/self.win_HW)

        if self.hasWindows and W>self.window_size and H>self.window_size:
            self.transform  = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
        else:
            self.transform  = transforms.Compose([
                transforms.Resize([H_len*self.win_HW,W_len*self.win_HW]),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

        rgb = self.transform (rgb)
        t = self.transform (t)

        if  self.hasWindows and (W<=self.window_size or H<=self.window_size):
            rgb_list = rgb
            t_list = t
        elif  self.hasWindows and W>self.window_size and H>self.window_size:
            HW_len = self.window_size
            rgb_list = self.get_img_list(rgb,HW_len)
            t_list = self.get_img_list(t,HW_len)
        else:
            rgb_list = rgb
            t_list = t

        sample_id = record["sample_id"]
        image_name = sample_id + ".png"
        dataset_name = record["label"]
        task_index = self.dataset_dict[dataset_name]
        source1_type, source2_type = SOURCE_TYPES[dataset_name]
        source1_keywords, source2_keywords = self.keyword_bank.pack_pair(
            sample_id, source1_type, source2_type
        )
        train_info = {'H':H,'W':W,                  #image origin size
                'H_len':H_len,'W_len':W_len,     #image windows size
                'name':image_name,            #image name in dataset
                'dataset':dataset_name,
                'sample_id':sample_id,
                'task_index':task_index,
                'task_type':dataset_name,
                'source1_type':source1_type,
                'source2_type':source2_type,
                'source1_keywords':source1_keywords,
                'source2_keywords':source2_keywords,
        }

        return rgb_list,t_list,train_info

    def _window_starts(self, length, window_len):
        if length <= window_len:
            return [0]
        starts = list(range(0, length - window_len + 1, self.window_stride))
        last = length - window_len
        if not starts or starts[-1] != last:
            starts.append(last)
        return starts

    def get_img_list(self,x,HW_len):
        img_list = self.do_get_img_list(x,0,0,HW_len)
        img_list = torch.stack(img_list)
        return img_list

    def do_get_img_list(self,x,h0,w0,HW_len):
        _,H,W = x.shape
        h_starts = self._window_starts(H - h0, HW_len)
        w_starts = self._window_starts(W - w0, HW_len)
        img_list = []

        for str_H in h_starts:
            str_H = str_H + h0
            end_H = str_H + HW_len
            for str_W in w_starts:
                str_W = str_W + w0
                end_W = str_W + HW_len
                img_list.append(x[:,str_H:end_H,str_W:end_W])
        return img_list

    def _blend_weight(self, channels, height, width, dtype=torch.float32):
        if self.window_overlap <= 0:
            return torch.ones(channels, height, width, dtype=dtype)
        h_weight = torch.hann_window(height, periodic=False, dtype=dtype).clamp_min(1e-3)
        w_weight = torch.hann_window(width, periodic=False, dtype=dtype).clamp_min(1e-3)
        weight = h_weight[:, None] * w_weight[None, :]
        return weight.unsqueeze(0).expand(channels, -1, -1)

    def do_recover_img(self,x,img_list,h0,w0,HW_len):

        H,W,=x.shape[1],x.shape[2]
        h_starts = self._window_starts(H - h0, HW_len)
        w_starts = self._window_starts(W - w0, HW_len)
        img = torch.zeros_like(x, dtype=img_list.dtype)
        norm = torch.zeros_like(x, dtype=img_list.dtype)
        weight = self._blend_weight(x.shape[0], HW_len, HW_len, dtype=img_list.dtype)
        index = 0
        for str_H in h_starts:
            str_H = str_H + h0
            end_H = str_H + HW_len
            for str_W in w_starts:
                str_W = str_W + w0
                end_W = str_W + HW_len
                patch = img_list[index]
                img[:,str_H:end_H,str_W:end_W] += patch * weight
                norm[:,str_H:end_H,str_W:end_W] += weight
                index += 1


        return img / norm.clamp_min(1e-6)


    def save_img_NewLoader(self,img_tensor_list,path,info_list):
        path = os.path.join(path,info_list["dataset"])
        if not os.path.exists(path):
            os.makedirs(path)

        H = info_list["H"]
        W = info_list["W"]
        img = img_tensor_list

        x = torch.zeros(3,H,W)
        if  self.hasWindows and H>self.window_size and W>self.window_size:
            img = self.do_recover_img(x,img,0,0,self.window_size)
        else:
            img = img.squeeze()

        re_transform = transforms.Compose([
            transforms.Resize([H,W]),
            ])
        img = re_transform(img)
        img = img.permute(1,2,0)

        img_path = os.path.join(path,info_list["name"])
        img = img.cpu().numpy()
        Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(img_path)
