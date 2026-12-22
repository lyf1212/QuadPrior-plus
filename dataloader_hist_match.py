'''
	Authored by Yifan Li, modified based on Wenjing Wang's code.
'''
import os
import sys
import json

import torch
import torch.utils.data as data

import numpy as np
from PIL import Image
import glob
import random
import cv2
import skimage

import torchvision.transforms.functional as TF
from torchvision import transforms
import pandas as pd

class lowlight_loader(data.Dataset):

	def __init__(self, dataset_type, load_size=None, final_size=256, is_training=True):
		self.no_process = False
		
		if dataset_type == "Test":
			self.normallight_list = sorted(glob.glob("/mnt/netdisk/liyf/Low_Light_Datasets/test/LOL_v1/high/*") \
								  + glob.glob("/mnt/netdisk/liyf/Low_Light_Datasets/test/LOL_v2/high/*") \
								  + glob.glob("/mnt/netdisk/liyf/Low_Light_Datasets/test/LSRW/high/*")) \
							      + glob.glob("/mnt/netdisk/liyf/Low_Light_Datasets/test/Five/high/*")
			self.lowlight_list = sorted(glob.glob("/mnt/netdisk/liyf/Low_Light_Datasets/test/LOL_v1/low/*") \
							   + glob.glob("/mnt/netdisk/liyf/Low_Light_Datasets/test/LOL_v2/low/*") \
							   + glob.glob("/mnt/netdisk/liyf/Low_Light_Datasets/test/LSRW/low/*")) \
							   + glob.glob("/mnt/netdisk/liyf/Low_Light_Datasets/test/Five/low/*")

			is_training = False
			self.no_process = True

		elif dataset_type == "Selected_BRISQUE_reweight_hist_match":
			with open('../distill_data_brisque.json', 'r') as f:
				dic = json.load(f)
			self.normallight_list = [i[0] for i in dic]
			self.score = [i[1] for i in dic]
			def softmax(x):
				exps = np.exp(x - np.max(x)) 
				return exps / np.sum(exps)
			def naive(x):
				return (x - x.min()) / (x.max() - x.min())

			self.reweight_p = softmax(naive(np.array(self.score)))
			# print(self.reweight_p)
			self.lowlight_list = []
			for img_path in self.normallight_list:
				low_img_name = img_path.split('/')[-1] if 'LSRW' not in img_path else img_path.split('/')[-1].replace('png', 'jpg')
				self.lowlight_list.append(os.path.join('/mnt/netdisk/liyf/Low_Light_Datasets/train/{}/low'.format(img_path.split('/')[-2]), low_img_name))
		elif dataset_type == "val":
			with open('../distill_data_brisque.json', 'r') as f:
				dic = json.load(f)
			self.normallight_list = [i[0] for i in dic][-200:]
			self.lowlight_list = []
			for img_path in self.normallight_list:
				low_img_name = img_path.split('/')[-1] if 'LSRW' not in img_path else img_path.split('/')[-1].replace('png', 'jpg')
				self.lowlight_list.append(os.path.join('/mnt/netdisk/liyf/Low_Light_Datasets/train/{}/low'.format(img_path.split('/')[-2]), low_img_name))

			is_training = False
			self.no_process = True
		
		else:
			exit("Unknown Dataset Type. Check your dataloader files!.")

		print("Total examples:", len(self.normallight_list), dataset_type)

		if load_size is None:
			self.load_size = final_size
		else:
			self.load_size = load_size
		self.final_size = final_size
		self.dataset_type = dataset_type
		self.is_training = is_training

		if not is_training:
			self.trans_center_crop = transforms.CenterCrop(self.final_size)
	
	def process(self, low_img, high_img):
		high_img = Image.open(high_img).convert('RGB')
		low_img = Image.open(low_img).convert('RGB')

		if self.is_training:
			hist_match_img = Image.fromarray(skimage.exposure.match_histograms(np.array(low_img), np.array(high_img), channel_axis=2))  # RGB.

			low_img = low_img.resize((self.load_size, self.load_size), Image.LANCZOS)
			hist_match_img = hist_match_img.resize((self.load_size, self.load_size), Image.LANCZOS)
			high_img = high_img.resize((self.load_size, self.load_size), Image.LANCZOS)

			i, j, h, w = transforms.RandomCrop.get_params(
				low_img, output_size=(self.final_size, self.final_size))
			
			low_img = TF.crop(low_img, i, j, h, w)
			hist_match_img = TF.crop(hist_match_img, i, j, h, w)
			high_img = TF.crop(high_img, i, j, h, w)

			# Random horizontal flipping
			if random.random() > 0.5:
				low_img = TF.hflip(low_img)
				hist_match_img = TF.hflip(hist_match_img)
				high_img = TF.hflip(high_img)

			# Random vertical flipping
			if random.random() > 0.5:
				low_img = TF.vflip(low_img)
				hist_match_img = TF.vflip(hist_match_img)
				high_img = TF.vflip(high_img)

			# normalize to [0,1] automatically with `torchvision.transforms.functional`.
			low_img = TF.to_tensor(low_img)
			hist_match_img = TF.to_tensor(hist_match_img)
			high_img = TF.to_tensor(high_img)
			
			return low_img, hist_match_img, high_img
		
		else:  # test.
			if not self.no_process:
				low_img = self.trans_center_crop(low_img)
				high_img = self.trans_center_crop(high_img)
			else:
				# normalize to [0,1] automatically with `torchvision.transforms.functional`.
				low_img = TF.to_tensor(low_img)
				high_img = TF.to_tensor(high_img)

				return low_img, high_img


		

	def __getitem__(self, index):
		if self.is_training:
			if random.random() < 0.95:
				index_reweight = np.random.choice(len(self.normallight_list), p=self.reweight_p)
				data_normallight_path = self.normallight_list[index_reweight]
				data_lowlight_path = self.lowlight_list[index_reweight]
			else:
				# TRICKS: zero2zero mapping for stability: the distilled model are not expected to predict any images from non-sense zero images.
				return torch.zeros(3, self.final_size, self.final_size), torch.zeros(3, self.final_size, self.final_size), torch.zeros(3, self.final_size, self.final_size)
				
			return self.process(data_lowlight_path, data_normallight_path)
		else:
			data_normallight_path = self.normallight_list[index]
			data_lowlight_path = self.lowlight_list[index]
			# print(data_lowlight_path, data_normallight_path)
			return self.process(data_lowlight_path, data_normallight_path)

	def __len__(self):
		# Note: if self.reweight=True, this number is not accurate because some fetch will be replaced.
		# Turn to check iters!.
		return len(self.normallight_list)


if __name__ == '__main__':
	train_dataset = lowlight_loader('Selected_BRISQUE_reweight_hist_match', final_size=512)
	for i, img in enumerate(train_dataset[0]):
		cv2.imwrite(f'./debug_data_{i}.png', (img.numpy().transpose(1,2,0)*255).astype(np.uint8))

