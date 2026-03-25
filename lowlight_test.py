import os
os.environ["CUDA_VISIBLE_DEVICES"]="7"
import torch
import torch.nn as nn
import torchvision
import torch.backends.cudnn as cudnn
import torch.optim

import sys
import argparse
import time
import numpy as np
from torchvision import transforms
from PIL import Image
import glob
import cv2

import torch.nn.functional as F
from restormer_arch import Restormer
import tqdm


import argparse
parser = argparse.ArgumentParser()

# Input Parameters
parser.add_argument('--state_name', type=str, default='./perceptual_25.pth')
parser.add_argument('--num_blocks', nargs="+", type=int, default=[2, 2, 2, 2])
parser.add_argument('--num_refinement_blocks', type=int, default=2)
parser.add_argument('--dim', type=int, default=8)
parser.add_argument('--use_quadprior_sft', default=True, action='store_true')


parser.add_argument('--denoise_weight', type=float, default=0)
parser.add_argument('--dataset_type', type=str, default="Select_BRISQUE_reweight_histmatch")
parser.add_argument('--lr', type=float, default=1e-4)
parser.add_argument('--scheduler_milestone', nargs="+", type=int, default=[10000])
parser.add_argument('--final_size', type=int, default=512)
parser.add_argument('--lpips_loss', type=float, default=1)
parser.add_argument('--ssim_loss', type=float, default=0)
parser.add_argument('--tv_weight', type=float, default=0)
parser.add_argument('--color_loss', type=float, default=0)
parser.add_argument('--exp_loss', type=float, default=0)
parser.add_argument('--select_num', type=int, default=2000)


config = parser.parse_args()

def test(config):
	DCE_net = Restormer(num_blocks=config.num_blocks, num_refinement_blocks=config.num_refinement_blocks, dim=config.dim, use_quadprior_sft=config.use_quadprior_sft).cuda()
	version = config.state_name.split('/')[-1].replace('.pth', '')

	stat = torch.load(config.state_name)
	DCE_net.load_state_dict(stat, strict=False)
	DCE_net.eval()

	if config.use_quadprior_sft:
		sys.path.append("..") 
		from cldm.model import load_state_dict
		from ciconv2d import PriorConv2d
		state_dict = load_state_dict('../checkpoints/COCO-final.ckpt', location='cpu')
		prior_conv_state = {}
		for name in state_dict.keys():
			if 'prior' in name:
				prior_conv_state[name.replace('_forward_module.control_model.prior_conv.', '')] = state_dict[name]
		from ciconv2d import PriorConv2d
		prior_conv = PriorConv2d('W', k=3, scale=0.0)
		prior_conv.load_state_dict(prior_conv_state)
		prior_conv.requires_grad = False
		prior_conv = prior_conv.cuda()

	factor = 64

	USE_128 = False
	if USE_128:
		save_path = f"results-{version}-320"
	else:
		save_path = f"results-{version}"

	if not os.path.exists(save_path):
		os.mkdir(save_path)

	
	Unsupervised_Test_Datasets = ["LOL"]

	print(save_path)

	with torch.no_grad():
		for dataset in Unsupervised_Test_Datasets:
			img_list = glob.glob(f"/mnt/netdisk/liyf/Low_Light_Datasets/test/{dataset}/low/*")
			for img_path in tqdm.tqdm(img_list):
				name = img_path.split("/")[-1]
				name = name.split(".")[0] + ".png"
				save_folder = f"{save_path}/{dataset}"
				result_path = f"{save_path}/{dataset}/{name}"

				data_lowlight = Image.open(img_path)
				data_lowlight = (np.asarray(data_lowlight)/255.0)

				if USE_128:
					data_lowlight = cv2.resize(data_lowlight, (320, 320))

				data_lowlight = torch.from_numpy(data_lowlight).float()
				data_lowlight = data_lowlight.permute(2,0,1)
				input_ = data_lowlight.cuda().unsqueeze(0)

				if not USE_128:
					h,w = input_.shape[2], input_.shape[3]
					H,W = ((h+factor)//factor)*factor, ((w+factor)//factor)*factor
					padh = H-h if h%factor!=0 else 0
					padw = W-w if w%factor!=0 else 0
					input_ = F.pad(input_, (0,padw,0,padh), 'reflect')
				if config.use_quadprior_sft:
					prior_input = prior_conv(input_)

					# Ablation: # 0:hue; 1:saturation; 2,3,4:RGB_order; 5:edge.
					# prior_input = prior_input[:,0:1,...].repeat(1,6,1,1)
					# prior_input = prior_input[:,1:2,...].repeat(1,6,1,1)
					# prior_input = prior_input[:,5:,...].repeat(1,6,1,1)
					# prior_input = torch.cat([prior_input[:,2:5,...], prior_input[:,2:5,...]], dim=1)
                    # print(prior_lowlight.shape)
		
					# Visualized!.
					# prior_input_vis = prior_input[:,[2,3,4], ...] - prior_input[:,[2,3,4], ...].min() / (prior_input[:,[2,3,4], ...].max() - prior_input[:,[2,3,4], ...].min())
					# torchvision.utils.save_image(prior_input_vis, './debug.jpg')
					restored = DCE_net(input_, prior_input) 
				else:
					restored = DCE_net(input_) 

				if not USE_128:
					restored = restored[:,:,:h,:w]

				if not os.path.exists(save_folder):
					os.makedirs(save_folder)
				torchvision.utils.save_image(restored, result_path)

if __name__ == '__main__':
	test(config)