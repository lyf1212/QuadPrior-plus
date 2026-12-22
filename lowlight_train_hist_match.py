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
import dataloader_hist_match
import Myloss
import numpy as np
from torchvision import transforms
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from paired_metrics import metric
import nni

from tqdm import tqdm

def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        m.weight.data.normal_(0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        m.weight.data.normal_(1.0, 0.02)
        m.bias.data.fill_(0)


def train(config):
    
    save_name = str(config.trail_name) + str(config.num_blocks).replace(', ', '_') + \
				"-" + str(config.num_refinement_blocks) + \
				"-" + str(config.dim) + \
				"-P"+ str(config.lpips_loss) + "-S" + str(config.ssim_loss) + \
                "-H" + str(config.histmatch_loss) + \
				"-sche" + str(config.scheduler_milestone) + "-lr" + str(config.lr) + \
				"-" + config.dataset_type + "-" + str(config.final_size) + \
				"-sft" + str(config.use_quadprior_sft) + "-grad_loss" + str(config.grad_loss) + "-pyramid_loss" + str(config.pyramid_loss)
    
    print(save_name)
    
    if config.use_quadprior_sft:
        from restormer_arch import Restormer
        DCE_net = Restormer(num_blocks=config.num_blocks, num_refinement_blocks=config.num_refinement_blocks, \
                        dim=config.dim, use_quadprior_sft=config.use_quadprior_sft).cuda()
    else:
        from restormer_arch_backup import Restormer
        DCE_net = Restormer(num_blocks=config.num_blocks, num_refinement_blocks=config.num_refinement_blocks, dim=config.dim).cuda()

    
    writer = SummaryWriter(log_dir="log_"+save_name)

    

    # return low_img, hist_match_img, high_img.
    train_dataset = dataloader_hist_match.lowlight_loader(config.dataset_type, final_size=config.final_size)        
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=config.train_batch_size, drop_last=True,
                                               shuffle=True, num_workers=config.num_workers, pin_memory=True)

    val_dataset = dataloader_hist_match.lowlight_loader('val', final_size=config.final_size, is_training=False)        
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=config.train_batch_size, drop_last=True,
                                               shuffle=False, num_workers=config.num_workers, pin_memory=True)
    
    import lpips

    import pytorch_ssim
    Loss_spa = pytorch_ssim.SSIM()


    def L1_loss(A, B):
        return torch.mean(torch.abs(A-B))

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, DCE_net.parameters()), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=config.scheduler_milestone, gamma=0.8)

    if config.lpips_loss > 0:
        import lpips
        lpips_fn = lpips.LPIPS(net='alex', spatial=False).cuda() # Can also set net = 'squeeze' or 'vgg'

    if config.use_quadprior_loss or config.use_quadprior_sft:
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

    if config.grad_loss > 0:
        from gradient_loss_quantile import gradient_loss
        grad_loss = gradient_loss(eps=config.grad_eps, lamda=config.grad_lamda, sigma=config.grad_sigma, if_norm=config.grad_norm)

    if config.pyramid_loss > 0:
        from pyramid_loss import pyramid_loss
        py_loss = pyramid_loss(details_weight=config.pyramid_detail_weight)

    min_score = 100000
    with tqdm(total=config.num_epochs*len(train_loader)) as pbar:
        for epoch in range(config.num_epochs):
            DCE_net.train()
            for iteration, (img_lowlight, img_histmatch, img_normallight) in enumerate(train_loader):

                img_lowlight = img_lowlight.cuda()
                img_histmatch = img_histmatch.cuda()
                img_normallight = img_normallight.cuda()

                if config.use_quadprior_sft:
                    prior_lowlight = prior_conv(img_lowlight)

                    # Ablation: # 0:hue; 1:saturation; 2,3,4:RGB_order; 5:edge.
                    # prior_lowlight = prior_lowlight[:,0:1,...].repeat(1,6,1,1)
                    # prior_lowlight = prior_lowlight[:,1:2,...].repeat(1,6,1,1)
                    # prior_lowlight = prior_lowlight[:,5:,...].repeat(1,6,1,1)
                    # prior_lowlight = torch.cat([prior_lowlight[:,2:5,...], prior_lowlight[:,2:5,...]], dim=1)
                    # print(prior_lowlight.shape)
                            
                enhanced_image = DCE_net(img_lowlight, prior_lowlight) if config.use_quadprior_sft else DCE_net(img_lowlight)
                
                loss_prior = 0
                if config.use_quadprior_loss:
                    prior_normallight = prior_conv(img_normallight)
                    prior_enhance = prior_conv(enhanced_image)
                    loss_prior = L1_loss(prior_enhance, prior_normallight) * config.quadprior_loss
                
                loss_mae = L1_loss(F.interpolate(img_normallight, scale_factor=config.downsample_scale), F.interpolate(enhanced_image, scale_factor=config.downsample_scale))

                # for ablation.
                loss_histmatch = L1_loss(img_histmatch, enhanced_image) * config.histmatch_loss
                
                if config.lpips_loss > 0:
                    loss_lpips = lpips_fn.forward(enhanced_image, img_normallight).mean() * config.lpips_loss
                else:
                    loss_lpips = 0
                
                if config.ssim_loss > 0:
                    loss_spa = 1 - Loss_spa(enhanced_image, img_normallight)
                else:
                    loss_spa = 0
                
                if config.grad_loss > 0:
                    loss_grad = grad_loss(enhanced_image, img_histmatch) * config.grad_loss
                else:
                    loss_grad = 0


                if config.pyramid_loss > 0:
                    loss_pyramid = py_loss(enhanced_image, img_histmatch, img_normallight) * config.pyramid_loss
                else:
                    loss_pyramid = 0

                loss_mae = 0
                loss = loss_mae + loss_histmatch + loss_lpips + loss_spa + loss_grad + loss_pyramid
                optimizer.zero_grad()
                loss.backward()


                writer.add_scalar('Train/all', loss, epoch*len(train_loader)+iteration)
                writer.add_scalar('Train/mae', loss_mae, epoch*len(train_loader)+iteration)
                if config.lpips_loss > 0:
                    writer.add_scalar('Train/lpips', loss_lpips, epoch*len(train_loader)+iteration)
                if config.ssim_loss > 0:
                    writer.add_scalar('Train/spatial', loss_spa, epoch*len(train_loader)+iteration)
                if config.grad_loss > 0:
                    writer.add_scalar('Train/grad', loss_grad, epoch*len(train_loader)+iteration)

                torch.nn.utils.clip_grad_norm(DCE_net.parameters(), config.grad_clip_norm)
                optimizer.step()
            
                pbar.update(1)

            
            DCE_net.eval()

            print("Validation and Testing")

            total_score = 0

            with torch.no_grad():
                for iteration, (img_lowlight, img_normallight) in enumerate(val_loader):
                    img_lowlight = img_lowlight.cuda()
                    img_normallight = img_normallight.cuda()
                    if config.use_quadprior_sft:
                        prior_lowlight = prior_conv(img_lowlight)
                        enhanced_image = DCE_net(img_lowlight, prior_lowlight)
                    else:
                        enhanced_image = DCE_net(img_lowlight)
                    total_score += torch.mean((enhanced_image - img_normallight) ** 2, dim=(1,2,3)).sum()
                                
            if (epoch+1) % 20 == 0:
                torch.save(DCE_net.state_dict(), config.snapshots_folder + f"{save_name}-Epoch{epoch}.pth")

            if min_score > total_score:
                min_score = total_score
                torch.save(DCE_net.state_dict(), config.snapshots_folder + f"{save_name}-Epoch{epoch}.pth")
                best_id = epoch

            scheduler.step()



if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    # path parameters.
    parser.add_argument('--snapshots_folder', type=str, default="snapshots/")

    # training parameters.
    parser.add_argument('--trail_name', type=str, default='ablation_woRGB_PYRAMID_5_1GRAD_0.8_5_2_P_ori')
    parser.add_argument('--weight_decay', type=float, default=0.0001)
    parser.add_argument('--grad_clip_norm', type=float, default=0.1)
    parser.add_argument('--num_epochs', type=int, default=100)
    parser.add_argument('--train_batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--scheduler_milestone', nargs="+", type=int, default=[10000])

    # network parameters.
    parser.add_argument('--num_blocks', nargs="+", type=int, default=[2,2,2,2])
    parser.add_argument('--num_refinement_blocks', type=int, default=2)
    parser.add_argument('--dim', type=int, default=8)
    parser.add_argument('--use_quadprior_sft', default=True, action='store_true')


    # loss weighting.
    parser.add_argument('--lpips_loss', type=float, default=2)
    parser.add_argument('--ssim_loss', type=float, default=0)
    # change Config.name.
    # change Config.name.
    # change Config.name.

    parser.add_argument('--histmatch_loss', type=float, default=0)
    parser.add_argument('--downsample_scale', type=float, default=1)

    parser.add_argument('--grad_loss', type=float, default=1)
    parser.add_argument('--grad_norm', type=bool, default=True)
    parser.add_argument('--grad_eps', type=float, default=0.8)
    parser.add_argument('--grad_lamda', type=float, default=5)
    parser.add_argument('--grad_sigma', type=float, default=2)

    parser.add_argument('--pyramid_loss', type=float, default=1)
    parser.add_argument('--pyramid_detail_weight', type=float, default=5)



    # dataset setting.
    parser.add_argument('--dataset_type', type=str, default="Selected_BRISQUE_reweight_hist_match")
    parser.add_argument('--final_size', type=int, default=512)





    config = parser.parse_args()


    params = nni.get_next_parameter()
    config = vars(config)
    config.update(params)
    config = argparse.Namespace(**config)

    if not os.path.exists(config.snapshots_folder):
        os.mkdir(config.snapshots_folder)
    

    print(config)
    train(config)

