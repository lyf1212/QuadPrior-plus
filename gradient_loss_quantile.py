import cv2
import numpy as np
import torch
import torchvision
import torchvision.transforms.functional as ttf
import torch.nn as nn
from torch.nn import functional as F

class Grad_Calculator(nn.Module):
    def __init__(self, if_norm=True):
        super().__init__()
        grad_x_kernel = torch.tensor([[1, 0, -1],[2,0,-2],[1,0,-1]], dtype=torch.float32, device='cuda')
        self.grad_x_conv = nn.Conv2d(1, 1, kernel_size=3, stride=1, padding=1, bias=False).cuda()
        self.grad_x_conv.weight = nn.Parameter(grad_x_kernel.unsqueeze(0).unsqueeze(0).repeat(1,3,1,1), requires_grad=False)

        grad_y_kernel = torch.tensor([[1, 2, 1], [0, 0, 0],[-1, -2, -1]], dtype=torch.float32, device='cuda')
        self.grad_y_conv = nn.Conv2d(1, 1, kernel_size=3, stride=1, padding=1, bias=False).cuda()
        self.grad_y_conv.weight = nn.Parameter(grad_y_kernel.unsqueeze(0).unsqueeze(0).repeat(1,3,1,1), requires_grad=False)

        self.if_norm = if_norm

    def forward(self, x):
        def norm(x):
            return (x - x.min()) / (x.max() - x.min())
        
        if self.if_norm:
            grad_x = norm(self.grad_x_conv(x))
            grad_y = norm(self.grad_y_conv(x))
        else:
            grad_x = self.grad_x_conv(x)
            grad_y = self.grad_y_conv(x)

        return grad_x, grad_y

class gradient_loss:
    def __init__(self, eps, lamda=5, sigma=1, loss_type='l1', if_norm=True):
        self.eps = eps
        self.lamda = lamda
        self.sigma = sigma
        self.gradient_fn = Grad_Calculator(if_norm)
        self.visualize = False
        if loss_type == 'l1':
            self.distance_measure = F.l1_loss 
        elif loss_type == 'l2':
            self.distance_measure = F.mse_loss
        else:
            raise NotImplementedError

    def smooth_fn(self, x, M, mask):
        # amplify small gradient, constraint gradient explode on larger ones.
        K = 1 + self.lamda * torch.exp(- M / self.sigma)
        if self.visualize:
            grad_vis = K*x*mask
            print(grad_vis.shape)
            grad_vis_np = grad_vis[0].cpu().detach().numpy().transpose(1,2,0)
            np.save('./grad_amplified.npy', grad_vis_np)
        return K * x * mask

    def __call__(self, result, target, visualize=False):
        '''
            result/target: [0, 1], bchw, c=3, rgb.
        '''
        grad_x_res, grad_y_res = self.gradient_fn(result)
        grad_x_gt, grad_y_gt = self.gradient_fn(target)

        # avoid amplifying noises.
        M_gt = torch.sqrt(grad_x_gt**2 + grad_y_gt**2)
        if visualize:
            self.visualize = visualize
            M_gt_vis = M_gt
            M_gt_vis_np = M_gt_vis[0].cpu().detach().numpy().transpose(1,2,0)
            np.save('./M_gt.npy', M_gt_vis_np)

        mask_gt = torch.ones_like(M_gt)
        thres = torch.quantile(M_gt, torch.tensor(self.eps, device='cuda'))
        # print(thres)
        mask_gt[M_gt < thres] = 0

        x_loss = self.distance_measure(grad_x_res, self.smooth_fn(grad_x_gt, M_gt, mask_gt))
        y_loss = self.distance_measure(grad_y_res, self.smooth_fn(grad_y_gt, M_gt, mask_gt))

        if visualize:
            grad_vis = grad_y_res
            grad_vis_np = grad_vis[0].cpu().detach().numpy().transpose(1,2,0)
            np.save('./grad_res.npy', grad_vis_np)

        loss = x_loss + y_loss

        return loss
        

if __name__ == '__main__':
    l_g = gradient_loss(eps=0.9, lamda=10, sigma=2, if_norm=False)
    img_gt = cv2.imread('/mnt/netdisk/liyf/QuadPrior-main/image_results/LOL_v2_results/low00691.png')
    img_res = cv2.imread('/mnt/netdisk/liyf/QuadPrior-main/lightweight/results-21.63-18.76-[2_2_2_2]-2-8-Dw0-P2-S2-ds_scale0.25-E0-sche[10000]-lr0.00012-Selected_BRISQUE_reweight_hist_match-512-sftTrue-prior_lossFalse-newPriorSFT2_mixtest-Epoch102/LOL_v2/low00691.png')
    img_res = cv2.resize(img_res, dsize=(img_gt.shape[1], img_gt.shape[0]))
    def img_2_tensor(x):
        return torch.tensor(x.transpose(2,0,1)/255., device='cuda', dtype=torch.float32).unsqueeze(0)
    img_res_t, img_gt_t = img_2_tensor(img_res), img_2_tensor(img_gt)
    loss = l_g(img_res_t, img_gt_t, visualize=True)
    print(loss)
