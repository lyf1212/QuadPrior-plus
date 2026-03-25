from torch.nn import functional as F
import torch
import torch.nn as nn
import math

class GaussianSmoothing(nn.Module):
    """
    Apply gaussian smoothing on a
    1d, 2d or 3d tensor. Filtering is performed seperately for each channel
    in the input using a depthwise convolution.
    Arguments:
        channels (int, sequence): Number of channels of the input tensors. Output will
            have this number of channels as well.
        kernel_size (int, sequence): Size of the gaussian kernel.
        sigma (float, sequence): Standard deviation of the gaussian kernel.
        dim (int, optional): The number of dimensions of the data.
            Default value is 2 (spatial).
    """
    def __init__(self, channels, kernel_size, sigma, dim=2):
        super(GaussianSmoothing, self).__init__()
        kernel_size = [kernel_size] * dim
        sigma = [sigma] * dim

        self.kernel_size = kernel_size[0]
        # The gaussian kernel is the product of the
        # gaussian function of each dimension.
        kernel = 1
        meshgrids = torch.meshgrid(
            [
                torch.arange(size, dtype=torch.float32)
                for size in kernel_size
            ]
        )
        for size, std, mgrid in zip(kernel_size, sigma, meshgrids):
            mean = (size - 1) / 2
            kernel *= 1 / (std * math.sqrt(2 * math.pi)) * \
                      torch.exp(-((mgrid - mean) / std) ** 2 / 2)

        # Make sure sum of values in gaussian kernel equals 1.
        kernel = kernel / torch.sum(kernel)

        # Reshape to depthwise convolutional weight
        kernel = kernel.view(1, 1, *kernel.size())
        kernel = kernel.repeat(channels, *[1] * (kernel.dim() - 1))

        self.register_buffer('weight', kernel.cuda())
        self.groups = channels

        self.conv = F.conv2d


    def forward(self, input):
        """
        Apply gaussian filter to input.
        Arguments:
            input (torch.Tensor): Input to apply gaussian filter on.
        Returns:
            filtered (torch.Tensor): Filtered output.
        """
        pad = self.kernel_size  // 2
        input = F.pad(input,(pad,pad,pad,pad),mode='reflect')
        return self.conv(input, weight=self.weight, groups=self.groups)


class PyLap(torch.nn.Module):
    def __init__(self,num_levels=4):
        super(PyLap,self).__init__()
        self.num_levels = num_levels 
        self.gaussian = GaussianSmoothing(1,11,1)

        nograd = [self.gaussian]
        for module in nograd:
            for param in module.parameters():
                param.requires_grad=False

    def _smooth(self,x):
        b,c,h,w = x.size()
        x_pack = x.view(-1,1,h,w)

        x_pack_blur = self.gaussian(x_pack) 
        return x_pack_blur.view(b,-1,h,w)
    def forward(self,data,inverse=False):
        if not inverse:
            pyramid = []
            current_level = data 
            for level in range(self.num_levels):
                
                blurred = F.interpolate(current_level, scale_factor=0.5, mode='bilinear', align_corners=False)
                blurred = self._smooth(blurred)
                upsampled = F.interpolate(blurred, size=current_level.shape[2:], mode='bilinear', align_corners=False)
                residual = current_level - upsampled
                pyramid.append(residual)
                current_level = blurred

            pyramid.append(current_level)  # Add the lowest resolution image to the pyramid
            return pyramid
        else:
            restorer_x = data[-1]
            for level in range(len(data)-2,-1,-1):
                # print(restorer_x.shape)
                restorer_x = F.interpolate(restorer_x, size=data[level].shape[2:], mode='bilinear', align_corners=False)
                restorer_x += data[level] 
            return restorer_x

class pyramid_loss:
    def __init__(self, pyramid_level=5, details_layers=[0,1], loss_type='l1', details_weight=1):
        self.pyramid_level = pyramid_level
        self.pyramid = PyLap(pyramid_level)
        self.details_layers = details_layers
        if loss_type == 'l1':
            self.distance_measure = F.l1_loss 
        elif loss_type == 'l2':
            self.distance_measure = F.mse_loss
        else:
            raise NotImplementedError
        self.details_weight = details_weight

    def __call__(self, result, hist_match, enhance):
        feat_result = self.pyramid(result)  # TODO: merge with grad-loss.
        feat_hist_match = self.pyramid(hist_match)
        feat_enhance = self.pyramid(enhance)
        loss_details = 0
        loss_residual = 0
        for i in self.details_layers:
            # print(f'de:{i}')
            loss_details += self.distance_measure(feat_result[i], feat_hist_match[i])
        for i in range(self.pyramid_level):
            if i not in self.details_layers:
                # print(f'res:{i}')
                loss_residual += self.distance_measure(feat_result[i], feat_enhance[i])
        return loss_residual + self.details_weight * loss_details
    
if __name__ == '__main__':
    low = torch.rand(1,3,512,512).requires_grad_()
    res = torch.rand(1,3,512,512).requires_grad_()
    target = torch.rand(1,3,512,512).requires_grad_()
    l = pyramid_loss()
    loss = l(low, res, target)
    print(loss)
    loss.backward()
