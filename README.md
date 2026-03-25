## QuadPrior++: Multi-dimension Augmented Physical Prior for Zero-Reference Illumination Enhancement [**TPAMI'25**]
Author: [Haofeng Huang*](https://huangerbai.github.io/), [Yifan Li*](https://lyf1212.github.io/), [Wenjing Wang](https://daooshee.github.io/website/), [Wenhan Yang](https://flyywh.github.io/), [Ling-Yu Duan](https://scholar.google.com/citations?user=hsXZOgIAAAAJ&hl=en), and [Jiaying Liu](http://39.96.165.147/people/liujiaying.html).
<div align="center">
<img src="./logo_final.png" alt="logo" width="50%">
</div>

This is the official PyTorch code for our paper QuadPrior++: Multi-dimension Augmented Physical Prior for Zero-Reference Illumination Enhancement.

## 👓 Our **Key Features** includes:
- **Zero-shot Low-light Enhancement**, which models the illumination-invariant nature through an intrinsic prior and only needs normal-light data for training.
- **Highly Efficient Distillation Framework**, which achieves 231 times faster and 3,368 times lightweight.
- **Wide-range Application & Clear Interpretability**, which can be applied to diverse light conditions (*eg.* over-exposed scenarios), and uncover the enhancement process precisely.

 
## Setup
### 🖥️ Environment Preparation
We highly recommend to create a new conda environment:
```
conda env create -f environment.yaml
conda activate quadprior
```
We have tested our model on CUDA11.8. You can download correct version of `torch`, `torchvision` from [this website](https://pytorch.org/get-started/previous-versions/).

### 🔥 Checkpoint download
You can download original checkpoints of [QuadPrior](https://github.com/daooshee/QuadPrior) follows their instructions. **Thanks for their wonderful works!**

The distillation models have been attached in this repo, including `fidelity.pth` focused on precise reconstruction, and `perceptual.pth` focused on more plausible human perceptuality.

### 💾 Dataset Preparation
As for **training set**, we adopt LOL and LSRW. Please refer to their brilliant works for more details!

You can download the datasets in following links:

LOL-v1 [Baidu Disk](https://pan.baidu.com/s/1ZAC9TWR-YeuLIkWs3L7z4g?pwd=cyh2) (code: `cyh2`), [Google Drive](https://drive.google.com/file/d/1L-kqSQyrmMueBh_ziWoPFhfsAh50h20H/view?usp=sharing)

LOL-v2 [Baidu Disk](https://pan.baidu.com/s/1X4HykuVL_1WyB3LWJJhBQg?pwd=cyh2) (code: `cyh2`), [Google Drive](https://drive.google.com/file/d/1Ou9EljYZW8o5dbDCf9R34FS8Pd8kEp2U/view?usp=sharing)

LSRW [Baidu Disk](https://pan.baidu.com/s/1XHWQAS0ZNrnCyZ-bq7MKvA)


Then put them into `./data`. In addition, we leverage a *reweight sampling* strategy during training, by reschedule the sampling probability ordered by a non-reference image quality assessment metric, [BRISQUE](https://github.com/rehanguha/brisque). The results are in `./data_brisque_LOL+LSRW`.

As for **testing set**, we adopt LOL, LSRW, and Adobe-FiveK. Please refer to their offical website for more information.

### 🤗 Code Preparation
First, clone the repo `QuadPrior`:
```
git clone https://github.com/daooshee/QuadPrior.git
```
Then, set the directory to be parallel with our codes:
```
- annotator
- assets
- checkpoints
...
- train.py
===============================
(The above are from QuadPrir repo)
(The followings are our codes)
===============================
- data
...
- gradient_loss_quantile.py
- pyramid_loss.py
...
```



## 🚀 Test
```
python lowlight_test.py
```
We provide `paired_metrics.py` to calculate PSNR, SSIM, LPIPS and LOE.

We adopt [PyIQA](https://github.com/chaofengc/IQA-PyTorch) to calculate Non-reference metrics. Thanks for their works!

### 🏃Train
```
python lowlight_train_hist_match.py
```

#### Note

We use filtered data for distillation. In detail, we calculate BRISQUE on generated images from main model and sorted. We sample the images with higher scores with higher probablity (Line 51 & 138).

We have not checked the version without this trick due to other research program. Feel free to contact if you have any confusion.

-------



If you have any questions, you can submit an Issue or contact liyifan02@stu.pku.edu.cn.

If you find our code useful, please consider citing our paper.

```
@article{quadprior++,
  title={{QuadPrior++}: Multi-dimension Augmented Physical Prior for Zero-Reference Illumination Enhancement }, 
  author={Haofeng Huang*, Yifan Li*, Wenjing Wang, Wenhan Yang, Ling-Yu Duan, and Jiaying Liu},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence}, 
  year={2025},
}
```

-------
