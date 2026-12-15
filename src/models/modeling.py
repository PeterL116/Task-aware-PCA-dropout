import torch
import copy

from torch import nn
from torch.nn import functional as F

import clip.clip as clip

from src.models import utils
import open_clip

from src.models.utils import GumbelSigmoidMask, get_dropout_mask


class CLIPEncoder(torch.nn.Module):
    def __init__(self, args, keep_lang=False):
        super().__init__()
        if args.model == 'ViT-L-14':
            self.model, self.train_preprocess, self.val_preprocess = open_clip.create_model_and_transforms(
                args.model, pretrained='laion400m_e31')
        elif args.model == 'ViT-B-16':
            print("****************Loading ViTB16 from openCLIP****************")
            self.model, self.train_preprocess, self.val_preprocess = open_clip.create_model_and_transforms(
                args.model, pretrained='laion400m_e31')
        else:
            self.model, self.train_preprocess, self.val_preprocess = clip.load(
                args.model, args.device, jit=False)
        self.cache_dir = args.cache_dir

    def forward(self, images, text=None):
        assert self.model is not None
        # if text==None:
        #     return self.model.encode_image(images)
        # else:
        if images is None:
            return self.model.encode_text(text)
        if text is None:
            return self.model.encode_image(images)
        return self.model(images, text)

    def save(self, filename):
        print(f'Saving clip encoder to {filename}')
        utils.torch_save(self, filename)
        # torch.save(self.model, filename)

    @classmethod
    def load(cls, filename, logger=None):
        print(f'Loading image encoder from {filename}')
        if logger != None:
            logger.info(f'Loading image encoder from {filename}')
        return utils.torch_load(filename)


class PCADropout(nn.Module):
    def __init__(self, percent=0.3, dropout_scores=None):
        super().__init__()
        if dropout_scores is None:
            self.register_buffer("dropout_mask", torch.tensor(1.))
        else:
            self.register_buffer("dropout_mask", get_dropout_mask(dropout_scores.detach(), percent))

    def forward(self, x):
        if self.training:
            if self.dropout_mask.ndim and self.dropout_mask.shape[-1] != x.shape[-1]:
                raise ValueError("PCA mask and activation channel dimensions differ")
            return x * self.dropout_mask.to(device=x.device, dtype=x.dtype)
        else:
            return x


# class DropoutCLIPEncoder(CLIPEncoder):
#     def __init__(self, args, keep_lang=False):
#         super().__init__(args, keep_lang=False)
#         self.dropout = PCADropout()
#
#     def forward(self, images, text=None):
#         # 获取 CLIP 的视觉模型部分
#         visual = self.model.visual
#
#         # 前向传播到 ln_post
#         x = visual.conv1(images)  # shape = [*, width, grid, grid]
#         x = x.reshape(x.shape[0], x.shape[1], -1)  # shape = [*, width, grid ** 2]
#         x = x.permute(0, 2, 1)  # shape = [*, grid ** 2, width]
#         x = torch.cat(
#             [visual.class_embedding.to(x.dtype)
#              + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), x],
#             dim=1)  # shape = [*, grid ** 2 + 1, width]
#         x = x + visual.positional_embedding.to(x.dtype)
#         x = visual.ln_pre(x)
#
#         x = x.permute(1, 0, 2)  # NLD -> LND
#         x = visual.transformer(x)
#         x = x.permute(1, 0, 2)  # LND -> NLD
#
#         x = visual.ln_post(x[:, 0, :])  # 获取 ln_post 输出
#
#         # 在 ln_post 后应用自定义 Dropout
#         x = self.dropout(x)
#
#         # 应用 proj（如果存在）
#         if visual.proj is not None:
#             x = x @ visual.proj
#
#         return x
#
#     def save(self, filename):
#         print(f'Saving pca clip encoder to {filename}')
#         utils.torch_save(self, filename)


class MaskedCLIPEncoder(CLIPEncoder):
    def __init__(self, args, keep_lang=False):
        super().__init__(args, keep_lang)
        self.params_to_exclude = ["bias", "positional_embedding", "ln", "ln_pre", "ln_post", "ln_final"]
        self.pruning_params = nn.ParameterDict(
            {name.replace('.', '_') + '_mask': GumbelSigmoidMask(param.shape)
             for name, param in self.model.named_parameters()
             if not any(exclusion in name for exclusion in self.params_to_exclude)})

    def forward(self, images, text=None):
        assert self.model is not None
        for name, param in self.model.named_parameters():
            if not any(exclusion in name for exclusion in self.params_to_exclude):
                modified_name = name.replace('.', '_') + '_mask'
                if modified_name in self.pruning_params:
                    soft_mask = self.pruning_params[modified_name].sample(hard=False).data
                param.data *= soft_mask
        return self.model(images, text)

    def save(self, filename):
        print(f'Saving masked clip encoder to {filename}')
        utils.torch_save(self, filename)


class ClassificationHead(torch.nn.Linear):
    def __init__(self, normalize, weights, biases=None, shape=[512, 1000]):
        if weights is not None:
            output_size, input_size = weights.shape
            super().__init__(input_size, output_size)
        else:
            super().__init__(shape[0], shape[1])
        self.normalize = normalize
        if weights is not None:
            self.weight = torch.nn.Parameter(weights.clone())

        if biases is not None:
            self.bias = torch.nn.Parameter(biases.clone())
        else:
            self.bias = torch.nn.Parameter(torch.zeros_like(self.bias))

    def forward(self, inputs):
        if self.normalize:
            inputs = inputs / inputs.norm(dim=-1, keepdim=True)
        return super().forward(inputs)

    def save(self, filename):
        print(f'Saving classification head to {filename}')
        utils.torch_save(self, filename)

    @classmethod
    def load(cls, filename, logger=None):
        print(f'Loading classification head from {filename}')
        if logger != None:
            logger.info(f'Loading classification head from {filename}')
        return utils.torch_load(filename)


class ImageClassifier(torch.nn.Module):
    def __init__(self,
                 image_encoder,
                 classification_head,
                 process_images=True):
        super().__init__()
        self.image_encoder = image_encoder
        self.classification_head = classification_head
        self.process_images = process_images
        if self.image_encoder is not None:
            self.train_preprocess = self.image_encoder.train_preprocess
            self.val_preprocess = self.image_encoder.val_preprocess

    def forward(self, inputs):
        if self.process_images:
            inputs = self.image_encoder(inputs)
        outputs = self.classification_head(inputs)
        return outputs

    def save(self, filename):
        print(f'Saving image classifier to {filename}')
        utils.torch_save(self, filename)

    @classmethod
    def load(cls, filename):
        print(f'Loading image classifier from {filename}')
        return utils.torch_load(filename)


class ImageClassifier_Norm(torch.nn.Module):
    def __init__(self,
                 image_encoder,
                 classification_head,
                 process_images=True):
        super().__init__()
        self.image_encoder = image_encoder
        self.classification_head = classification_head
        self.process_images = process_images
        if self.image_encoder is not None:
            self.train_preprocess = self.image_encoder.train_preprocess
            self.val_preprocess = self.image_encoder.val_preprocess

    def forward(self, inputs):
        if self.process_images:
            inputs = self.image_encoder(inputs)
        inputs = inputs / inputs.norm(dim=-1, keepdim=True)
        outputs = self.classification_head(inputs)
        return outputs

    def save(self, filename):
        print(f'Saving image classifier to {filename}')
        utils.torch_save(self, filename)

    @classmethod
    def load(cls, filename):
        print(f'Loading image classifier from {filename}')
        return utils.torch_load(filename)


class ImageEncoder(torch.nn.Module):
    def __init__(self, args, keep_lang=False):
        super().__init__()

        self.model, self.train_preprocess, self.val_preprocess = clip.load(
            args.model, args.device, jit=False)

        self.cache_dir = args.cache_dir

        if not keep_lang and hasattr(self.model, 'transformer'):
            delattr(self.model, 'transformer')

    def forward(self, images):
        assert self.model is not None
        return self.model.encode_image(images)

    def save(self, filename):
        print(f'Saving image encoder to {filename}')
        utils.torch_save(self, filename)

    @classmethod
    def load(cls, filename):
        print(f'Loading image encoder from {filename}')
        return utils.torch_load(filename)
