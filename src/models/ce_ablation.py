import random
from asyncio.constants import LOG_THRESHOLD_FOR_CONNLOST_WRITES
import os
import copy
import time

import numpy as np
import tqdm

import torch
import pandas as pd
import clip.clip as clip
from clip.loss import ClipLoss

from src.args import parse_arguments
from torch.nn import functional as F
from src.datasets.common import get_dataloader, maybe_dictionarize
from src.datasets.domainnet import DomainNet, DomainNetRealTrain
from src.models.eval import evaluate
from src.models.modeling import ClassificationHead, CLIPEncoder, ImageClassifier, PCADropout
from src.models.utils import cosine_lr, torch_load, LabelSmoothing, get_logits, PCA_svd, get_dropout_scores
from src.models.zeroshot import get_zeroshot_classifier
from src.datasets.laion import get_data
import src.datasets as datasets
import src.templates as templates
from tqdm import tqdm

from src.utils.FTP import SGDP, AdamP


def ce_ablation(args, clip_encoder, classification_head, logger):
    assert args.train_dataset is not None, "Please provide a training dataset."
    logger.info('Fine-tuning Using CE Loss')
    model = clip_encoder

    if not 0 <= args.dropout_rate <= 1:
        raise ValueError("dropout_rate must be in [0,1]")
    dropout_modules = []
    if args.dropout_rate > 0:
        if torch.cuda.device_count() > 1:
            raise ValueError("PCA Feature Bank currently supports one GPU only; select one visible device") #保护措施
        visual = clip_encoder.model.visual
        if not hasattr(visual, 'transformer'):
            raise ValueError("PCA hooks require a visual Transformer")
        blocks = visual.transformer.resblocks  #一系列残差块  
        layer_indices = list(dict.fromkeys(args.dropout_layers))  
        if not layer_indices or any(i < 0 or i >= len(blocks) for i in layer_indices):
            raise ValueError("dropout_layers must select existing Transformer blocks")  #保护措施
        for index in layer_indices:
            block = blocks[index]
            for module in (block.attn, block.mlp):
                module.pca_batch_first = block.attn.batch_first
                dropout_modules.append(module)  # module被装填到dropout_modules列表中

    def register_dropout_hooks(dropout_modules):
        hooks = []
        for module in dropout_modules:
            module.dropout_percent = args.dropout_rate
            module.epoch = 0
            module.feature_bank = []
            module.dropout_scores = None
            hooks.append(module.register_forward_hook(dropout_hook))
        return hooks #hooks是一个列表，包含了所有注册的前向钩子函数的句柄。
    #每个钩子函数都与dropout_modules中的一个模块相关联，用于在前向传播时收集特征并应用PCA dropout。   

    hooks = register_dropout_hooks(dropout_modules)

    input_key = 'images'
    preprocess_fn = clip_encoder.train_preprocess #预处理
    image_enc = None
    clip_encoder.process_images = True
    print_every = 100
    template = getattr(templates, args.template) # 

    dataset_class = getattr(datasets, args.train_dataset)
    print(f"Training dataset {args.train_dataset}")

    if issubclass(dataset_class, DomainNet):  #判断是否是子集
        dataset = dataset_class(args,
                                preprocess_fn)
        num_batches = len(dataset.data_loader)
    else:
        dataset = dataset_class(preprocess_fn,
                                location=args.data_location,
                                batch_size=args.batch_size)
        num_batches = len(dataset.train_loader)  #batch的数量

    print(f"Num batches is {num_batches}")

    model = model.cuda()
    classification_head = classification_head.cuda()
    devices = list(range(torch.cuda.device_count()))
    logger.info('Using devices' + str(devices))
    model = torch.nn.DataParallel(model, device_ids=devices)
    classification_head = torch.nn.DataParallel(classification_head,
                                                device_ids=devices)  #并行计算
    classification_head.train()
    model.train() #def ce_ablation中已经自动包含了model.train()，无需再次调用，但是在optimizer的选择上会有多种方案

    if args.optm == 'adamw':
        clip_params = list(model.parameters())
        total_params = clip_params
        params = [p for p in total_params if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
        print('optimizer: AdamW')

    elif args.optm == "sgdp":
        # Initalize optimizer parameters
        optimizer_params = {
            "lr": args.lr,
            "weight_decay": args.wd,
            "momentum": 0.9,
            "nesterov": True,
            "k": 1,
            "exclude_set": {'module.head.weight', 'module.head.bias'}
        }
        # Cache pre-trained model weights
        params_to_opt = [x[1] for x in model.named_parameters() if x[1].requires_grad]
        params_to_opt_name = [x[0] for x in model.named_parameters() if x[1].requires_grad]
        params_anchor = copy.deepcopy(params_to_opt)
        param_group = [{'params': params_to_opt,
                        'pre': params_anchor,
                        'name': params_to_opt_name}]
        optimizer = SGDP(param_group, **optimizer_params)
        print('optimizer: SGDP')

    elif args.optm == "adamp":
        # Initalize optimizer parameters
        optimizer_params = {
            "lr": args.lr,
            "weight_decay": args.wd,
            "k": 1,
            "exclude_set": {'module.head.weight', 'module.head.bias'}
        }

        # Cache pre-trained model weights
        params_to_opt = [x[1] for x in model.named_parameters() if x[1].requires_grad]
        params_to_opt_name = [x[0] for x in model.named_parameters() if x[1].requires_grad]
        params_anchor = copy.deepcopy(params_to_opt)
        param_group = [{'params': params_to_opt,
                        'pre': params_anchor,
                        'name': params_to_opt_name}]
        optimizer = AdamP(param_group, **optimizer_params)
        print('optimizer: AdamP')   #载入预训练好的模型权重

    else:
        optimizer_params = {
            "lr": args.lr,
            "weight_decay": args.wd,
            "momentum": 0.9,
            "nesterov": True,
        }
        optimizer = torch.optim.SGD(model.parameters(), **optimizer_params)
        print('optimizer: SGD')

    scheduler = cosine_lr(optimizer, args.lr, args.warmup_length,
                          args.epochs * num_batches, args.min_lr)

    ###Code for CE Ablation
    all_texts = []
    for classname in dataset.classnames:
        texts = []
        for t in template:
            texts.append(t(classname))
        texts = clip.tokenize(texts)  # tokenize
        all_texts.append(texts)

    all_texts = torch.stack(all_texts, dim=0)  #文本提示词拼接

    assert all_texts.shape[0] == len(dataset.classnames)
    assert all_texts.shape[1] == len(template)
    assert all_texts.shape[2] == 77
    #######

    stats = []
    for epoch in tqdm(range(args.epochs), desc="Training Epochs"):
        print("Epoch : ", epoch)
        epoch_stats = {}
        epoch_stats['epoch'] = epoch   #标记epoch轮数
        id_ce_loss_sum = 0
        for module in dropout_modules:
            module.epoch = epoch
        model.train()
        model = model.cuda()
        classification_head.train()
        data_loader = get_dataloader(dataset,
                                     is_train=True,
                                     args=args,
                                     image_encoder=image_enc)

        for i, batch in tqdm(enumerate(data_loader)):
            start_time = time.time()
            step = i + epoch * num_batches #标记batch的总数，相当于是说现在到了第几个batch
            if epoch != -1:
                scheduler(step)
            optimizer.zero_grad()  #清空梯度

            batch = maybe_dictionarize(batch)
            inputs = batch[input_key].cuda()
            labels = batch['labels'].cuda()

            # sample prompts for #C classes
            b = torch.arange(len(dataset.classnames))
            s = torch.randint(low=0,
                              high=all_texts.shape[1],
                              size=(all_texts.shape[0],))
            current_texts = all_texts[b, s, :]  #文本提示词有随机性
            current_texts = current_texts.cuda()
            assert current_texts.shape[0] == len(dataset.classnames)
            assert current_texts.shape[1] == 77

            ft_image_features = model(inputs, None)
            ft_text_features = model(None, current_texts)
            ft_image_features = ft_image_features / ft_image_features.norm(
                dim=-1, keepdim=True)
            ft_text_features = ft_text_features / ft_text_features.norm(
                dim=-1, keepdim=True)      #二次预处理
            logit_scale = model.module.model.logit_scale.exp()
            # 每个batch都会有预处理的文本提示词，ft_image_features是图像特征，ft_text_features是文本特征
            #每个batch都会计算交叉熵
            assert ft_text_features.shape[0] == len(dataset.classnames)
            logits = logit_scale * ft_image_features @ ft_text_features.T
            xent_loss = F.cross_entropy(logits, labels)   #每个batch的交叉熵损失

            xent_loss.backward()
            optimizer.step() #反向传播

            id_ce_loss_sum += xent_loss.item() #batch的交叉熵损失累加

            if i % print_every == 0:  #进度记录
                percent_complete = 100 * i / num_batches
                logger.info(
                    f"Train Epoch: {epoch} [{percent_complete:.0f}% {i}/{num_batches}]\t"
                    f"ID FLYP Loss: {xent_loss.item():.4f}")
                print(
                    f"Train Epoch: {epoch} [{percent_complete:.0f}% {i}/{num_batches}]\t"
                    f"ID FLYP Loss: {xent_loss.item():.4f}")

        # 每个 epoch 结束时：随机选择一层 计算 PCA 和更新 dropout scores
        def pca_steps(dropout_modules, random=False):

            def update_dropout_scores(dropout_module):
                feature_bank = torch.cat(dropout_module.feature_bank, dim=0) 
                _, pca_weights, pca_info = PCA_svd(feature_bank, 384, return_info=True) #对feature_bank进行PCA降维
                dropout_module.pca_info = pca_info  #保存基本信息
                dropout_scores = get_dropout_scores(pca_weights) #原始通道在主成分中的评分
                dropout_module.dropout_scores = dropout_scores  # 更新 dropout scores

            def reset_feature_bank(dropout_module):
                dropout_module.feature_bank = []  # 清空 feature_bank

            def reset_dropout_scores(dropout_module):
                dropout_module.dropout_scores = None #清空dropout scores

            def select_dropout_layer(dropout_layers):
                dropout_layer = np.random.choice(dropout_layers)
                index = dropout_layers.index(dropout_layer)
                return index   #随机选择被dropout的层

            if not dropout_modules:
                return
            target_layer_idx = select_dropout_layer(layer_indices) if random else 0
            # print("next_dropout_layers: ", args.dropout_layers[target_layer_idx])
            down = 2 * target_layer_idx
            up = 2 * (target_layer_idx + 1)

            for idx, dropout_module in enumerate(dropout_modules):
                # 判断是否在随机模式下需要跳过更新
                if random and not (down <= idx < up):
                    reset_dropout_scores(dropout_module)
                    reset_feature_bank(dropout_module)
                    continue  # 跳过当前循环，进入下一次迭代

                # 更新 dropout_scores 和 feature_bank
                update_dropout_scores(dropout_module)
                reset_feature_bank(dropout_module)

        pca_steps(dropout_modules)

        id_ce_loss_avg = id_ce_loss_sum / num_batches  #平均batch的交叉熵损失

        # Evaluate
        args.current_epoch = epoch
        classification_head_new = get_zeroshot_classifier(
            args, model.module.model)
        classification_head_new = classification_head_new.cuda()

        eval_results = evaluate(model, args, classification_head_new,
                                epoch_stats, logger)  #当所有batch训练完后，进行评估

        # Saving model
        if args.save is not None:
            os.makedirs(args.save, exist_ok=True)
            model_path = os.path.join(args.save, f'checkpoint_{epoch}.pt')
            logger.info('Saving model to' + str(model_path))
            model.module.save(model_path)
            optim_path = os.path.join(args.save, f'optim_{epoch}.pt')
            torch.save(optimizer.state_dict(), optim_path)

        ood_acc = 0
        num_datasets = 0
        for k, v in epoch_stats.items():
            if 'Accuracy' in k:
                if k == 'ImageNet Accuracy':
                    # ignore the ID acc term
                    continue
                ood_acc += v
                num_datasets += 1
        if num_datasets != 0:
            ood_acc = ood_acc / num_datasets
        else:
            ood_acc = 0

        epoch_stats['Avg OOD Acc'] = round(ood_acc, 4)
        logger.info(f"Avg OOD Acc : {ood_acc:.4f}")
        logger.info(f"Avg ID CE Loss : {id_ce_loss_avg:.4f}")
        epoch_stats['Avg ID CE Loss'] = round(id_ce_loss_avg, 4)
        stats.append(epoch_stats)
        stats_df = pd.DataFrame(stats)
        log_dir = "expt_logs/" + args.exp_name + "/" + "_BS" + str(
            args.batch_size) + "_WD" + str(args.wd) + "_LR" + str(args.lr) + "_run" + str(args.run)
        os.makedirs(log_dir, exist_ok=True)
        stats_df.to_csv(log_dir + '/stats.tsv', sep='\t')

    for hook in hooks:
        hook.remove()
    if args.save is not None:
        return model_path


def dropout_hook(module, input, output, mode='no_flatten'):
    # no_grad does not disable hooks; eval must explicitly bypass both operations.
    if not module.training:
        return output
    tensor = output[0] if isinstance(output, tuple) else output
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 3:
        raise ValueError("PCA hook requires a three-dimensional token tensor")
    batch_first = getattr(module, 'pca_batch_first', False)
    if mode == 'no_flatten':
        feature = tensor[:, 0, :] if batch_first else tensor[0, :, :]
    else:
        feature = tensor.mean(dim=1 if batch_first else 0)
    module.feature_bank.append(feature.detach().to(device='cpu', copy=True))
    if module.epoch > 0 and module.dropout_scores is not None:
        dropout_layer = PCADropout(percent=module.dropout_percent,
                                   dropout_scores=module.dropout_scores)
        masked = dropout_layer(tensor)
        return (masked,) + output[1:] if isinstance(output, tuple) else masked
    return output

# def dropout_hook_no_flatten(module, input, output):
#     """收集输出并应用 dropout（如果不是第 0 轮）"""
#     # 将输出特征存储到 feature_bank
#     if isinstance(output, tuple):
#         module.feature_bank.append(output[0][0, :, :].cpu().detach())
#     else:
#         if output.ndimension() == 3:
#             module.feature_bank.append(output[0, :, :].cpu().detach())
#         else:
#             module.feature_bank.append(output.cpu().detach())
#
#     # 如果不是第 0 轮，应用基于 PCA 的 dropout
#     if module.epoch > 0:
#         dropout_layer = PCADropout(percent=module.dropout_percent, dropout_scores=module.dropout_scores)
#         return dropout_layer(output)
#     return output
#
#
# def dropout_hook_mean(module, input, output):
#     if isinstance(output, tuple):
#         mean_output = torch.mean(output[0], dim=0)
#     else:
#         mean_output = torch.mean(output, dim=0)
#
#     module.feature_bank.append(mean_output.cpu().detach())
#
#     if module.epoch > 0:
#         dropout_layer = PCADropout(percent=module.dropout_percent, dropout_scores=module.dropout_scores)
#         return dropout_layer(output)
#     return output
#

# def dropout_hook_flatten(module, input, output):
#     """收集输出并应用 dropout（如果不是第 0 轮）"""
#     # 将输出特征存储到 feature_bank
#     token_num, batch_size, feature_dim = output[0].shape
#     flatten_output = output[0].view(batch_size * token_num, feature_dim)  # flatten feature
#     # print(flatten_output.shape)
#     module.feature_bank.append(flatten_output.cpu().detach())
#
#     # 如果不是第 0 轮，应用基于 PCA 的 dropout
#     if module.epoch > 0:
#         dropout_layer = PCADropout(percent=module.dropout_percent, dropout_scores=module.dropout_scores)
#         return dropout_layer(output)
#     return output

# def dropout_hook_incremental(module, input, output):
#     # print("Dropout Hook Triggered")
#     # print(f"Zero elements before dropout: {(output == 0).sum().item()}")  # 输出张量的原始数据
#
#     if module.dropout_scores is not None:
#         theta = module.theta
#
#         X = output
#         R = 384
#         _, W = PCA_svd(X, R, center=True)
#         dropout_scores = get_dropout_score(W)
#
#         module.dropout_scores = theta * module.dropout_scores + (1 - theta) * dropout_scores
#
#     dropout_layer = PCADropout(percent=module.dropout_percent, dropout_scores=module.dropout_scores)
#
#     output = dropout_layer(output)
#
#     # zero_count = (output == 0).sum().item()  # 统计为零的元素数量
#     # print(f"Zero elements after dropout: {zero_count}")
#     return output
