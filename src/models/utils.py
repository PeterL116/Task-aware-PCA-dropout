import os
import torch
import pickle

from torch import nn
from tqdm import tqdm
import math
import numpy as np


def compute_model_diff(model0, model1, device='cuda'):
    """
    Computes the parameter differences between two models (model0 and model1) at the filter level,
    and includes the layer names in the output. This function ensures both models are on the same device.
    
    Args:
        model0 (torch.nn.Module): The zero-shot (original) CLIP model.
        model1 (torch.nn.Module): The fine-tuned CLIP model.
        device (str): The device to move both models to ('cpu' or 'cuda').
        
    Returns:
        diff (dict): A nested dictionary where `diff[layer_name][channel_num]` gives the parameter difference
                     (scalar) for each filter/channel in the model.
    """
    diff = {}

    # Move both models to the specified device
    model0 = model0.to(device)
    model1 = model1.to(device)

    params_to_exclude = ["bias", "positional_embedding", "ln", "ln_pre", "ln_post", "ln_final"]

    for (name0, param0), (name1, param1) in tqdm(zip(model0.named_parameters(), model1.named_parameters())):

        # Check if the layer names match and parameter shapes match (important for safe comparison)
        if name0 != name1:
            print(f"Layer name mismatch: {name0} vs {name1}")
            continue
        if param0.shape != param1.shape:
            print(f"Skipping layer {name0} due to shape mismatch: {param0.shape} vs {param1.shape}")
            continue

        if not any(exclude in name0 for exclude in params_to_exclude):
            # Initialize the dictionary for the current layer
            diff[name0] = {}
            diff2 = torch.abs(param0 - param1)

            # If the parameter is a weight tensor with dimensions (out_channels, in_channels, kernel_size)
            # or (out_channels, in_features) etc., calculate the difference for each filter
            if len(diff2.shape) >= 2:  # filters exist in 2D and above
                for channel_num in range(diff2.shape[0]):  # Loop over output channels
                    normalized_diff2 = diff2 / torch.norm(diff2)

                    if len(normalized_diff2.shape) == 2:
                        normalized_diff2 = normalized_diff2.max(dim=-1)[0]
                    elif len(normalized_diff2.shape) == 3:
                        normalized_diff2 = normalized_diff2.max(dim=-1)[0].max(dim=-1)[0]
                    elif len(normalized_diff2.shape) == 4:
                        normalized_diff2 = normalized_diff2.max(dim=-1)[0].max(dim=-1)[0].max(dim=-1)[0]
                    # Compute the scalar difference (sum of absolute differences) between corresponding filters
                    diff[name0][channel_num] = normalized_diff2[channel_num].item()
    return diff


def PCA_svd(X, R, center=True, return_info=False):
    """Centered thin SVD on the input device; request R, use min(R,N,D).

    Scores remain unweighted squared PCA loadings. Variance is diagnostic only.
    """
    if not isinstance(X, torch.Tensor):
        raise TypeError("X must be a torch.Tensor")

    if X.dim() != 2 or min(X.shape) == 0:
        raise ValueError("PCA requires a non-empty [N,D] matrix")
    if not isinstance(R, int) or R < 1:
        raise ValueError("R must be a positive integer")
    X = X.detach().to(dtype=torch.float64 if X.dtype == torch.float64 else torch.float32)
    if not torch.isfinite(X).all():
        raise ValueError("PCA features must be finite")
    X_center = X - X.mean(dim=0, keepdim=True) if center else X
    _, singular_values, vh = torch.linalg.svd(
        X_center, full_matrices=False, driver='gesvd' if X_center.is_cuda else None) #singular_values是一维的
    v = vh.transpose(-2, -1)
    effective_R = min(R, v.shape[1])
    W = v[:, :effective_R]
    reduced = X_center @ W
    
    if  not return_info:
        return reduced, W
        
    energy = singular_values.double().square()

    # Pad missing singular values with zero if N < D.
    # The full feature space still has D dimensions.
    D = X.shape[1]

    full_energy = torch.zeros(
        D, dtype=torch.float64, device=energy.device
    )
    full_energy[:energy.numel()] = energy

    total = full_energy.sum()
    zero_total_variance = total.item() == 0.0

    if zero_total_variance:
        ratio = torch.zeros_like(full_energy)
        cumulative = torch.zeros_like(full_energy)
        min_R_999 = None
    else:
        ratio = full_energy / total
        cumulative = torch.cumsum(ratio, dim=0)

        # Find the smallest R satisfying cumulative variance >= 0.999
        target = torch.tensor(
            0.999, dtype=cumulative.dtype,
            device=cumulative.device
        )

        index = torch.searchsorted(cumulative, target).item()

        min_R_999 = index + 1 if index < D else None

    def q_at(r):
        if zero_total_variance or D < r:
            return None
        return cumulative[r - 1].item()

    q383 = q_at(383)
    q384 = q_at(384)

    info = {
        "requested_R": R,
        "effective_R": effective_R,
        "input_shape": list(X.shape),
        "W_shape": list(W.shape),

        "explained_variance_ratio": ratio.cpu().tolist(),
        "cumulative_explained_variance": cumulative.cpu().tolist(),

        "q383": q383,
        "q384": q384,
        "min_R_999": min_R_999,

        "retained_variance": (
            cumulative[effective_R - 1].item()
            if not zero_total_variance else 0.0
        ),

        "zero_total_variance": zero_total_variance
    }

    return reduced, W, info


def get_dropout_scores(W):
    return torch.sum(W ** 2, 1)


def get_dropout_mask(vector, percent, mid_layer=False):
    if vector.ndim != 1 or not torch.isfinite(vector).all():
        raise ValueError("PCA scores must be a finite [D] vector")
    if not 0 <= percent <= 1:
        raise ValueError("dropout percent must be in [0,1]")
    drop_num = int(vector.numel() * percent)
    indices = torch.argsort(vector, descending=True, stable=True)
    dropout_mask = torch.ones_like(vector)
    dropout_mask[indices[:drop_num]] = 0
    return dropout_mask.view(1, 1, -1) if mid_layer else dropout_mask



def assign_learning_rate(param_group, new_lr):
    param_group["lr"] = new_lr


def _warmup_lr(base_lr, warmup_length, step):
    return base_lr * (step + 1) / warmup_length


def cosine_lr(optimizer, base_lrs, warmup_length, steps, min_lr=0.0):
    if not isinstance(base_lrs, list):
        base_lrs = [base_lrs for _ in optimizer.param_groups]
    assert len(base_lrs) == len(optimizer.param_groups)

    def _lr_adjuster(step):
        for param_group, base_lr in zip(optimizer.param_groups, base_lrs):
            if step < warmup_length:
                lr = _warmup_lr(base_lr, warmup_length, step)
            else:
                e = step - warmup_length
                es = steps - warmup_length
                lr = 0.5 * (1 + np.cos(np.pi * e / es)) * base_lr + min_lr
            assign_learning_rate(param_group, lr)

    return _lr_adjuster


def accuracy(output, target, topk=(1,)):
    pred = output.topk(max(topk), 1, True, True)[1].t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    return [
        float(correct[:k].reshape(-1).float().sum(0,
                                                  keepdim=True).cpu().numpy())
        for k in topk
    ]


def torch_save(classifier, save_path):
    if os.path.dirname(save_path) != '':
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'wb') as f:
        pickle.dump(classifier.cpu(), f)


def torch_load(save_path, device=None):
    with open(save_path, 'rb') as f:
        classifier = pickle.load(f)
    if device is not None:
        classifier = classifier.to(device)
    return classifier


def fisher_save(fisher, save_path):
    if os.path.dirname(save_path) != '':
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fisher = {k: v.cpu() for k, v in fisher.items()}
    with open(save_path, 'wb') as f:
        pickle.dump(fisher, f)


def fisher_load(save_path, device=None):
    with open(save_path, 'rb') as f:
        fisher = pickle.load(f)
    if device is not None:
        fisher = {k: v.to(device) for k, v in fisher.items()}
    return fisher


def get_logits(inputs, classifier, classification_head):
    assert callable(classifier)
    if hasattr(classifier, 'to'):
        classifier = classifier.to(inputs.device)
        classification_head = classification_head.to(inputs.device)
    feats = classifier(inputs)
    return classification_head(feats)


def get_feats(inputs, classifier):
    assert callable(classifier)
    if hasattr(classifier, 'to'):
        classifier = classifier.to(inputs.device)
    feats = classifier(inputs)
    # feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats


def get_probs(inputs, classifier):
    if hasattr(classifier, 'predict_proba'):
        probs = classifier.predict_proba(inputs.detach().cpu().numpy())
        return torch.from_numpy(probs)
    logits = get_logits(inputs, classifier)
    return logits.softmax(dim=1)


class LabelSmoothing(torch.nn.Module):
    def __init__(self, smoothing=0.0):
        super(LabelSmoothing, self).__init__()
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing

    def forward(self, x, target):
        logprobs = torch.nn.functional.log_softmax(x, dim=-1)

        nll_loss = -logprobs.gather(dim=-1, index=target.unsqueeze(1))
        nll_loss = nll_loss.squeeze(1)
        smooth_loss = -logprobs.mean(dim=-1)
        loss = self.confidence * nll_loss + self.smoothing * smooth_loss
        return loss.mean()


class GumbelSigmoidMask(nn.Module):
    def __init__(self, mask_shape):
        super(GumbelSigmoidMask, self).__init__()
        self.sigmoid = nn.Sigmoid()
        self.gumbel_pi = nn.Parameter(1.5 * torch.ones(mask_shape))

    def sample(self, tau=1., eps=1e-10, hard=False, flip=False):
        logits = self.sigmoid(self.gumbel_pi)
        if flip:
            logits = 1. - logits
        uniform = logits.new_empty([2] + list(logits.shape)).uniform_(0, 1)

        noise = -((uniform[1] + eps).log() / (uniform[0] + eps).log() + eps).log()
        res = torch.sigmoid((logits + noise) / tau)

        if hard:
            res = ((res > 0.5).type_as(res) - res).detach() + res
        return res

    def fix_mask_after_pruning(self):
        fixed_mask = torch.zeros_like(self.gumbel_pi)
        fixed_mask[self.gumbel_pi >= 0] = 1.
        return fixed_mask
