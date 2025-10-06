import argparse
from typing import List, Optional, Tuple, Union

import clip

# Imports
import torch
import torch.nn as nn
from clip.model import CLIP
from torch.nn.modules.module import T
from .open_clip import create_model_and_transforms
from .open_clip import load_openai_model

def get_model(
    model_name: str = "ViT-B/16", device: Union[str, torch.device] = "cuda" if torch.cuda.is_available() else "cpu", params: argparse.Namespace = None
):
    """Load CLIP model from library"""
    # model, preprocess = clip.load(model_name, device=device)
    if model_name == "ViT-B/16":
        # model_name = "hf-hub:openai/clip-vit-base-patch16"
        pretrained_weight = "/research/nfs_chao_209/hongjie/pretrained_weights/clip-vit-base-patch16/pytorch_model.bin"
        model, preprocess_train, preprocess_val = create_model_and_transforms(
                model_name,
                pretrained=None,
                precision='amp',
                device=device,
                jit=False,
                force_quick_gelu=False,
                force_custom_text=False,
                force_patch_dropout=None,
                force_image_size=None,
                pretrained_image=False,
                image_mean=None,
                image_std=None,
                aug_cfg={},
                output_dict=True,
                params=params
        )
        oa_model, _ = clip.load(model_name, device="cpu")
        state = oa_model.state_dict()
        incompatible = model.load_state_dict(state, strict=False)
        print("missing:", incompatible.missing_keys)  # typically your PEFT keys
        print("unexpected:", incompatible.unexpected_keys)
    else:
        raise NotImplementedError(f"Model {model_name} not implemented.")
    model = model.to(device)
    return model, preprocess_train, preprocess_val

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Required
    parser.add_argument("-F", "--config_file", type=str, help="YML Configuration file", required=True)
    parser.add_argument("-I", "--input_csv", type=str, help="Input CSV File", required=True)
    parser.add_argument("-V", "--validation_csv", type=str, help="Validation CSV File", required=False)

    # Load from checkpoint
    parser.add_argument(
        "-M", "--clip_model", type=str, help="Path to a pretrained checkpoint", default=None, required=False
    )

    # VR-LwF Loss
    parser.add_argument("--lwf_loss", action="store_true", help="Run with VR-LwF loss")
    parser.add_argument(
        "--path_replayed_vocabulary",
        type=str,
        help="txt file with replayed sentences",
        default=None,
        required=("--lwf_loss" in sys.argv) and ("--path_replayed_vocabulary_features" not in sys.argv),
    )
    parser.add_argument(
        "--path_replayed_vocabulary_features",
        type=str,
        help="CSV file with replayed sentences features",
        default=None,
        required=("--lwf_loss" in sys.argv) and ("--path_replayed_vocabulary" not in sys.argv),
    )
    parser.add_argument(
        "--path_logits_per_vr_old_train",
        type=str,
        help="Precomputed similarities between replayed vocabulary and train images",
        default=None,
        required=("--lwf_loss" in sys.argv) and ("--path_replayed_vocabulary" not in sys.argv),
    )
    parser.add_argument(
        "--path_logits_per_vr_old_val",
        type=str,
        help="Precomputed similarities between replayed vocabulary and validation images",
        default=None,
    )
    parser.add_argument("--device", type=str, help="Device to use", default="cuda:0", required=False)
    ########################PETL#########################
    parser.add_argument('--ft_attn_module', default=None, choices=['adapter', 'convpass', 'repadapter'],
                        help='Module used to fine-tune attention module. (default: %(default)s)')
    parser.add_argument('--ft_attn_mode', default='parallel',
                        choices=['parallel', 'sequential_after', 'sequential_before'],
                        help='fine-tune mode for attention module. (default: %(default)s)')
    parser.add_argument('--ft_attn_ln', default='before',
                        choices=['before', 'after'],
                        help='fine-tune mode for attention module before layer norm or after. (default: %(default)s)')

    parser.add_argument('--ft_mlp_module', default=None, choices=['adapter', 'convpass', 'repadapter'],
                        help='Module used to fine-tune mlp module. (default: %(default)s)')
    parser.add_argument('--ft_mlp_mode', default='parallel',
                        choices=['parallel', 'sequential_after', 'sequential_before'],
                        help='fine-tune mode for mlp module. (default: %(default)s)')
    parser.add_argument('--ft_mlp_ln', default='before',
                        choices=['before', 'after'],
                        help='fine-tune mode for attention module before layer norm or after. (default: %(default)s)')

    ########################AdaptFormer/Adapter#########################
    parser.add_argument('--adapter_bottleneck', type=int, default=64,
                        help='adaptformer bottleneck middle dimension. (default: %(default)s)')
    parser.add_argument('--adapter_init', type=str, default='lora_kaiming',
                        choices=['lora_kaiming', 'xavier', 'zero', 'lora_xavier'],
                        help='how adapter is initialized')
    parser.add_argument('--adapter_scaler', default=0.1,
                        help='adaptformer scaler. (default: %(default)s)')

    ########################ConvPass#########################
    parser.add_argument('--convpass_xavier_init', action='store_true',
                        help='whether apply xavier_init to the convolution layer in ConvPass')
    parser.add_argument('--convpass_bottleneck', type=int, default=8,
                        help='convpass bottleneck middle dimension. (default: %(default)s)')
    parser.add_argument('--convpass_init', type=str, default='lora_xavier',
                        choices=['lora_kaiming', 'xavier', 'zero', 'lora_xavier'],
                        help='how convpass is initialized')
    parser.add_argument('--convpass_scaler', default=10, type=float,
                        help='ConvPass scaler. (default: %(default)s)')

    ########################VPT#########################
    parser.add_argument('--vpt_mode', type=str, default=None, choices=['deep', 'shallow'],
                        help='VPT mode, deep or shallow')
    parser.add_argument('--vpt_num', default=10, type=int,
                        help='Number of prompts (default: %(default)s)')
    parser.add_argument('--vpt_layer', default=None, type=int,
                        help='Number of layers to add prompt, start from the last layer (default: %(default)s)')
    parser.add_argument('--vpt_dropout', default=0.1, type=float,
                        help='VPT dropout rate for deep mode. (default: %(default)s)')

    ########################SSF#########################
    parser.add_argument('--ssf', action='store_true',
                        help='whether turn on Scale and Shift the deep Features (SSF) tuning')

    ########################lora_kaiming#########################
    parser.add_argument('--lora_bottleneck', type=int, default=0,
                        help='lora bottleneck middle dimension. (default: %(default)s)')
    parser.add_argument('--merge_factor', default=1, type=float,
                        help='merge factor')

    ########################FacT#########################
    parser.add_argument('--fact_dim', type=int, default=8,
                        help='FacT dimension. (default: %(default)s)')
    parser.add_argument('--fact_type', type=str, default=None, choices=['tk', 'tt'],
                        help='FacT method')
    parser.add_argument('--fact_scaler', type=float, default=1.0,
                        help='FacT scaler. (default: %(default)s)')

    ########################repadapter#########################
    parser.add_argument('--repadapter_bottleneck', type=int, default=8,
                        help='repadapter bottleneck middle dimension. (default: %(default)s)')
    parser.add_argument('--repadapter_init', type=str, default='lora_xavier',
                        choices=['lora_xavier', 'lora_kaiming', 'xavier', 'zero'],
                        help='how repadapter is initialized')
    parser.add_argument('--repadapter_scaler', default=1, type=float,
                        help='repadapter scaler. (default: %(default)s)')
    parser.add_argument('--repadapter_group', type=int, default=2,
                        help='repadapter group')

    ########################BitFit#########################
    parser.add_argument('--bitfit', action='store_true',
                        help='whether turn on BitFit')
    ########################Full FT##########################
    parser.add_argument('--full', action='store_true',
                        help='whether turn on full finetune')

    # Few-shot fine-tuning (CLIP-Adapter)
    parser.add_argument("--few_shots", action="store_true", help="Few-shot fine-tuning of the CLIP-Adapter module")
    parser.add_argument("-K", "--shots", type=int, choices=[1, 2, 4, 8], help="Number of shot per class", default=None)
    parser.add_argument("--override_adapter", action="store_true", help="Discards adapter module from state dict")

    args = parser.parse_args()

    model, _, _ = get_model(model_name="ViT-B/16", device=args.device, params=args)