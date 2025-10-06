from __future__ import annotations

"""
Utility helpers for run naming and simple logging glue used across training scripts.

Currently provides:
- parse_run_name: Build a descriptive run name based on selected PEFT methods and k-shot parameters.
"""

from datetime import datetime
from typing import Iterable


def _nz(val, name: str) -> str:
	"""Format a name=value token only when the value is not None/False/empty."""
	if val is None:
		return ""
	if isinstance(val, bool):
		return name if val else ""
	if isinstance(val, (list, tuple, set, dict)) and len(val) == 0:
		return ""
	return f"{name}{val}"


def _join(parts: Iterable[str], sep: str = "-") -> str:
	return sep.join([p for p in parts if p])


def parse_run_name(args, cfg=None) -> str:
	"""Create a concise, unique run name based on PEFT choices and k-shot settings.

	Expected args (robust to missing attributes):
	  - ft_attn_module, ft_attn_mode, ft_attn_ln
	  - ft_mlp_module, ft_mlp_mode, ft_mlp_ln
	  - lora_bottleneck
	  - vpt_mode, vpt_num, vpt_layer
	  - ssf, bitfit, full
	  - fact_type, fact_dim, fact_scaler
	  - repadapter_bottleneck (implicitly covered via ft_*_module == 'repadapter')
	  - k_shot_img, k_shot_cap, k_label
	  - config_file (optional, for model tag)

	Returns a string like:
	  ViT-B-16_lora8-attn-adapter-parallel-before_kimg100-kcap10_lbl3_20250927-142015
	"""

	model_tag = "run"

	tokens = [model_tag]

	# PEFT: LoRA
	lora_bottleneck = getattr(args, "lora_bottleneck", 0) or 0
	if lora_bottleneck and int(lora_bottleneck) > 0:
		tokens.append(f"lora{int(lora_bottleneck)}")

	# PEFT: Attention / MLP adapters
	ft_attn_module = getattr(args, "ft_attn_module", None)
	if ft_attn_module:
		tokens.append(
			_join(
				[
					"attn",
					ft_attn_module,
					getattr(args, "ft_attn_mode", None) or "",
					getattr(args, "ft_attn_ln", None) or "",
				]
			)
		)

	ft_mlp_module = getattr(args, "ft_mlp_module", None)
	if ft_mlp_module:
		tokens.append(
			_join(
				[
					"mlp",
					ft_mlp_module,
					getattr(args, "ft_mlp_mode", None) or "",
					getattr(args, "ft_mlp_ln", None) or "",
				]
			)
		)

	# PEFT: VPT
	vpt_mode = getattr(args, "vpt_mode", None)
	if vpt_mode:
		vpt_num = getattr(args, "vpt_num", None)
		vpt_layer = getattr(args, "vpt_layer", None)
		tokens.append(
			_join([
				"vpt",
				vpt_mode,
				_nz(vpt_num, "n"),
				_nz(vpt_layer, "l"),
			])
		)

	# PEFT: SSF, BitFit, FacT
	if getattr(args, "ssf", False):
		tokens.append("ssf")
	if getattr(args, "bitfit", False):
		tokens.append("bitfit")

	fact_type = getattr(args, "fact_type", None)
	if fact_type:
		fact_dim = getattr(args, "fact_dim", None)
		fact_scaler = getattr(args, "fact_scaler", None)
		tokens.append(
			_join([
				"fact",
				fact_type,
				_nz(fact_dim, "d"),
				_nz(fact_scaler, "s"),
			])
		)

	# Full FT
	if getattr(args, "full", False):
		tokens.append("fullft")
	
	tokens.append(f"text_{args.text_encoder}")

	# K-shot settings
	k_img = getattr(args, "k_shot_img", None)
	k_cap = getattr(args, "k_shot_cap", None)
	k_lbl = getattr(args, "k_label", None)
	ks = _join([
		_nz(k_img, "kimg"),
		_nz(k_cap, "kcap"),
		_nz(k_lbl, "lbl"),
	])
	if ks:
		tokens.append(ks)

    # lwf
	lwf = getattr(args, "lwf_loss", False)
	if lwf:
		tokens.append("lwf")
	
	tokens.append(f"lr_{args.init_lr}")

	tokens.append(f"maxepochs_{args.epochs}")

	# Timestamp for uniqueness
	tokens.append(datetime.now().strftime("%Y%m%d-%H%M%S"))

	return _join(tokens, sep="_")

