#
# WildCLIP by Gabeff et al.
# © ECEO and A. Mathis Lab
# https://github.com/amathislab/wildclip
#
# Licensed under GNU Lesser General Public License v3.0
#

"""
Starting from a pretrained_clip model, this script adapts it to the context of camera traps.
"""

import argparse
import logging
import os
import wandb
import shutil
import sys
from pathlib import Path
from typing import Dict, Tuple, Union

import numpy as np
import pandas as pd
import torch

from clip import tokenize
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.callbacks import Callback
from pytorch_lightning.loggers import TensorBoardLogger, WandbLogger
from torch.utils.data import DataLoader

from datasets.datasets import SerengetiDataset, SerengetiDatasetWithVocabularyReplay
from datasets.sampler import BalancingSampler, SequentialSampler
from models.clip_adapter import CLIPAdapter, get_model
from models.lightning_wrapper import CLIPLightningWrapper, CLIPLightningWrapperLwF
from utils.clip_utils import load_prompts, process_features, process_logits, set_device, set_seed
from utils.lwf_utils import run_logits_per_vr_old, run_replayed_vocabulary_logits
from utils.parse_config_file import parse_transforms, process_config_file

from sklearn.metrics import average_precision_score

import random

from utils.logging import parse_run_name

# Configure Python logging so INFO messages show up (W&B captures stdout/stderr)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

def process_input_csv(
    input_csv: str,
    validation_csv: bool = True,
    label_col: str = None,
    few_shots: bool = False,
    shots: int = None,
    k_shot_img: int = None,
    k_shot_cap: int = None,
    k_label: int = None,
    k_shot_col: str = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Process input CSV

    If multiple captions correspond to an image in label_col, they should be separated with a "; ".
    The resulting dataframes will be exploded with each image-caption entry.

    Args:
        input_csv: path to input annotations
        use_validation: if there is a validation set
        validation_sites_json: entries corresponding to SiteID in input CSV of the validation sites
        label_col: name of the pandas caption column
        few_shots: if few shots setting, only select the K shots
        shots: number of shots to use (predefined)
        k_shot_col: column of the predefined shots

    Returns:
        train image path and caption pairs
        validation image path and caption pairs (empty if use_validation set to false)
        prompt set: unique set of captions (considering both the train and validation sets)
    """

    t_pairs = k_shot_img * k_shot_cap if k_shot_img is not None and k_shot_cap is not None else None
    # Load input annotations
    annotations_train_df = pd.read_csv(input_csv, index_col=0)

    species_dist = annotations_train_df['Species'].value_counts().to_dict()
    logging.info("Species Distribution(original training data):")
    logging.info(f"Number of categories: {len(species_dist)}")
    for species, count in species_dist.items():
        logging.info(f"{species}: {count}")

    if validation_csv is not None:
        annotations_val_df = pd.read_csv(validation_csv, index_col=0)
    else:
        annotations_val_df = pd.DataFrame(index=None, columns=annotations_train_df.columns)

    if few_shots and shots is not None and k_shot_col is not None:
        annotations_train_df = annotations_train_df[annotations_train_df[k_shot_col] <= shots]

    # one image typically has multiple captions describing it, so we build multiple pairs
    # Captions should
    annotations_train_df[label_col] = annotations_train_df[label_col].str.split("; ")

    # Report average number of captions per image by species (after selection)
    # Count captions robustly: lists -> len(list); others/NaN -> 0
    annotations_train_df["_num_caps"] = annotations_train_df[label_col].apply(
            lambda lst: len(lst) if isinstance(lst, (list, tuple)) else 0
    )
    avg_caps_per_species = (
            annotations_train_df.groupby("Species")["_num_caps"].mean().sort_values(ascending=False)
    )
    overall_avg_caps = annotations_train_df["_num_caps"].mean()
    logging.info("Average captions per image by species:")
    for species, avg in avg_caps_per_species.items():
        logging.info("%s: %.2f", species, avg)
    logging.info("Overall average captions per image: %.2f", overall_avg_caps)
    # Clean up helper column before explode
    annotations_train_df.drop(columns=["_num_caps"], inplace=True)

    if k_shot_img is not None:
        # annotations_train_df = annotations_train_df.sample(n=k_shot_img, random_state=42)
        # spe = species_dist.keys()
        # spe = [s for s in spe if species_dist[s] >= k_shot_img]
        # annotations_train_df = annotations_train_df[annotations_train_df['Species'].isin(spe)]
        annotations_train_df = annotations_train_df.groupby('Species', group_keys=False).apply(
            lambda x: x if len(x) < k_shot_img else x.sample(n=k_shot_img, random_state=42)
        )
        species_dist = annotations_train_df['Species'].value_counts().to_dict()
    
    if k_shot_cap is not None:
        # Function to randomly select up to 10 captions
        def select_captions(captions_list):
            if k_label is not None:
                captions_list = [c for c in captions_list if int(c[-1]) == k_label]
            captions_list = [c[:-1] for c in captions_list]
            if len(captions_list) <= k_shot_cap:
                return captions_list
            else:
                random.seed(42)  # For reproducibility
                return random.sample(captions_list, min(len(captions_list), k_shot_cap))
        def select_all_captions(captions_list, num_species):
            if k_label is not None:
                captions_list = [c for c in captions_list if int(c[-1]) == k_label]
            captions_list = [c[:-1] for c in captions_list]
            random.seed(42)  # For reproducibility
            return random.sample(captions_list, min(len(captions_list), t_pairs//num_species))
        # Apply the function to limit captions        
        annotations_train_df[label_col] = annotations_train_df.apply(lambda x: select_captions(x[label_col]) if species_dist[x['Species']] >= k_shot_img else select_all_captions(x[label_col], species_dist[x['Species']]), axis=1)

    species_dist = annotations_train_df['Species'].value_counts().to_dict()
    logging.info("Species Distribution(training data):")
    logging.info(f"Number of categories: {len(species_dist)}")
    for species, count in species_dist.items():
        logging.info(f"{species}: {count}")

    annotations_train_df = annotations_train_df.explode(label_col)
    n_pairs = len(annotations_train_df)
    logging.info("Number of training pairs: %s", n_pairs)

    if validation_csv is not None:
        annotations_val_df[label_col] = annotations_val_df[label_col].str.split("; ")
        annotations_val_df = annotations_val_df.explode(label_col)

    if validation_csv is not None:
        train_prompt_set = annotations_train_df[label_col].unique()
        val_prompt_set = annotations_val_df[label_col].unique()
        prompt_set = np.unique(np.concatenate((train_prompt_set, val_prompt_set), axis=0))
    else:
        prompt_set = annotations_train_df[label_col].unique()

    return annotations_train_df, annotations_val_df, prompt_set

def explode_logits_per_vr(
    logits_per_vr_df: pd.DataFrame, annotations_df: pd.DataFrame
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Explode logits per vr df to for each image-caption pair
    Args:
        logits_per_vr_df: dataframe containing logits between replayed vocabulary and images
        annotations_df: dataframe of image path -caption pairs
    Returns:
        logits_per_vr: tensor containing logits between replayed vocabulary and images for each image-caption pair
    """

    # Load and merge with datasets
    logits_per_vr_old_col = logits_per_vr_df.columns.tolist()
    annotations_df = annotations_df.merge(logits_per_vr_df, left_index=True, right_index=True)

    # Convert to tensors
    logits_per_vr_old = torch.tensor(annotations_df[logits_per_vr_old_col].values)

    return logits_per_vr_old


def prepare_lightning_wrapper(
    adapted_clip_model: CLIPAdapter,
    cfg_train: Dict,
    lwf_loss: bool = False,
    replayed_vocabulary_features: torch.Tensor = None,
    clip_model_file: Union[Path, str] = None,
    override_adapter: bool = False,
    params: argparse.Namespace = None,
) -> CLIPLightningWrapper:
    """Prepare the pytorch lightning wrapper around the adapted clip model

    Args:
        adapted_clip_model: pytorch model following the CLIP Adapter architecture
        cfg_train: config parameters relative to training
        device: device to load model on
        lwf_loss: if true, loads replayed voc features and class specific wrapper
        path_replayed_vocabulary_features: path to replayed voc features
        clip_model_file: optional path to previous checkpoint
        override_adapter: if true, overrides the previous adapter module

    Returns:
        lightning_model: adapted_clip_model with lightning wrapper
    """
    lock_lora = cfg_train.get("lock_lora", False)
    # Lightning wrapper
    if lwf_loss:
        # Replayed vocabulary embeddings passed through old text encoder
        lightning_model = CLIPLightningWrapperLwF(
            model=adapted_clip_model, vr_features=replayed_vocabulary_features, lock_vision=cfg_train["lock_vision"], lock_lora=lock_lora, params=params
        )
    else:
        lightning_model = CLIPLightningWrapper(
            model=adapted_clip_model,
            lock_vision=cfg_train["lock_vision"],
            lock_lora=lock_lora,
            params=params,
        )

    # Load a previous checkpoint if provided
    if clip_model_file is not None:
        model_dict = torch.load(clip_model_file)

        # In some cases, we want to override the MLP adapter,
        # this is for example when the wrong embedding dimension was provided (going from ResNet to ViT)
        # but did not raise an error during training.
        if override_adapter:
            for key in list(model_dict["state_dict"].keys()):
                if "adapter" in key:
                    del model_dict["state_dict"][key]

        # Strict is set to false since after deletion of the adapter, state_dict keys don't match
        lightning_model.load_state_dict(model_dict["state_dict"], strict=False)

        # If an adapter has already been trained, then we keep alpha value.
        # If not, the alpha parameter was usually set to 0 as an untrainable parameter.
        # In this case, we set it to default 0.7.
        is_alpha_0 = lightning_model.model.adapter.alpha <= 1e-5
        if cfg_train["use_vision_adapter"] and is_alpha_0:
            lightning_model.model.adapter.alpha = torch.nn.Parameter(
                torch.FloatTensor([0.7]), requires_grad=cfg_train["learn_adapter_alpha"]
            )

    return lightning_model


class InferenceEveryNEpochs(Callback):
    """Run inference on a fixed image set every N epochs and save logits to CSV.

    Uses the model's predict_step pathway with registered text tokens.
    Handles both logits return and (image_features, text_features) return.
    """

    def __init__(
        self,
        n: int,
        config_file: Union[str, Path],
        test_csv: Union[str, Path],
        prompts_file: Union[str, Path],
        zero_shot_clip: bool = False,
        model_file: Union[str, Path] = None,
        preprocess: callable = None,
        save_dir: Path = Path("."),
        batch_size: int = 128,
        num_workers: int = 4,
        device: str = "cpu",
        args: argparse.Namespace = None,
    ) -> None:
        super().__init__()
        self.n = max(1, int(n))
        cfg, cfg_train, cfg_test, _ = process_config_file(config_file)
        self.annotations_test_df = pd.read_csv(test_csv, index_col=0)
        abs_paths = [cfg["data_path"] / Path(p) for p in self.annotations_test_df["crop_path"].astype(str).tolist()]
        exists_mask = [p.exists() for p in abs_paths]
        self.annotations_test_df = self.annotations_test_df.iloc[pd.Series(exists_mask).values]
        self.test_filenames = [p for p, ok in zip(abs_paths, exists_mask) if ok]
        self.test_sample_ids = self.annotations_test_df.index.values
        self.test_labels = self.annotations_test_df[cfg_test["label_col"]].values
        self.preprocess = preprocess
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        batch_size = cfg_test.get("batch_size", 128)
        num_workers = cfg_test.get("num_workers", 4)
        serengeti_test_dataset = SerengetiDataset(self.test_filenames, transform_func=self.preprocess)
        self.test_dataloader = DataLoader(
            serengeti_test_dataset, batch_size=batch_size, num_workers=num_workers, pin_memory=True
        )
        # Prompts
        prompts_file = Path(prompts_file)
        prompts_dict = load_prompts(prompts_file)
        self.prompt_set = list(prompts_dict.values())
        # Build and keep tokens; registration happens in on_fit_start when pl_module/device exist
        self.tokens = torch.cat([tokenize(prompt) for prompt in self.prompt_set], dim=0).to(device)
        self.run_name = parse_run_name(args)
        self.query_file = args.prompts_file
        self.ood_words_file = args.ood_words_file

    def on_fit_start(self, trainer, pl_module):
        # Register tokens on module before any predict calls
        tokens = self.tokens
        try:
            tokens = tokens.to(pl_module.device)
        except Exception:
            pass
        if hasattr(pl_module, "_register_text_tokens"):
            pl_module._register_text_tokens(tokens)
        else:
            # Fallback if helper isn't present
            pl_module.text_tokens = tokens

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        epoch = trainer.current_epoch + 1
        
        # Only run on global rank 0 to avoid duplicate work in multi-GPU setups
        if getattr(trainer, "global_rank", 0) != 0:
            return

        if epoch % self.n == 0:
            logging.info("Running inference callback at epoch %s", epoch)
            # # Run prediction without nesting Trainer loops to avoid assertion errors
            try:
                # Temporarily force logits output
                orig_return_features = getattr(pl_module.model, "return_features_only", False)
                if orig_return_features:
                    pl_module.model.return_features_only = False

                preds = []
                was_training = pl_module.training
                pl_module.eval()
                device = getattr(pl_module, "device", torch.device("cpu"))
                with torch.no_grad():
                    for images, _ in self.test_dataloader:
                        images = images.to(device, non_blocking=True)
                        # Ensure tokens on correct device
                        text_tokens = pl_module.text_tokens.to(device)
                        out = pl_module.model(images, text_tokens)
                        preds.append(out)
                # Restore train/eval state
                if was_training:
                    pl_module.train()
                # Restore original return_features_only flag
                if getattr(pl_module.model, "return_features_only", False) != orig_return_features:
                    pl_module.model.return_features_only = orig_return_features
            except Exception as e:
                logging.warning("Inference failed at epoch %s: %s", epoch, e)
                return
            output_filename = self.save_dir / self.run_name / f"inference_epoch_{epoch:03d}.csv"
            if preds is not None:
                # Basic shape guard to catch mismatches early
                try:
                    first = preds[0]
                    if isinstance(first, (list, tuple)):
                        batch_cols = first[0].shape[-1]
                    else:
                        batch_cols = first.shape[-1]
                    if batch_cols != len(self.prompt_set):
                        logging.warning(
                            "Predicted logits width (%s) != number of prompts (%s). Downstream assignment may fail.",
                            batch_cols,
                            len(self.prompt_set),
                        )
                except Exception:
                    pass
                predictions_df = process_logits(
                    preds,
                    sample_ids=self.test_sample_ids,
                    prompt_set=self.prompt_set,
                    labels=self.test_labels,
                    save_filename=output_filename,
                )
            if self.query_file and os.path.exists(self.query_file):
                queries_path = Path(self.query_file)
            else:
                queries_path = Path("/home/tian.855/wildclip/src/captions/serengeti_test_queries_T1T8T10_nattr_1.csv")
            templates = ["template_1"]
            n_attr = 1
            if self.ood_words_file and os.path.exists(self.ood_words_file):
                ood_words_path = Path(self.ood_words_file)
            else:
                ood_words_path = Path("/home/tian.855/wildclip/src/captions/ood_words.txt")
            with open(ood_words_path, "r") as f:
                ood_words = f.read().splitlines()

            def mean_average_precision_score(queries, results_df):
                """Computes mAP for a set of query and predicted relevance score to each query"""
                APi = {}
                for query in queries:
                    true = results_df["true"].apply(lambda d: query in d).astype(int).values
                    if np.sum(true) == 0:
                        #Query never seen in ground truth.
                        APi[query] = np.nan
                        continue
                    scores = results_df[query].values #Cosine similarity between this query and all images
                    AveP = average_precision_score(true, scores)
                    APi[query] = AveP
                
                if len(queries): 
                    return np.nanmean(list(APi.values())), APi
                else:
                    return np.nan, APi
            
            results_df = (
                self.annotations_test_df[["crop_path", "CaptureEventID"]]
                .merge(predictions_df, left_index=True, right_index=True) #test and input csv crops have the same index
            )
            # Each image corresponds to many captions, all separated by a "; "
            results_df["true"] = results_df["true"].str.split("; ")

            # We get the queries that matches parameters of interest, that have at least one ground truth image, and the cosine similarity with test images have been computed
            if queries_path.suffix == ".txt":
                with open(queries_path, "r") as f:
                    queries = f.read().splitlines()
            elif queries_path.suffix == ".csv":
                queries_df = pd.read_csv(queries_path, index_col=0)
                queries_subset_df = queries_df[(queries_df["template"].isin(templates)) & (queries_df["n_attributes"] == n_attr)]
                queries = queries_subset_df["query"].values
            queries = list(set(queries).intersection(set([q for qs in results_df["true"].values for q in qs])))
            queries = list(set(queries).intersection(set(results_df.columns)))
            new_queries = [q for q in queries if any([o in q for o in ood_words])]
            base_queries = list(set(queries) - set(new_queries))

            # We take max similarity for all queries along the event images to also get predictions at the event level
            predictions_event_df = (
                results_df
                [queries+["CaptureEventID"]]
                .groupby("CaptureEventID")
                .max() # for each column, which are the similarity between test queries and test images
                .reset_index()
            )
            results_event_df = results_df.drop(queries, axis=1).merge(predictions_event_df, on="CaptureEventID").drop_duplicates("CaptureEventID")
            name = self.save_dir.parent.name
            #Compute performance separately for test base and test novel queries, at the image and event level 
            base_mAP, base_APi = mean_average_precision_score(base_queries, results_df)
            new_mAP, new_APi = mean_average_precision_score(new_queries, results_df)
            logging.info("* %s mAP base classes at crop level: %.3f", name, base_mAP)
            logging.info("* %s mAP new classes at crop level: %.3f", name, new_mAP)

            base_mAP_event, base_APi_event = mean_average_precision_score(base_queries, results_event_df)
            new_mAP_event, new_APi_event = mean_average_precision_score(new_queries, results_event_df)
            logging.info("* %s mAP base classes at event level: %.3f", name, base_mAP_event)
            logging.info("* %s mAP new classes at event level: %.3f", name, new_mAP_event)

            wandb.log({
                f"mAP_base_crop": base_mAP,
                f"mAP_new_crop": new_mAP,
                f"APi_base_crop": base_APi,
                f"APi_new_crop": new_APi,
                f"mAP_base_event": base_mAP_event,
                f"mAP_new_event": new_mAP_event,
                f"APi_base_event": base_APi_event,
                f"APi_new_event": new_APi_event,
            }, commit=False)

def get_checkpoint_path_few_shots(cfg: Dict, shots: int = None, args: argparse.Namespace = None) -> Path:
    """Since few shots experiments are run multiple times, output files have a specific index

    Args:
        cfg: config parameters
        shots: number of shots used during fine-tuning

    Returns:
        checkpoint path name
    """

    if shots is not None:
        chkpt_path = Path(
            cfg["save_dir"] / args.experiment_name / (args.experiment_name + "_" + str(shots) + "_shots.pth")
        )
    else:
        chkpt_path = Path(cfg["save_dir"] / args.experiment_name / (args.experiment_name + "_all_shots.pth"))

    # we repeat few shot experiments multiple times, so the file name may already exist, which in this case, we increment the ID
    base_path = chkpt_path.parent
    name = chkpt_path.stem

    exp_id = 0
    new_filename = f"{name}_{exp_id}.pth"
    while (base_path / new_filename).exists():
        exp_id += 1
        new_filename = f"{name}_{exp_id}.pth"

    chkpt_path = base_path / new_filename
    return chkpt_path

def get_checkpoint_path(cfg: Dict, shots: int = None, args: argparse.Namespace = None) -> Path:
    """Create a checkpoint path based on the run name

    Args:
        cfg: config parameters
        shots: number of shots used during fine-tuning

    Returns:
        checkpoint path name
    """

    run_name = parse_run_name(args, cfg=cfg)

    chkpt_path = Path(cfg["save_dir"] / args.experiment_name / (run_name + "_last_ckp.pth"))

    base_path = chkpt_path.parent
    os.makedirs(base_path, exist_ok=True)
    name = chkpt_path.stem

    exp_id = 0
    new_filename = f"{name}_{exp_id}.pth"
    while (base_path / new_filename).exists():
        exp_id += 1
        new_filename = f"{name}_{exp_id}.pth"

    chkpt_path = base_path / new_filename
    return chkpt_path

def fine_tune_clip(
    config_file: Union[str, Path],
    input_csv: Union[str, Path],
    validation_csv: Union[str, Path],
    clip_model_file: Union[str, Path] = None,
    lwf_loss: bool = False,
    path_replayed_vocabulary: Union[str, Path] = None,
    path_replayed_vocabulary_features: Union[str, Path] = None,
    path_logits_per_vr_old_train: Union[str, Path] = None,
    path_logits_per_vr_old_val: Union[str, Path] = None,
    few_shots: bool = False,
    shots: int = None,
    override_adapter: bool = False,
    device: str = "cuda:0",
    args: argparse.Namespace = None,
    wandb_logger: WandbLogger = None,
) -> Path:

    """Process to finetune CLIP visual backbone with or without the adapter module

    For consistency purposes, every model follows the CLIP Adapter architecture, even when the adapter module is not finetuned.
    The process is as follows:
        loading data
        building datasets samplers and dataloaders
        loading model
        building the lightning wrapper
        training model
        saving fine-tuned model

    Returns:
        path to fine-tuned model
    """
    # Process configuration file
    cfg, cfg_train, _, cfg_optim = process_config_file(config_file)
    if args.init_lr is not None:
        cfg_optim["init_lr"] = args.init_lr
    else:
        args.init_lr = cfg_optim["init_lr"]

    if args.epochs is not None:
        cfg_train["max_num_epochs"] = args.epochs
    else:
        args.epochs = cfg_train["max_num_epochs"]
    logging.info("Training for %s epochs", cfg_train["max_num_epochs"])

    # Set up loggers (TensorBoard + optional Weights & Biases)
    tb_logger = TensorBoardLogger(save_dir=cfg["save_dir"], name=args.experiment_name)

    # seed, device
    seed = set_seed()
    device = set_device(device)

    # Process input CSV
    annotations_train_df, annotations_val_df, prompt_set = process_input_csv(
        input_csv=input_csv,
        validation_csv=validation_csv,
        label_col=cfg["label_col"],
        few_shots=few_shots,
        shots=shots,
        k_shot_img=args.k_shot_img,
        k_shot_cap=args.k_shot_cap,
        k_label=args.k_label,
        k_shot_col=cfg["k_shot_col"],
    )

    # Tokenize captions
    map_prompt_tokens = {prompt: tokenize(prompt) for prompt in prompt_set}

    # Captions
    train_tokens = annotations_train_df[cfg["label_col"]].map(map_prompt_tokens).values
    train_captions = annotations_train_df[cfg["label_col"]].values
    val_tokens = annotations_val_df[cfg["label_col"]].map(map_prompt_tokens).values
    val_captions = annotations_val_df[cfg["label_col"]].values
    train_filenames = cfg["data_path"] / annotations_train_df["crop_path"].values
    val_filenames = cfg["data_path"] / annotations_val_df["crop_path"].values

    # Prepare VR-LwF loss components
    replayed_voc_features = None
    if lwf_loss:
        if path_logits_per_vr_old_train:
            logits_per_vr_old_train_df = pd.read_csv(path_logits_per_vr_old_train, index_col=0)
            if path_logits_per_vr_old_val and validation_csv is not None:
                logits_per_vr_old_val_df = pd.read_csv(path_logits_per_vr_old_val, index_col=0)

        else:
            # We need to compute the cosine similarity with train / val images
            logits_per_vr_old_train_df = run_logits_per_vr_old(
                config_file,
                path_replayed_vocabulary,
                zero_shot_clip=clip_model_file is not None,
                model_file=clip_model_file,
                input_csv=input_csv,
                params=args,
                type='train'
            )
            if validation_csv is not None:
                logits_per_vr_old_val_df = run_logits_per_vr_old(
                    config_file,
                    path_replayed_vocabulary,
                    zero_shot_clip=clip_model_file is not None,
                    model_file=clip_model_file,
                    input_csv=validation_csv,
                    params=args,
                    type='val'
                )

        # We also need to explode logits per vocabulary replay since we already exploded the columns of
        # of the input CSV for each caption.
        logits_per_vr_old_train = explode_logits_per_vr(logits_per_vr_old_train_df, annotations_train_df)
        if validation_csv is not None:
            logits_per_vr_old_val = explode_logits_per_vr(logits_per_vr_old_val_df, annotations_val_df)

        if path_replayed_vocabulary_features is not None:
            replayed_voc_features = pd.read_csv(path_replayed_vocabulary_features, index_col=0).values
            replayed_voc_features = torch.tensor(replayed_voc_features, dtype=torch.float32).to(device)

        else:
            # We need to compute the embeddings of the replayed vocabulary
            replayed_voc_features = run_replayed_vocabulary_logits(
                config_file=config_file,
                replayed_vocabulary_file=path_replayed_vocabulary,
                zero_shot_clip=clip_model_file is not None,
                model_file=clip_model_file,
                input_csv=input_csv,
                params=args,
            )
            replayed_voc_features = torch.tensor(replayed_voc_features, dtype=torch.float32).to(device)

    # Datasets
    if lwf_loss:
        serengeti_train_dataset = SerengetiDatasetWithVocabularyReplay(
            train_filenames, logits_per_vr_old_train, train_tokens
        )
        serengeti_val_dataset = SerengetiDatasetWithVocabularyReplay(val_filenames, logits_per_vr_old_val, val_tokens)
    else:
        serengeti_train_dataset = SerengetiDataset(train_filenames, train_tokens)
        serengeti_val_dataset = SerengetiDataset(val_filenames, val_tokens)

    # Samplers
    if few_shots:
        train_sampler = SequentialSampler(serengeti_train_dataset, shuffle=True)
    else:
        train_sampler = BalancingSampler(
            train_captions, replacement=True, num_samples_per_epoch=cfg_train["num_samples_per_epoch"]
        )

    if validation_csv is not None:
        val_sampler = BalancingSampler(
            val_captions,
            replacement=True,
            num_samples_per_epoch=int(cfg_train["num_samples_per_epoch"] * cfg_train["validation_set_fraction"]),
        )
    else:
        val_sampler = None

    # Data loaders
    train_dataloader = DataLoader(
        serengeti_train_dataset,
        sampler=train_sampler,
        batch_size=cfg_train["batch_size"],
        num_workers=6,
        pin_memory=False,
    )
    val_dataloader = DataLoader(
        serengeti_val_dataset, batch_size=cfg_train["batch_size"], sampler=val_sampler, num_workers=6, pin_memory=False
    )
    # Create CLIP Adapted model
    clip_model, train_transform, val_transform = get_model(model_name=cfg["clip_model_name"], device=device, params=args)

    if lwf_loss:
        return_features_only = True
    else:
        return_features_only = False

    adapted_clip_model = CLIPAdapter(
        clip_model,
        embed_dim=cfg_train["embed_dim"],
        adapter_hidden_channels=cfg_train["adapter_hidden_channels"],
        use_vision_adapter=cfg_train["use_vision_adapter"],
        learn_alpha=cfg_train["learn_adapter_alpha"],
        return_features_only=return_features_only,
    )

    # Create lightning wrapper
    lightning_model = prepare_lightning_wrapper(
        adapted_clip_model,
        cfg_train,
        lwf_loss,
        replayed_voc_features,
        clip_model_file,
        override_adapter,
        params=args,
    )
    logging.info(lightning_model.model)
    # Proper logging formatting; convert alpha to a scalar if it's a 0-dim tensor/Parameter
    try:
        alpha_val = float(lightning_model.model.adapter.alpha.item())
    except Exception:
        alpha_val = lightning_model.model.adapter.alpha
    logging.info("Value of alpha: %s", alpha_val)

    # Transforms
    train_data_transform = parse_transforms(transform_cfg=cfg_train["transforms"], input_transform=train_transform)
    train_dataloader.dataset.set_transform_func(train_data_transform)
    val_dataloader.dataset.set_transform_func(val_transform)

    # Callbacks
    callbacks = [
        ModelCheckpoint(
            every_n_epochs=1,
            save_last=False,
            save_top_k=1,
            monitor="val_loss",
            save_on_train_epoch_end=False,
            save_weights_only=True,
        )
    ]

    # Add periodic inference on the validation set every 5 epochs (if validation is provided)
    try:
        if validation_csv is not None and len(annotations_val_df) > 0 and args.test_csv and args.prompts_file:
            infer_dir = Path(cfg["save_dir"]) / args.experiment_name / "inference"
            callbacks.append(
                InferenceEveryNEpochs(
                    n=10,
                    config_file=config_file,
                    test_csv=args.test_csv,
                    prompts_file=args.prompts_file,
                    preprocess=val_transform,
                    save_dir=infer_dir,
                    batch_size=128,
                    num_workers=6,
                    device=device,
                    args=args
                )
            )
    except Exception as e:
        logging.warning("Failed to attach inference callback: %s", e)

    # Configures trainable parameters, optimizer and scheduler
    total_steps = len(train_dataloader) * cfg_train["max_num_epochs"]
    lightning_model.prepare(cfg_optim, total_steps)
    # Count parameters without consuming self.trainable_parameters (which may be a generator)
    trainable_count = sum(p.numel() for p in lightning_model.model.parameters() if p.requires_grad)
    total_count = sum(p.numel() for p in lightning_model.model.parameters())
    logging.info("Number of trainable parameters: %s", trainable_count)
    logging.info("Number of total parameters: %s", total_count)

    # If W&B is enabled, watch the model to log gradients/parameters
    if wandb_logger is not None:
        try:
            wandb_logger.watch(lightning_model, log="all", log_freq=min(max(len(train_dataloader) // 10, 10), 200))
        except Exception:
            pass

    # Honor --device selection (e.g., cuda:1) by mapping to devices=[index]
    trainer_devices = 1
    try:
        if isinstance(args, argparse.Namespace):
            dev_arg = getattr(args, "device", None)
            if isinstance(dev_arg, str) and dev_arg.startswith("cuda:"):
                gpu_index = int(dev_arg.split(":", 1)[1])
                trainer_devices = [gpu_index]
                logging.info("Using GPU index from args.device: %s", gpu_index)
    except Exception as e:
        logging.warning("Falling back to default GPU selection due to device parse error: %s", e)

    trainer = Trainer(
        logger=[tb_logger, wandb_logger] if wandb_logger is not None else tb_logger,
        callbacks=callbacks,
        accelerator="gpu",
        devices=trainer_devices,
        max_epochs=cfg_train["max_num_epochs"],
        min_epochs=cfg_train["min_num_epochs"],
        num_sanity_val_steps=0,
        log_every_n_steps=min(max(len(train_dataloader) // 10, 100), len(train_dataloader)),
    )

    if len(val_dataloader) == 0:
        trainer.fit(model=lightning_model, train_dataloaders=train_dataloader)
    else:
        trainer.fit(model=lightning_model, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader)

    # Saves last checkpoint
    if few_shots:
        chkpt_path = get_checkpoint_path_few_shots(cfg, shots, args)
    else:
        chkpt_path = get_checkpoint_path(cfg, None, args)

    logging.info("Saving last checkpoint to: %s", chkpt_path)
    trainer.save_checkpoint(filepath=chkpt_path)

    # Log final checkpoint to W&B as an artifact for reproducibility
    if wandb_logger is not None:
        try:
            art = wandb.Artifact(name=f"{args.experiment_name}-last", type="model")
            art.add_file(str(chkpt_path))
            wandb_logger.experiment.log_artifact(art)
        except Exception:
            pass

    # Copy config file
    shutil.copy(config_file, Path(chkpt_path).parent)

    return chkpt_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Required
    parser.add_argument("-F", "--config_file", type=str, help="YML Configuration file", required=True)
    parser.add_argument("-I", "--input_csv", type=str, help="Input CSV File", required=True)
    parser.add_argument("-T_I", "--test_csv", type=str, help="Test csv file", required=False, default=None)
    parser.add_argument(
        "-C", "--prompts_file", type=str, help="TXT file with one prompt to test per line", required=False, default=None
    )
    parser.add_argument("-V", "--validation_csv", type=str, help="Validation CSV File", required=False)
    parser.add_argument("-O", "--ood_words_file", type=str, default="/home/tian.855/wildclip/src/captions/ood_words.txt", help="OOD words file", required=False)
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
    # parser.add_argument("--experiment_name", type=str, help="Experiment name", default="clip_adapter", required=False)
    parser.add_argument("--init_lr", type=float, help="Override initial learning rate from config", default=None, required=False)
    parser.add_argument("--epochs", type=int, help="Override max_epochs from config", default=None, required=False)
    parser.add_argument("--no_wandb", action="store_true", help="Disable wandb logging")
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
    ########################ln_bias#########################
    parser.add_argument('--c_bias', action='store_true',
                        help='whether turn on LayerNorm bias tuning')
    ########################Full FT##########################
    parser.add_argument('--full', action='store_true',
                        help='whether turn on full finetune')
    
    ########################Text Encoder Tuning##########################
    parser.add_argument('--text_encoder', type=str,
                        choices=['full', 'peft', 'lora', 'bitfit', 'c_bias', 'none'],
                        default='peft',
                        help='which text encoder tuning method to use. (default: %(default)s)')
    
    ############### Pretrained Setting ################
    parser.add_argument(
        "--k_shot_img",
        type=int,
        help="k_shot_img",
    )
    parser.add_argument(
        "--k_shot_cap",
        type=int,
        help="k_shot_cap",
    )
    parser.add_argument(
        "--k_label",
        type=int,
        help="k_shot_cap",
    )
    #########################Eval setting#############################
    # parser.add_argument(
    #     '--queries_path',
    #     type=str,
    #     default="/home/tian.855/Camera_Trap_Search/captions/serengeti_test_queries_T1T8T10_nattr_1.csv",
    #     help="queries_path"
    # )

    parser.add_argument(
        "--experiment_name", 
        default="visual_lora_text_bitfit_100Epoch",
        help="Name of the experiment, used to name output files",
    )

    # Few-shot fine-tuning (CLIP-Adapter)
    parser.add_argument("--few_shots", action="store_true", help="Few-shot fine-tuning of the CLIP-Adapter module")
    parser.add_argument("-K", "--shots", type=int, choices=[1, 2, 4, 8], help="Number of shot per class", default=None)
    parser.add_argument("--override_adapter", action="store_true", help="Discards adapter module from state dict")

    opt = parser.parse_args()

    run_name = parse_run_name(opt)

    # Set up W&B logger (optional via --no_wandb)
    wb_logger = None
    if not opt.no_wandb:
        wb_logger = WandbLogger(project="WildCLIP", name=run_name, log_model=False)
        # Store CLI args in W&B config for traceability
        try:
            wb_logger.experiment.config.update(vars(opt), allow_val_change=True)
        except Exception:
            pass

    fine_tuned_clip_ckpt = fine_tune_clip(
        Path(opt.config_file),
        Path(opt.input_csv),
        opt.validation_csv,
        opt.clip_model,
        opt.lwf_loss,
        opt.path_replayed_vocabulary,
        opt.path_replayed_vocabulary_features,
        opt.path_logits_per_vr_old_train,
        opt.path_logits_per_vr_old_val,
        opt.few_shots,
        opt.shots,
        opt.override_adapter,
        device=opt.device,
        args=opt,
        wandb_logger=wb_logger,
    )
