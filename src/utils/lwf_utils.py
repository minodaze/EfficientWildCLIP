#
# WildCLIP by Gabeff et al.
# © ECEO and A. Mathis Lab
# https://github.com/amathislab/wildclip
#
# Licensed under GNU Lesser General Public License v3.0
#

""" Pre-run replayed vocabulary on a given model
"""
import torch
import pandas as pd

from eval_clip import eval_clip


def run_replayed_vocabulary_logits(config_file, replayed_vocabulary_file, zero_shot_clip, model_file, input_csv, params):
    """Returns the text embeddings of the replayed vocabulary.

    Since we return text embeddings only, input_csv can be anything.
    """
    csv_path = "/home/tian.855/wildclip/results/lwf/replayed_vocabulary_features.csv"

    _, text_features_df = eval_clip(
        config_file=config_file,
        test_csv=input_csv,
        prompts_file=replayed_vocabulary_file,
        zero_shot_clip=zero_shot_clip,
        model_file=model_file,
        return_features=True,
        args=params,
        is_eval=True,
    )
    pd.DataFrame(text_features_df).to_csv(csv_path)
    text_features = torch.tensor(text_features_df.values)

    return text_features

def run_logits_per_vr_old(config_file, replayed_vocabulary_file, zero_shot_clip, model_file, input_csv, params, type='train'):
    """Returns the cosine similarly between text embeddings of the replayed vocabulary
    and image embeddings of the input images.
    """

    predictions_df = eval_clip(
        config_file=config_file,
        test_csv=input_csv,
        prompts_file=replayed_vocabulary_file,
        zero_shot_clip=zero_shot_clip,
        model_file=model_file,
        return_features=False,
        override_results=False,
        args=params,
        is_eval=True,
    )

    prediction_df = predictions_df.drop("true", axis=1)
    csv_path = f"/home/tian.855/wildclip/results/lwf/replayed_vocabulary_logits_{type}.csv"
    prediction_df.to_csv(csv_path)

    return prediction_df
