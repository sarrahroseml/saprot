#!/usr/bin/env python

import os
import sys
import torch


def convertcheckpoint_pl_to_hf(lightning_ckpt_path, hf_export_dir):
    """
    Convert a PyTorch Lightning checkpoint into a Hugging Face-style state dict.

    This saves only the `pytorch_model.bin` (state_dict) without instantiating the model
    or copying a config.json.

    Args:
        lightning_ckpt_path (str): Path to the Lightning .ckpt file.
        hf_export_dir (str): Directory where the state_dict will be saved.
    """
    # Load checkpoint
    ckpt = torch.load(lightning_ckpt_path, map_location="cpu")
    sd = ckpt.get("state_dict", ckpt)

    # Remove 'model.' prefix if present
    first_key = next(iter(sd.keys()))
    if first_key.startswith("model."):
        sd = {k[len("model."):]: v for k, v in sd.items()}

    # Remove unwanted key if it exists
    sd.pop("esm.embeddings.position_ids", None)

    # Write only the state_dict
    os.makedirs(hf_export_dir, exist_ok=True)
    out_path = os.path.join(hf_export_dir, "pytorch_model.bin")
    torch.save(sd, out_path)
    print(f"Saved state_dict to {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: convertcheckpoint_pl_to_hf.py <lightning_ckpt_path> <hf_export_dir>")
        sys.exit(1)

    _, ckpt_path, export_dir = sys.argv
    convertcheckpoint_pl_to_hf(ckpt_path, export_dir)
