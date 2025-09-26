import sys
import os
import torch


sys.path.append('.')
from torch.utils.data import DataLoader
import yaml
import argparse
import torch.distributed as dist
from model.saprot.saprot_lm_model import SaprotLMModel


from easydict import EasyDict
from utils.others import setup_seed
from utils.module_loader import *


def run(config):
    torch.autograd.set_detect_anomaly(True)


    ckpt = os.environ.get("CKPT_PATH", None)
    if ckpt: 
        print("Resuming from checkpoint:", ckpt)
        model = SaprotLMModel.load_from_checkpoint(ckpt)
    else: 
        model = SaprotLMModel(config)


    try:
        mode = int(os.getenv("FREEZE_BASE", "0"))
    except ValueError:
        mode = 0
    
    if mode == 1:
        # Mode 1: freeze *all* base_model layers
        for p in model.model.esm.encoder.parameters():
            p.requires_grad = False
        print("Mode 1: backbone fully frozen")
    elif mode == 2:
        # Mode 2: freeze everything, then unfreeze last 8 layers
        for p in model.model.esm.encoder.parameters():
            p.requires_grad = False
        # Grab  transformer layers
        layers = model.model.esm.encoder.layer
        for layer in layers[-8:]:
            for p in layer.parameters():
                p.requires_grad = True
        print("Mode 2: backbone frozen except last 8 layers")
    elif mode == 3:
        # Mode 3: freeze everything, then unfreeze last 16 layers
        for p in model.model.esm.encoder.parameters():
            p.requires_grad = False
        # Grab  transformer layers
        layers = model.model.esm.encoder.layer
        for layer in layers[-16:]:
            for p in layer.parameters():
                p.requires_grad = True
        print("Mode 3: backbone frozen except last 16 layers")
    elif mode == 4:
        # Mode 4: freeze everything, then unfreeze last 32 layers
        for p in model.model.esm.encoder.parameters():
            p.requires_grad = False
        # Grab  transformer layers
        layers = model.model.esm.encoder.layer
        for layer in layers[-32:]:
            for p in layer.parameters():
                p.requires_grad = True
        print("Mode 4: backbone frozen except last 32 layers")
    elif mode == 5:
        # Mode 5: freeze everything, then unfreeze last 64 layers
        for p in model.model.esm.encoder.parameters():
            p.requires_grad = False
        # Grab  transformer layers
        layers = model.model.esm.encoder.layer
        for layer in layers[-64:]:
            for p in layer.parameters():
                p.requires_grad = True
        print("Mode 5: backbone frozen except last 64 layers")
    else:
        # Mode 0 or any other value: no freezing
        print("Mode 0: training entire model")

    print('parameters')
    for i, (name, param) in enumerate(model.named_parameters()):
        print(f"{i}: {name}", param.requires_grad, id(param))
    #return
    
    print('loading dataset')
    # Initialize a dataset

    # Added 
    train_ds = load_dataset(config.dataset)
    train_weights = train_ds.build_sample_weights()

    sampler = torch.utils.data.WeightedRandomSampler(
    weights=train_weights,
    num_samples=len(train_weights),
    replacement=True
    )
    val_ds   = load_dataset(config.dataset) 

    # 3) wrap them in DataLoaders
    train_loader = train_ds.train_dataloader()
    val_loader   = val_ds.val_dataloader()

    
    print("init trainer")
    # Initialize a trainer
    trainer, checkpoint_cb = load_trainer(config) # Added returning checkpoint

    print("MODEL CLASS:", type(model))
    from pytorch_lightning.utilities.model_helpers import is_overridden
    print({m: is_overridden(m, model) for m in ["training_step","validation_step","configure_optimizers"]})
    print('starting fit')
    # Train and validate
    trainer.fit(model=model, train_dataloaders=train_loader, val_dataloaders=val_loader,ckpt_path=ckpt )

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', help="running configurations", type=str, required=True)
    return parser.parse_args()


def main(args):
    with open(args.config, 'r', encoding='utf-8') as r:
        config = EasyDict(yaml.safe_load(r))

    if config.setting.seed:
        setup_seed(config.setting.seed)

    # set os environment variables
    for k, v in config.setting.os_environ.items():
        if v is not None and k not in os.environ:
            os.environ[k] = str(v)

        elif k in os.environ:
            # override the os environment variables
            config.setting.os_environ[k] = os.environ[k]

    # Only the root node will print the log
    if config.setting.os_environ.NODE_RANK != 0:
        config.Trainer.logger = False
    # Add config path to config object 
    config.training_yaml = args.config 
    run(config)


if __name__ == '__main__':
    main(get_args())

