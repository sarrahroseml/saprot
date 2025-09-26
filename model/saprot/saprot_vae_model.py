import torch
import os
import torchmetrics

from torch.nn.functional import cross_entropy
from ..model_interface import register_model
from .base import SaprotBaseModel

class VAEHead(nn.Module): 
    def __init__(self, hidden_size, vocab_size, z_dim= 512, ff=512, tied_weight=torch.Tensor): 
        super().__init__()

        # Encoder 
        self.zd = 256
        self.mean_layer = nn.Linear(self.d, self.zd)
        self.log_var =  nn.Linear(self.d, self.zd)
        self.noise = torch.randn(self.zd)

        # Decoder 
        self.proj_up = nn.Linear(self.zd, self.ff)
        self.gelu = nn.GELU()
        self.proj_down = nn.Linear(self.ff, self.zd)
        self.proj_vocab = nn.Linear(self.zd, vocab_size)
        if tied_weight is not None:
            self.proj_vocab.weight = tied_weight

    def forward(self, h): 
        mu, logvar = self.mean_layer(h), self.log_var(h)
        std_dev = (logvar * 0.5).exp()
        eps = torch.randn_like (std_dev)
        z = mu + std_dev * eps
        return {"mu": mu, "logvar": logvar, "z": z}


        
@register_model
class SaprotLMModel(SaprotBaseModel):
    def __init__(self, config):
        hf = config.model.kwargs 
        super().__init__(
            task                = "lm",
            config_path         = hf.config_path,         # <-- HF model ID or dir
            load_pretrained     = hf.load_pretrained,
            lr_scheduler_kwargs = config.model.lr_scheduler_kwargs,
            optimizer_kwargs    = config.model.optimizer_kwargs,
            save_path           = config.model.save_path,
            load_prev_scheduler = config.model.load_prev_scheduler,
            save_weights_only   = config.model.save_weights_only,
        )
        self.save_hyperparameters("config")
        self.config = config
        # base model only
        self.backbone: AutoModel = AutoModelForMaskedLM.from_pretrained(
            config.model.kwargs.config_path, 
            trust_remote_code=True,
            
        )

        hidden_size = self.backbone.config.hidden_size
        vocab_size = self.backbone.config.vocab_size
        self.vae = VAEHead()
        
    
    def initialize_metrics(self, stage):
        return {f"{stage}_acc": torchmetrics.Accuracy(ignore_index=-1)}
    
    def forward(self, inputs, coords=None):
        if coords is not None:
            inputs = self.add_bias_feature(inputs, coords)
            
        outputs = self.model(**inputs)
        
        # Get hidden representations
        if "output_hidden_states" in inputs and inputs["output_hidden_states"]:
            input_ids = inputs["input_ids"]
            ends = (input_ids == 2).int()
            indices = ends.argmax(dim=-1)
            repr_list = []
            hidden_states = outputs["hidden_states"][-1]
            for i, idx in enumerate(indices):
                repr = hidden_states[i][1:idx].mean(dim=0)
                repr_list.append(repr)
            
            reprs = torch.stack(repr_list, dim=0)
            outputs["hidden_states"] = reprs
        
        return outputs
    
    def loss_func(self, stage, outputs, labels):
        logits = outputs['logits']
        # merge the first and second dimension of logits
        logits = logits.view(-1, logits.size(-1))
        
        # flatten labels
        labels = labels['labels'].flatten().to(logits.device)
        
        loss = cross_entropy(logits, labels, ignore_index=-1)
        getattr(self, f"{stage}_acc").update(logits.detach(), labels)
        
        if stage == 'train':
            log_dict = self.get_log_dict("train")
            log_dict["train_loss"] = loss
            self.log_info(log_dict)
            self.reset_metrics("train")
        
        return loss
    
    def test_epoch_end(self, outputs):
        log_dict = self.get_log_dict("test")
        log_dict["test_loss"] = torch.cat(self.all_gather(outputs), dim=-1).mean()
        
        print(log_dict)
        self.log_info(log_dict)
        
        self.reset_metrics("test")
  
    def validation_step(self, batch, batch_idx):
        # 1) Unpack the tuple
        wrapped_inputs, labels_dict = batch

        # 2) Extract the correct HF inputs
        hf_inputs = wrapped_inputs["inputs"]

        # 3) Forward through HF model with valid kwargs
        outputs   = self.model(**hf_inputs)

        # 4) Compute loss using the labels dict
        loss = self.loss_func("valid", outputs, labels_dict)

        # 5) Log loss
        self.log("valid_loss", loss, prog_bar=True,
                on_step=False, on_epoch=True, sync_dist=True)

        # 6) Update accuracy metric
        preds = outputs["logits"].argmax(dim=-1)
        labels = labels_dict["labels"]
        self.valid_acc.update(preds.flatten(), labels.flatten())
        self.log("valid_acc", self.valid_acc,
                prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)

        return {"val_loss": loss} 
