import torch
import os
import torchmetrics
import torch.nn as nn

from torch.nn.functional import cross_entropy
from ..model_interface import register_model
from .base import SaprotBaseModel

class SpanBoundaryHead(nn.Module): 
    def __init__(self, hidden_size, vocab_size, max_span_len=64):
        super().__init__()
        # encodes relative psoition inside span
        self.rel_pos_emb = nn.Embedding(max_span_len, hidden_size)
        # mlp that turns concatenated features into vocab logits
        self.proj = nn.Sequential(
            # input, output
            nn.Linear(hidden_size*3, hidden_size), 
            nn.GELU(), 
            nn.LayerNorm(hidden_size), 
            nn.Linear(hidden_size, vocab_size)
        )
        self.max_span_len = max_span_len 

    
    def forward(self, hidden, span_bounds): 
        # hidden is the last layer representations: [B, L, H ]
        all_logits = []
        all_pos = []
        # for each span, gabs only the 2 boundary tokens & concats with learned pos embedding 
        # tuns mlp & outputs logits for every token in the span 
        for b, spans in enumerate(span_bounds): 
            # slice out bth seq -> [L, H]
            H = hidden[b] # L, H
            L = H.size(0)
            for (s, e) in spans: 
                if s == 0 or e == L: continue
                left_idx = max(s-1, 0)
                right_idx = min(e, H.size(0)-1)
                left_h = H[left_idx]
                right_h = H[right_idx]
                span_len = e - s
                if span_len == 0: 
                    continue 
                span_len = min(e - s, self.max_span_len)
                e = s + span_len

                rel_pos  = torch.arange(span_len, device=H.device)
                rel_h = self.rel_pos_emb(rel_pos) #[span_len, H]
                         #[H]   ->  [1, H]    ->   [span_len, H]
                left_rep = left_h.unsqueeze(0).expand(span_len, -1)
                right_rep = right_h.unsqueeze(0).expand(span_len, -1)
                
                z = torch.cat([left_rep, right_rep, rel_h], dim=-1) # [span_len, 3H]
                logits = self.proj(z) #[span_len, v]
                # save logis for all tokens in this span
                all_logits.append(logits)
                # build idx tensor telling you which batch element and which token positions these logits correspond to 
                pos_idx = torch.arange(s, e, device=H.device) #[s, s+1, ...., e-1]
                # torch.full_like makes another 1d tensor same shape as pod but every value is index b w shape [span_len]
                # stacks 1d tensors into a 2d tensor with 2 cols [span_len, 2]
                all_pos.append(torch.stack([torch.full_like(pos_idx, b), pos_idx], dim=1))
                # [[b, s    ],
                #    [b, s+1  ],
                # [b, e-1  ]

        if not all_logits: 
            return None, None 
            #[total_span_tokens, vocab]   [total_span_tokens, 2]
        return torch.cat(all_logits, 0), torch.cat(all_pos, 0)




@register_model
class SaprotSpanModel(SaprotBaseModel):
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
        # loss = mlm loss + sbo_weight * sbo_loss
        self.sbo_weight = 0.3

        hidden = self.model.config.hidden_size
        vocab = self.model.config.vocab_size
        self.sbo_head = SpanBoundaryHead(hidden, vocab, max_span_len=64)

        self.train_acc = torchmetrics.Accuracy(task="multiclass", num_classes=vocab, ignore_index=-100)
        self.valid_acc = torchmetrics.Accuracy(task="multiclass", num_classes=vocab, ignore_index=-100)
    
    #def initialize_metrics(self, stage):
        #return {f"{stage}_acc": torchmetrics.Accuracy(ignore_index=-100)}
    
    def forward(self, **inputs):
        inputs = {**inputs, "output_hidden_states": True}
        hf_out = self.model(**inputs) #EsmForMaskedLM forward 

        #.hidden states is a tuple (layer0, layerN)
        last_hidden = hf_out.hidden_states[-1]
        return {
            "logits": hf_out.logits, #[B, L, V]
            "hidden_states": last_hidden  # [B, L, H]
        }
    
    def loss_func(self, stage, outputs, labels, inputs):
        # MLM 
        logits = outputs['logits']
        input_ids = inputs["input_ids"]
        # merge the first and second dimension of logits
        flat_logits = logits.view(-1, logits.size(-1))
        
        # flatten labels
        flat_labels = labels['labels'].flatten().to(logits.device)
        
        mlm_loss = cross_entropy(flat_logits, flat_labels, ignore_index=-100)

        # SBO 
    
        span_bounds = labels.get("span_bounds")
        if span_bounds: 
            # last layer token representation for every batch item/token
            hidden = outputs["hidden_states"]
            # builds logits for every token inside every masked span, using only boundary 
            # representations and relative positions 
            # [total_span_tokens, vocab]    [total_span_toknes, 2] -> (batch_index, token_index)
            sbo_logits, sbo_pos = self.sbo_head(hidden, span_bounds)
            if sbo_logits is not None: 
                # all rows, col 0 -> which seq in the batch
                b_idx = sbo_pos[:, 0]
                # all rows, col 1 -> which token pos in that seq 
                t_idx = sbo_pos[:, 1]
                targets = labels["labels"][b_idx, t_idx]
                sbo_loss = cross_entropy(sbo_logits, targets, ignore_index=-100)
            
            else: 
                sbo_loss = torch.tensor(0., device=logits.device)
        else: 
            sbo_loss = torch.tensor(0., device=logits.device)
        loss = mlm_loss + self.sbo_weight * sbo_loss
        if stage == 'train':
            log_dict = self.get_log_dict("train")
            log_dict["train_loss"] = loss
            self.log_info(log_dict)
            self.reset_metrics("train")
        
        #logits[b, l, :] = scores for all vocab tokens at positions l 
        preds = logits.argmax(-1).flatten() #choose the best scoring token per position & flatten to make it 1D [B*L]
        metric = getattr(self, f"{stage}_acc")
        metric.update(preds, flat_labels)
        
        return loss
    
    def training_step(self, batch, batch_idx): 
        inputs, labels = batch 
        outs = self.forward(**inputs)
        loss = self.loss_func("train", outs, labels, inputs)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train_acc", self.train_acc, on_epoch=True, prog_bar=True)
        return loss
  
    def validation_step(self, batch, batch_idx):
        inputs, labels = batch
        outputs = self.forward(**inputs)
        loss = self.loss_func("valid", outputs, labels, inputs)
        self.log("valid_loss", loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        self.log("valid_acc", self.valid_acc, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)

        return {"val_loss": loss} 
