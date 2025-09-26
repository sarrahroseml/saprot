import json
import random
import copy
import math
import os
import numpy as np


from torch.utils.data import Subset
from transformers import EsmTokenizer
from ..data_interface import register_dataset
from ..lmdb_dataset import *

@register_dataset
class SaprotLMDataset(LMDBDataset):
	"""
	Dataset of Mask Token Reconstruction with Structure information
	"""

	def __init__(self,
	             tokenizer: str,
	             max_length: int = 512,
	             use_bias_feature: bool = False,
				 mask_ratio: float = 0.15,
				 **kwargs):
		"""

		Args:
			tokenizer: EsmTokenizer config path
			max_length: max length of sequence
			use_bias_feature: whether to use structure information
			mask_ratio: ratio of masked tokens
			**kwargs: other arguments for LMDBDataset
		"""
		super().__init__(**kwargs)
		self.tokenizer = EsmTokenizer.from_pretrained(tokenizer)
		self.aa = [k for k in self.tokenizer.get_vocab().keys()]

		self.max_length = max_length
		self.mask_ratio = mask_ratio
	
	def __len__(self):
		return int(self._get("length"))
	
	def __getitem__(self, index):
		entry = json.loads(self._get(index))
		seq = entry['seq'][:self.max_length]
		
		# mask sequence for training
		ids = self.tokenizer.encode(seq, add_special_tokens=False)
		# convert
		tokens = self.tokenizer.convert_ids_to_tokens(ids)
		return ids
	
	def sample_spans(self, L, geom_p=0.2): 
		"""
		Return a boolean mask of length L where contiguous spans are True. 
		"""
		n_target = int(round(L * self.mask_ratio))
		mask = np.zeros(L, dtype=bool)
		if n_target == 0: 
			return mask 
		lengths = []
		total = 0
		taken=np.zeros(L, dtype=bool)

		while total < n_target: 
			span_len = np.random.geometric(geom_p)
			span_len = min(span_len, n_target - total)
			lengths.append(span_len)
			total+= span_len 
		for span_len in lengths: 
			candidates = np.where(~taken)[0] #(array(0,2,3),) before [0]
			if len(candidates) == 0: 
				# no longer possible to fit in a contiguous block
				break 
			start = np.random.choice(candidates)
			start = min (start, L - span_len)
			if taken[start:start+span_len].any():
				continue

			mask[start:start+span_len] = True 
			taken[start:start+span_len] = True 
		
		return mask 
	
	
	def collate_fn(self, batch, geom_p=0.2):
		pad_id = self.tokenizer.pad_token_id
		mask_id =  self.tokenizer.mask_token_id
		vocab_sz = self.tokenizer.vocab_size
		max_len = self.max_length

		B = len(batch)
		input_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
		labels = torch.full_like(input_ids, -100)
		span_bounds = [] #list of list of (start, end)
		for i, ids in enumerate(batch): 
			# ids is a list of token ids for each sequence
			L = len(ids)
			# convert to tensor 
			ids_t = torch.tensor(ids)
			# copy it into padded batch tensor at row i
			input_ids[i, :L] = ids_t
		
			# sample spans 
			# create boolean mask of length L using span sampler
			span_mask_np = self.sample_spans(L, geom_p)
			# convert numpy mask to torch tensor 
			span_mask = torch.from_numpy(span_mask_np)

			#80/10/10
			# draw a random number for each position to decide which masking variant to apply
			probs = torch.rand(L)
			to_mask = span_mask

			#for positions being masked, store original token ids in labels
			#unmasked positions keep  -100 elsewhere so lossignores them 
			#labels[i, :L] is the row for sample i first L positions & boolean mask of length L true where masjed
			#ids_t selects the original token ids at those masked positions & everything else in labels stays -100
			labels[i, :L][to_mask] = ids_t[to_mask]

			# split masked positions with 80% to be masked and 10% replace with random token
			mask_pos = to_mask & (probs < 0.8)
			rand_pos = to_mask & (probs >= 0.8) & (probs < 0.9)

			# do replacement 
			input_ids[i, :L][mask_pos] = mask_id
			# one random id per true in rand_pos
			special = set(self.tokenizer.all_special_ids)
			valid_ids = torch.tensor([i for i in range(vocab_sz) if i not in special], dtype=torch.long)
			rand_choices = valid_ids[torch.randint(0, len(valid_ids), (rand_pos.sum(),), device=input_ids.device)]
			input_ids[i, :L][rand_pos] = rand_choices

			
			# record span boundaries for sbO
			spans = []
			in_span = False 
			s = 0
			for idx, m in enumerate(span_mask_np): 
				if m and not in_span: 
					# enter new span 
					in_span = True
					s = idx # mark start 
				if (not m or idx == L-1) and in_span: 
					# leaving a span or at last token
					e = idx if not m else idx+1
					spans.append((s,e))
					in_span = False
			span_bounds.append(spans)
		attn_mask = (input_ids != pad_id).long()
		batch_inputs = {"input_ids": input_ids, 
		"attention_mask": attn_mask}
		batch_labels = {"labels": labels, 
		"span_bounds": span_bounds}
		return batch_inputs, batch_labels