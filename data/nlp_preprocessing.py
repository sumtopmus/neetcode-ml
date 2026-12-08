import torch
import torch.nn as nn
from torchtyping import TensorType
from typing import List

class Solution:
    def get_dataset(self, positive: List[str], negative: List[str]) -> TensorType[float]:
        # 1. Build vocabulary: collect all unique words, sort them, assign integer IDs starting at 1
        # 2. Encode each sentence by replacing words with their IDs
        # 3. Combine positive + negative into one list of tensors
        # 4. Pad shorter sequences with 0s using nn.utils.rnn.pad_sequence(tensors, batch_first=True)
        v = set()
        def tokenize(sentences):    
            for s in sentences:
                for w in s.split(' '):
                    v.add(w)
        tokenize(positive)
        tokenize(negative)

        v_map = {}
        for w in sorted(v):
            v_map[w] = len(v_map) + 1

        tensors = []
        def tensorize(sentences):    
            for s in sentences:
                words = s.split(' ')
                tensors.append(torch.empty(len(words)))
                for i, w in enumerate(words):
                    tensors[-1][i] = v_map[w]
        tensorize(positive)
        tensorize(negative)

        tensor = nn.utils.rnn.pad_sequence(tensors, batch_first=True)
        return tensor
            
        
