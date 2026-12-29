"""
Enhanced TD-BERT Model Architecture.

Three key improvements over original TD-BERT:
1. Replace BERT-base with DeBERTa-v3-base
2. Replace target-token max pooling with target-aware attention
3. Add explicit multi-target interaction

Architecture:
    Input sentence
        ↓
    DeBERTa-v3-base encoder
        ↓
    Contextual representations
        ↓
    TargetAwareAttention (per target)
        ↓
    Target representations [batch, num_targets, hidden_dim]
        ↓
    MultiTargetInteraction
        ↓
    Interacted representations
        ↓
    Classifier (per target)
        ↓
    Sentiment logits [batch, num_targets, num_classes]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel


class TargetAwareAttention(nn.Module):
    """
    Target-aware attention module to replace max pooling.
    
    Given hidden states and a target mask, computes a weighted representation
    of the target using learned attention weights.
    
    Instead of: V = max(target_tokens)
    We compute: V = sum(alpha_i * h_i) where alpha_i = attention(h_i, query)
    """
    
    def __init__(self, hidden_size: int, dropout: float = 0.1):
        """
        Initialize target-aware attention.
        
        Args:
            hidden_size: Hidden dimension from encoder
            dropout: Dropout probability
        """
        super().__init__()
        self.hidden_size = hidden_size
        
        # Attention parameters
        self.W_h = nn.Linear(hidden_size, hidden_size)
        self.W_q = nn.Linear(hidden_size, hidden_size)
        self.v = nn.Linear(hidden_size, 1)
        
        self.dropout = nn.Dropout(dropout)
        self.tanh = nn.Tanh()
    
    def forward(self, hidden_states, target_mask):
        """
        Compute target-aware attention.
        
        Args:
            hidden_states: [batch_size, seq_len, hidden_size]
            target_mask: [batch_size, seq_len] - 1 for target tokens, 0 otherwise
        
        Returns:
            target_representation: [batch_size, hidden_size]
            attention_weights: [batch_size, seq_len] - for visualization
        """
        batch_size, seq_len, hidden_size = hidden_states.size()
        
        # Extract target tokens using mask
        # Expand mask for broadcasting: [batch, seq_len, 1]
        mask_expanded = target_mask.unsqueeze(-1)
        
        # Masked hidden states: [batch, seq_len, hidden]
        target_hidden = hidden_states * mask_expanded
        
        # Compute target query as mean of target tokens
        # Sum over sequence length, divide by number of target tokens
        target_sum = torch.sum(target_hidden, dim=1)  # [batch, hidden]
        target_count = torch.sum(target_mask, dim=1, keepdim=True).clamp(min=1)  # [batch, 1]
        query = target_sum / target_count  # [batch, hidden]
        
        # Compute attention scores
        # e_i = v^T tanh(W_h h_i + W_q q)
        h_proj = self.W_h(hidden_states)  # [batch, seq_len, hidden]
        q_proj = self.W_q(query).unsqueeze(1)  # [batch, 1, hidden]
        
        # Combine and apply tanh
        combined = self.tanh(h_proj + q_proj)  # [batch, seq_len, hidden]
        
        # Compute attention scores
        scores = self.v(combined).squeeze(-1)  # [batch, seq_len]
        
        # Mask out non-target tokens (set to large negative value)
        # Use -1e4 instead of -1e9 for fp16 compatibility
        mask_value = torch.finfo(scores.dtype).min if scores.dtype == torch.float16 else -1e9
        scores = scores.masked_fill(target_mask == 0, mask_value)
        
        # Apply softmax over target tokens only
        attention_weights = F.softmax(scores, dim=-1)  # [batch, seq_len]
        
        # Apply dropout to attention weights
        attention_weights = self.dropout(attention_weights)
        
        # Compute weighted sum
        attention_weights_expanded = attention_weights.unsqueeze(-1)  # [batch, seq_len, 1]
        target_representation = torch.sum(
            hidden_states * attention_weights_expanded,
            dim=1
        )  # [batch, hidden]
        
        return target_representation, attention_weights


class MultiTargetInteraction(nn.Module):
    """
    Multi-target interaction module using self-attention.
    
    Allows different targets in the same sentence to interact before classification.
    This is useful when a sentence contains multiple aspects with different sentiments.
    
    Example:
        "The camera is excellent but the battery life is terrible."
        - camera representation can be influenced by battery representation
        - helps model understand contrastive sentiment patterns
    """
    
    def __init__(self, hidden_size: int, num_heads: int = 8, dropout: float = 0.1):
        """
        Initialize multi-target interaction.
        
        Args:
            hidden_size: Hidden dimension
            num_heads: Number of attention heads
            dropout: Dropout probability
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        
        # Multi-head self-attention
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 4, hidden_size),
            nn.Dropout(dropout)
        )
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, target_representations, target_valid_mask):
        """
        Apply multi-target interaction.
        
        Args:
            target_representations: [batch_size, num_targets, hidden_size]
            target_valid_mask: [batch_size, num_targets] - 1 for real targets, 0 for padding
        
        Returns:
            interacted_representations: [batch_size, num_targets, hidden_size]
        """
        # target_representations: [batch, num_targets, hidden]
        # target_valid_mask: [batch, num_targets]
        
        # Convert mask to attention mask format (True = ignore)
        # PyTorch attention expects: True for positions to IGNORE
        attention_mask = (target_valid_mask == 0)  # [batch, num_targets]
        
        # Self-attention with residual connection
        # MultiheadAttention expects: [batch, seq, dim] with batch_first=True
        attn_output, _ = self.attention(
            target_representations,
            target_representations,
            target_representations,
            key_padding_mask=attention_mask
        )
        
        # First residual connection + layer norm
        target_representations = self.norm1(target_representations + self.dropout(attn_output))
        
        # Feed-forward network with residual connection
        ffn_output = self.ffn(target_representations)
        target_representations = self.norm2(target_representations + ffn_output)
        
        return target_representations


class SentimentClassifier(nn.Module):
    """
    Classifier head for sentiment prediction.
    
    Takes a target representation and outputs class logits.
    """
    
    def __init__(self, hidden_size: int, num_classes: int, dropout: float = 0.1):
        """
        Initialize classifier.
        
        Args:
            hidden_size: Input hidden dimension
            num_classes: Number of sentiment classes (3 or 4)
            dropout: Dropout probability
        """
        super().__init__()
        
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes)
        )
    
    def forward(self, target_representations):
        """
        Compute class logits.
        
        Args:
            target_representations: [batch_size, num_targets, hidden_size]
                                   or [batch_size, hidden_size]
        
        Returns:
            logits: [batch_size, num_targets, num_classes]
                    or [batch_size, num_classes]
        """
        return self.classifier(target_representations)


class EnhancedTDBERT(nn.Module):
    """
    Enhanced TD-BERT model with three improvements:
    1. DeBERTa-v3-base encoder (instead of BERT-base)
    2. Target-aware attention (instead of max pooling)
    3. Multi-target interaction (new capability)
    """
    
    def __init__(
        self,
        model_name: str = 'microsoft/deberta-v3-base',
        num_classes: int = 3,
        dropout: float = 0.1,
        num_attention_heads: int = 8,
        *,
        encoder_config=None,
    ):
        """
        Initialize Enhanced TD-BERT.
        
        Args:
            model_name: HuggingFace model identifier
            num_classes: Number of sentiment classes (3 or 4)
            dropout: Dropout probability
            num_attention_heads: Number of heads in multi-target interaction
            encoder_config: Local configuration when loading all weights separately
        """
        super().__init__()
        
        if encoder_config is None:
            self.encoder_config = AutoConfig.from_pretrained(model_name)
            self.encoder = AutoModel.from_pretrained(model_name)
        else:
            self.encoder_config = encoder_config
            self.encoder = AutoModel.from_config(encoder_config)
        
        # Get hidden size dynamically from model config
        self.hidden_size = self.encoder_config.hidden_size
        self.num_classes = num_classes
        
        # Three key modules
        self.target_attention = TargetAwareAttention(
            hidden_size=self.hidden_size,
            dropout=dropout
        )
        
        self.multi_target_interaction = MultiTargetInteraction(
            hidden_size=self.hidden_size,
            num_heads=num_attention_heads,
            dropout=dropout
        )
        
        self.classifier = SentimentClassifier(
            hidden_size=self.hidden_size,
            num_classes=num_classes,
            dropout=dropout
        )
        
        # For attention visualization
        self.last_attention_weights = None
    
    def forward(
        self,
        input_ids,
        attention_mask,
        target_masks,
        target_valid_mask,
        labels=None
    ):
        """
        Forward pass.
        
        Args:
            input_ids: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len]
            target_masks: [batch_size, num_targets, seq_len]
            target_valid_mask: [batch_size, num_targets]
            labels: [batch_size, num_targets] (optional, for training)
        
        Returns:
            Dictionary with:
                - logits: [batch_size, num_targets, num_classes]
                - loss: scalar (if labels provided)
                - attention_weights: list of [batch_size, seq_len] (for visualization)
        """
        batch_size, num_targets, seq_len = target_masks.size()
        
        # 1. Encode sentence with DeBERTa
        encoder_outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        hidden_states = encoder_outputs.last_hidden_state  # [batch, seq_len, hidden]
        
        # 2. Extract target representations using target-aware attention
        target_representations = []
        attention_weights_list = []
        
        for i in range(num_targets):
            # Get target mask for this target: [batch, seq_len]
            target_mask_i = target_masks[:, i, :]
            
            # Compute target representation
            target_repr, attn_weights = self.target_attention(
                hidden_states,
                target_mask_i
            )
            
            target_representations.append(target_repr)
            attention_weights_list.append(attn_weights)
        
        # Stack target representations: [batch, num_targets, hidden]
        target_representations = torch.stack(target_representations, dim=1)
        
        # 3. Multi-target interaction
        interacted_representations = self.multi_target_interaction(
            target_representations,
            target_valid_mask
        )
        
        # 4. Classification
        logits = self.classifier(interacted_representations)  # [batch, num_targets, num_classes]
        
        # Store attention weights for visualization
        self.last_attention_weights = attention_weights_list
        
        # 5. Compute loss if labels provided
        loss = None
        if labels is not None:
            loss = self.compute_loss(logits, labels, target_valid_mask)
        
        return {
            'logits': logits,
            'loss': loss,
            'attention_weights': attention_weights_list
        }
    
    def compute_loss(self, logits, labels, target_valid_mask):
        """
        Compute cross-entropy loss, ignoring padded targets.
        
        Args:
            logits: [batch_size, num_targets, num_classes]
            labels: [batch_size, num_targets]
            target_valid_mask: [batch_size, num_targets]
        
        Returns:
            loss: scalar
        """
        batch_size, num_targets, num_classes = logits.size()
        
        # Flatten for loss computation
        logits_flat = logits.view(-1, num_classes)  # [batch*num_targets, num_classes]
        labels_flat = labels.view(-1)  # [batch*num_targets]
        valid_mask_flat = target_valid_mask.view(-1)  # [batch*num_targets]
        
        # Compute loss
        loss_fn = nn.CrossEntropyLoss(reduction='none')
        losses = loss_fn(logits_flat, labels_flat)  # [batch*num_targets]
        
        # Mask out padded targets
        losses = losses * valid_mask_flat
        
        # Average over valid targets only
        num_valid = valid_mask_flat.sum().clamp(min=1)
        loss = losses.sum() / num_valid
        
        return loss
    
    def get_attention_weights(self):
        """
        Get attention weights from last forward pass.
        
        Returns:
            List of attention weight tensors, one per target
        """
        return self.last_attention_weights


# Model smoke tests
