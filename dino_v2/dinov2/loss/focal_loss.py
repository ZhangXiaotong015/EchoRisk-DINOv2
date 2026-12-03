import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        """
        Challenge-grade Focal Loss for handling severe class imbalances.
        alpha: Balancing factor for minority vs majority class (0.25 standard).
        gamma: Focusing parameter to down-weight easy examples (2.0 standard).
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # Calculate standard cross entropy prob inputs
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)  # Probability of target class
        
        # Compute alpha factor based on class target values
        alpha_t = self.alpha * (targets == 1).float() + (1 - self.alpha) * (targets == 0).float()
        
        # Apply the Focal Loss modulation formula
        focal_loss = alpha_t * ((1 - pt) ** self.gamma) * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss

