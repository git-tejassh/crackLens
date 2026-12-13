import numpy as np
import torch
import torch.nn as nn
from skimage.morphology import skeletonize, dilation, disk
from skimage.measure import label

from monai.losses import DiceCELoss


def diceBCEloss(gt: list[float], pred: list[float]) -> float:
    ''' 
    Calculate the Dice binary cross-entropy loss between ground truth and predicted values. The loss measures prediction accuracy while emphasizing overlap between the two inputs.

    Params:
    gt: Ground truth values.
    pred: Predicted values.

    Returns:
    The Dice binary cross-entropy loss.
    '''
    
    criterion = DiceCELoss(
       sigmoid=True,
       batch=True 
    )

    return criterion(pred, gt)