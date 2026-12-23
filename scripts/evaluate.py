"""Score the frozen model on a folder of photo/mask pairs.

Usage:
    python scripts/evaluate.py data/compiled_val_data    # dry run
    python scripts/evaluate.py data/compiled_test_data   # once
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import segmentation_models_pytorch as smp

from train import load_config, build_model
from cracklens.data import CrackDataset, load_photo, load_mask
from cracklens.infer import pred_probs
from cracklens.metrics import iou, precision_recall_f1, centerline_iou

METRICS = ('iou', 'precision', 'recall', 'f1', 'centerline_iou')

def main():
    folder = Path(sys.argv[1])
    config = load_config(Path('configs/train.toml'))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out_dir = Path(config['out_dir'])
    threshold = config['threshold']
    
    model = build_model(config).to(device)
    ckpt = torch.load(out_dir / 'best_checkpoint.pt', map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    pre = smp.encoders.get_preprocessing_fn(config['encoder'], 'imagenet')
    
    crack500 = {p.stem for p in Path('data/CRACK500/testcrop').glob('*.jpg')}
    
    rows = []
    count = 0
    for photo_path, mask_path in CrackDataset(folder, pre, crop_size=config['val_crop_size'], train=False).pairs:
        source = 'crack500' if photo_path.stem in crack500 else 'deepcrack'
        
        photo = np.array(load_photo(photo_path), dtype=np.float32)
        mask = load_mask(mask_path)
        probs = pred_probs(model, photo, pre, device)
        preds = (probs > threshold).astype(bool)
        count += 1
        
        iou_score = iou(mask, preds)
        precision, recall, f1 = precision_recall_f1(mask, preds)
        centerline_iou_score = centerline_iou(mask, preds)
        
        rows.append({'file': photo_path.name,
                     'source': source,   
                     'iou': iou_score, 
                     'precision': precision, 
                     'recall': recall, 
                     'f1': f1, 
                     'centerline_iou': centerline_iou_score})
        
    with open(out_dir / f'eval_results_{folder.name}.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames = ['file', 'source', *METRICS], )
        writer.writeheader()
        writer.writerows(rows)
    
    
    for name in ('crack500', 'deepcrack', 'all'):
        group = [r for r in rows if name in ('all', r['source'])]
        mean_metrics = {m: np.nanmean([r[m] for r in group]) for m in METRICS}
        
        print(f' \n{name.upper()} ({len(group)} images) \n Mean Metrics:')
        for metric, value in mean_metrics.items():
            print(f'  {metric}: {value:.4f}')
            
    


if __name__ == '__main__':
    main()    