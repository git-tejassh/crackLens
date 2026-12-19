from pathlib import Path
import numpy as np
import torch
import segmentation_models_pytorch as smp
from train import load_config, build_model, validate
from cracklens.data import make_loader, CrackDataset, load_photo, load_mask
from cracklens.infer import pred_probs
from cracklens.metrics import iou, precision_recall_f1


def main():
    config = load_config(Path('configs/train.toml'))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(config).to(device)
    ckpt = torch.load(Path(config['out_dir']) / 'best_checkpoint.pt', map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    pre = smp.encoders.get_preprocessing_fn(config['encoder'], 'imagenet')
    

    
    pairs = CrackDataset(Path(config['val_dir']), pre , crop_size=config['val_crop_size'], train=False).pairs
    cutoff = np.linspace(0.05, 0.95, 19)
    scores = {c: [] for c in cutoff}
    
    for photo_path, mask_path in pairs:
        image = np.array(load_photo(photo_path), dtype=np.float32)
        mask = load_mask(mask_path)
        probs = pred_probs(model, image, pre, device)
        
        best_f1_score = float('-inf')
          
        for c in cutoff:
            pred_mask = probs >= c
            iou_score = iou(mask, pred_mask)
            precision, recall, f1 = precision_recall_f1(mask, pred_mask)
            
            scores[c].append({'iou': iou_score, 'precision': precision, 'recall': recall, 'f1': f1})
            
    mean_f1 = {}
            
    with open(Path(config['out_dir']) / 'cutoff_results_full.txt', 'w') as f:
        for c in cutoff:
            mean = {k: np.nanmean([s[k] for s in scores[c]]) for k in ['iou', 'precision', 'recall', 'f1']}
            mean_f1[c] = mean['f1']
            line = (f"Cutoff: {c:.3f} | IoU: {mean['iou']:.4f} | F1: {mean['f1']:.4f} | "
            f"Precision: {mean['precision']:.4f} | Recall: {mean['recall']:.4f}")
            print(line)
            f.write(line + '\n')
                    
                    
    best = max(mean_f1.values())
    chosen = min((c for c in cutoff if mean_f1[c] >= best - 0.005), key=lambda c: abs(c - 0.5))

    line = f"Chosen Cutoff: {chosen:.2f} | Chosen F1 Score: {mean_f1[chosen]:.4f}"
    print(line)
    with open(Path(config['out_dir']) / 'chosen_cutoff.txt', 'w') as f:
        f.write(line + '\n')

    

        
if __name__ == '__main__':
    main()