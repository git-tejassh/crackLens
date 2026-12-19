from pathlib import Path
import numpy as np
import torch
import segmentation_models_pytorch as smp
from train import load_config, build_model, validate
from cracklens.data import make_loader

def main():
    config = load_config(Path('configs/train.toml'))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = build_model(config).to(device)
    ckpt = torch.load(Path(config['out_dir']) / 'best_checkpoint.pt', map_location=device, weights_only=False)
    
    model.load_state_dict(ckpt['model_state_dict'])
    pre = smp.encoders.get_preprocessing_fn(config['encoder'], 'imagenet')
    val_loader = make_loader(config['val_dir'], pre, batch_size = config['batch_size'], train = False, crop_size = config['val_crop_size'], num_workers = config['num_workers'])
    best_f1_score = float('-inf')
    for cutoff in np.linspace(0.05, 0.95, 19):
        print(f'Cutoff: {cutoff:.2f}')
        scores = validate(model, val_loader, device, cutoff=cutoff)
        print(f'{"-"*30}\n')
        print(f'IoU: {scores["iou"]:.4f} | F1 Score: {scores["f1"]:.4f} \n Precision: {scores["precision"]:.4f} | Recall: {scores["recall"]:.4f}\n')
        print(f'{"-"*30}\n')
        f1_score = scores['f1']
        
        with open(Path(config['out_dir']) / 'cutoff_results.txt', 'a') as f:
            f.write(f'Cutoff: {cutoff:.2f}, F1 Score: {f1_score:.4f}\n')
        
        if f1_score > best_f1_score:
            best_f1_score = f1_score
            with open(Path(config['out_dir']) / 'best_cutoff.txt', 'w') as f:
                f.write(f'Best Cutoff: {cutoff:.2f}, Best F1 Score: {best_f1_score:.4f}\n')
        
if __name__ == '__main__':
    main()