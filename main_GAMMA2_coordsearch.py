"""Search loss weights for single-fold fundus segmentation macro Dice.

Each weight pair trains a fresh model for 10 epochs on the same stratified
training/validation split. Search starts with b=0 and alternates over
--a_values and --b_values until neither improves.
Trial scores and checkpoints are saved under a new run directory; best.json
identifies the winning pair. Validation scores are not an independent test.
"""

import os
import argparse
import csv
import json
import numpy as np
import pandas as pd
from collections import Counter
from tqdm import tqdm
from PIL import Image
from torch.autograd import Variable
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, ConcatDataset, Subset
from torch.optim.lr_scheduler import StepLR
from segmentation_models_pytorch.losses import DiceLoss

from torchvision import transforms

from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
import sys
import wandb
from datetime import datetime

from datasetss.GAMMAfull import GlaucomaDataset_full
from models.models_m4oe import SoftMoEVisionTransformer
from datasetss.GAMMA import GlaucomaDataset_complete
from models.models_m4oe_GAMMAfull import SoftMoEVisionTransformer_gammafull


class Logger(object):
    """
    Logger class that duplicates stdout messages to both the console and a log file.
    """
    def __init__(self, filename="log.txt"):
        """
        Initialize the Logger.

        Args:
            filename (str): File path to save the log.
        """
        self.terminal = sys.stdout  # Save the original standard output.
        self.log = open(filename, "a", encoding="utf-8")  # Open log file for writing.

    def write(self, message):
        """
        Write a message to both the console and the log file.

        Args:
            message (str): Message to write.
        """
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        """
        Flush the output buffers of both console and log file.
        """
        self.terminal.flush()
        self.log.flush()

class FocalLoss(nn.Module):
    """
    Focal Loss module that down-weights well-classified examples to focus training on hard negatives.

    Attributes:
        gamma (float): Focusing parameter that adjusts the rate at which easy examples are down-weighted.
        alpha (Tensor or None): Weighting factor for classes.
        size_average (bool): Determines if the loss is averaged over the batch.
    """
    def __init__(self, gamma=0, alpha=None, size_average=True):
        """
        Initialize the FocalLoss.

        Args:
            gamma (float): Focusing parameter gamma.
            alpha (Tensor, list, or None): Weighting factors for classes.
            size_average (bool): If True, average the loss over all samples.
        """
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        if isinstance(alpha, list):
            self.alpha = torch.Tensor(alpha)
        self.size_average = size_average

    def forward(self, input, target):
        """
        Compute the focal loss between the input and target.

        Args:
            input (Tensor): Predicted logits with shape [N, C, ...].
            target (Tensor): Ground truth labels with shape [N, ...].

        Returns:
            Tensor: Computed focal loss.
        """
        # If input has more than 2 dimensions, reshape it to (N*H*W, C)
        if input.dim() > 2:
            input = input.view(input.size(0), input.size(1), -1)  # (N, C, H*W)
            input = input.transpose(1, 2)  # (N, H*W, C)
            input = input.contiguous().view(-1, input.size(2))  # (N*H*W, C)
        target = target.view(-1, 1)

        logpt = F.log_softmax(input, dim=1)  # Compute log-softmax
        logpt = logpt.gather(1, target)  # Gather log-probabilities corresponding to target labels
        logpt = logpt.view(-1)
        pt = logpt.exp()  # Convert log-probabilities to probabilities

        if self.alpha is not None:
            # Ensure alpha is of same type as input data
            if self.alpha.type() != input.data.type():
                self.alpha = self.alpha.type_as(input.data)
            at = self.alpha.gather(0, target.data.view(-1))
            logpt = logpt * Variable(at)

        # Compute the focal loss
        loss = -1 * (1 - pt) ** self.gamma * logpt
        if self.size_average:
            return loss.mean()
        else:
            return loss.sum()


class DiceFocalLoss(nn.Module):
    """Sum multiclass Dice and focal losses for segmentation logits."""

    def __init__(self, gamma=2, alpha=None):
        super().__init__()
        self.dice = DiceLoss(mode='multiclass')
        self.focal = FocalLoss(gamma=gamma, alpha=alpha)

    def forward(self, logits, target):
        #print("Dice loss:", self.dice(logits, target))
        #print("Focal loss:", self.focal(logits, target))
        return self.dice(logits, target) + self.focal(logits, target)


def train(model, train_loader, test_loader, 
          criterion_1, criterion_2, 
          optimizer, scheduler, num_epochs, use_wandb, save_dir, a, b):
    """
    Train the model and periodically evaluate on a test set.

    Args:
        model (nn.Module): The model to be trained.
        train_loader (DataLoader): DataLoader for the training dataset.
        test_loader (DataLoader): DataLoader for the test dataset.
        criterion_1 (nn.Module): Loss function for the first label.
        #criterion_3 (nn.Module): Loss function for the third label.
        criterion_2 (nn.Module): Loss function for the second label.
        optimizer (torch.optim.Optimizer): Optimizer for training.
        scheduler (torch.optim.lr_scheduler): Learning rate scheduler.
        num_epochs (int): Number of training epochs.
        use_wandb (bool): Flag to enable wandb logging.
        save_dir (str): Directory to save checkpoints.
    """
    global_step = 0
    device = next(model.parameters()).device
    for epoch in range(num_epochs):
        model.train()  # Set model to training mode.
        running_loss = 0.0

        # Lists to collect predictions and true labels for performance metrics.
        all_preds1, all_labels1 = [], []
        #all_preds3, all_labels3 = [], []
        all_preds2, all_labels2 = [], []

        # Iterate over batches in the training set.
        for i, ((fundus, OCT_slices), (grade, optical_cups), sample_id) in enumerate(tqdm(train_loader, total=len(train_loader))):
            global_step += 1

            # Move inputs and labels to GPU.
            fundus = fundus.to(device)
            OCT_slices = torch.stack(OCT_slices, dim=1).to(device)
            label1 = grade.long().to(device)
            optical_cups = optical_cups.to(device)

            optimizer.zero_grad()  # Zero the gradients.

            # Forward pass: obtain outputs and an additional loss component (tc_loss)
            outputs1, outputs2, tc_loss = model((fundus, OCT_slices))
            
            # Create a mask for valid labels (non-negative)
            valid_idx = (label1 >= 0)
            if valid_idx.sum() > 0:
                loss1 = criterion_1(outputs1[valid_idx], label1[valid_idx])
            else:
                loss1 = outputs1.new_zeros(())
            loss2 = criterion_2(outputs2, optical_cups.long())

            loss = loss1 + a * loss2 + b * tc_loss
            #print(f"Step {global_step}: loss1={loss1.item()}, loss2={loss2.item()}, tc_loss={tc_loss.item()}, total_loss={loss.item()}")
            # TODO CODE CLEANING FOR NEXT RELEASE : 
            # RELEASE ADAPTED AUTO MULTI-LOSS REWEIGHTING MECHANISM 
            # FROM Mod-Squad: Designing Mixtures of Experts As Modular Multi-Task Learners
            
            loss.backward()  # Backpropagation.
            optimizer.step()  # Update parameters.
            running_loss += loss.item()

            # Get predicted classes from model outputs.
            _, pred1 = torch.max(outputs1.data, 1)
            #_, pred3 = torch.max(outputs3.data, 1)
            _, pred2 = torch.max(outputs2.data, 1)

            # Store predictions and labels for later evaluation.
            all_preds1.extend(pred1.cpu().numpy())
            all_labels1.extend(label1.cpu().numpy())
            #all_preds3.extend(pred3.cpu().numpy())
            #all_labels3.extend(optical_cups.cpu().numpy())

            if valid_idx.sum() > 0:
                valid_pred2 = pred2[valid_idx]
                valid_label2 = optical_cups[valid_idx]
                all_preds2.extend(valid_pred2.cpu().numpy())
                all_labels2.extend(valid_label2.cpu().numpy())

            # Every 2000 global steps, evaluate on the test set and save a checkpoint.
            if global_step % 2000 == 0:
                print(f"\n*** Global step {global_step}: Running test ***")
                test(model, test_loader, use_wandb)
                model.train()
                #checkpoint_path = os.path.join(save_dir, f"checkpoint_step_{global_step}.pt")
                #torch.save(model.state_dict(), checkpoint_path)
                #print(f"Checkpoint saved: {checkpoint_path}\n")

                # Compute and print metrics.
                acc1 = accuracy_score(all_labels1, all_preds1)
                f1_1 = f1_score(all_labels1, all_preds1, average='macro')
                labels2 = np.asarray(all_labels2).reshape(-1)
                preds2 = np.asarray(all_preds2).reshape(-1)
                acc2 = accuracy_score(labels2, preds2)
                f1_2 = f1_score(labels2, preds2, average='macro')


                print(f'Epoch {epoch+1} - Label1: Accuracy: {acc1:.3f}, F1: {f1_1:.3f}')
                print(f'Epoch {epoch+1} - Label2: Accuracy: {acc2:.3f}, F1: {f1_2:.3f}')


                # Reset the prediction/label lists after evaluation.
                if global_step > 0:
                    all_preds1, all_labels1 = [], []
                    #all_preds3, all_labels3 = [], []
                    all_preds2, all_labels2 = [], []

            # Log average loss every 10 batches.
            if i % 1 == 0:
                avg_loss = running_loss / 1
                print(f'[Epoch {epoch+1}, Batch {i+1}] loss: {avg_loss:.3f}')
                if use_wandb:
                    wandb.log({"train_loss": avg_loss})
                running_loss = 0.0

        # Update the learning rate scheduler at the end of the epoch.
        scheduler.step()

        # Log epoch-level metrics to wandb if enabled.
        if use_wandb and all_labels1 and all_labels2:
            labels2 = np.asarray(all_labels2).reshape(-1)
            preds2 = np.asarray(all_preds2).reshape(-1)
            wandb.log({
                "train_accuracy_label1": accuracy_score(all_labels1, all_preds1),
                "train_f1_label1": f1_score(all_labels1, all_preds1, average='macro'),
                "train_accuracy_label2": accuracy_score(labels2, preds2),
                "train_f1_label2": f1_score(labels2, preds2, average='macro')
            })
        # Save the model checkpoint after each epoch.
        torch.save(model.state_dict(), os.path.join(save_dir, f"model_epoch_{epoch+1}.pt"))


def test(model, test_loader, use_wandb):
    """
    Evaluate grade classification and three-class segmentation.

    Segmentation Dice is computed per class from the aggregate confusion matrix.
    Classes absent from both targets and predictions are excluded from the macro
    average. Pixel accuracy is reported separately.

    Args:
        model (nn.Module): The trained model.
        test_loader (DataLoader): DataLoader for the test dataset.
        use_wandb (bool): Flag to enable wandb logging.

    Returns:
        tuple: Two tuples containing (accuracy, F1 score, confusion matrix) for label1 and label2.
    """
    model.eval()  # Set model to evaluation mode.
    correct1 = 0
    all_test_preds1 = []
    all_test_labels1 = []
    cm2 = np.zeros((3, 3), dtype=np.int64)
    device = next(model.parameters()).device

    with torch.no_grad():
        # Iterate over batches in the test dataset.
        for (fundus, OCT_slices), (label1, optical_cups), sample_id in test_loader:
            fundus = fundus.to(device)
            OCT_slices = torch.stack(OCT_slices, dim=1).to(device)
            label1 = label1.long().to(device)
            optical_cups = optical_cups.long().to(device)
            
            # Forward pass to get outputs.
            outputs1, outputs2, tc_loss = model((fundus, OCT_slices))
            pred1 = outputs1.argmax(dim=1)
            if outputs2.ndim != 4 or outputs2.shape[1] != 3:
                raise ValueError("Expected segmentation logits with shape [batch, 3, height, width]")
            pred2 = outputs2.argmax(dim=1)
            if pred2.shape != optical_cups.shape:
                raise ValueError("Segmentation predictions and masks must have matching shapes")
            
            # Create masks for valid labels.
            valid_mask1 = label1 >= 0
            if valid_mask1.sum() > 0:
                correct1 += (pred1[valid_mask1] == label1[valid_mask1]).sum().item()
            valid_mask2 = optical_cups >= 0
            if (optical_cups[valid_mask2] >= 3).any():
                raise ValueError("Segmentation masks must contain class indices 0, 1, or 2")
            if valid_mask1.sum() > 0:
                all_test_preds1.extend(pred1[valid_mask1].cpu().numpy())
                all_test_labels1.extend(label1[valid_mask1].cpu().numpy())
            if valid_mask2.sum() > 0:
                counts = torch.bincount(
                    3 * optical_cups[valid_mask2] + pred2[valid_mask2], minlength=9
                )
                cm2 += counts.reshape(3, 3).cpu().numpy()
    
    # Calculate accuracy for each label.
    accuracy_val1 = 100 * correct1 / len(all_test_preds1)
    total_pixels = cm2.sum()
    accuracy_val2 = 100 * np.trace(cm2) / total_pixels if total_pixels else float('nan')
    
    # Compute F1 scores.
    f1_val1 = f1_score(all_test_labels1, all_test_preds1, average='macro')
    denominators = cm2.sum(axis=0) + cm2.sum(axis=1)
    dice = np.full(3, np.nan)
    np.divide(2 * np.diag(cm2), denominators, out=dice, where=denominators != 0)
    f1_val2 = np.nanmean(dice) if np.any(denominators != 0) else float('nan')
    
    # Compute confusion matrices.
    cm1 = confusion_matrix(all_test_labels1, all_test_preds1)

    # Print the evaluation metrics.
    print(f'Test Accuracy for Label1: {accuracy_val1:.2f}%')
    print(f'Test F1 for Label1: {f1_val1:.3f}')
    print(f'Confusion Matrix for Label1:\n{cm1}')
    print(f'Segmentation pixel accuracy: {accuracy_val2:.2f}%')
    for class_index, score in enumerate(dice):
        print(f'Segmentation Dice for class {class_index}: {score:.3f}')
    print(f'Segmentation macro Dice/F1: {f1_val2:.3f}')
    print(f'Segmentation confusion matrix:\n{cm2}')
    
    return ((accuracy_val1, f1_val1, cm1), (accuracy_val2, f1_val2, cm2))
    
            #(accuracy_val3, f1_val3, cm3),
            #(accuracy_val2, f1_val2, cm2))


def cross_validate(dataset, labels, args, save_path, num_classes, a, b):
    """Train and evaluate on the first of five stratified splits."""
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    train_idx, val_idx = next(folds.split(np.zeros(len(labels)), labels))
    print("Memory allocated: ", torch.cuda.max_memory_allocated() / (1024**3))
    print("\n--- Validation fold 1/5 ---")
    np.random.seed(args.seed + 1)
    torch.manual_seed(args.seed + 1)
    torch.cuda.manual_seed(args.seed + 1)

    train_loader = DataLoader(
        Subset(dataset, train_idx), batch_size=args.batch_size, shuffle=True, num_workers=4
    )
    val_loader = DataLoader(
        Subset(dataset, val_idx), batch_size=args.batch_size, shuffle=False, num_workers=4
    )

    model = SoftMoEVisionTransformer_gammafull(
        num_experts=32, slots_per_expert=1, moe_layer_index=0,
        img_size=224, patch_size=16,
        num_classes_1=num_classes, num_classes_2=3,
        embed_dim=768, depth=2, num_heads=8, mlp_ratio=4,
    ).to('cuda')

    counts = np.bincount(labels[train_idx], minlength=num_classes)
    weights = 1 - counts / counts.sum()

    distribution = [3124, 7170, 993226]
    weights2 = 1 - np.array(distribution) / sum(distribution)

    criterion_1 = FocalLoss(gamma=2, alpha=torch.tensor(weights).float())
    criterion_2 = DiceFocalLoss(gamma=2, alpha=torch.tensor(weights2).float())
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = StepLR(optimizer, step_size=5, gamma=0.1)

    fold_dir = os.path.join(save_path, "fold_1")
    os.makedirs(fold_dir, exist_ok=True)
    train(
        model, train_loader, val_loader, criterion_1, criterion_2, optimizer, scheduler,
        num_epochs=10, use_wandb=args.use_wandb, save_dir=fold_dir, a=a, b=b,
    )
    grade, segmentation = test(model, val_loader, args.use_wandb)
    if args.use_wandb:
        wandb.log({
            "fold": 1,
            "validation_grade_accuracy": grade[0],
            "validation_grade_f1": grade[1],
            "validation_pixel_accuracy": segmentation[0],
            "validation_macro_dice": segmentation[1],
        })
    return np.asarray([[grade[0], grade[1], segmentation[0], segmentation[1]]])


def coordinate_search(dataset, labels, args, save_path, num_classes):
    """Alternate discrete loss weights to maximize single-fold macro Dice."""
    cache = {}
    results_path = os.path.join(save_path, "trials.csv")
    with open(results_path, "w", newline="", encoding="utf-8") as results:
        writer = csv.writer(results)
        writer.writerow(["trial", "a", "b", "macro_dice"])
        results.flush()

        def evaluate(a, b):
            key = (a, b)
            if key not in cache:
                trial = len(cache) + 1
                trial_dir = os.path.join(save_path, f"trial_{trial:03d}")
                print(f"\n=== Trial {trial}: a={a}, b={b} ===")
                scores = cross_validate(dataset, labels, args, trial_dir, num_classes, a, b)
                dice = scores[:, 3]
                if not np.isfinite(dice).all():
                    raise ValueError(f"Non-finite validation macro Dice for a={a}, b={b}: {dice}")
                cache[key] = (float(dice[0]), trial)
                writer.writerow([trial, a, b, cache[key][0]])
                results.flush()
            return cache[key][0]

        a, b = args.a_values[0], 0.0
        best_score = evaluate(a, b)
        while True:
            previous = (a, b)
            for candidate in args.a_values:
                score = evaluate(candidate, b)
                if score > best_score:
                    a, best_score = candidate, score
            for candidate in args.b_values:
                score = evaluate(a, candidate)
                if score > best_score:
                    b, best_score = candidate, score
            if (a, b) == previous:
                break

    best = {"a": a, "b": b, "macro_dice": best_score, "trial": cache[(a, b)][1]}
    with open(os.path.join(save_path, "best.json"), "w", encoding="utf-8") as output:
        json.dump(best, output, indent=2)
        output.write("\n")
    print(f"\nBest weights: a={a}, b={b}, macro Dice={best_score:.4f} "
          f"(trial {best['trial']})")
    return best


def nonnegative_weight(value):
    weight = float(value)
    if not np.isfinite(weight) or weight < 0:
        raise argparse.ArgumentTypeError("weights must be finite and non-negative")
    return weight


def main():
    """
    Parse command-line arguments, set up data loaders, model, loss functions, optimizer, and scheduler,
    and then start the training and evaluation process.
    """
    #/scratch/eecs442f26_class_root/eecs442f26_class/noahgard/checkpoints
    #/scratch/engin_root/engin1/noahgard/checkpoints
    parser = argparse.ArgumentParser(description='Coordinate search loss weights using single-fold fundus segmentation macro Dice')
    parser.add_argument('--save_dir', type=str, default='/scratch/engin_root/engin1/noahgard/checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--data_dir', type=str, default='./GAMMA',
                        help='Directory containing the dataset')
    parser.add_argument('--epochs', type=int, choices=[10], default=10, help='Training epochs per fold (fixed at 10)')
    parser.add_argument('--a_values', type=nonnegative_weight, nargs='+', default=[0.0, 0.1, 1.0, 10.0],
                        help='Candidate weights for segmentation loss')
    parser.add_argument('--b_values', type=nonnegative_weight, nargs='+', default=[0.0, 0.1, 1.0, 10.0],
                        help='Candidate weights for tc_loss')
    parser.add_argument('--batch_size', type=int, default=17, help='Batch size')
    parser.add_argument('--seed', type=int, default=442, help='Random seed')
    parser.add_argument('--lr', type=float, default=5e-5, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=5e-5, help='Weight decay for optimizer')
    parser.add_argument('--use_wandb', type=bool, default=False, help='Flag to use wandb logging')
    parser.add_argument('--wandb_project', type=str, default='iclr_rebuttal_test', help='W&B project name')
    parser.add_argument('--wandb_name', type=str, default='single_task', help='W&B run name')
    parser.add_argument('--target_label', type=str, default='grade',
                        help="Which label to use. For example, 'grade' or 'fovea_coordinates'")
    parser.add_argument('--split', type=str, default='train', choices=['train', 'test'],
                        help="Dataset split to use: 'train' or 'test'")
    args = parser.parse_args()

    # Redirect standard output to both console and a log file.
    sys.stdout = Logger(f"GAMMA2_log_{args.lr}_{args.weight_decay}_{args.batch_size}_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.txt")
    
    # Initialize wandb if enabled.
    if args.use_wandb:
        wandb.init(
            project=args.wandb_project,
            config={
                "learning_rate": args.lr,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "optimizer": "AdamW",
                "scheduler": "StepLR",
                "seed": args.seed,
            },
            name=args.wandb_name
        )

    # Create the directory to save checkpoints if it does not exist.
    run_name = f"GAMMA2_coordsearch_{args.batch_size}_{args.lr}_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    save_path = os.path.join(args.save_dir, run_name)
    os.makedirs(save_path, exist_ok=False)

    # Set random seeds for reproducibility.
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Define image transforms.
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # Combine the existing 70/30 subsets before creating the stratified split.
    parts = [
        GlaucomaDataset_full(data_dir=args.data_dir, transform=transform, split=split, random_state=args.seed)
        for split in ('train', 'test')
    ]
    dataset = ConcatDataset(parts)
    labels = np.concatenate([part.df["grade"].to_numpy() for part in parts])
    coordinate_search(dataset, labels, args, save_path, parts[0].num_classes)

    #print max memory allocated
    allocated = torch.cuda.memory_allocated() / (1024**3)
    reserved = torch.cuda.memory_reserved() / (1024**3)
    peak = torch.cuda.max_memory_allocated() / (1024**3)

    print(f"Allocated: {allocated:.2f} GB | Reserved: {reserved:.2f} GB | Peak: {peak:.2f} GB")
    # Finish the wandb run if enabled.
    if args.use_wandb:
        wandb.finish()


if __name__ == '__main__':
    main()
