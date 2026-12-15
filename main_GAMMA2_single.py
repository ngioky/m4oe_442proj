"""Cross-validate single-task glaucoma grading and cup segmentation models."""

import os
import argparse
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

from datasetss.GAMMAfull import GlaucomaDataset_full
from models.models_m4oe import SoftMoEVisionTransformer
from datasetss.GAMMA import GlaucomaDataset_complete
from models.models_m4oe_GAMMAfull_single_glaucoma import SoftMoEVisionTransformer_gammafull_single_glaucoma
from models.models_m4oe_GAMMAfull_single_seg import SoftMoEVisionTransformer_gammafull_single_seg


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
        #self.dice = DiceLoss(mode='multiclass')
        self.focal = FocalLoss(gamma=gamma, alpha=alpha)

    def forward(self, logits, target):
        #print("Dice loss:", self.dice(logits, target))
        print("Focal loss:", self.focal(logits, target))
        return self.focal(logits, target)


def train(model, train_loader, test_loader, criterion, optimizer, scheduler,
          num_epochs, use_wandb, save_dir, task):
    """Train one task and periodically evaluate the corresponding validation fold."""
    global_step = 0
    device = next(model.parameters()).device
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for i, ((fundus, OCT_slices), (grade, optical_cups), sample_id) in enumerate(tqdm(train_loader, total=len(train_loader))):
            global_step += 1
            fundus = fundus.to(device)
            OCT_slices = torch.stack(OCT_slices, dim=1).to(device)
            target = (grade if task == "glaucoma" else optical_cups).long().to(device)
            optimizer.zero_grad()
            outputs, tc_loss = model((fundus, OCT_slices))
            if task == "glaucoma":
                valid = target >= 0
                if not valid.any():
                    raise ValueError("Training batch contains no valid glaucoma grades")
                task_loss = criterion(outputs[valid], target[valid])
            else:
                task_loss = criterion(outputs, target)
            loss = task_loss + 0.05 * tc_loss
            print(f"Step {global_step}: {task}_loss={task_loss.item()}, tc_loss={0.05*tc_loss.item()}, total_loss={loss.item()}")
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            if global_step % 2000 == 0:
                print(f"\n*** Global step {global_step}: Running validation ***")
                test(model, test_loader, use_wandb, task)
                model.train()
                checkpoint_path = os.path.join(save_dir, f"checkpoint_step_{global_step}.pt")
                torch.save(model.state_dict(), checkpoint_path)
                print(f"Checkpoint saved: {checkpoint_path}\n")
            print(f'[Epoch {epoch+1}, Batch {i+1}] loss: {running_loss:.3f}')
            if use_wandb:
                wandb.log({f"{task}/train_loss": running_loss})
            running_loss = 0.0
        scheduler.step()
        torch.save(model.state_dict(), os.path.join(save_dir, f"model_epoch_{epoch+1}.pt"))


def test(model, test_loader, use_wandb, task):
    """Evaluate the selected task, aggregating segmentation Dice over all pixels."""
    model.eval()
    predictions, labels = [], []
    cm = np.zeros((3, 3), dtype=np.int64)
    device = next(model.parameters()).device

    with torch.no_grad():
        for (fundus, OCT_slices), (grade, optical_cups), sample_id in test_loader:
            fundus = fundus.to(device)
            OCT_slices = torch.stack(OCT_slices, dim=1).to(device)
            target = (grade if task == "glaucoma" else optical_cups).long().to(device)
            outputs, _ = model((fundus, OCT_slices))
            if task == "glaucoma":
                valid = target >= 0
                predictions.extend(outputs.argmax(dim=1)[valid].cpu().numpy())
                labels.extend(target[valid].cpu().numpy())
                continue
            if outputs.ndim != 4 or outputs.shape[1] != 3:
                raise ValueError("Expected segmentation logits with shape [batch, 3, height, width]")
            pred = outputs.argmax(dim=1)
            if pred.shape != target.shape:
                raise ValueError("Segmentation predictions and masks must have matching shapes")
            valid = target >= 0
            if (target[valid] >= 3).any():
                raise ValueError("Segmentation masks must contain class indices 0, 1, or 2")
            counts = torch.bincount(3 * target[valid] + pred[valid], minlength=9)
            cm += counts.reshape(3, 3).cpu().numpy()

    if task == "glaucoma":
        if not labels:
            raise ValueError("Validation fold contains no valid glaucoma grades")
        accuracy = 100 * accuracy_score(labels, predictions)
        score = f1_score(labels, predictions, average="macro")
        cm = confusion_matrix(labels, predictions)
    else:
        if not cm.sum():
            raise ValueError("Validation fold contains no valid segmentation pixels")
        accuracy = 100 * np.trace(cm) / cm.sum()
        denominators = cm.sum(axis=0) + cm.sum(axis=1)
        dice = np.full(3, np.nan)
        np.divide(2 * np.diag(cm), denominators, out=dice, where=denominators != 0)
        score = np.nanmean(dice)
        for class_index, class_score in enumerate(dice):
            print(f"Segmentation Dice for class {class_index}: {class_score:.3f}")
    print(f"{task} accuracy: {accuracy:.2f}%")
    print(f"{task} macro F1/Dice: {score:.3f}")
    print(f"{task} confusion matrix:\n{cm}")
    return accuracy, score, cm


def cross_validate(dataset, labels, args, save_path, num_classes, task):
    """Train one single-task model on each of five stratified folds."""
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    scores = []

    for fold, (train_idx, val_idx) in enumerate(folds.split(np.zeros(len(labels)), labels), 1):
        print("Memory allocated: ", torch.cuda.max_memory_allocated() / (1024**3))
        print(f"\n--- Fold {fold}/5 ---")
        torch.manual_seed(args.seed + fold)
        torch.cuda.manual_seed(args.seed + fold)

        train_loader = DataLoader(
            Subset(dataset, train_idx), batch_size=args.batch_size, shuffle=True, num_workers=4
        )
        val_loader = DataLoader(
            Subset(dataset, val_idx), batch_size=args.batch_size, shuffle=False, num_workers=4
        )

        model_class = (SoftMoEVisionTransformer_gammafull_single_glaucoma
                       if task == "glaucoma" else SoftMoEVisionTransformer_gammafull_single_seg)
        model = model_class(
            num_experts=16, slots_per_expert=1, moe_layer_index=0,
            img_size=224, patch_size=16,
            num_classes_1=num_classes, num_classes_2=3,
            embed_dim=768, depth=2, num_heads=8, mlp_ratio=4,
        ).to('cuda')
        #model.set_grad_checkpointing(True)

        counts = np.bincount(labels[train_idx], minlength=num_classes)
        weights = 1 - counts / counts.sum()

        distribution = [3124, 7170, 993226]
        weights2 = 1 - np.array(distribution) / sum(distribution)

        criterion = (FocalLoss(gamma=2, alpha=torch.tensor(weights).float())
                     if task == "glaucoma"
                     else DiceFocalLoss(gamma=4, alpha=torch.tensor(weights2).float()))
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = StepLR(optimizer, step_size=5, gamma=0.1)

        fold_dir = os.path.join(save_path, task, f"fold_{fold}")
        os.makedirs(fold_dir, exist_ok=True)
        train(
            model, train_loader, val_loader, criterion, optimizer, scheduler,
            num_epochs=args.epochs, use_wandb=args.use_wandb, save_dir=fold_dir, task=task,
        )
        accuracy, score, _ = test(model, val_loader, args.use_wandb, task)
        scores.append([accuracy, score])
        if args.use_wandb:
            wandb.log({
                f"{task}/fold": fold,
                f"{task}/validation_accuracy": accuracy,
                f"{task}/validation_macro_f1": score,
            })
        del model, optimizer, scheduler

    scores = np.asarray(scores)
    print(f"\n--- {task} five-fold validation summary ---")
    for name, mean, std in zip(
        ["Accuracy (%)", "Macro F1" if task == "glaucoma" else "Macro Dice"],
        scores.mean(axis=0), scores.std(axis=0, ddof=1),
    ):
        print(f"{name}: {mean:.3f} +/- {std:.3f}")
    return scores


def main():
    """
    Parse command-line arguments, set up data loaders, model, loss functions, optimizer, and scheduler,
    and then start the training and evaluation process.
    """
    #/scratch/eecs442f26_class_root/eecs442f26_class/noahgard/checkpoints
    #/scratch/engin_root/engin1/noahgard/checkpoints
    parser = argparse.ArgumentParser(description='Run five-fold glaucoma grading and segmentation validation')
    parser.add_argument('--save_dir', type=str, default='/scratch/engin_root/engin1/noahgard/checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--data_dir', type=str, default='./GAMMA',
                        help='Directory containing the dataset')
    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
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
    sys.stdout = Logger(f"GAMMA2_log_{args.lr}_{args.weight_decay}_{args.batch_size}_{args.seed}.txt")
    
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
    save_path = os.path.join(args.save_dir, f"GAMMA2_{args.batch_size}_{args.lr}_{args.seed}")
    os.makedirs(save_path, exist_ok=True)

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

    # Combine the existing 70/30 subsets before creating five new folds.
    parts = [
        GlaucomaDataset_full(data_dir=args.data_dir, transform=transform, split=split, random_state=args.seed)
        for split in ('train', 'test')
    ]
    dataset = ConcatDataset(parts)
    labels = np.concatenate([part.df["grade"].to_numpy() for part in parts])
    for task in ("glaucoma", "segmentation"):
        cross_validate(dataset, labels, args, save_path, parts[0].num_classes, task)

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
