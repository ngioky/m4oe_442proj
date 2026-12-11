"""
This script trains and evaluates RSNA mammography classification models with five-fold validation.
It supports logging via wandb and uses focal loss to handle class imbalance.
"""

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
from torch.utils.data import DataLoader, Subset
from torch.optim.lr_scheduler import StepLR

from torchvision import transforms

from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import KFold
import sys
import wandb

from models.models_m4oe_RSNA import SoftMoEVisionTransformer_RSNA
from models.models_m4oe_RSNA_withoutMToE import SoftMoEVisionTransformer_RSNA_withoutMToE
from models.models_m4oe_RSNA_singletask import SoftMoEVisionTransformer_RSNA_singletask
from models.models_m4oe_RSNA_singletasknomsoe import SoftMoEVisionTransformer_RSNA_singletasknomsoe
from datasetss.RSNA import RSNADataset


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
        self.log = open(filename, "a", encoding="utf-8")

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
        pt = logpt.exp()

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


def train(model, train_loader, validation_loader,
          criterion_1, criterion_2,
          optimizer, scheduler, num_epochs, use_wandb, single_task=False, target_index=0):
    """
    Train the model and evaluate on the validation fold after each epoch.

    Args:
        model (nn.Module): The model to be trained.
        train_loader (DataLoader): DataLoader for the training dataset.
        validation_loader (DataLoader): DataLoader for the validation fold.
        criterion_1 (nn.Module): Loss function for the first label.
        criterion_2 (nn.Module): Loss function for the second label.
        optimizer (torch.optim.Optimizer): Optimizer for training.
        scheduler (torch.optim.lr_scheduler): Learning rate scheduler.
        num_epochs (int): Number of training epochs.
        use_wandb (bool): Flag to enable wandb logging.
        single_task (bool): Whether the model predicts a single label.
        target_index (int): Single-task label index: 0 for density, 1 for BI-RADS.
    """
    global_step = 0
    for epoch in range(num_epochs):
        model.train()  # Set model to training mode.
        running_loss = 0.0

        #print max memory allocated
        allocated = torch.cuda.memory_allocated() / (1024**3)
        reserved = torch.cuda.memory_reserved() / (1024**3)
        peak = torch.cuda.max_memory_allocated() / (1024**3)
    
        print(f"Allocated: {allocated:.2f} GB | Reserved: {reserved:.2f} GB | Peak: {peak:.2f} GB")

        # Iterate over batches in the training set.
        for i, ((CC, MLO), (label1, label2), patient_id) in enumerate(tqdm(train_loader, total=len(train_loader))):
            global_step += 1
            # Move inputs and labels to GPU.
            CC = CC.to('cuda')
            MLO = MLO.to('cuda')
            label1 = label1.long().to('cuda')
            label2 = label2.long().to('cuda')

            optimizer.zero_grad()  # Zero the gradients.

            outputs = model((CC, MLO))
            if single_task:
                outputs1, tc_loss = outputs
                label = (label1, label2)[target_index]
                criterion = (criterion_1, criterion_2)[target_index]
                valid_idx = label >= 0
                if valid_idx.sum() > 0:
                    loss = criterion(outputs1[valid_idx], label[valid_idx]) + tc_loss
                else:
                    raise ValueError("Training batch contains no valid target labels")
            else:
                outputs1, outputs2, tc_loss = outputs
                valid_idx = (label2 >= 0) & (label1 >= 0)
                if valid_idx.sum() > 0:
                    loss2 = criterion_2(outputs2[valid_idx], label2[valid_idx])
                    loss1 = criterion_1(outputs1[valid_idx], label1[valid_idx])
                    loss = loss1 + loss2 + tc_loss
                else:
                    raise ValueError("Training batch contains no samples with both labels")
            
            # TODO CODE CLEANING FOR NEXT RELEASE : 
            # RELEASE ADAPTED AUTO MULTI-LOSS REWEIGHTING MECHANISM 
            # FROM Mod-Squad: Designing Mixtures of Experts As Modular Multi-Task Learners
            
            loss.backward()  # Backpropagation.
            optimizer.step()  # Update parameters.
            running_loss += loss.item()

            if global_step % 2000 == 0:
                print(f"\n*** Global step {global_step}: Running validation ***")
                test(model, validation_loader, use_wandb, single_task, target_index)
                model.train()

            # Log average loss every 10 batches.
            if i % 10 == 9:
                avg_loss = running_loss / 10
                print(f'[Epoch {epoch+1}, Batch {i+1}] loss: {avg_loss:.3f}')
                if use_wandb:
                    wandb.log({"train_loss": avg_loss})
                running_loss = 0.0

        # Update the learning rate scheduler at the end of the epoch.
        scheduler.step()

        print(f"Epoch {epoch + 1} validation:")
        validation1, validation2 = test(model, validation_loader, use_wandb, single_task, target_index)
        if use_wandb:
            validation_metrics = {}
            if validation1 is not None:
                validation_metrics.update({
                    "validation_accuracy_density": validation1[0],
                    "validation_f1_density": validation1[1],
                })
            if validation2 is not None:
                validation_metrics.update({
                    "validation_accuracy_birads": validation2[0],
                    "validation_f1_birads": validation2[1],
                })
            wandb.log(validation_metrics)
    return validation1, validation2

def test(model, test_loader, use_wandb, single_task=False, target_index=0):
    """
    Evaluate the model on the test set and report accuracy, F1 score, and confusion matrix for each label.

    Args:
        model (nn.Module): The trained model.
        test_loader (DataLoader): DataLoader for the test dataset.
        use_wandb (bool): Flag to enable wandb logging.

    Returns:
        tuple: Metrics for density and BI-RADS; an untrained task is None.
    """
    model.eval()  # Set model to evaluation mode.
    correct1, correct2 = 0, 0
    all_test_preds1 = []
    all_test_preds2 = []
    all_test_labels1 = []
    all_test_labels2 = []

    with torch.no_grad():
        # Iterate over batches in the test dataset.
        for ((CC, MLO), 
             (label1, label2), record_id) in test_loader:
            # Move data to GPU.
            CC = CC.to('cuda')
            MLO = MLO.to('cuda')
            label1 = label1.long().to('cuda')
            label2 = label2.long().to('cuda')
            
            # Forward pass to get outputs.
            outputs = model((CC, MLO))
            if single_task:
                logits, _ = outputs
                outputs1 = logits if target_index == 0 else None
                outputs2 = logits if target_index == 1 else None
            else:
                outputs1, outputs2 = outputs[:2]
            if outputs1 is not None:
                _, pred1 = torch.max(outputs1.data, 1)
            if outputs2 is not None:
                _, pred2 = torch.max(outputs2.data, 1)
            
            # Create masks for valid labels.
            valid_mask1 = label1 >= 0
            if outputs1 is not None and valid_mask1.sum() > 0:
                correct1 += (pred1[valid_mask1] == label1[valid_mask1]).sum().item()
            valid_mask2 = label2 >= 0
            if outputs2 is not None and valid_mask2.sum() > 0:
                correct2 += (pred2[valid_mask2] == label2[valid_mask2]).sum().item()
            
            # Collect predictions and labels for metric computation.
            if outputs2 is not None and valid_mask2.sum() > 0:
                all_test_preds2.extend(pred2[valid_mask2].cpu().numpy())
                all_test_labels2.extend(label2[valid_mask2].cpu().numpy())
            # if valid_mask3.sum() > 0:
            #     all_test_preds3.extend(pred3[valid_mask3].cpu().numpy())
            #     all_test_labels3.extend(label3[valid_mask3].cpu().numpy())
            if outputs1 is not None and valid_mask1.sum() > 0:
                all_test_preds1.extend(pred1[valid_mask1].cpu().numpy())
                all_test_labels1.extend(label1[valid_mask1].cpu().numpy())
    
    results = []
    for name, labels, preds, correct in (
        ("Density", all_test_labels1, all_test_preds1, correct1),
        ("BI-RADS", all_test_labels2, all_test_preds2, correct2),
    ):
        if single_task and name != ("Density", "BI-RADS")[target_index]:
            results.append(None)
            continue
        if not labels:
            raise ValueError(f"No valid {name} labels in validation fold")
        accuracy = 100 * correct / len(labels)
        f1 = f1_score(labels, preds, average='macro')
        cm = confusion_matrix(labels, preds)
        print(f'Validation Accuracy for {name}: {accuracy:.2f}%')
        print(f'Validation F1 for {name}: {f1:.3f}')
        print(f'Confusion Matrix for {name}:\n{cm}')
        results.append((accuracy, f1, cm))
    return tuple(results)


def main():
    """
    Parse command-line arguments, set up data loaders, model, loss functions, optimizer, and scheduler,
    and then start the training and evaluation process.
    """
    parser = argparse.ArgumentParser(description='Five-fold RSNA mammography classification')
    parser.add_argument('--data_dir', type=str, default='/scratch/engin_root/engin1/noahgard/rsna/', help='Directory containing the RSNA dataset')
    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--num_workers', type=int, default=8, help='DataLoader workers')
    parser.add_argument('--seed', type=int, default=442, help='Random seed')
    parser.add_argument('--lr', type=float, default=5e-5, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=5e-5, help='Weight decay for optimizer')
    parser.add_argument('--use_wandb', type=bool, default=False, help='Flag to use wandb logging')
    parser.add_argument('--wandb_project', type=str, default='iclr_rebuttal_test', help='W&B project name')
    parser.add_argument('--wandb_name', type=str, default='single_task', help='W&B run name')
    parser.add_argument('--target_label', type=str, default='birads',
                        help="Which label to use. For example, 'tissueden' or 'cancer_risk_label'")
    parser.add_argument('--num_experts', type=int, default=64, help='Number of MToE experts in the model')
    parser.add_argument('--split', type=str, default='train', choices=['train', 'test'],
                        help="Dataset split to use: 'train' or 'test'")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    # Redirect standard output to both console and a log file.
    sys.stdout = Logger(f"RSNAfull2_{args.lr}_{args.weight_decay}_{args.batch_size}_{args.seed}_{args.num_experts}.txt")
    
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
                "num_experts": args.num_experts,
            },
            name=args.wandb_name
        )

    # Set random seeds for reproducibility.
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    dataset = RSNADataset(data_dir=args.data_dir)
    if dataset.df.empty:
        raise ValueError("RSNA dataset contains no labeled CC/MLO pairs")
    patient_ids = dataset.df["patient_id"].unique()
    if len(patient_ids) < 5:
        raise ValueError("Five-fold validation requires at least five patients")
    num_classes_1 = 4
    num_classes_2 = int(dataset.df["BIRADS"].max()) + 1
    if not torch.cuda.is_available():
        raise RuntimeError("RSNA training requires a CUDA device")
    device = torch.device('cuda')
    folds = KFold(n_splits=5, shuffle=True, random_state=args.seed)
    model_specs = (
        ("SoftMoEVisionTransformer_RSNA", SoftMoEVisionTransformer_RSNA, False, 0),
        ("SoftMoEVisionTransformer_RSNA_withoutMToE", SoftMoEVisionTransformer_RSNA_withoutMToE, False, 0),
        ("SoftMoEVisionTransformer_RSNA_singletask", SoftMoEVisionTransformer_RSNA_singletask, True, 0),
        ("SoftMoEVisionTransformer_RSNA_singletask", SoftMoEVisionTransformer_RSNA_singletask, True, 1),
        ("SoftMoEVisionTransformer_RSNA_singletasknomsoe", SoftMoEVisionTransformer_RSNA_singletasknomsoe, True, 0),
        ("SoftMoEVisionTransformer_RSNA_singletasknomsoe", SoftMoEVisionTransformer_RSNA_singletasknomsoe, True, 1),
    )
    all_results = {}
    patient_folds = list(folds.split(patient_ids))
    for model_name, model_class, single_task, target_index in model_specs:
        run_name = f"{model_name} ({('Density', 'BI-RADS')[target_index]})" if single_task else model_name
        print(f"\n{'=' * 20} {run_name}: five-fold validation {'=' * 20}")
        fold_metrics = []
        for fold, (train_patients, validation_patients) in enumerate(patient_folds, 1):
            train_mask = dataset.df["patient_id"].isin(patient_ids[train_patients])
            validation_mask = dataset.df["patient_id"].isin(patient_ids[validation_patients])
            train_indices = np.flatnonzero(train_mask.to_numpy())
            validation_indices = np.flatnonzero(validation_mask.to_numpy())
            train_loader = DataLoader(Subset(dataset, train_indices), batch_size=args.batch_size,
                                      shuffle=True, num_workers=args.num_workers)
            validation_loader = DataLoader(Subset(dataset, validation_indices), batch_size=args.batch_size,
                                           shuffle=False, num_workers=args.num_workers)
            print(f"\nFold {fold}/5: {len(train_indices)} training and {len(validation_indices)} validation samples")

            model_kwargs = {
                "num_experts": args.num_experts,
                "slots_per_expert": 1,
                "moe_layer_index": 0,
                "img_size": 224,
                "patch_size": 16,
                "num_classes_1": (num_classes_1, num_classes_2)[target_index] if single_task else num_classes_1,
                "embed_dim": 768,
                "depth": 2,
                "num_heads": 8,
                "mlp_ratio": 4,
            }
            if not single_task:
                model_kwargs["num_classes_2"] = num_classes_2
            model = model_class(**model_kwargs).to(device)
            train_labels = dataset.df.iloc[train_indices]
            density_counts = np.bincount(train_labels["density"].to_numpy(), minlength=num_classes_1)
            criterion_1 = FocalLoss(gamma=2, alpha=torch.tensor(1 - density_counts / density_counts.sum()).float())
            criterion_2 = None
            if not single_task or target_index == 1:
                birads_counts = np.bincount(train_labels["BIRADS"].to_numpy(), minlength=num_classes_2)
                criterion_2 = FocalLoss(gamma=2, alpha=torch.tensor(1 - birads_counts / birads_counts.sum()).float())
            optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            scheduler = StepLR(optimizer, step_size=5, gamma=0.1)
            fold_metrics.append(train(model, train_loader, validation_loader, criterion_1, criterion_2,
                                      optimizer, scheduler, args.epochs, args.use_wandb, single_task, target_index))
            del scheduler, optimizer, model, criterion_1, criterion_2, train_loader, validation_loader
            torch.cuda.empty_cache()

        model_results = {}
        task_specs = ((("Density", "BI-RADS")[target_index], target_index),) if single_task else (("Density", 0), ("BI-RADS", 1))
        for task, index in task_specs:
            accuracy = [metrics[index][0] for metrics in fold_metrics]
            f1 = [metrics[index][1] for metrics in fold_metrics]
            model_results[task] = {
                "mean_accuracy": float(np.mean(accuracy)),
                "std_accuracy": float(np.std(accuracy)),
                "mean_f1": float(np.mean(f1)),
                "std_f1": float(np.std(f1)),
            }
            print(
                f"\nFinal {task} results for {run_name}: "
                f"mean accuracy {np.mean(accuracy):.2f}% (std {np.std(accuracy):.2f}), "
                f"mean macro F1 {np.mean(f1):.3f} (std {np.std(f1):.3f})"
            )
        all_results.setdefault(model_name, {}).update(model_results)

    # Finish the wandb run if enabled.
    if args.use_wandb:
        wandb.finish()

    #print max memory allocated
    allocated = torch.cuda.memory_allocated() / (1024**3)
    reserved = torch.cuda.memory_reserved() / (1024**3)
    peak = torch.cuda.max_memory_allocated() / (1024**3)

    print(f"Allocated: {allocated:.2f} GB | Reserved: {reserved:.2f} GB | Peak: {peak:.2f} GB")

    print("\n" + "=" * 24 + " FINAL FIVE-FOLD RESULTS " + "=" * 24)
    for model_name, task_results in all_results.items():
        print(f"\n{model_name}")
        for task, metrics in task_results.items():
            print(
                f"  {task}: mean accuracy {metrics['mean_accuracy']:.2f}% "
                f"(std {metrics['std_accuracy']:.2f}), mean macro F1 "
                f"{metrics['mean_f1']:.3f} (std {metrics['std_f1']:.3f})"
            )


if __name__ == '__main__':
    main()
