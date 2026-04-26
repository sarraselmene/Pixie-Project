import argparse
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

# Import your model architecture and settings
import train_multitask_lstm
import sys
sys.modules['__main__'].Preprocessor = train_multitask_lstm.Preprocessor
sys.modules['__main__'].TargetNormalizer = train_multitask_lstm.TargetNormalizer
from train_multitask_lstm import MultiTaskBiLSTM, MultiTaskDataset, WINDOW, STRIDE, SCORES, get_device

def main():
    parser = argparse.ArgumentParser(description="Plot LSTM Predictions vs Truth")
    parser.add_argument("--student", type=str, default="student_V1", help="Student ID to plot")
    parser.add_argument("--context", type=str, default="lecture", help="Context to plot (lecture, group work, etc.)")
    args = parser.parse_args()
    
    device = get_device()
    print(f"[INFO] Using device: {device}")

    # We'll calculate prep and tnorm dynamically since the latest pickle wasn't pulled from Linux
    from train_multitask_lstm import TRAIN_IDS, TargetNormalizer
    
    print(f"[INFO] Loading data to calculate normalizers...")
    df_all = pd.read_csv("all_students.csv")
    gt_all = pd.read_csv("ground_truth_annotations.csv")
    
    sort_cols = ["persistent_id", "context", "frame_id"]
    df_all = df_all.sort_values(sort_cols).reset_index(drop=True)
    gt_all = gt_all.sort_values(sort_cols).reset_index(drop=True)
    
    tr_mask = df_all["persistent_id"].isin(TRAIN_IDS).values
    df_tr = df_all[tr_mask].reset_index(drop=True)
    Y_tr = gt_all[tr_mask][SCORES].values.astype(np.float32)
    
    prep = sys.modules['__main__'].Preprocessor()
    prep.fit_transform(df_tr)
    
    tnorm = TargetNormalizer()
    tnorm.fit(Y_tr)

    # 2. Load Model
    model = MultiTaskBiLSTM(input_dim=prep.input_dim).to(device)
    try:
        model.load_state_dict(torch.load("multitask_lstm.pth", map_location=device))
        model.eval()
    except FileNotFoundError:
        print("[ERROR] multitask_lstm.pth not found. Please run training first.")
        return

    # 3. Load Data
    print(f"[INFO] Filtering data for {args.student} ({args.context})...")
    
    # Filter for the specific student and context
    mask = (df_all["persistent_id"] == args.student) & (df_all["context"] == args.context)
    if mask.sum() == 0:
        print(f"[ERROR] No data found for student '{args.student}' in context '{args.context}'.")
        return
        
    df_s = df_all[mask].reset_index(drop=True)
    gt_s = gt_all[mask].reset_index(drop=True)
    
    # 4. Process Data
    X = prep.transform(df_s)
    Y = gt_s[SCORES].values.astype(np.float32)
    Y_z = tnorm.transform(Y)
    
    ids = np.array([args.student] * len(X))
    ds = MultiTaskDataset(X, Y_z, ids, window=WINDOW, stride=STRIDE, noise_std=0.0)
    ds.training_mode = False
    
    if len(ds) == 0:
        print("[ERROR] Not enough frames to create a sequence window.")
        return

    ld = DataLoader(ds, batch_size=256, shuffle=False)
    
    all_p, all_t = [], []
    with torch.no_grad():
        for Xb, Yb in ld:
            p, _ = model(Xb.to(device))
            all_p.append(p.cpu())
            all_t.append(Yb)
            
    # Denormalize predictions back to 0.0 - 1.0 scale
    preds_norm = torch.cat(all_p).numpy()
    targs_norm = torch.cat(all_t).numpy()
    
    preds_raw = np.clip(tnorm.inverse(preds_norm), 0, 1)
    targs_raw = np.clip(tnorm.inverse(targs_norm), 0, 1)
    
    # 5. Plotting
    print(f"[INFO] Generating plots...")
    # Assuming 30fps originally, and STRIDE=5 means each sequence step is 5/30 seconds
    time_axis = np.arange(len(preds_raw)) * (STRIDE / 30.0)
    
    fig, axes = plt.subplots(4, 2, figsize=(16, 12), sharex=True)
    fig.suptitle(f"AI Prediction vs Truth: {args.student} ({args.context.title()})", fontsize=18, fontweight='bold', y=0.98)
    
    # Aesthetic colors
    true_color = "#2c3e50" # Dark slate
    pred_color = "#e74c3c" # Vibrant red
    
    axes = axes.flatten()
    for i, s in enumerate(SCORES):
        name = s.replace("_gt", "").capitalize()
        ax = axes[i]
        
        # Plot lines
        ax.plot(time_axis, targs_raw[:, i], label="True Behavior", color=true_color, linestyle="dashed", linewidth=2.5, alpha=0.8)
        ax.plot(time_axis, preds_raw[:, i], label="AI Prediction", color=pred_color, linewidth=2)
        
        # Formatting
        ax.set_title(name, fontsize=14, fontweight='bold')
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3, linestyle='--')
        
        # Hide top and right spines for a cleaner look
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        if i == 0:
            ax.legend(loc="upper right", frameon=True, shadow=True)
        if i >= 6:
            ax.set_xlabel("Time (Seconds)", fontsize=12)
            
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    out_file = f"plot_{args.student}_{args.context.replace(' ', '_')}.png"
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    print(f"[SUCCESS] Saved beautiful chart to: {out_file}")

if __name__ == "__main__":
    main()
