import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_USE_LEGACY_KERAS'] = '1'
# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import tensorflow as tf
import pandas as pd
from utils.preprocess import process_features
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.layers import (
    Input, Dense, Reshape, Conv1D, LSTMCell, GRUCell,
    RNN, SimpleRNNCell, MultiHeadAttention, GlobalAveragePooling1D, Attention, Activation,Flatten
)
from tensorflow.keras.models import Model
from ncps.wirings import FullyConnected, AutoNCP
from baseline_cells import *
from sklearn.metrics import mean_squared_error, mean_absolute_error
from reaction_diffusion_attention import RDA
from PCM import PCM
import matplotlib.pyplot as plt
from utils.preprocess import moving_average

base_model_name = 'Degradation_Estimation'
feature_dir = 'tf_features_pronostia'
weights_dir = 'model_weights'
output_dir = "statistics"
plots_dir = "plots"
os.makedirs(output_dir, exist_ok=True)

hidden_dim = ff_dim = ncp_units = 64 # model width (d_model/dim/units/embed_dim/key_dim/state_size)
num_heads = 8                        # attention heads
num_unfolds = 5                      # ODE solver steps
d_state = 16                         # S7/Jamba SSM state dimension
d_conv = 4                           # S7/Jamba convolution width
num_steps = 5                        # OT-Transformer iterations / PDE-Attention nt
batch_size = 32
learning_rate = 0.001
epochs = 25
k_folds = 5
random_state = 42



plt.style.use('seaborn-v0_8-whitegrid')

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 12,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "lines.linewidth": 1.2,
    "lines.markersize": 6,
})


bearings = {
    # '100Hz4kN': ['Bearing1_1', 'Bearing1_2', 'Bearing1_3', 'Bearing1_4', 'Bearing1_5', 'Bearing1_6', 'Bearing1_7'],
    '100Hz4.2kN': [
        'Bearing2_1', 
        # 'Bearing2_2', 
        # 'Bearing2_3', 'Bearing2_4', 'Bearing2_5', 'Bearing2_6', 'Bearing2_7'],
    # '100Hz5kN': ['Bearing3_1', 'Bearing3_2', 'Bearing3_3'
                 ]
}
def score(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    error = y_pred - y_true
    mask_early = error < 0
    mask_late = error >= 0
    score_early = tf.reduce_sum(tf.exp(-error[mask_early] / 13) - 1)
    score_late = tf.reduce_sum(tf.exp(error[mask_late] / 10) - 1)
    return score_early + score_late

# Wiring for custom cells
wiring = FullyConnected(64)
ncp_wiring = AutoNCP(units=64,output_size=5)

# Model builder
def build_model(cell_type, input_shape=(64,), num_classes=1):
    inp = Input(shape=input_shape)
    x = Reshape((1,input_shape[0]))(inp)
    x = Conv1D(32, 3, padding='same', activation='relu')(x)
    x = Conv1D(64, 2, padding='same', activation='relu')(x)

    if cell_type == "LSTM":
        x = RNN(LSTMCell(hidden_dim), return_sequences=False)(x)
    elif cell_type == "GRU":
        x = RNN(GRUCell(hidden_dim), return_sequences=False)(x)
    elif cell_type == "SDPA-Transformer":
        x = SPDATransformer(embed_dim=hidden_dim, num_heads=num_heads, ff_dim=ff_dim)(x)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "CfC":
        x = CfC(ncp_wiring, return_sequences=False)(x)
    elif cell_type == "LTC":
        x = RNN(LTCCell(ncp_wiring), return_sequences=False)(x)
    elif cell_type == "mmRNN":
        x = RNN(ODELSTM(hidden_dim), return_sequences=False)(x)
    elif cell_type == "PhasedLSTM":
        x = RNN(PhasedLSTM(hidden_dim), return_sequences=False)(x)
    elif cell_type == "CT-GRU":
        x = RNN(GRUODE(hidden_dim), return_sequences=False)(x)
    elif cell_type == "CT-RNN":
        x = RNN(CTRNNCell(hidden_dim, num_unfolds=num_unfolds, method='euler'), return_sequences=False)(x)
    elif cell_type == "NODE":
        x = RNN(NODE(units=hidden_dim, hidden_dim=hidden_dim, num_unfolds=num_unfolds),return_sequences=False)(x)
    elif cell_type == "DeepState":
        x = DeepState(dim=hidden_dim)(x)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "S4":
        x = S4(d_model=hidden_dim)(x)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "Mamba":
        x = Mamba(d_model=hidden_dim)(x)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "ODEFormer":
        x = ODEformer(hidden_dim=hidden_dim, num_heads=num_heads, ff_dim=ff_dim)(x)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "mTAN":
        x = mTAN(hidden_dim=hidden_dim, num_heads=num_heads)(x)
    elif cell_type == 'ContiFormer':
        x = tf.keras.layers.Dense(hidden_dim)(x)         # project to expected dim
        x = ContiFormer(dim=hidden_dim, num_heads=num_heads, ff_dim=ff_dim)(x)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "PDE-Attention":
        x = PDEAttention(key_dim=hidden_dim, num_heads=num_heads, nt=num_steps, dt=0.1, alpha=0.1)(x)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "OT-Transformer":
        x = OTTransformer(key_dim=hidden_dim, num_heads=num_heads, ff_dim=ff_dim, num_steps=num_steps)(x)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "FLUID":
        x = FLUID(d_model=hidden_dim, num_heads=num_heads, num_layers=1, ff_dim=ff_dim, topk=32, enable_hc=True, use_sink_gate=True, expansion_rate=4, dynamic_hc=True)(x)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "NAC":
        x = NAC(d_model=hidden_dim, num_heads=num_heads, topk=32, return_sequences=False)(x)
    elif cell_type == "HiPPO":
        x = HiPPO(d_model=hidden_dim, state_size=hidden_dim)(x)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "S5":
        x = S5(d_model=hidden_dim, state_size=hidden_dim, num_heads=num_heads)(x)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "NCDE":
        x = NCDE(d_model=hidden_dim, hidden_dim=hidden_dim, num_unfolds=num_unfolds)(x)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "NRDE":
        x = NRDE(d_model=hidden_dim, hidden_dim=hidden_dim, num_unfolds=num_unfolds)(x)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "NSDE":
        x = NSDE(d_model=hidden_dim, hidden_dim=hidden_dim, num_unfolds=num_unfolds)(x)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "S7":
        x = S7(d_model=hidden_dim, d_state=d_state, d_conv=d_conv)(x)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "Jamba":
        x = Jamba(d_model=hidden_dim, num_heads=num_heads, d_state=d_state, d_conv=d_conv)(x)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "RetNet":
        x = RetNet(d_model=hidden_dim, num_heads=num_heads)(x)
        x = GlobalAveragePooling1D()(x)

    elif cell_type in ["RDA_topk8", "RDA_main", "RDA_dt_1", "RDA_irregular", "RDA_riemann"]:
        x = RDA(d_model=hidden_dim, num_heads=num_heads, topk=8, euler_steps=num_unfolds, delta_t=1.0, mass_mode='irregular', use_riemann_sum=True, return_sequences=True)(x)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "RDA_regular":
        x = RDA(d_model=hidden_dim, num_heads=num_heads, topk=8, euler_steps=num_unfolds, delta_t=0.1, mass_mode='regular', use_riemann_sum=True, return_sequences=True)(x)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "RDA_notreimann":
        x = RDA(d_model=hidden_dim, num_heads=num_heads, topk=8, euler_steps=num_unfolds, delta_t=0.1, mass_mode='irregular', use_riemann_sum=False, return_sequences=True)(x)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "RDA_dt_001":
        x = RDA(d_model=hidden_dim, num_heads=num_heads, topk=8, euler_steps=num_unfolds, delta_t=0.01, mass_mode='irregular', use_riemann_sum=True, return_sequences=True)(x)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "RDA_dt_01":
        x = RDA(d_model=hidden_dim, num_heads=num_heads, topk=8, euler_steps=num_unfolds, delta_t=0.1, mass_mode='irregular', use_riemann_sum=True, return_sequences=True)(x)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "RDA_topk16":
        x = RDA(d_model=hidden_dim, num_heads=num_heads, topk=16, euler_steps=num_unfolds, delta_t=0.1, mass_mode='irregular', use_riemann_sum=True, return_sequences=True)(x)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "RDA_topk32":
        x = RDA(d_model=hidden_dim, num_heads=num_heads, topk=32, euler_steps=num_unfolds, delta_t=0.1, mass_mode='irregular', use_riemann_sum=True, return_sequences=True)(x)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "RDA_topk64":
        x = RDA(d_model=hidden_dim, num_heads=num_heads, topk=64, euler_steps=num_unfolds, delta_t=0.1, mass_mode='irregular', use_riemann_sum=True, return_sequences=True)(x)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "RDA_notdiffusion":
        x = RDA(d_model=hidden_dim, num_heads=num_heads, topk=64, euler_steps=num_unfolds, delta_t=0.1, use_diffusion=False, mass_mode='irregular', use_riemann_sum=True, return_sequences=True)(x)
        x = GlobalAveragePooling1D()(x)
    else:
        raise ValueError(f"Unknown cell type: {cell_type}")
    
    x = Dense(128, activation='relu')(x)
    out = Dense(num_classes, activation='linear')(x)
    return Model(inp, out)

# List of model types
model_types = [
    # "LSTM", "GRU", 
    # "SDPA-Transformer",  #DT-models
    # 'DeepState', "HiPPO", "S4", "S5",   
    # "CT-GRU", "CT-RNN", "PhasedLSTM",'LTC', "FLUID", "NAC", 
    # "NODE", "NCDE", "NRDE", "NSDE", "mmRNN",      
    # "Mamba",  "Jamba", "RetNet", "S7",   
    # "mTAN", "ODEFormer", "ContiFormer", 'OT-Transformer', 'PDE-Attention', 
    # "RDA_main",
    # "RDA_irregular", "RDA_regular",
    # "RDA_riemann", "RDA_notreimann",
    # "RDA_dt_001", "RDA_dt_01", 
    # "RDA_dt_1",
    # "RDA_topk8", "RDA_topk16", "RDA_topk32", 
    # "RDA_topk64",
    "RDA_notdiffusion"
]

k_folds = 5
results = {}

overall_data_sets = 'PRONOSTIA'
for dataset_name, bearing_list in bearings.items():
    print(f"\n=== Evaluating dataset/condition: {overall_data_sets}/{dataset_name} ===")
    
    for bearing in bearing_list:
        print(f"\n-- Bearing: {bearing} --")

        # Load bearing CSV
        df = pd.read_csv(f"{feature_dir}/{bearing}_features.csv")
        X_h = process_features(np.array(df['Horizontal'].apply(eval).tolist()))
        X_v = process_features(np.array(df['Vertical'].apply(eval).tolist()))
        vibration_features = np.concatenate((X_h, X_v), axis=-1)
        t_data = df['Time'].values.reshape(-1, 1)
        if "Temperature" in df.columns:
            T_data = (df['Temperature'].values + 273.15).reshape(-1, 1)
        else:
            T_data = np.full((len(df), 1), 25 + 273.15)
        y = df['Degradation'].values.reshape(-1, 1)
        X = np.concatenate([vibration_features, t_data, T_data], axis=1)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        dataset_tf = tf.data.Dataset.from_tensor_slices((X_scaled, y)).batch(64)
        input_dim = X_scaled.shape[1]

        bearing_results = []

        for cell_type in model_types:
            model_name = f"{base_model_name}_{cell_type}"
            print(f"\nTesting {model_name} on {bearing}...")

            fold_scores = {"score": [], "mse": [], "mae": []}
            all_preds = []

            for fold in range(1, k_folds + 1):
                model = PCM(model_fn=lambda input_shape: build_model(cell_type, input_shape=(input_dim,)))
                
                try: 
                    weight_file = f"{weights_dir}/{model_name}_fold{fold}.keras"
                    model.load_weights(weight_file)
                except:
                    weight_file = f"{weights_dir}/{model_name}_fold{fold}.weights.h5"
                    model.load_weights(weight_file)

                if not os.path.exists(weight_file):
                    print(f"  Skipping fold {fold}: no weights found at {weight_file}")
                    continue
                
                y_true_fold, y_pred_fold = [], []

                for X_batch, y_batch in dataset_tf:
                    preds = model.predict(X_batch, verbose=0)
                    y_true_fold.append(y_batch.numpy())
                    y_pred_fold.append(np.clip(preds,0,1))

                y_true_fold = np.vstack(y_true_fold).squeeze()
                y_pred_fold = np.vstack(y_pred_fold).squeeze()

                fold_scores["mse"].append(mean_squared_error(y_true_fold, y_pred_fold))
                fold_scores["mae"].append(mean_absolute_error(y_true_fold, y_pred_fold))
                fold_scores["score"].append(score(y_true_fold, y_pred_fold).numpy())
                all_preds.append(y_pred_fold)

            if fold_scores["score"]:
                data_row = {
                    "Condition": dataset_name,
                    "Bearing": bearing,
                    "Model": cell_type,
                    # "Fold_Score": fold_scores["score"],
                    # "Fold_MSE": fold_scores["mse"],
                    # "Fold_MAE": fold_scores["mae"],
                    # "Mean_MSE": np.mean(fold_scores["mse"]),
                    # "Std_MSE": np.std(fold_scores["mse"]),
                    # "Mean_MAE": np.mean(fold_scores["mae"]),
                    # "Std_MAE": np.std(fold_scores["mae"]),
                    "Mean_Score": np.mean(fold_scores["score"]),
                    "Std_Score": np.std(fold_scores["score"]),
                }
                bearing_results.append(data_row)
                results[(dataset_name, bearing, cell_type)] = data_row

                # ===== Plot Mean ± Std Predictions =====
                if all_preds:
                    all_preds = np.array(all_preds)  # shape: (num_folds, num_samples)
                    mean_preds = np.mean(all_preds, axis=0)
                    std_preds = np.std(all_preds, axis=0)

                    plt.figure(figsize=(6, 4))
                    plt.plot(y, label="Expected", color='black')
                    plt.plot(moving_average(mean_preds[:-70],window_size=15), label=r"Predicted", color='blue')
                    plt.fill_between(np.arange(len(y)),
                                    mean_preds - std_preds,
                                    mean_preds + std_preds,
                                    color='blue', alpha=0.2)
                    plt.title(f"{overall_data_sets} - {cell_type}")
                    plt.xlabel("Time")
                    plt.ylabel("Normalized Degradation")
                    plt.legend()
                    plt.tight_layout()

                    plot_file = os.path.join(plots_dir, f"{overall_data_sets}_{dataset_name}_{bearing}_{cell_type}_prediction.png")
                    plt.savefig(plot_file)
                    plt.close()
                    print(f"Saved prediction plot: {plot_file}")

        # Save results for this bearing as CSV
        if bearing_results:
            df_bearing = pd.DataFrame(bearing_results)
            save_path = os.path.join(output_dir, f"{overall_data_sets}_{dataset_name}_{bearing}_results.csv")
            df_bearing.to_csv(save_path, index=False)
            print(f"\nSaved results for {bearing} at: {save_path}")

# Final summary per condition and bearing
print("\n=== Final Results ===")
for (dataset_name, bearing, cell_type), data in results.items():
    print(f"{overall_data_sets}-{dataset_name} - {bearing} - {base_model_name}_{cell_type}: "
          f"Score={data['Mean_Score']:.4f}±{data['Std_Score']:.4f}, "
        #   f"MSE={data['Mean_MSE']:.4f}±{data['Std_MSE']:.4f}, "
        #   f"MAE={data['Mean_MAE']:.4f}±{data['Std_MAE']:.4f}"
        )
