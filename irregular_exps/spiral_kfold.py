import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_USE_LEGACY_KERAS'] = '1'
# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


import numpy as np
import tensorflow as tf
import pandas as pd
from sklearn.model_selection import KFold
from tensorflow.keras.layers import Input, Dense, RNN, LSTMCell, GRUCell, Activation, GlobalAveragePooling1D
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.optimizers import AdamW
from sklearn.model_selection import train_test_split
from ncps.tf import LTCCell, CfC
from ncps.wirings import FullyConnected, AutoNCP
from baseline_cells import *
from reaction_diffusion_attention import RDA


base_model_name = 'Spiral'
weights_dir = 'model_weights'

# SHARED HYPERPARAMETERS
hidden_dim = ff_dim = ncp_units = 64 # model width (d_model/dim/units/embed_dim/key_dim/state_size)
num_heads = 16                       # attention heads
num_unfolds = 5                      # ODE solver steps
d_state = 16                         # S7/Jamba SSM state dimension
d_conv = 4                           # S7/Jamba convolution width
num_steps = 5                        # OT-Transformer iterations / PDE-Attention nt
batch_size = 32
learning_rate = 0.001
epochs = 25
k_folds = 5
random_state = 42

# Load Dataset
def generate_noisy_spirals(n_spirals=300, steps=150, turns=3, noise_std=0.005,):
    all_t = []
    all_xy = []

    for _ in range(n_spirals):
        t = np.linspace(0, 2 * np.pi * turns, steps)
        r = t / (2 * np.pi * turns)
        x = r * np.cos(t)
        y = r * np.sin(t)
        xy = np.stack([x, y], axis=-1)
        xy += np.random.normal(scale=noise_std, size=xy.shape)
        all_t.append(t[:, None])
        all_xy.append(xy)
    return (
        np.concatenate(all_t, axis=0).astype(np.float32),
        np.concatenate(all_xy, axis=0).astype(np.float32),
    )

t_data, y_data = generate_noisy_spirals(n_spirals=300, steps=1000, turns=3, noise_std=0.005)
X, X_test, y, y_test = train_test_split(t_data[:, None, :],y_data, test_size=0.1)

wiring = FullyConnected(hidden_dim)
ncp_wiring = AutoNCP(units=hidden_dim,output_size=5)

# Model builder
def build_model(cell_type, input_shape=(1,1), num_outputs=2):
    inp = Input(shape=input_shape)
    if cell_type == "LSTM":
        x = RNN(LSTMCell(hidden_dim), return_sequences=False)(inp)
    elif cell_type == "GRU":
        x = RNN(GRUCell(hidden_dim), return_sequences=False)(inp)
    elif cell_type == "SDPA-Transformer":
        x = SPDATransformer(embed_dim=hidden_dim, num_heads=num_heads, ff_dim=ff_dim)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "CfC":
        x = CfC(ncp_wiring, return_sequences=False)(inp)
    elif cell_type == "LTC":
        x = RNN(LTCCell(ncp_wiring), return_sequences=False)(inp)
    elif cell_type == "mmRNN":
        x = RNN(ODELSTM(hidden_dim), return_sequences=False)(inp)
    elif cell_type == "PhasedLSTM":
        x = RNN(PhasedLSTM(hidden_dim), return_sequences=False)(inp)
    elif cell_type == "CT-GRU":
        x = RNN(GRUODE(hidden_dim), return_sequences=False)(inp)
    elif cell_type == "CT-RNN":
        x = RNN(CTRNNCell(hidden_dim, num_unfolds=num_unfolds, method='euler'), return_sequences=False)(inp)
    elif cell_type == "NODE":
        x = RNN(NODE(units=hidden_dim, hidden_dim=hidden_dim, num_unfolds=num_unfolds),return_sequences=False)(inp)
    elif cell_type == "DeepState":
        x = DeepState(dim=hidden_dim)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "S4":
        x = S4(d_model=hidden_dim)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "Mamba":
        x = Mamba(d_model=hidden_dim)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "ODEFormer":
        x = ODEformer(hidden_dim=hidden_dim, num_heads=num_heads, ff_dim=ff_dim)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "mTAN":
        x = mTAN(hidden_dim=hidden_dim, num_heads=num_heads)(inp)
    elif cell_type == 'ContiFormer':
        x = tf.keras.layers.Dense(hidden_dim)(inp)         # project to expected dim
        x = ContiFormer(dim=hidden_dim, num_heads=num_heads, ff_dim=ff_dim)(x)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "PDE-Attention":
        x = PDEAttention(key_dim=hidden_dim, num_heads=num_heads, nt=num_steps, dt=0.1, alpha=0.1)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "OT-Transformer":
        x = OTTransformer(key_dim=hidden_dim, num_heads=num_heads, ff_dim=ff_dim, num_steps=num_steps)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "FLUID":
        x = FLUID(d_model=hidden_dim, num_heads=num_heads, num_layers=1, ff_dim=ff_dim, topk=32, enable_hc=True, use_sink_gate=True, expansion_rate=4, dynamic_hc=True)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "NAC":
        x = NAC(d_model=hidden_dim, num_heads=num_heads, topk=32, return_sequences=False)(inp)
    elif cell_type == "HiPPO":
        x = HiPPO(d_model=hidden_dim, state_size=hidden_dim)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "S5":
        x = S5(d_model=hidden_dim, state_size=hidden_dim, num_heads=num_heads)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "NCDE":
        x = NCDE(d_model=hidden_dim, hidden_dim=hidden_dim, num_unfolds=num_unfolds)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "NRDE":
        x = NRDE(d_model=hidden_dim, hidden_dim=hidden_dim, num_unfolds=num_unfolds)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "NSDE":
        x = NSDE(d_model=hidden_dim, hidden_dim=hidden_dim, num_unfolds=num_unfolds)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "S7":
        x = S7(d_model=hidden_dim, d_state=d_state, d_conv=d_conv)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "Jamba":
        x = Jamba(d_model=hidden_dim, num_heads=num_heads, d_state=d_state, d_conv=d_conv)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "RetNet":
        x = RetNet(d_model=hidden_dim, num_heads=num_heads)(inp)
        x = GlobalAveragePooling1D()(x)

    elif cell_type in ["RDA_topk8", "RDA_main", "RDA_dt_01", "RDA_irregular", "RDA_riemann"]:
        x = RDA(d_model=hidden_dim, num_heads=num_heads, topk=8, euler_steps=num_unfolds, delta_t=0.1, mass_mode='irregular', use_riemann_sum=True, return_sequences=True)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "RDA_regular":
        x = RDA(d_model=hidden_dim, num_heads=num_heads, topk=8, euler_steps=num_unfolds, delta_t=0.1, mass_mode='regular', use_riemann_sum=True, return_sequences=True)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "RDA_notreimann":
        x = RDA(d_model=hidden_dim, num_heads=num_heads, topk=8, euler_steps=num_unfolds, delta_t=0.1, mass_mode='irregular', use_riemann_sum=False, return_sequences=True)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "RDA_dt_001":
        x = RDA(d_model=hidden_dim, num_heads=num_heads, topk=8, euler_steps=num_unfolds, delta_t=0.01, mass_mode='irregular', use_riemann_sum=True, return_sequences=True)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "RDA_dt_1":
        x = RDA(d_model=hidden_dim, num_heads=num_heads, topk=8, euler_steps=num_unfolds, delta_t=1.0, mass_mode='irregular', use_riemann_sum=True, return_sequences=True)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "RDA_topk16":
        x = RDA(d_model=hidden_dim, num_heads=num_heads, topk=16, euler_steps=num_unfolds, delta_t=0.1, mass_mode='irregular', use_riemann_sum=True, return_sequences=True)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "RDA_topk32":
        x = RDA(d_model=hidden_dim, num_heads=num_heads, topk=32, euler_steps=num_unfolds, delta_t=0.1, mass_mode='irregular', use_riemann_sum=True, return_sequences=True)(inp)
        x = GlobalAveragePooling1D()(x)
    elif cell_type == "RDA_topk64":
        x = RDA(d_model=hidden_dim, num_heads=num_heads, topk=64, euler_steps=num_unfolds, delta_t=0.1, mass_mode='irregular', use_riemann_sum=True, return_sequences=True)(inp)
        x = GlobalAveragePooling1D()(x)
    else:
        raise ValueError(f"Unknown cell type: {cell_type}")

    x = Activation('relu')(x)
    out = Dense(num_outputs, activation='linear')(x)
    return Model(inp, out)

# Callbacks
def get_callbacks(model_name):
    return [
        ModelCheckpoint(
            f"{weights_dir}/{model_name}.weights.h5",
            monitor="val_loss",
            mode="auto",
            save_best_only=True,
            save_weights_only=True,
            verbose=0
        )
    ]

# Model types
model_types = [
    "LSTM", "GRU", "SDPA-Transformer",  #DT-models
    'DeepState', "HiPPO", "S4", "S5",   
    "CT-GRU", "CT-RNN", "PhasedLSTM",'LTC','CfC', "FLUID", "NAC", 
    "NODE", "NCDE", "NRDE", "NSDE", "mmRNN",      
    "Mamba",  "Jamba", "RetNet", "S7",   
    "mTAN", "ODEFormer", "ContiFormer", 'OT-Transformer', 'PDE-Attention', 
    
    "RDA_main",
    "RDA_irregular", "RDA_regular",
    "RDA_riemann", "RDA_notreimann",
    "RDA_dt_001", "RDA_dt_01", 
    "RDA_dt_1",
    "RDA_topk8", "RDA_topk16", "RDA_topk32", 
    "RDA_topk64",
]

# K-fold CV
k_folds = 5
results = {}

for cell_type in model_types:
    model_name = f"{base_model_name}_{cell_type}"
    print(f"\nTraining {model_name} with {k_folds}-fold CV...")

    fold_mae = []
    kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)
    for fold, (train_idx, val_idx) in enumerate(kf.split(X, y), 1):
        print(f"  Fold {fold}/{k_folds}")
        X_train_fold, X_val_fold = X[train_idx], X[val_idx]
        y_train_fold, y_val_fold = y[train_idx], y[val_idx]

        train_ds = tf.data.Dataset.from_tensor_slices((X_train_fold, y_train_fold)).shuffle(buffer_size=5000).batch(64)
        val_ds = tf.data.Dataset.from_tensor_slices((X_val_fold, y_val_fold)).batch(64)

        model = build_model(cell_type)
        model.compile(optimizer=AdamW(learning_rate=learning_rate),loss="mse",metrics=['mae'], jit_compile=False)
        # model.fit(train_ds, validation_data=val_ds, epochs=epochs,
        #           callbacks=get_callbacks(f"{model_name}_fold{fold}"), verbose=0)

        model.load_weights(f"{weights_dir}/{model_name}_fold{fold}.weights.h5")

        _, mae = model.evaluate(X_test, y_test, verbose=0)
        fold_mae.append(mae)

    # Store CV stats
    mean_acc = np.mean(fold_mae)
    std_acc = np.std(fold_mae)
    results[cell_type] = {"fold_mae": fold_mae, "mean": mean_acc, "std": std_acc}

    print(f"{model_name} Fold MAE: {fold_mae}")
    print(f"{model_name} Mean MAE: {mean_acc:.4f}, Std: {std_acc:.4f}")

# Final summary
print("\n=== Final Model Results ===")
for cell_type, data in results.items():
    print(f"{base_model_name}_{cell_type}: Mean={data['mean']:.4f}, Std={data['std']:.4f}")
