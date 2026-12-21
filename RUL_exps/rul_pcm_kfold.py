import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_USE_LEGACY_KERAS'] = '1'
# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


import numpy as np
import pandas as pd
from utils.preprocess import process_features
from sklearn.preprocessing import StandardScaler
import tensorflow as tf

from tensorflow.keras.layers import Input, Dense, Reshape, Conv1D, LSTMCell, GRUCell, GlobalAveragePooling1D, RNN
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from ncps.wirings import AutoNCP
from ncps.wirings import FullyConnected
from baseline_cells import *
from tensorflow.keras.optimizers import AdamW
from sklearn.model_selection import train_test_split
from PCM import PCM

from reaction_diffusion_attention import RDA


base_model_name = 'Degradation_Estimation'
feature_dir = 'tf_features_xjtu'
weights_dir = 'model_weights'
stat_dir = 'statistics'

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


def score(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    error = y_pred - y_true

    mask_early = error < 0  # early prediction
    mask_late = error >= 0  # late prediction

    score_early = tf.reduce_sum(tf.exp(-error[mask_early] / 13) - 1)
    score_late = tf.reduce_sum(tf.exp(error[mask_late] / 10) - 1)

    return score_early + score_late

bearings = ['Bearing1_1', 'Bearing1_2', 'Bearing1_3']

# Load and preprocess data
dfs = [pd.read_csv(f'{feature_dir}/{bearing}_features_with_labels.csv') for bearing in bearings]

# Process features
horizontal_data = [np.array(df['Horizontal'].apply(eval).tolist()) for df in dfs]
X_h = np.vstack([process_features(data) for data in horizontal_data])
vertical_data = [np.array(df['Vertical'].apply(eval).tolist()) for df in dfs]
X_v = np.vstack([process_features(data) for data in vertical_data])
vibration_features = np.concatenate((X_h, X_v), axis=-1)

# Get other features
t_data = np.concatenate([df['Time'].values.reshape(-1, 1) for df in dfs], axis=0)
# T_data = np.concatenate([(df['Temperature'].values + 273.15).reshape(-1, 1) for df in dfs], axis=0)
T_data = np.concatenate([np.full((df.shape[0], 1), 25 + 273.15) for df in dfs], axis=0)
y = np.concatenate([df['Degradation'].values.reshape(-1, 1) for df in dfs], axis=0)
RPM = np.concatenate([df['RPM'].values.reshape(-1, 1) for df in dfs], axis=0)
Load = np.concatenate([df['Load'].values.reshape(-1, 1) for df in dfs], axis=0)

# Combine features and normalize
X = np.concatenate([vibration_features, t_data, T_data], axis=1)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_val, y_train, y_val, t_train, t_val, T_train, T_val, Load_train, Load_val, RPM_train, RPM_val = train_test_split(
    X, y, t_data, T_data, Load, RPM, test_size=0.1, random_state=42
)

def create_dataset(X, y, t_data, T_data, Load, RPM, batch_size=32):
    dataset = tf.data.Dataset.from_tensor_slices((
        (X, t_data, T_data),  # Inputs
        (y, (Load, RPM))      # Targets and physics data
    ))
    return dataset.shuffle(buffer_size=1024).batch(batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)


# Wiring for custom cells
wiring = FullyConnected(ncp_units)
ncp_wiring = AutoNCP(units=ncp_units,output_size=5)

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

    elif cell_type in ["RDA_topk8", "RDA_main", "RDA_dt_01", "RDA_irregular", "RDA_riemann"]:
        x = RDA(d_model=hidden_dim, num_heads=num_heads, topk=8, euler_steps=num_unfolds, delta_t=0.1, mass_mode='irregular', use_riemann_sum=True, return_sequences=True)(x)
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
    elif cell_type == "RDA_dt_1":
        x = RDA(d_model=hidden_dim, num_heads=num_heads, topk=8, euler_steps=num_unfolds, delta_t=1.0, mass_mode='irregular', use_riemann_sum=True, return_sequences=True)(x)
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

# Callbacks
def get_callbacks(model_name):
    return [
        ModelCheckpoint(
            f"{weights_dir}/{model_name}.weights.h5",
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            save_weights_only=True,
            verbose=0
        )
    ]

# Run k-fold CV
k_folds = 5
results = {}

for cell_type in model_types:
    model_name = f"{base_model_name}_{cell_type}"
    print(f"\nTraining {model_name} with {k_folds}-fold CV...")

    fold_score = []

    kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)

    for fold, (train_idx, val_idx) in enumerate(kf.split(X_scaled, y), 1):
        print(f"  Fold {fold}/{k_folds}")

        # Split data
        X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        t_train, t_val = t_data[train_idx], t_data[val_idx]
        T_train, T_val = T_data[train_idx], T_data[val_idx]
        Load_train, Load_val = Load[train_idx], Load[val_idx]
        RPM_train, RPM_val = RPM[train_idx], RPM[val_idx]

        # Physics-aware datasets
        train_ds = create_dataset(X_train, y_train, t_train, T_train, Load_train, RPM_train)
        val_ds = create_dataset(X_val, y_val, t_val, T_val, Load_val, RPM_val)

        # Build model
        input_dim = X_scaled.shape[1]
        model = PCM(model_fn=lambda input_shape: build_model(cell_type, input_shape=(input_dim,)))

        model.compile(AdamW(learning_rate=1e-3))

        callbacks = get_callbacks(f"{model_name}_fold{fold}")

        # Train
        model.fit(train_ds, validation_data=val_ds, epochs=50, verbose=0, callbacks=callbacks)

        # Load best weights and evaluate
        model.load_weights(f"{weights_dir}/{model_name}_fold{fold}.weights.h5")
        _, val_score = model.evaluate(val_ds, verbose=0)

        fold_score.append(val_score)  # percentage

    # Store CV stats
    mean_acc = np.mean(fold_score)
    std_acc = np.std(fold_score)

    results[cell_type] = {"fold_score": fold_score,
                          "mean": mean_acc, "std": std_acc}

    print(f"{model_name} Fold Score: {fold_score}")
    print(f"{model_name} Mean Score: {mean_acc:.4f}, Std: {std_acc:.4f}")

# Final summary
print("\n=== Final Model Results ===")
for cell_type, data in results.items():
    print(f"{base_model_name}_{cell_type}: "
          f"Mean={data['mean']:.4f}, Std={data['std']:.4f}")