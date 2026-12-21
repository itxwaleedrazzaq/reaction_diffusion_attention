import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_USE_LEGACY_KERAS'] = '1'
# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


import numpy as np
import tensorflow as tf
import pandas as pd
from sklearn.model_selection import KFold
from tensorflow.keras.layers import Input, Dense, Reshape, Conv2D, Dropout, GlobalAveragePooling1D, Lambda, RNN, LSTMCell, GRUCell,  Activation
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.optimizers import AdamW
from utils_udacity import batch_generator, INPUT_SHAPE
from ncps.wirings import FullyConnected, AutoNCP
from baseline_cells import *
from reaction_diffusion_attention import RDA


# Paths and hyperparameters
base_model_name = 'Udacity_Simulator'
data_dir = 'data'
weights_dir = 'model_weights'

hidden_dim = ff_dim = ncp_units = 64 # model width (d_model/dim/units/embed_dim/key_dim/state_size)
num_heads = 16                       # attention heads
num_unfolds = 5                      # ODE solver steps
d_state = 16                         # S7/Jamba SSM state dimension
d_conv = 4                           # S7/Jamba convolution width
num_steps = 5                        # OT-Transformer iterations / PDE-Attention nt
batch_size = 32
learning_rate = 0.001
k_folds = 5
random_state = 42
nb_epoch = 10
batch_size = 40
learning_rate = 1.0e-4
keep_prob = 0.5

# Load CSV
data_df = pd.read_csv(os.path.join(data_dir, 'driving_log.csv'))
X = data_df[['center', 'left', 'right']].values
y = data_df['steering'].values

# Wiring for custom cells
# wiring = FullyConnected(32)
wiring = FullyConnected(ncp_units)
ncp_wiring = AutoNCP(units=ncp_units,output_size=5)

# Model builder
def build_model(cell_type, input_shape=INPUT_SHAPE, num_classes=1):
    inp = Input(shape=input_shape)
    x = Lambda(lambda x: x / 127.5 - 1.0)(inp)
    x = Conv2D(24, (5, 5), activation='elu', strides=(2, 2))(x)
    x = Conv2D(36, (5, 5), activation='elu', strides=(2, 2))(x)
    x = Conv2D(48, (5, 5), activation='elu', strides=(2, 2))(x)
    x = Conv2D(64, (3, 3), activation='elu')(x)
    x = Conv2D(64, (3, 3), activation='elu')(x)
    x = Dropout(0.5)(x)
    x = Reshape((-1, x.shape[1]*x.shape[2]))(x)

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
    
    x = Activation('elu')(x)
    out = Dense(num_classes, activation='linear')(x)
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

# ---- Model types ----
model_types = [
    # "LSTM", "GRU", "SDPA-Transformer",  #DT-models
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



# K-fold CV
k_folds = 5
results = {}

for cell_type in model_types:
    model_name = f"{base_model_name}_{cell_type}"
    print(f"\nTraining {model_name} with {k_folds}-fold CV...")

    fold_mse = []
    kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)

    for fold, (train_idx, val_idx) in enumerate(kf.split(X, y), 1):
        print(f"  Fold {fold}/{k_folds}")

        # Split data
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # Build model
        model = build_model(cell_type, input_shape=INPUT_SHAPE)
        model.compile(
            optimizer=AdamW(learning_rate=0.001),
            loss="mse",
            metrics=["mae"]
        )

        callbacks = get_callbacks(f"{model_name}_fold{fold}")

        # Train
        # model.fit(
        #     batch_generator(data_dir, X_train, y_train, batch_size, True),
        #     steps_per_epoch=len(X_train)//batch_size,
        #     epochs=5,
        #     validation_data=batch_generator(data_dir, X_val, y_val, batch_size, False),
        #     validation_steps=len(X_val)//batch_size,
        #     callbacks=callbacks,
        #     verbose=0,
        # )

        # Load best weights and evaluate
        model.load_weights(f"{weights_dir}/{model_name}_fold{fold}.weights.h5")
        mse, _ = model.evaluate(
            batch_generator(data_dir, X_val, y_val, batch_size, False),
            steps=len(X_val)//batch_size,
            verbose=0
        )
        fold_mse.append(mse)

    # Store CV stats
    mean_acc = np.mean(fold_mse)
    std_acc = np.std(fold_mse)
    results[cell_type] = {"fold_mse": fold_mse, "mean": mean_acc, "std": std_acc}

    print(f"{model_name} Fold MSE: {fold_mse}")
    print(f"{model_name} Mean MSE: {mean_acc:.4f}, Std: {std_acc:.4f}")

# Final summary
print("\n=== Final Model Results ===")
for cell_type, data in results.items():
    print(f"{base_model_name}_{cell_type}: Mean={data['mean']:.4f}, Std={data['std']:.4f}")
