import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_USE_LEGACY_KERAS'] = '1'
# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Dense, LSTMCell, GRUCell, RNN, Flatten, GlobalAveragePooling1D, TimeDistributed,Conv2D,Dense,Dropout
)
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import StratifiedKFold
from ncps.wirings import FullyConnected, AutoNCP
from baseline_cells import *
from reaction_diffusion_attention import RDA

base_model_name = 'CarRacing'
feature_dir = 'tf_features'
weights_dir = 'model_weights'
stat_dir = 'statistics'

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

X = []
y = []
pickle_in = open('CarRacing/data/data.pickle','rb')
data = pickle.load(pickle_in)

for obs,actions in data:
    X.append(obs)
    y.append(actions)

X_events = np.expand_dims(np.array(X),axis=1)
y = np.array(y).astype(dtype='uint8')
num_classes = len(np.unique(y))


# Wiring
wiring = FullyConnected(hidden_dim)
ncp_wiring = AutoNCP(units=hidden_dim,output_size=5)

# ---- Model builder ----
def build_model(cell_type,input_shape=(None,96,96,3), num_classes=5):
    inp = Input(shape=input_shape)
    x = TimeDistributed(Conv2D(10,(3,3),activation='relu',strides=(2,2)))(inp)
    x = TimeDistributed(Dropout(0.2))(x)
    x = TimeDistributed(Conv2D(20,(5,5),activation='relu',strides=(2,2)))(x)
    x = TimeDistributed(Dropout(0.2))(x)
    x = TimeDistributed(Conv2D(30,(5,5),activation='relu',strides=(2,2)))(x)
    x = TimeDistributed(Dropout(0.2))(x)
    x = TimeDistributed(Flatten())(x)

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


    x = Dense(64, activation="relu")(x)
    out = Dense(num_classes, activation="softmax")(x)
    return Model(inp, out)

# ---- Model types ----
model_types = [
    "LSTM", "GRU", "SDPA-Transformer",  #DT-models
    'DeepState', "HiPPO", "S4", "S5",   
    "CT-GRU", "CT-RNN", "PhasedLSTM",'LTC', "FLUID", "NAC", 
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
    "RDA_notdiffusion"
]


# ---- Callbacks ----
def get_callbacks(model_name):
    return [
        ReduceLROnPlateau(monitor='val_accuracy',
                            factor=0.90,
                            patience=2, 
                            min_lr=1e-10,
                            mode='max'),
        ModelCheckpoint(
            f"{weights_dir}/{model_name}.weights.h5",
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            save_weights_only=True,
            verbose=0
        )
    ]

# ---- K-Fold CV ----
k_folds = 5
results = {}

skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=42)

for cell_type in model_types:
    model_name = f"{base_model_name}_{cell_type}"
    print(f"\nTraining {model_name} with {k_folds}-fold CV...")

    fold_accuracies = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_events, y), 1):
        print(f"  Fold {fold}/{k_folds}")

        # Split data
        X_train, X_val = X_events[train_idx], X_events[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train)).shuffle(10000).batch(32)
        val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(32)

        # Build model
        model = build_model(cell_type, input_shape=(None,96,96,3), num_classes=5)
        model.compile(
            optimizer=Adam(learning_rate=0.0001),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )
        callbacks = get_callbacks(f"{model_name}_fold{fold}")

        # Train
        # model.fit(train_ds, validation_data=val_ds, epochs=50,callbacks=callbacks, verbose=0)

        # Load best weights and evaluate
        model.load_weights(f"{weights_dir}/{model_name}_fold{fold}.weights.h5")
        _, val_acc = model.evaluate(val_ds, verbose=0)

        fold_accuracies.append(val_acc * 100)

    # Store CV results
    mean_acc = np.mean(fold_accuracies)
    std_acc = np.std(fold_accuracies)

    results[cell_type] = {"fold_accuracies": fold_accuracies, "mean": mean_acc, "std": std_acc}
    print(f"{model_name} Fold Accuracies: {fold_accuracies}")
    print(f"{model_name} Mean Accuracy: {mean_acc:.2f}%, Std: {std_acc:.2f}%")

# ---- Final summary ----
print("\n=== Final Model Results ===")
for cell_type, data in results.items():
    print(f"{base_model_name}_{cell_type}: "
          f"Mean={data['mean']:.2f}%, Std={data['std']:.2f}%")
