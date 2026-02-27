import tensorflow as tf
from tensorflow.keras.callbacks import Callback
import numpy as np
import scipy
import sys
from noise import add_noise
from model6 import create_cnn_transformer_model  # Import from your new file!


gpus = tf.config.list_physical_devices('GPU')

if gpus:
    print(f"Found {len(gpus)} GPU(s):")
    for gpu in gpus:
        print(f"- {gpu.name}")
    tf.config.set_visible_devices(gpus[0], 'GPU')
else:
    print("No GPUs found by TensorFlow.")



# Define an additional validation set
class AdditionalValidationSet(tf.keras.callbacks.Callback):
    def __init__(self, validation_data, validation_name):
        super(AdditionalValidationSet, self).__init__()
        self.validation_data = validation_data # This will be your (x_val_2, y_val_2)
        self.validation_name = validation_name # A name like 'val_set_2'

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        # Evaluate the model on the additional validation set
        results = self.model.evaluate(
            self.validation_data[0], # x_val
            self.validation_data[1], # y_val
            verbose=0
        )
        
        # Add the results to the logs dictionary with a unique name
        for metric_name, result_value in zip(self.model.metrics_names, results):
            log_key = f"{self.validation_name}_{metric_name}" # e.g., 'val_set_2_loss'
            logs[log_key] = result_value

def focal_loss(gamma=2.0, alpha=0.25):
    def loss(y_true, y_pred):
        # y_true: [batch, 1] integer labels
        # y_pred: [batch, num_classes] probabilities from softmax

        # Squeeze y_true to a shape of [batch_size]
        y_true = tf.squeeze(y_true, axis=-1)

        # Convert y_true to a one-hot encoded tensor
        y_true_one_hot = tf.one_hot(tf.cast(y_true, tf.int32), depth=tf.shape(y_pred)[-1])

        # Clamp predictions to avoid log(0)
        y_pred = tf.clip_by_value(y_pred,
                                 tf.keras.backend.epsilon(),
                                 1 - tf.keras.backend.epsilon())

        # Compute focal loss for all classes
        
        # Cross-entropy is calculated for each class (element-wise)
        cross_entropy = - y_true_one_hot * tf.math.log(y_pred)
        
        # The modulating factor is also calculated for each class's prediction
        modulating_factor = tf.pow(1.0 - y_pred, gamma)
        
        # The focal loss is the element-wise product of these three tensors
        focal_loss = alpha * modulating_factor * cross_entropy

        # Sum the loss for each sample across the classes, then take the mean over the batch
        return tf.reduce_mean(tf.reduce_sum(focal_loss, axis=-1))

    return loss



# Instantiate the custom focal loss function with desired parameters
focal_loss_obj = focal_loss(gamma=2.0, alpha=1.0)


# define a load training set function
def load_training_set(file_path,baselines=None):
    temp = scipy.io.loadmat(file_path)
    xc = temp['coor']
    yc = temp['label']
    zfs = temp['zfs'] if 'zfs' in temp else np.full((1, 1000), 2.0)
    zfs_flipped = zfs[:, ::-1]
    zfs = np.concatenate((zfs_flipped, zfs, zfs), axis=1).flatten()
    xc = add_noise(xc, zfs)

    if baselines is not None:

        # baselines's shape is (~, 131072). if xc's shape is (~, 131072), this is good
        # but sometimes xc's shape is (~,65536) or (~,32768), if so, we need to stride baselines to match xc's shape
        if xc.shape[1] < baselines.shape[1]:
            stride = baselines.shape[1] // xc.shape[1]
            baselines = baselines[:, ::stride]

        # Get the number of rows we need to match. we need to repeat baselines if necessary to match xc's number of rows
        n_rows_target = xc.shape[0]
        n_rows_pattern = baselines.shape[0]
        repeating_indices = np.arange(n_rows_target) % n_rows_pattern
        resized_baselines = baselines[repeating_indices]
        xc = xc + resized_baselines[:xc.shape[0], :]

    # make a mask for xc, with shape (xc.shape[0], 131072/128=1024)
    mask = np.ones((xc.shape[0], 131072//128), dtype='float32')

    # if xc's shape is (~, n) and n < 131072, we need to pad xc to (~, 131072) by concatenating zeros
    # in that case, we need to set mask to 0.0 for the padded part of xc, i.e., mask[:, n/128:] = 0.0
    if xc.shape[1] < 131072:
        padding = np.zeros((xc.shape[0], 131072 - xc.shape[1]))
        mask[:, xc.shape[1]//128:] = 0.0
        xc = np.concatenate((xc, padding), axis=1)
        
    return xc, yc, mask

temp = scipy.io.loadmat('../data4/baselines.mat')
baselines = temp['baselines']
# baselines = None

xc_urine, yc_urine, mask_urine = load_training_set('../data5/coor15_128k_urine.mat', baselines=baselines)
xc_serum, yc_serum, mask_serum = load_training_set('../data5/coor15_128k_serum.mat', baselines=baselines)

xc_urine_64k, yc_urine_64k, mask_urine_64k = load_training_set('../data5/coor15_64k_urine.mat', baselines=baselines)
xc_serum_64k, yc_serum_64k, mask_serum_64k = load_training_set('../data5/coor15_64k_serum.mat', baselines=baselines)

xc_urine_32k, yc_urine_32k, mask_urine_32k = load_training_set('../data5/coor15_32k_urine.mat', baselines=baselines)
xc_serum_32k, yc_serum_32k, mask_serum_32k = load_training_set('../data5/coor15_32k_serum.mat', baselines=baselines)

previous_weights_file = "./model6_data5_c15_r1.weights.h5"
checkpoint_filepath = "./model6_data5_c15_r2.weights.h5"
log_file = "./model6_data5_c15_r2.txt"
epochs = 40


# Preallocate arrays
odd_idx = np.arange(1, 3000, 2)  # 1, 3, 5, ..., 2999

n_sets = 6
n_samples = len(odd_idx) * n_sets
n_features = xc_urine.shape[1]
n_features2 = mask_urine.shape[1]

x_train = np.empty((n_samples, n_features), dtype=np.float32)
y_train = np.empty((n_samples,), dtype=np.int8)
mask_train = np.empty((n_samples, n_features2), dtype=np.float32)

datasets = [
    (xc_urine, yc_urine, mask_urine),
    (xc_serum, yc_serum, mask_serum),
    (xc_urine_64k, yc_urine_64k, mask_urine_64k),
    (xc_serum_64k, yc_serum_64k, mask_serum_64k),
    (xc_urine_32k, yc_urine_32k, mask_urine_32k),
    (xc_serum_32k, yc_serum_32k, mask_serum_32k),
]

offset = 0
for x_src, y_src, m_src in datasets:
    selected_x = x_src[odd_idx]
    selected_y = y_src[odd_idx].ravel()
    selected_m = m_src[odd_idx]
    
    n = selected_x.shape[0]
    x_train[offset:offset+n] = selected_x
    y_train[offset:offset+n] = selected_y
    mask_train[offset:offset+n] = selected_m
    offset += n

# Add small uniform shifts (done in-place)
shifts = np.random.uniform(-0.0006, 0.0006, size=(x_train.shape[0], 1)).astype(np.float32)
x_train += shifts

# Flip half of data (in-place on slices)
indices_to_modify = np.random.choice(x_train.shape[0], size=x_train.shape[0] // 2, replace=False)
x_train[indices_to_modify] = np.flip(x_train[indices_to_modify], axis=1)
mask_train[indices_to_modify] = np.flip(mask_train[indices_to_modify], axis=1)
y_train[indices_to_modify] = 2 - y_train[indices_to_modify]

# Shuffle in-place using same permutation
p = np.random.permutation(x_train.shape[0])
x_train[:] = x_train[p]
y_train[:] = y_train[p]
mask_train[:] = mask_train[p]


# set x_train [:,65536-512, 65536+512) to 0.0 for all traing sample and
# x_train[:, 65536-512:65536+512] = 0.0
x_train_reshaped = x_train[..., np.newaxis]
# x_train_reshaped = np.concatenate([x_train, np.zeros_like(x_train)], axis=-1)
# x_train_reshaped[:, 65536-512:65536+512, 1] = 1.0

print(f"Reshaped x_train shape: {x_train_reshaped.shape}")

model = create_cnn_transformer_model(max_transformer_len=1024, num_heads=4, num_transformer_blocks=4, num_classes=3,cnn_dropout=0.2, final_dropout=0.4)

custom_lr = 0.0001
optimizer = tf.keras.optimizers.Adam(learning_rate=custom_lr)
model.compile(optimizer=optimizer,
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
            #   loss=focal_loss_obj,
              metrics=['accuracy'])
model.summary()

# Load previously saved weights if available
try:
    previous_weights =  previous_weights_file # r0 is from coarse training
    model.load_weights(previous_weights)
    print("Loaded weights from ", previous_weights)
except Exception as e:
    print("Could not load weights:", e)

# This will cut the learning rate in half if val_loss doesn't improve for 3 epochs
reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,      # Factor by which the learning rate will be reduced. new_lr = lr * factor
    patience=3,      # Number of epochs with no improvement after which learning rate will be reduced.
    min_lr=1e-6      # Lower bound on the learning rate.
)

checkpoint_filepath = checkpoint_filepath
checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
    checkpoint_filepath,
    monitor="val_accuracy",
    save_best_only=False,
    save_weights_only=True,
)

class TextLogger(Callback):
    def on_epoch_end(self, epoch, logs=None):
        with open(log_file, "a") as f:
            line = f"epoch {epoch+1} - " + " - ".join(f"{k}: {v:.4f}" for k, v in logs.items())
            f.write(line + "\n")

# Train the model
history = model.fit(
    x=[x_train_reshaped, mask_train],
    y=y_train,
    batch_size=4,
    epochs=epochs,
    callbacks=[checkpoint_callback,TextLogger()],
)
