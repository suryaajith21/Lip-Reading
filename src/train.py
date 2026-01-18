import os
import tensorflow as tf
from dataset import load_data
from model import build_model

print("Visible Devices:", tf.config.list_physical_devices())

def CTCLoss(y_true, y_pred):
    batch_len = tf.cast(tf.shape(y_true)[0], dtype="int64")
    input_length = tf.cast(tf.shape(y_pred)[1], dtype="int64")
    label_length = tf.cast(tf.shape(y_true)[1], dtype="int64")

    input_length = input_length * tf.ones(shape=(batch_len, 1), dtype="int64")
    label_length = label_length * tf.ones(shape=(batch_len, 1), dtype="int64")

    loss = tf.keras.backend.ctc_batch_cost(y_true, y_pred, input_length, label_length)
    return loss

# def train():
#     if not os.path.exists('checkpoints'):
#         os.makedirs('checkpoints')

#     # Data Pipeline Optimization
#     train_data = tf.data.Dataset.list_files('./data/s1/*.mpg')
#     train_data = train_data.shuffle(500)
    
#     # Keep parallel calls - this helps CPU training significantly
#     train_data = train_data.map(load_data, num_parallel_calls=tf.data.AUTOTUNE)
    
#     # Batch size 2 is safer for CPU to avoid OOM
#     train_data = train_data.padded_batch(2, padded_shapes=([75,46,140,1], [40]))
#     train_data = train_data.prefetch(tf.data.AUTOTUNE)

#     model = build_model()
    
#     optimizer = tf.keras.optimizers.Adam(learning_rate=0.0001)
    
#     model.compile(optimizer=optimizer, loss=CTCLoss)

#     checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
#         filepath='checkpoints/model_checkpoint.weights.h5',
#         save_weights_only=True,
#         monitor='loss',
#         mode='min',
#         save_best_only=True,
#         verbose=1
#     )

#     history = model.fit(
#         train_data, 
#         epochs=100, 
#         callbacks=[checkpoint_cb]
#     )

#     model.save_weights('checkpoints/final_weights.weights.h5')

def train():
    if not os.path.exists('checkpoints'):
        os.makedirs('checkpoints')

    train_data = tf.data.Dataset.list_files('./data/s1/*.mpg')
    train_data = train_data.shuffle(500)
    train_data = train_data.map(load_data, num_parallel_calls=tf.data.AUTOTUNE)
    train_data = train_data.padded_batch(2, padded_shapes=([75,46,140,1], [40]))
    train_data = train_data.prefetch(tf.data.AUTOTUNE)

    model = build_model()
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.0001)
    model.compile(optimizer=optimizer, loss=CTCLoss)


    checkpoint_path = 'checkpoints/model_checkpoint.weights.h5'
    if os.path.exists(checkpoint_path):
        print(f"🔄 Found checkpoint at {checkpoint_path}. Loading weights to resume...")
        try:
            model.load_weights(checkpoint_path)
            print("✅ Weights loaded successfully. Resuming training.")
        except Exception as e:
            print(f"⚠️ Error loading weights: {e}. Starting fresh.")
    else:
        print("🆕 No checkpoint found. Starting fresh training.")


    checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_path,
        save_weights_only=True,
        monitor='loss',
        mode='min',
        save_best_only=True,
        verbose=1
    )


    history = model.fit(
        train_data, 
        epochs=100, 
        callbacks=[checkpoint_cb]
    )

    model.save_weights('checkpoints/final_weights.weights.h5')

if __name__ == "__main__":
    train()