import tensorflow as tf
import numpy as np
from jiwer import wer, cer
from dataset import load_data, num_to_char
from model import build_model

def decode_batch_predictions(pred):
    input_len = np.ones(pred.shape[0]) * 75
    results = tf.keras.backend.ctc_decode(pred, input_length=input_len, greedy=True)[0][0]
    output_text = []
    for result in results:
        result = tf.strings.reduce_join(num_to_char(result)).numpy().decode("utf-8")
        output_text.append(result)
    return output_text

def evaluate():
    model = build_model()
    model.load_weights('checkpoints/model_checkpoint.weights.h5')
    print("✅ Model loaded.")

    test_data = tf.data.Dataset.list_files('./data/s1/*.mpg').take(10)
    test_data = test_data.map(load_data).batch(1)

    total_cer = 0
    count = 0

    print("-" * 50)
    print(f"{'GROUND TRUTH':<30} | {'PREDICTION':<30}")
    print("-" * 50)

    for batch in test_data:
        video, alignment = batch
        

        preds = model(video, training=False)
        
        pred_texts = decode_batch_predictions(preds)
        
        real_text = tf.strings.reduce_join(num_to_char(alignment[0])).numpy().decode("utf-8")

        for pred in pred_texts:
            if len(pred) == 0: c_score = 1.0
            else: c_score = cer(real_text, pred)
            
            total_cer += c_score
            count += 1
            print(f"{real_text:<30} | {pred:<30}")

    print("-" * 50)
    print(f"Average CER: {total_cer / count:.2%}")
    print("-" * 50)

if __name__ == "__main__":
    evaluate()