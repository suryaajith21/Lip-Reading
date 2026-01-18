import os
import cv2
import tensorflow as tf
import numpy as np
from typing import List

vocab = [x for x in "abcdefghijklmnopqrstuvwxyz'?!123456789 "]
char_to_num = tf.keras.layers.StringLookup(vocabulary=vocab, oov_token="")
num_to_char = tf.keras.layers.StringLookup(
    vocabulary=char_to_num.get_vocabulary(), oov_token="", invert=True
)

def load_video(path: str) -> np.ndarray:
    """Reads video, converts to grayscale, crops mouth region, and normalizes."""
    if isinstance(path, bytes):
        path = path.decode('utf-8')
        
    cap = cv2.VideoCapture(path)
    frames = []
    for _ in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (360, 288))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frames.append(frame[190:236, 80:220]) 
    cap.release()

    frames = np.array(frames)
    if len(frames) < 75:

        padding = np.zeros((75 - len(frames), 46, 140))
        frames = np.concatenate((frames, padding), axis=0)
    else:

        frames = frames[:75]

    mean = np.mean(frames)
    std = np.std(frames)
    if std == 0:
        return (frames - mean).astype(np.float32)
    return ((frames - mean) / std).astype(np.float32)

def load_alignments(path: str) -> np.ndarray:
    """Reads alignment file and returns tokenized indices."""
    if isinstance(path, bytes):
        path = path.decode('utf-8')
        
    with open(path, 'r') as f:
        lines = f.readlines()
    tokens = []
    for line in lines:
        line = line.split()
        if line[2] != 'sil':
            tokens = [*tokens, ' ', line[2]]

    str_tokens = tf.strings.unicode_split(tokens, input_encoding='UTF-8').numpy()
    

    flat_tokens = [char.decode('utf-8') for sublist in str_tokens for char in sublist]

    return char_to_num(flat_tokens)[1:].numpy()

def load_data_internal(path):
    """Internal python function to be wrapped by tf.py_function."""
    path = path.numpy().decode('utf-8')
    file_name = path.split(os.sep)[-1].split('.')[0]
    video_path = os.path.join('data', 's1', f'{file_name}.mpg')
    alignment_path = os.path.join('data', 'alignments', 's1', f'{file_name}.align')
    
    frames = load_video(video_path)
    alignments = load_alignments(alignment_path)
    frames = np.expand_dims(frames, axis=-1)
    
    return frames, alignments

def load_data(path):
    """TensorFlow wrapper that calls the python logic."""
    frames, alignments = tf.py_function(
        func=load_data_internal, 
        inp=[path], 
        Tout=(tf.float32, tf.int64)
    )
    
    frames.set_shape((75, 46, 140, 1))
    alignments.set_shape((None,))
    
    return frames, alignments