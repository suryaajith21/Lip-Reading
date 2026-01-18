import cv2
import numpy as np
import tensorflow as tf
from model import build_model
from dataset import num_to_char

# --- CONFIG ---
PREDICT_EVERY_N_FRAMES = 10
WINDOW_SIZE = 75

def load_trained_model():
    model = build_model()
    try:
        model.load_weights('checkpoints/model_checkpoint.weights.h5')
        print("✅ Model weights loaded.")
    except Exception as e:
        print(f"⚠️ Error: {e}")
    return model

def decode_prediction(pred):
    input_len = np.ones(pred.shape[0]) * 75
    results = tf.keras.backend.ctc_decode(pred, input_length=input_len, greedy=True)[0][0]
    output_text = tf.strings.reduce_join(num_to_char(results)).numpy().decode("utf-8")
    return output_text

def run():
    model = load_trained_model()
    cap = cv2.VideoCapture(0)

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    frame_buffer = []
    current_prediction = "Waiting for buffer..."
    frame_count = 0
    
    print("🎥 Camera On. Auto-detecting face...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        mouth_roi = None

        for (x, y, w, h) in faces:

            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

            mouth_y = int(y + h * 0.5)
            mouth_h = int(h * 0.5)
            mouth_x = int(x + w * 0.15)
            mouth_w = int(w * 0.7)

            try:
                crop = gray[mouth_y:mouth_y+mouth_h, mouth_x:mouth_x+mouth_w]
                mouth_roi = cv2.resize(crop, (140, 46))
                
                cv2.rectangle(frame, (mouth_x, mouth_y), (mouth_x+mouth_w, mouth_y+mouth_h), (0, 255, 0), 2)
            except:
                continue 

            break 

        if mouth_roi is not None:
            frame_buffer.append(mouth_roi)
        else:

            cv2.putText(frame, "NO FACE DETECTED", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        if len(frame_buffer) > WINDOW_SIZE:
            frame_buffer.pop(0)
            
 
        frame_count += 1
        if len(frame_buffer) == WINDOW_SIZE and frame_count % PREDICT_EVERY_N_FRAMES == 0:
 
            frames = np.array(frame_buffer)

            mean = np.mean(frames)
            std = np.std(frames)
            if std != 0:
                frames = (frames - mean) / std

            input_data = np.expand_dims(frames, axis=[0, -1]).astype(np.float32)

            pred = model(input_data, training=False)
            current_prediction = decode_prediction(pred)

        h_frame, w_frame, _ = frame.shape
        cv2.rectangle(frame, (0, h_frame-60), (w_frame, h_frame), (0,0,0), -1) 
        cv2.putText(frame, f"Pred: {current_prediction}", (20, h_frame-20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        

        if mouth_roi is not None:
            cv2.imshow('Model Input (Mouth)', mouth_roi)

        cv2.imshow('LipNet Real-Time', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run()