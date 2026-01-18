import cv2
import numpy as np
import tensorflow as tf
from model import build_model
from dataset import num_to_char

def record_and_predict():
    print("🧠 Loading model...")
    model = build_model()
    model.load_weights('checkpoints/model_checkpoint.weights.h5')

    req_height = model.input_shape[2] 
    req_width = model.input_shape[3]  
    print(f"✅ Model Loaded. Expecting Inputs: {req_width}x{req_height}")

    # 2. RECORD VIDEO
    cap = cv2.VideoCapture(0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    save_path = 'temp_debug.avi'
    writer = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'DIVX'), 25, (width, height))
    
    print("------------------------------------------------------")
    print(f"🔴 RECORDING SESSION")
    print(f"   Say: 'BIN BLUE AT F NINE SOON'")
    print("------------------------------------------------------")
    
    for i in range(3, 0, -1):
        print(f"   Starting in {i}...")
        cv2.waitKey(1000)
        
    print("🎥 GO!")
    
    frames_recorded = 0
    while frames_recorded < 75:
        ret, frame = cap.read()
        if ret:
            writer.write(frame)
            cv2.imshow('Recording...', frame)
            cv2.waitKey(1)
            frames_recorded += 1
        else:
            break
            
    print("✅ Recording Saved.")
    writer.release()
    cap.release()
    cv2.destroyAllWindows()

    print("\nProcessing video...")
    cap = cv2.VideoCapture(save_path)
    frames = []
    
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        if len(faces) > 0:
            x,y,w,h = faces[0]
            mouth_crop = gray[int(y+h/2):y+h, x:x+w]
        else:

            h_img, w_img = gray.shape
            mouth_crop = gray[h_img//2-50:h_img//2+50, w_img//2-50:w_img//2+50]

        resized_frame = cv2.resize(mouth_crop, (req_width, req_height))
        frames.append(resized_frame)

    cap.release()

    frames = np.array(frames)
    frames = frames[:75]
    while len(frames) < 75:
        frames = np.concatenate([frames, [np.zeros((req_height, req_width))]], axis=0)

    mean = np.mean(frames)
    std = np.std(frames)
    frames = (frames - mean) / std

    input_data = np.expand_dims(frames, axis=[0, -1]).astype(np.float32)

    print("🔮 Running Inference...")
    try:

        pred = model(input_data, training=False)
        
        # Decode
        input_len = np.ones(pred.shape[0]) * 75
        decoded = tf.keras.backend.ctc_decode(pred, input_length=input_len, greedy=True)[0][0]
        output_text = tf.strings.reduce_join(num_to_char(decoded)).numpy().decode("utf-8")
        
        print("\n" + "="*40)
        print(f"🗣️  RESULT: {output_text.upper()}")
        print("="*40 + "\n")
        
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    record_and_predict()