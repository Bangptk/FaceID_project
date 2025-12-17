import cv2
import pickle
import numpy as np
from flask import Flask, render_template, Response

app = Flask(__name__)

# Load bộ lọc nhận diện khuôn mặt của OpenCV
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Load "bộ não" KNN đã huấn luyện
try:
    with open("models/trained_knn_model.clf", "rb") as f:
        knn_clf = pickle.load(f)
    print("--- Đã tải thành công file Model KNN! ---")
except Exception as e:
    print(f"Lỗi không tải được model: {e}")
    knn_clf = None

def gen_frames():
    cap = cv2.VideoCapture(0) # Mở Webcam
    while True:
        success, frame = cap.read()
        if not success:
            break
        
        # Chuyển ảnh sang màu xám để nhận diện nhanh hơn
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        for (x, y, w, h) in faces:
            # Cắt khuôn mặt và chuẩn hóa kích thước về 64x64 (giống lúc train)
            roi_face = cv2.resize(gray[y:y+h, x:x+w], (64, 64)).flatten()
            
            # Dự đoán tên bằng KNN
            if knn_clf:
                name = knn_clf.predict([roi_face])[0]
            else:
                name = "Unknown"
            
            # Vẽ khung xanh và hiện tên sinh viên
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # Trả kết quả về trình duyệt
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(debug=True)