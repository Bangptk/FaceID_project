import cv2
import os
import pickle
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

def train():
    X, y = [], []
    datapath = "data"
    
    # Sử dụng bộ lọc có sẵn của OpenCV để tìm mặt
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    print("--- BẮT ĐẦU HUẤN LUYỆN ---")
    for person_name in os.listdir(datapath):
        person_dir = os.path.join(datapath, person_name)
        if not os.path.isdir(person_dir): continue
        
        print(f"Đang học mặt của: {person_name}")
        for img_name in os.listdir(person_dir):
            img = cv2.imread(os.path.join(person_dir, img_name))
            if img is None: continue
            
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            
            for (x, y_pos, w, h) in faces:
                # Cắt khuôn mặt và resize về 64x64 để làm vector đặc trưng
                roi_face = cv2.resize(gray[y_pos:y_pos+h, x:x+w], (64, 64))
                X.append(roi_face.flatten())
                y.append(person_name)

    if len(X) > 0:
        knn = KNeighborsClassifier(n_neighbors=3, weights='distance')
        knn.fit(X, y)
        if not os.path.exists("models"): os.makedirs("models")
        with open("models/trained_knn_model.clf", "wb") as f:
            pickle.dump(knn, f)
        print("--- THÀNH CÔNG! ĐÃ CÓ FILE MODEL ---")
    else:
        print("Không tìm thấy mặt trong ảnh ở thư mục data.")

if __name__ == "__main__":
    train()