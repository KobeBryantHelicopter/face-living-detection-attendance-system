import face_recognition
import os
import cv2

# 全局变量
known_encodings = []
known_names = []

def load_known_faces():
    """
    从 known_faces 文件夹加载已知人脸
    """
    global known_encodings, known_names
    path = 'known_faces'
    if not os.path.exists(path):
        print(f"[ERROR] 文件夹 '{path}' 不存在")
        return

    for filename in os.listdir(path):
        if filename.endswith('.jpg') or filename.endswith('.png'):
            filepath = os.path.join(path, filename)
            print(f"[INFO] 加载人脸图像: {filepath}")
            img = face_recognition.load_image_file(filepath)
            encodings = face_recognition.face_encodings(img)
            if encodings:
                known_encodings.append(encodings[0])
                known_names.append(os.path.splitext(filename)[0])
            else:
                print(f"[WARNING] 未检测到人脸: {filename}")

    print(f"[INFO] 已加载 {len(known_encodings)} 张人脸")

# 初始化加载人脸库
load_known_faces()

def recognize_face(image, threshold=0.48):
    """
    输入BGR图像，返回（匹配人名, 相似度分数）或 (None, None)
    """
    rgb_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    encodings = face_recognition.face_encodings(rgb_img)

    if not encodings:
        print("[INFO] 没有检测到人脸")
        return None, None

    for face_encoding in encodings:
        distances = face_recognition.face_distance(known_encodings, face_encoding)
        min_distance = min(distances)
        best_index = distances.tolist().index(min_distance)

        print(f"[INFO] 最小距离: {min_distance:.4f}")
        if min_distance < threshold:
            matched_name = known_names[best_index]
            print(f"[INFO] 识别成功: {matched_name} (距离: {min_distance:.3f})")

            similarity_percent = (1 - min_distance) * 100

            return matched_name, similarity_percent
        else:
            print(f"[INFO] 未找到匹配 (最小距离 {min_distance:.3f})")
            return None, None

    return None, None
