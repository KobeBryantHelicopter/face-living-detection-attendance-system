# liveness_methods.py

import cv2
import base64
import requests
import json
import os
import numpy as np
import torch
from src.anti_spoof_predict import AntiSpoofPredict  # 确保路径正确
from torchvision import transforms

# 百度接口密钥（仅当使用 SaaS API）
API_KEY = 'FOj1KgCY7a14EVlfwkWAMMJW'
SECRET_KEY = 'JtgkgaT1YIpEqUPtQlQVwNNxBGSsIgb5'

model_path = "./2.7_80x80_MiniFASNetV2.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 实例化模型（Silent-Face-Anti-Spoofing）
model = AntiSpoofPredict(device)  # 注意：不要调用 .load_model（该方法不存在）

# -----------------------------------------
# 获取百度 Access Token
# -----------------------------------------
def get_baidu_access_token():
    url = f"https://aip.baidubce.com/oauth/2.0/token"
    params = {
        'grant_type': 'client_credentials',
        'client_id': API_KEY,
        'client_secret': SECRET_KEY
    }
    res = requests.get(url, params=params)
    return res.json().get("access_token", None)

# -----------------------------------------
# 活体检测主函数
# -----------------------------------------
def detect_liveness(image, method):
    if method == "api":
        # ---------- 使用百度API ----------
        access_token = get_baidu_access_token()
        if not access_token:
            print("获取 AccessToken 失败")
            return False

        _, buffer = cv2.imencode('.jpg', image)
        img_b64 = base64.b64encode(buffer).decode('utf-8')

        request_url = f"https://aip.baidubce.com/rest/2.0/face/v3/faceverify?access_token={access_token}"
        headers = {"Content-Type": "application/json"}
        body = json.dumps([{
            "image": img_b64,
            "image_type": "BASE64",
            "face_field": "quality",
            "liveness_control": "HIGH"
        }])

        response = requests.post(request_url, data=body, headers=headers)
        result = response.json()
        print("百度API返回：", json.dumps(result, indent=2, ensure_ascii=False))

        if result.get("error_code") != 0:
            print(f"❌ 百度接口错误: {result.get('error_msg')}")
            return False

        face_list = result.get("result", {}).get("face_list", [])
        if not face_list:
            print("❌ 百度未检测到人脸")
            return False

        face = face_list[0]
        blur = face["quality"].get("blur", 1)
        complete = face["quality"].get("completeness", 0)
        
        print(f"✔️ 模糊度: {blur}, 完整度: {complete}")
        #return blur < 0.7 and complete == 1
        live_score = face.get("liveness", {}).get("livemapscore", 0)
        return live_score > 0.9
       

    elif method == "model":
        # ---------- 使用本地模型 ----------
        height, width = image.shape[:2]
        image_bbox = [0, 0, width, height]
        resized_img = cv2.resize(image, (80, 80)) 
        prediction = model.predict(resized_img, model_path)
        # if isinstance(prediction, (np.ndarray, torch.Tensor)):
        #     prediction = prediction.item()
        print("[DEBUG] prediction:", prediction)

        # 4. 取第二个类别概率（活体）
        live_prob = prediction[0, 1]

        threshold = 0.5  # 阈值可调
        is_live = live_prob > threshold

        print(f"[INFO] 活体概率: {live_prob:.4f}, 阈值: {threshold}, 判定活体: {is_live}")
        return is_live

        # prediction 为 1 表示真实人脸，0 表示攻击
        #return prediction == 1

    elif method == "custom":
        # 灰度图像
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # 1. 模糊度检测
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()

        # 2. 边缘密度（Canny）
        edges = cv2.Canny(gray, 100, 200)
        edge_density = np.sum(edges > 0) / edges.size

        # 3. 锐度评分（Sobel）
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1)
        sharpness = np.mean(np.abs(sobelx) + np.abs(sobely))

        # 4. 平均亮度
        brightness = np.mean(gray)

        # 5. 中心区域 vs 全图亮度比（防照片/屏幕伪造）
        h, w = gray.shape
        center = gray[h//3:2*h//3, w//3:2*w//3]
        center_mean = np.mean(center)
        contrast_ratio = center_mean / brightness if brightness > 0 else 1.0

        # 打印调试信息
        print(f"[Custom] 模糊度: {blur_score:.2f}, 边缘密度: {edge_density:.4f}")
        print(f"[Custom] 锐度: {sharpness:.2f}, 平均亮度: {brightness:.2f}, 亮度比: {contrast_ratio:.2f}")

        # 活体判断条件（经验值可微调）
        if (
            blur_score > 50 and
            edge_density > 0.01 and
            sharpness > 15 and
            60 < brightness < 200 and
            contrast_ratio < 0.8
        ):
            return True
        else:
            return False
