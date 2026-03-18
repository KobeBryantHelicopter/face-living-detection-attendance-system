from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import cv2
import numpy as np
import base64
from datetime import datetime
import csv
import os

from face_recognition_utils import recognize_face
from liveness_methods import detect_liveness

app = Flask(__name__)
CORS(app)  # 允许跨域请求

RECORD_FILE = 'records.csv'

# 初始化打卡记录文件（若不存在）
if not os.path.exists(RECORD_FILE):
    with open(RECORD_FILE, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['姓名', '打卡时间', '活体方式'])

# 读取已有记录（用于判断是否已打卡）
def has_already_checked_in(name):
    if not os.path.exists(RECORD_FILE):
        return False
    with open(RECORD_FILE, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        #next(reader)  # 跳过表头
        for row in reader:
            if row and row[0] == name:
                return True
    return False

@app.route('/attendance', methods=['POST'])
def attendance():
    try:
        data = request.get_json()
        img_data = data['image']
        method = data['method']

        # 解析 base64 图像数据
        header, encoded = img_data.split(",", 1)
        image_bytes = base64.b64decode(encoded)
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # Step 1: 活体检测
        is_live = detect_liveness(image, method)
        if not is_live:
            return jsonify({"status": "fail", "message": "活体检测未通过，请勿使用照片或视频"})

        # Step 2: 人脸识别
        name, score = recognize_face(image)
        if not name:
            return jsonify({"status": "unmatched", "message": "未识别到人脸或未匹配人脸库"})


        # Step 3: 检查是否已打卡
        if has_already_checked_in(name):
            return jsonify({"status": "duplicate", "message": f"{name} 已打卡 (相似度：{score:.1f}%)"})

        # Step 4: 记录打卡
        now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        with open(RECORD_FILE, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([name, now, method])

        return jsonify({"status": "success", "message": f"{name} 考勤成功！相似度：{score:.1f}%，打卡时间：{now}"})

    except Exception as e:
        print("[ERROR]", e)
        return jsonify({"status": "fail", "message": f"识别失败：{str(e)}"}), 500

@app.route('/export', methods=['GET'])
def export_records():
    try:
        return send_file(RECORD_FILE, mimetype='text/csv', as_attachment=True, download_name='attendance_records.csv')
    except Exception as e:
        return f"导出失败：{str(e)}", 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)