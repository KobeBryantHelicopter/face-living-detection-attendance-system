实验所用环境python3.8.12,使用的浏览器为chrome，使用edge不行。
实验所用的活体检测方案分别为百度的活体检测API（https://ai.baidu.com/tech/face）、小视科技的静默活体检测模型
（https://github.com/minivision-ai/Silent-Face-Anti-Spoofing）和自定义模型
实验所用的人脸识别模型为Dlib 的深度学习人脸识别模型

实验执行命令：
python -m http.server 8000 
python app.py

chrome浏览器访问：
http://localhost:8000/index.html

界面中可以选择三种活体检测方案，
如果是第一次打卡就会在下方识别记录中显示：【时间】{name} 考勤成功！相似度：{score}%，打卡时间：{now}；
后续重复打卡会显示：【时间】{name} 已打卡 (相似度：{score}%)
前端可以显示所拍摄的图像
点击【拍照考勤】可以执行打卡
点击【导出记录】可以导出records.csv
点击【清空记录】可以清空前端显示的打卡信息


index.html：前端界面
known_faces：数据库中用于人脸识别的图片
app.py：启动服务器、定义接口、处理逻辑
liveness_methods.py：实现三种活体检测方式
face_recognition_utils.py：加载人脸库 + 实现识别函数
records.csv：存储打卡记录的数据文件，只会记录首次打卡的记录，记录首次打卡的姓名、时间以及活体检测方式
src、resources、Silent-Face-Anti-Spoofing-master、anti_spoof_predict.py：小视科技的静默活体检测模型
2.7_80x80_MiniFASNetV2.pth：静默活体检测的预训练模型


