import numpy as np
import cv2

# รายการของคลาสที่โมเดลสามารถตรวจจับได้
CLASSES = ["BACKGROUND", "AEROPLANE", "BICYCLE", "BIRD", "BOAT",
           "BOTTLE", "BUS", "CAR", "CAT", "CHAIR", "COW", "DININGTABLE",
           "DOG", "HORSE", "MOTORBIKE", "PERSON", "POTTEDPLANT", "SHEEP",
           "SOFA", "TRAIN", "TVMONITOR"]

# สร้างสีสุ่มสำหรับแต่ละคลาส
COLORS = np.random.uniform(0, 255, size=(len(CLASSES), 3))

# โหลดโมเดลที่ผ่านการฝึกมาแล้ว
net = cv2.dnn.readNetFromCaffe("MobileNetSSD.prototxt", "MobileNetSSD.caffemodel")

# เปิดกล้องเว็บแคม
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ข้อผิดพลาด: ไม่สามารถเปิดกล้องเว็บแคมได้.")
    exit()

# กำหนดขนาดใหม่ที่ต้องการสำหรับวิดีโอ
resize_width = 800
resize_height = 600

while True:
    ret, frame = cap.read()
    if not ret:
        print("ข้อผิดพลาด: ไม่สามารถดึงเฟรมได้.")
        break

    # ปรับขนาดของเฟรม
    frame = cv2.resize(frame, (resize_width, resize_height))

    # พลิกเฟรมในแนวนอน (mirror effect)
    frame = cv2.flip(frame, 1)  # 1 หมายถึงการพลิกในแนวนอน

    (h, w) = frame.shape[:2]
    # เตรียมข้อมูลภาพให้เหมาะสมกับโมเดล
    blob = cv2.dnn.blobFromImage(frame, 0.007843, (300, 300), 127.5)
    net.setInput(blob)
    detections = net.forward()

    # วนลูปตรวจจับวัตถุ
    for i in np.arange(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.5:
            class_index = int(detections[0, 0, i, 1])
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")
            label = "{} [{:.2f}%]".format(CLASSES[class_index], confidence * 100)
            cv2.rectangle(frame, (startX, startY), (endX, endY), COLORS[class_index], 2)
            cv2.rectangle(frame, (startX, startY - 30), (endX, startY), COLORS[class_index], cv2.FILLED)
            y = startY - 15 if startY - 15 > 15 else startY + 15
            cv2.putText(frame, label, (startX + 20, y + 5), cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)

    # แสดงภาพที่ตรวจจับได้
    cv2.imshow("Frame", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ปิดกล้องและหน้าต่าง
cap.release()
cv2.destroyAllWindows()
