import cv2
import face_recognition
import os
import serial
import numpy as np

# 1. إعداد الاتصال بالأردوينو (تأكد من المنفذ)
try:
    ser = serial.Serial('/dev/ttyACM0', 115200, timeout=1)
    print("تم الاتصال بالأردوينو بنجاح.")
except:
    print("تحذير: لم يتم العثور على الأردوينو. سيعمل النظام ككاشف بصري فقط.")
    ser = None

# 2. تحميل وتعلم الوجوه المعروفة
known_face_encodings = []
known_face_names = []

# مسار مجلد الوجوه المعروفة
path_to_faces = "known_faces"

print("بدء تحميل قاعدة بيانات الوجوه...")
for filename in os.listdir(path_to_faces):
    if filename.endswith(".jpg") or filename.endswith(".png"):
        # تحميل الصورة
        image = face_recognition.load_image_file(f"{path_to_faces}/{filename}")
        # استخراج التشفير البيومتري للوجه
        try:
            encoding = face_recognition.face_encodings(image)[0]
            known_face_encodings.append(encoding)
            # استخدام اسم الملف (بدون الامتداد) كاسم للشخص
            known_face_names.append(os.path.splitext(filename)[0])
            print(f"تم تحميل وجه: {os.path.splitext(filename)[0]}")
        except IndexError:
            print(f"تحذير: لم يتم العثور على وجه واضح في الملف {filename}. تم تجاهله.")

print("جاهز للرصد.")

# 3. تشغيل الكاميرا
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret: break

    # تحويل الصورة إلى RGB لأن مكتبة face_recognition تستخدمها
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # رصد الوجوه واستخراج تشفيرها في الإطار الحالي
    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    fire_status = 0 # افتراضياً لا يوجد إطلاق

    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        # مقارنة الوجه المرصود بالوجوه المعروفة
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=0.6)
        name = "Unknown"

        # استخدام الوجه صاحب أقرب مسافة
        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
        best_match_index = np.argmin(face_distances)
        
        if matches[best_match_index]:
            name = known_face_names[best_match_index]

        # رسم مربع حول الوجه والاسم
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # منطق التوجيه والإطلاق (فقط للوجوه المعروفة)
        if name != "Unknown":
            # حساب مركز الوجه
            face_center_x = (left + right) // 2
            face_center_y = (top + bottom) // 2
            
            # حساب الانحراف عن مركز الكاميرا (بافتراض أبعاد 640x480)
            error_x = face_center_x - 320
            error_y = face_center_y - 240

            # منطق الإطلاق: إذا كان الوجه المعروف قريباً جداً من المركز
            if abs(error_x) < 30 and abs(error_y) < 30:
                fire_status = 1
            
            # إرسال البيانات للأردوينو
            if ser:
                command = f"X{error_x}Y{error_y}F{fire_status}\n"
                ser.write(command.encode())
            
            # رسم مؤشر التصويب
            color = (0, 0, 255) if fire_status == 1 else (0, 255, 0)
            cv2.circle(frame, (face_center_x, face_center_y), 10, color, -1)

    cv2.imshow("Security Research - Face Recognition Test", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
if ser: ser.close()
cv2.destroyAllWindows()
