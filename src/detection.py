import os
import cv2
import numpy as np
from ultralytics import YOLO
from preprocess import deskew_plate, normalize_color, reduce_glare_and_enhance

_yolo_model = None
def get_yolo_model(weights_path):
    global _yolo_model
    if _yolo_model is None:
        _yolo_model = YOLO(weights_path, verbose=False)
    return _yolo_model

def deskew_plate(plate_img):
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(gray, 50, 150)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return plate_img

    cnt = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(cnt)
    angle = rect[-1]

    if angle < -45:
        angle = 90 + angle
    elif angle > 45:
        angle = angle - 90

    (h, w) = plate_img.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    rotated = cv2.warpAffine(plate_img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    print(f"Góc xoay hiệu chỉnh (fix): {angle:.2f}°")

    if rotated.shape[0] > rotated.shape[1]:
        rotated = cv2.rotate(rotated, cv2.ROTATE_90_CLOCKWISE)
        print("Ảnh bị dọc, đã xoay ngang lại.")

    return rotated

def normalize_color(plate_img):
    b, g, r = cv2.split(plate_img)
    r = cv2.subtract(r, 30)
    merged = cv2.merge((b, g, r))

    lab = cv2.cvtColor(merged, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    enhanced = cv2.merge((l, a, b))
    result = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    return result



def reduce_glare_and_enhance(plate_img):
    hsv = cv2.cvtColor(plate_img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    glare_mask = cv2.inRange(v, 220, 255)
    v[glare_mask > 0] = 200
    hsv = cv2.merge([h, s, v])
    img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    img = cv2.bilateralFilter(img, 7, 75, 75)
    sharpen = np.array([[0, -1, 0],
                        [-1, 5, -1],
                        [0, -1, 0]])
    img = cv2.filter2D(img, -1, sharpen)
    return img

def detect_plate(input_path, weights_path, conf_thres=0.5):
    model = get_yolo_model(weights_path)

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Không tìm thấy file: {input_path}")

    ext = os.path.splitext(input_path)[-1].lower()
    os.makedirs("outputs", exist_ok=True)

    if ext in [".jpg", ".jpeg", ".png", ".bmp"]:
        img = cv2.imread(input_path)
        results = model(img, conf=conf_thres)
        bboxes = []

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                bboxes.append((x1, y1, x2, y2))

        for i, bbox in enumerate(bboxes):
            plate, _, _ = extract_plate_and_parts(img, bbox, show=True)
            if plate is not None:
                out_path = f"outputs/plate_{i+1}.jpg"
                cv2.imwrite(out_path, plate)
                print(f"Đã lưu biển số tại: {out_path}")

        return img, bboxes

    elif ext in [".mp4", ".avi", ".mov", ".mkv"]:
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError(f"Không thể mở video: {input_path}")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = model(frame, conf=conf_thres)
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    plate, _, _ = extract_plate_and_parts(frame, (x1, y1, x2, y2))
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)

            cv2.imshow("License Plate Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()
        return None, []

    else:
        raise ValueError(f"Định dạng file không hỗ trợ: {ext}")


def extract_plate_and_parts(img, bbox, show=True):
    x1, y1, x2, y2 = bbox
    plate = img[y1:y2, x1:x2]
    plate = cv2.convertScaleAbs(plate, alpha=1.0, beta=50) 

    h, w = plate.shape[:2]
    cropped_up, cropped_down = None, None

    if h / w > 0.4:  
        mid_y = y1 + (y2 - y1) // 2
        cropped_up = img[y1:mid_y, x1:x2]
        cropped_down = img[mid_y:y2, x1:x2]
    else:
        cropped_up = plate
        cropped_down = None

    plate = deskew_plate(plate)
    plate = reduce_glare_and_enhance(plate)
    plate = normalize_color(plate)

    return plate, cropped_up, cropped_down

def draw_result_on_original_image(image, bbox, plate_text):
    x1, y1, x2, y2 = bbox
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.2
    thickness = 2

    cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 255), 2)

    text_size, _ = cv2.getTextSize(plate_text, font, font_scale, thickness)
    text_x = x1
    text_y = y1 - 10 if y1 - 10 > 20 else y1 + text_size[1] + 10

    cv2.putText(image, plate_text, (text_x, text_y), font, font_scale, (0, 0, 255), thickness, cv2.LINE_AA)
    return image

def detect_plate_frame(frame, model, conf_thres=0.2):
    results = model(frame, conf=conf_thres)
    bboxes = []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            bboxes.append((x1, y1, x2, y2))
    return frame, bboxes
