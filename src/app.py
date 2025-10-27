import os
import cv2
import yaml
import base64
import torch
import tempfile
import time
import numpy as np
import torch.nn.functional as F
from PIL import Image
from flask import Flask, request, jsonify, render_template, Response, send_file
from torchvision import transforms as T
from detection import (
    get_yolo_model, draw_result_on_original_image,
    extract_plate_and_parts, deskew_plate, detect_plate,
    detect_plate_frame, normalize_color, reduce_glare_and_enhance
)
from crnn import CRNN, BeamSearchDecoder

# ---------------------- FLASK APP ----------------------
app = Flask(__name__)

# ---------------------- CONFIG ----------------------
def load_config(path="D:\\LAB\\Plate\\src\\config.yaml"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Không tìm thấy file config: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

cfg = load_config()
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------- MODEL LOADING ----------------------
def load_crnn_model(weights_path, device='cpu'):
    charset = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    num_class = len(charset) + 1
    model = CRNN(1, 32, 100, num_class, 64, 256, leaky_relu=False)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device).eval()
    return model, charset

yolo_model = get_yolo_model(cfg["paths"]["yolo_weights"])
ocr_model, charset = load_crnn_model(cfg["paths"]["crnn_weights"], device)

# ---------------------- HELPER: OCR ----------------------
def read_plate_text_crnn(model, plate_img, charset, beam_size=10, device='cpu', max_len=12):
    if plate_img is None or plate_img.size == 0:
        return "", 0.0

    transform = T.Compose([
        T.Grayscale(num_output_channels=1),
        T.Resize((32, 100)),
        T.ToTensor(),
        T.Normalize((0.5,), (0.5,))
    ])

    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    pil_img = Image.fromarray(gray)
    img_tensor = transform(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(img_tensor)
        log_probs = F.log_softmax(logits, dim=2)
        probs = torch.exp(log_probs)
        conf = probs.mean().item()
        log_probs_np = log_probs.permute(1, 0, 2).cpu().numpy()
        decoder = BeamSearchDecoder(beam_size=beam_size, blank=0)
        label_map = {i+1: c for i, c in enumerate(charset)}
        best_seq = decoder.beam_search_decode(log_probs_np[0])
        text = ''.join([label_map.get(int(i), '') for i in best_seq if int(i) != 0])

    return text.upper()[:max_len], conf

# ---------------------- PIPELINE ----------------------
def recognize_from_frame(frame, yolo_model, crnn_model, cfg, charset, device):
    try:
        _, bboxes = detect_plate_frame(frame, yolo_model)
        if not bboxes:
            return frame, "", 0.0

        result_img = frame.copy()
        plate_texts = []
        confs = []

        for bbox in bboxes:
            plate, top, bottom = extract_plate_and_parts(frame, bbox, show=False)
            if plate is None or plate.size == 0:
                continue

            # Preprocess plate
            plate = deskew_plate(plate)
            plate = normalize_color(plate)
            plate = reduce_glare_and_enhance(plate)

            if top is not None and bottom is not None:
                top_text, top_conf = read_plate_text_crnn(crnn_model, top,
                                                          charset, cfg["ocr"]["beam_size"],
                                                          device, cfg["ocr"]["max_len"])
                bottom_text, bottom_conf = read_plate_text_crnn(crnn_model, bottom,
                                                                charset, cfg["ocr"]["beam_size"],
                                                                device, cfg["ocr"]["max_len"])
                plate_text = f"{top_text}-{bottom_text}"
                conf = (top_conf + bottom_conf) / 2
            else:
                plate_text, conf = read_plate_text_crnn(crnn_model, plate,
                                                        charset, cfg["ocr"]["beam_size"],
                                                        device, cfg["ocr"]["max_len"])

            plate_texts.append(plate_text)
            confs.append(conf)
            result_img = draw_result_on_original_image(result_img, bbox, plate_text)

        final_text = plate_texts[0] if plate_texts else ""
        final_conf = confs[0] if confs else 0.0
        return result_img, final_text, final_conf

    except Exception as e:
        print(f"Lỗi recognize_from_frame: {e}")
        return frame, "", 0.0

# ---------------------- ROUTES ----------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        if not data or "image" not in data:
            return jsonify({"error": "Thiếu dữ liệu ảnh base64"}), 400

        img_b64 = data["image"]
        img_bytes = base64.b64decode(img_b64)
        img_array = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if img is None:
            return jsonify({"error": "Không thể giải mã ảnh"}), 400

        result_img, plate_text, conf = recognize_from_frame(img, yolo_model, ocr_model, cfg, charset, device)

        _, buffer = cv2.imencode(".jpg", result_img)
        annotated_b64 = base64.b64encode(buffer).decode("utf-8")

        return jsonify({"plate": plate_text, "confidence": float(conf), "annotated": annotated_b64})
    except Exception as e:
        return jsonify({"error": f"Lỗi xử lý: {str(e)}"}), 500
    
@app.route("/predict_video", methods=["POST"])
def predict_video():
    if "file" not in request.files:
        return jsonify({"error": "Thiếu file video"}), 400

    file = request.files["file"]
    temp_path = "temp_video.mp4"
    file.save(temp_path)

    cap = cv2.VideoCapture(temp_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25  # fallback

    results = []
    frame_num = 0
    process_every_n_frame = max(1, int(fps // 2))  # xử lý ~2 frame/giây

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_num += 1

        # Chỉ xử lý 1 frame mỗi n frame
        if frame_num % process_every_n_frame != 0:
            continue

        timestamp = frame_num / fps

        try:
            # Nhận dạng biển số
            result_img, plate_text, conf = recognize_from_frame(
                frame, yolo_model, ocr_model, cfg, charset, device
            )
        except Exception as e:
            print(f"Error processing frame {frame_num}: {e}")
            continue

        # Encode frame annotated ra base64
        _, buffer = cv2.imencode(".jpg", result_img)
        frame_b64 = base64.b64encode(buffer).decode("utf-8")

        results.append({
            "frame": frame_b64,
            "plate": plate_text if plate_text else "--",
            "confidence": float(conf) if conf else 0.0,
            "timestamp": round(timestamp, 2)
        })

    cap.release()

    return jsonify({"results": results})

@app.route("/predict_frame", methods=["POST"])
def predict_frame():
    try:
        # 📸 Lấy frame từ FormData
        if "frame" not in request.files:
            return jsonify({"error": "No frame uploaded"}), 400

        file = request.files["frame"]
        img_bytes = file.read()
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"error": "Cannot decode frame"}), 400

        # 🧠 Nhận diện + đọc biển số (⚠️ sửa ở đây: dùng ocr_model, không phải load_crnn_model)
        annotated_img, plate_text, conf = recognize_from_frame(
            frame, yolo_model, ocr_model, cfg, charset, device
        )

        # ✂️ Giới hạn số ký tự hợp lệ cho biển số (VD: chỉ cho phép 10 ký tự)
        max_chars = 10
        plate_text = ''.join(c for c in plate_text.upper() if c.isalnum() or c == '-')[:max_chars]

        # ✅ Vẽ overlay text lên góc ảnh (nếu chưa vẽ trong recognize_from_frame)
        if plate_text:
            cv2.putText(
                annotated_img,
                plate_text,
                (30, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.8,
                (0, 0, 255),
                4,
                cv2.LINE_AA
            )

        # 🖼️ Encode annotated frame để trả về client
        _, buffer = cv2.imencode(".jpg", annotated_img)
        annotated_b64 = base64.b64encode(buffer).decode("utf-8")

        return jsonify({
            "plate": plate_text,
            "confidence": round(float(conf), 3),
            "annotated": annotated_b64
        })

    except Exception as e:
        print("❌ Lỗi xử lý frame:", e)
        return jsonify({"error": str(e)}), 500



if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    print(f"Server đang chạy tại: http://127.0.0.1:{port}")
    app.run(host="0.0.0.0", port=port, debug=True)