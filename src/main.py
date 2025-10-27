import os
import cv2
import torch
import yaml
import torch.nn.functional as F
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from detection import detect_plate, extract_plate_and_parts, draw_result_on_original_image, get_yolo_model, detect_plate_frame
from crnn import CRNN
from crnn import BeamSearchDecoder
from collections import Counter
from utils import save_cropped_parts
from PIL import Image
import torchvision.transforms as T

def load_config(path="config.yaml"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Không tìm thấy file config: {path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg

def is_blurry(image, thresh):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    fm = cv2.Laplacian(gray, cv2.CV_64F).var()
    return fm < thresh

def load_crnn_model(weights_path, device='cpu'):
    charset = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    num_class = len(charset) + 1  
    model = CRNN(
        img_channel=1,
        img_height=32,
        img_width=100,
        num_class=num_class,
        map_to_seq_hidden=64,
        rnn_hidden=256,
        leaky_relu=False
    )
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()
    return model, charset

def read_plate_text_crnn(model, plate_img, beam_size=10, max_len=12, only_digits=False, device='cpu', charset=None):
    if plate_img is None or getattr(plate_img, "size", 0) == 0:
        print("Error: Plate image is None or empty")
        return ""

    if charset is None:
        charset = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"

    transform = T.Compose([
        T.Grayscale(num_output_channels=1),
        T.Resize((32, 100)),
        T.ToTensor(),
        T.Normalize((0.5,), (0.5,))
    ])

    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    gray = cv2.convertScaleAbs(gray, alpha=1.5, beta=20)
    pil_img = Image.fromarray(gray)
    img_tensor = transform(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits_tensor = model(img_tensor)
        log_probs = F.log_softmax(logits_tensor, dim=2)
        log_probs_np = log_probs.permute(1, 0, 2).cpu().numpy()
        greedy_idx = torch.argmax(log_probs, dim=2).permute(1, 0).cpu().numpy()

    decoder = BeamSearchDecoder(beam_size=beam_size, blank=0)
    label_map = {i+1: c for i, c in enumerate(charset)}

    beam_result = None
    greedy_result = None

    for b in range(log_probs_np.shape[0]):
        best_seq = decoder.beam_search_decode(log_probs_np[b])
        beam_text = ''.join([label_map.get(int(i), '') for i in best_seq if int(i) != 0])
        seq = greedy_idx[b].tolist()
        prev = None
        out = []
        for p in seq:
            if p != prev and p != 0:
                out.append(p)
            prev = p
        greedy_text = ''.join([label_map.get(int(i), '') for i in out])

        beam_result = beam_text
        greedy_result = greedy_text

    final = beam_result if beam_result else greedy_result if greedy_result else ""

    if only_digits:
        final = ''.join([c for c in final if c.isdigit()])
    else:
        final = ''.join([c for c in final.upper() if c.isalnum() and c in "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"])

    return final[:max_len]
"""
def main():
    cfg = load_config("src\config.yaml")
    paths = cfg["paths"]
    detection_cfg = cfg["detection"]
    ocr_cfg = cfg["ocr"]
    preprocess_cfg = cfg["preprocess"]

    input_path   = paths["input_path"]
    yolo_weights = paths["yolo_weights"]
    crnn_weights = paths["crnn_weights"]
    save_dir     = paths["save_dir"]
    os.makedirs(save_dir, exist_ok=True)

    device = torch.device(detection_cfg["device"] if torch.cuda.is_available() else "cpu")
    yolo_model = get_yolo_model(yolo_weights)
    crnn_model, charset = load_crnn_model(crnn_weights, device)

    ext = os.path.splitext(input_path)[-1].lower()
    if ext in [".jpg", ".jpeg", ".png", ".bmp"]:
        img, bboxes = detect_plate(input_path, yolo_weights)

        for i, bbox in enumerate(bboxes, start=1):
            plate, top, bottom = extract_plate_and_parts(img, bbox, show=False)
            save_cropped_parts(top, bottom, save_dir, f"plate_{i}")

            if top is not None and bottom is not None:
                top_text = read_plate_text_crnn(crnn_model, top,
                                                beam_size=ocr_cfg["beam_size"],
                                                max_len=ocr_cfg["max_len"],
                                                only_digits=ocr_cfg["only_digits"],
                                                device=device, charset=charset)
                bottom_text = read_plate_text_crnn(crnn_model, bottom,
                                                   beam_size=ocr_cfg["beam_size"],
                                                   max_len=ocr_cfg["max_len"],
                                                   only_digits=ocr_cfg["only_digits"],
                                                   device=device, charset=charset)
                plate_text = f"{top_text}-{bottom_text}"
            else:
                plate_text = read_plate_text_crnn(crnn_model, plate,
                                                  beam_size=ocr_cfg["beam_size"],
                                                  max_len=ocr_cfg["max_len"],
                                                  only_digits=ocr_cfg["only_digits"],
                                                  device=device, charset=charset)

            print(f"Biển số nhận dạng: {plate_text}")

            img_result = draw_result_on_original_image(img.copy(), bbox, plate_text)
            save_path = os.path.join(save_dir, f"result_{i}.jpg")
            cv2.imwrite(save_path, img_result)

            cv2.imshow("License Plate Detection", img_result)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    elif ext in [".mp4", ".avi", ".mov", ".mkv"]:
        cap = cv2.VideoCapture(0)
        plate_history = []
        frame_id = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_id += 1

            _, bboxes = detect_plate_frame(frame, yolo_model)

            for bbox in bboxes:
                plate, top, bottom = extract_plate_and_parts(frame, bbox, show=False)
                if plate is None or is_blurry(plate, preprocess_cfg["blur_threshold"]):
                    continue

                if top is not None and bottom is not None:
                    top_text = read_plate_text_crnn(crnn_model, top,
                                                    beam_size=ocr_cfg["beam_size"],
                                                    max_len=ocr_cfg["max_len"],
                                                    device=device, charset=charset)
                    bottom_text = read_plate_text_crnn(crnn_model, bottom,
                                                       beam_size=ocr_cfg["beam_size"],
                                                       max_len=ocr_cfg["max_len"],
                                                       device=device, charset=charset)
                    plate_text = f"{top_text}-{bottom_text}"
                else:
                    plate_text = read_plate_text_crnn(crnn_model, plate,
                                                      beam_size=ocr_cfg["beam_size"],
                                                      max_len=ocr_cfg["max_len"],
                                                      device=device, charset=charset)

                plate_history.append(plate_text)
                if len(plate_history) >= 10:
                    common = Counter(plate_history).most_common(1)[0][0]
                    frame = draw_result_on_original_image(frame, bbox, common)
                    plate_history.clear()
                else:
                    frame = draw_result_on_original_image(frame, bbox, plate_text)

                cv2.imshow("License Plate Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()

    else:
        print(f"Định dạng file không hỗ trợ: {ext}")


"""

def recognize_from_image(img_path, yolo_model, crnn_model, cfg, charset, device):
    img, bboxes = detect_plate(img_path, cfg["paths"]["yolo_weights"])
    results = []

    for i, bbox in enumerate(bboxes, start=1):
        plate, top, bottom = extract_plate_and_parts(img, bbox, show=False)
        if top is not None and bottom is not None:
            top_text = read_plate_text_crnn(crnn_model, top,
                                            beam_size=cfg["ocr"]["beam_size"],
                                            max_len=cfg["ocr"]["max_len"],
                                            only_digits=cfg["ocr"]["only_digits"],
                                            device=device, charset=charset)
            bottom_text = read_plate_text_crnn(crnn_model, bottom,
                                               beam_size=cfg["ocr"]["beam_size"],
                                               max_len=cfg["ocr"]["max_len"],
                                               only_digits=cfg["ocr"]["only_digits"],
                                               device=device, charset=charset)
            plate_text = f"{top_text}-{bottom_text}"
        else:
            plate_text = read_plate_text_crnn(crnn_model, plate,
                                              beam_size=cfg["ocr"]["beam_size"],
                                              max_len=cfg["ocr"]["max_len"],
                                              only_digits=cfg["ocr"]["only_digits"],
                                              device=device, charset=charset)

        img_result = draw_result_on_original_image(img.copy(), bbox, plate_text)
        results.append((img_result, plate_text))
    return results


def recognize_from_frame(frame, yolo_model, crnn_model, cfg, charset, device):
    _, bboxes = detect_plate_frame(frame, yolo_model)
    result_img = frame.copy()
    plate_text = "---"

    for bbox in bboxes:
        plate, top, bottom = extract_plate_and_parts(frame, bbox, show=False)
        if plate is None or is_blurry(plate, cfg["preprocess"]["blur_threshold"]):
            continue
        if top is not None and bottom is not None:
            top_text = read_plate_text_crnn(crnn_model, top,
                                            beam_size=cfg["ocr"]["beam_size"],
                                            max_len=cfg["ocr"]["max_len"],
                                            device=device, charset=charset)
            bottom_text = read_plate_text_crnn(crnn_model, bottom,
                                               beam_size=cfg["ocr"]["beam_size"],
                                               max_len=cfg["ocr"]["max_len"],
                                               device=device, charset=charset)
            plate_text = f"{top_text}-{bottom_text}"
        else:
            plate_text = read_plate_text_crnn(crnn_model, plate,
                                              beam_size=cfg["ocr"]["beam_size"],
                                              max_len=cfg["ocr"]["max_len"],
                                              device=device, charset=charset)

        result_img = draw_result_on_original_image(result_img, bbox, plate_text)
    return result_img, plate_text


# if __name__ == "__main__":
#     main()
