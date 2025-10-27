import cv2
import os

def save_cropped_parts(cropped_up, cropped_down, save_dir, filename):
    os.makedirs(save_dir, exist_ok=True)
    up_path = os.path.join(save_dir, f"{filename}_top.jpg")
    down_path = os.path.join(save_dir, f"{filename}_bottom.jpg")
    cv2.imwrite(up_path, cropped_up)
    cv2.imwrite(down_path, cropped_down)
    return up_path, down_path
