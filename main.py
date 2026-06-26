import os
import math
import cv2
import torch
import numpy as np
import pandas as pd
from ultralytics import YOLO
from segment_anything import sam_model_registry, SamPredictor
import torch.nn as nn

# ========== CẤU HÌNH ==========
CHARACTER_SET = '0123456789'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
idx2char = {i + 1: c for i, c in enumerate(CHARACTER_SET)}  # CTC: 0 là blank
IMG_WIDTH = 128
IMG_HEIGHT = 32


# ========== BƯỚC 1: TÁCH NỀN + XOAY + CẮT ==========
def remove_background_and_align(image_path: str, checkpoint_path: str = "sam_vit_b.pth") -> str:
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    sam = sam_model_registry["vit_b"](checkpoint=checkpoint_path)
    sam.to("cpu")
    predictor = SamPredictor(sam)
    predictor.set_image(image_rgb)

    input_point = np.array([[100, 100]])
    input_label = np.array([1])

    masks, _, _ = predictor.predict(point_coords=input_point, point_labels=input_label, multimask_output=False)
    mask = masks[0].astype(np.uint8)
    inverted_mask = 1 - mask
    mask_uint8 = (inverted_mask * 255).astype(np.uint8)

    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise Exception("Không tìm thấy vùng nền!")

    largest_contour = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(largest_contour)
    angle = rect[-1]

    if angle < -45:
        final_angle = angle + 90
    elif angle > 45:
        final_angle = -(90 - angle)
    else:
        final_angle = angle

    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, final_angle, 1.0)
    rotated_image = cv2.warpAffine(image, M, (w, h))
    rotated_mask = cv2.warpAffine(mask_uint8, M, (w, h))

    contours_rotated, _ = cv2.findContours(rotated_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours_rotated:
        raise Exception("Không tìm thấy vùng nền sau xoay!")

    largest_contour_rotated = max(contours_rotated, key=cv2.contourArea)
    x, y, w_crop, h_crop = cv2.boundingRect(largest_contour_rotated)

    white_bg = np.ones_like(rotated_image, dtype=np.uint8) * 255
    mask_filled = np.zeros(rotated_mask.shape, dtype=np.uint8)
    cv2.drawContours(mask_filled, [largest_contour_rotated], -1, 255, thickness=cv2.FILLED)

    masked_region = cv2.bitwise_and(rotated_image, rotated_image, mask=mask_filled)
    mask_inv = cv2.bitwise_not(mask_filled)
    background_white = cv2.bitwise_and(white_bg, white_bg, mask=mask_inv)

    final_img = cv2.add(masked_region, background_white)
    cropped_final = final_img[y:y + h_crop, x:x + w_crop].copy()

    output_path = "cropped_final_with_white_bg.png"
    cv2.imwrite(output_path, cropped_final)
    return output_path


# ========== CRNN MODEL ==========
class CRNN(nn.Module):
    def __init__(self, num_classes):
        super(CRNN, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1), nn.ReLU(), nn.BatchNorm2d(64), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(), nn.BatchNorm2d(128), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, 1, 1), nn.ReLU(), nn.BatchNorm2d(256),
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(), nn.BatchNorm2d(256), nn.MaxPool2d((2, 1)),
            nn.Conv2d(256, 512, 3, 1, 1), nn.ReLU(), nn.BatchNorm2d(512),
            nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU(), nn.BatchNorm2d(512), nn.MaxPool2d((2, 1))
        )
        self.final_pool = nn.AdaptiveAvgPool2d((1, None))
        self.rnn1 = nn.LSTM(512, 256, bidirectional=True, batch_first=True)
        self.rnn2 = nn.LSTM(512, 256, bidirectional=True, batch_first=True)
        self.rnn3 = nn.LSTM(512, 256, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(512, num_classes + 1)

    def forward(self, x):
        x = self.cnn(x)
        x = self.final_pool(x)
        b, c, h, w = x.size()
        x = x.squeeze(2).permute(0, 2, 1)
        x, _ = self.rnn1(x)
        x, _ = self.rnn2(x)
        x, _ = self.rnn3(x)
        x = self.fc(x)
        return x.permute(1, 0, 2)


def load_crnn_model(weight_path):
    model = CRNN(num_classes=len(CHARACTER_SET))
    model.load_state_dict(torch.load(weight_path, map_location=DEVICE))
    model.to(DEVICE).eval()
    return model


def crnn_predict(image: np.ndarray, model: CRNN) -> str:
    img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)
    img = torch.tensor(img, dtype=torch.float32).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(img)
        output = output.softmax(2)
        pred = output.argmax(2).squeeze(1).cpu().numpy()

        decoded = []
        prev = -1
        for p in pred:
            if p != prev and p != 0:
                decoded.append(idx2char[p])
            prev = p
        return ''.join(decoded)


# ========== BƯỚC 2–3: YOLO + OCR ==========
def extract_info_with_yolo_and_crnn(image_path: str, yolo_model_path="best.pt", crnn_model_path="crnn_ocr.pth"):
    yolo_model = YOLO(yolo_model_path)
    crnn_model = load_crnn_model(crnn_model_path)

    results = yolo_model(image_path)[0]
    img = cv2.imread(image_path)

    boxes = []
    for box in results.boxes:
        cls_id = int(box.cls[0].item())
        label = results.names[cls_id]
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cropped = img[y1:y2, x1:x2]
        prediction = crnn_predict(cropped, crnn_model)
        boxes.append({"cls": cls_id, "digits": prediction, "x": (x1 + x2) // 2, "y": (y1 + y2) // 2})

    return boxes


# ========== BƯỚC 4: GHÉP CẶP ==========
def pair_code_and_serial(boxes):
    codes = sorted([b for b in boxes if b["cls"] == 0], key=lambda x: (x["y"], x["x"]))
    seris = sorted([b for b in boxes if b["cls"] == 1], key=lambda x: (x["y"], x["x"]))

    paired = []
    used_seris = set()

    for code in codes:
        best_match = None
        min_dist = float("inf")
        for i, seri in enumerate(seris):
            if i in used_seris:
                continue
            dist = math.sqrt((code["x"] - seri["x"]) ** 2 + (code["y"] - seri["y"]) ** 2)
            if dist < min_dist:
                min_dist = dist
                best_match = (i, seri)

        if best_match:
            used_seris.add(best_match[0])
            cx = (code["x"] + best_match[1]["x"]) // 2
            cy = (code["y"] + best_match[1]["y"]) // 2
            paired.append({"ma": code["digits"], "seri": best_match[1]["digits"], "x": cx, "y": cy})
        else:
            paired.append({"ma": code["digits"], "seri": "", "x": code["x"], "y": code["y"]})

    for i, seri in enumerate(seris):
        if i not in used_seris:
            paired.append({"ma": "", "seri": seri["digits"], "x": seri["x"], "y": seri["y"]})

    return paired


# ========== BƯỚC 5: GHI EXCEL ==========
def save_to_excel(cards: list, output_file: str):
    for card in cards:
        card["ma"] = str(card.get("ma", "")).strip()
        card["seri"] = str(card.get("seri", "")).strip()

    cards = sorted(cards, key=lambda c: (c.get("y", 0), c.get("x", 0)))
    new_df = pd.DataFrame(cards)[["ma", "seri"]]

    if os.path.exists(output_file):
        try:
            old_df = pd.read_excel(output_file)
            if not all(col in old_df.columns for col in ["ma", "seri"]):
                print("⚠️ File cũ không đúng định dạng. Tạo mới.")
                old_df = pd.DataFrame(columns=["ma", "seri"])
            df = pd.concat([old_df, new_df], ignore_index=True)
        except Exception as e:
            print("⚠️ Lỗi khi đọc file Excel cũ:", e)
            df = new_df
    else:
        df = new_df

    try:
        df.to_excel(output_file, index=False)
        print(f"✅ Đã thêm {len(new_df)} dòng vào {output_file} (Tổng: {len(df)} dòng)")
    except Exception as e:
        print("❌ Lỗi khi ghi file Excel:", e)


# ========== MAIN ==========
if __name__ == "__main__":
    print("🔍 Nhập đường dẫn ảnh cần xử lý:")
    image_path = input(">>> ").strip()

    yolo_path = "best.pt"
    crnn_path = "crnn_ocr.pth"
    sam_path = "sam_vit_b.pth"
    output_file = "ketqua.xlsx"

    if not os.path.exists(image_path):
        print("❌ Ảnh không tồn tại. Vui lòng kiểm tra lại đường dẫn.")
        exit()

    print("🚀 Đang xử lý...")
    try:
        aligned_path = remove_background_and_align(image_path, sam_path)
        boxes = extract_info_with_yolo_and_crnn(aligned_path, yolo_path, crnn_path)
        paired = pair_code_and_serial(boxes)
        save_to_excel(paired, output_file)
        print("🎉 Hoàn tất!")
    except Exception as e:
        print("❌ Lỗi:", e)
