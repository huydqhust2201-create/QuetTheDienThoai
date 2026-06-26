# Phone Card OCR - Automated Phone Card Information Extraction

## 📋 Overview

This project is an automated system for extracting **code** and **serial number** information from phone recharge cards (prepaid cards). It uses a combination of deep learning models to detect, segment, and recognize digits from phone card images, then exports the results to an Excel file.

## 🎯 Features

- **Background Removal & Alignment**: Automatically removes the background and aligns the phone card image using SAM (Segment Anything Model)
- **Object Detection**: Uses YOLOv8 to detect code and serial number regions on the card
- **Optical Character Recognition (OCR)**: Employs a custom CRNN model to recognize digits from detected regions
- **Smart Pairing**: Automatically pairs codes with their corresponding serial numbers based on spatial proximity
- **Excel Export**: Saves extracted information to an Excel file with append functionality

## 🏗️ Architecture

The pipeline consists of 5 main steps:

1. **Background Removal & Alignment** (SAM)
   - Uses Segment Anything Model (ViT-B) to segment the phone card from the background
   - Automatically detects the card orientation and rotates to align horizontally
   - Crops the card region and places it on a white background

2. **Region Detection** (YOLOv8)
   - Detects two classes of regions:
     - Class 0: Code regions
     - Class 1: Serial number regions

3. **Digit Recognition** (CRNN)
   - CRNN (Convolutional Recurrent Neural Network) architecture
   - Recognizes sequences of digits (0-9) using CTC decoding
   - Input size: 128×32 pixels (grayscale)

4. **Code-Serial Pairing**
   - Pairs detected codes with serial numbers based on Euclidean distance
   - Handles unpaired codes and serial numbers gracefully

5. **Excel Export**
   - Exports results to `ketqua.xlsx`
   - Supports appending to existing files

## 📁 Project Structure

```
The_Dien_Thoai/
├── main.py                 # Main processing script
├── test.py                 # Testing/development script
├── best.pt                 # YOLOv8 trained weights for detection
├── crnn_ocr.pth            # CRNN trained weights for OCR
├── sam_vit_b.pth           # SAM ViT-B checkpoint for segmentation
├── ketqua.xlsx             # Output Excel file (generated)
├── cropped_final_with_white_bg.png  # Intermediate processed image
└── README.md               # This file
```

## 🔧 Requirements

### Dependencies

```bash
pip install opencv-python
pip install torch torchvision
pip install numpy
pip install pandas
pip install openpyxl
pip install ultralytics
pip install segment-anything
```

### Hardware Requirements

- **CPU**: Works on CPU, but GPU is recommended for faster processing
- **GPU**: CUDA-compatible GPU (optional but recommended)
- **RAM**: Minimum 8GB (16GB recommended for SAM model)

## 🚀 Usage

### Basic Usage

1. Navigate to the project directory:
   ```bash
   cd The_Dien_Thoai
   ```

2. Run the main script:
   ```bash
   python main.py
   ```

3. Enter the path to your phone card image when prompted:
   ```
   🔍 Nhập đường dẫn ảnh cần xử lý:
   >>> path/to/your/image.jpg
   ```

4. The results will be saved to `ketqua.xlsx`

### Programmatic Usage

```python
from main import (
    remove_background_and_align,
    extract_info_with_yolo_and_crnn,
    pair_code_and_serial,
    save_to_excel
)

# Step 1: Preprocess image
aligned_path = remove_background_and_align("input_image.jpg", "sam_vit_b.pth")

# Step 2-3: Detect and recognize
boxes = extract_info_with_yolo_and_crnn(aligned_path, "best.pt", "crnn_ocr.pth")

# Step 4: Pair codes with serials
paired = pair_code_and_serial(boxes)

# Step 5: Export to Excel
save_to_excel(paired, "ketqua.xlsx")
```

## 📊 Output Format

The output Excel file (`ketqua.xlsx`) contains two columns:

| ma (Code) | seri (Serial Number) |
|-----------|---------------------|
| 123456    | 789012345678        |
| 654321    | 210987654321        |

## 🧠 Model Details

### CRNN Architecture

```
CNN Backbone:
├── Conv2d(1, 64) → ReLU → BatchNorm → MaxPool
├── Conv2d(64, 128) → ReLU → BatchNorm → MaxPool
├── Conv2d(128, 256) → ReLU → BatchNorm
├── Conv2d(256, 256) → ReLU → BatchNorm → MaxPool
├── Conv2d(256, 512) → ReLU → BatchNorm
└── Conv2d(512, 512) → ReLU → BatchNorm → MaxPool

RNN:
├── BiLSTM(512, 256)
├── BiLSTM(512, 256)
└── BiLSTM(512, 256)

Classifier:
└── Linear(512, 11)  # 10 digits + blank (CTC)
```

### Pre-trained Weights

| Model | File | Purpose |
|-------|------|---------|
| SAM ViT-B | `sam_vit_b.pth` | Background segmentation |
| YOLOv8 | `best.pt` | Code/Serial detection |
| CRNN | `crnn_ocr.pth` | Digit recognition |

## ⚙️ Configuration

Key parameters can be modified in `main.py`:

```python
CHARACTER_SET = '0123456789'  # Supported characters
IMG_WIDTH = 128               # CRNN input width
IMG_HEIGHT = 32               # CRNN input height
DEVICE = 'cuda' or 'cpu'      # Auto-detected
```

## 🐛 Troubleshooting

### Common Issues

1. **"Không tìm thấy vùng nền!"** (Background region not found)
   - Ensure the image contains a clear phone card
   - Try adjusting the input point coordinates in `remove_background_and_align()`

2. **CUDA Out of Memory**
   - SAM model runs on CPU by default to avoid memory issues
   - Reduce image size before processing

3. **Poor OCR accuracy**
   - Ensure good image quality and lighting
   - The card should be clearly visible without blur

## 📝 License

This project is for educational and research purposes.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues and pull requests.

## 📧 Contact

For questions or suggestions, please open an issue in the repository.

---

**Note**: This project requires pre-trained model weights (`best.pt`, `crnn_ocr.pth`, `sam_vit_b.pth`) to function. Ensure all weight files are present in the project directory before running.
