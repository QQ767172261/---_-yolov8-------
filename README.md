基于yolov8的人体动作识别系统


创建一个 深度学习目标检测_基于yolov8的人体动作识别系统 识别摔倒 站立 跳跃坐下等姿势进行识别

@[toc]

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/75c95cf354de4d5e84adfbf636424135.png)

构建一个基于YOLOv8的人体动作识别系统，+GUI界面，按照以下步骤进行。这个系统将支持图片、视频和摄像头检测，并具有打开/关闭摄像头、上传图片、开始识别、保存预测结果等功能。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e65a8636a6a34a7883e257e24b97b40b.png)

最起码的你要有数据集作为支撑吧
### 1. 数据集准备

确保你的数据集已经准备好，并按照YOLO格式标注（即每行代表一个对象，格式为`class_id x_center y_center width height`，所有值均为相对值）。对于人体动作识别，假设我们有6种类别：

- `0`: 站立
- `1`: 行走
- `2`: 摔倒
- `3`: 跳跃
- `4`: 坐下
- `5`: 跑步
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a4e325c5726042ada72a7b937288cc84.png)

### 2. 模型训练

#### 数据集配置文件 (`data.yaml`)

```yaml
train: ./images/train
val: ./images/val
test: ./images/test

nc: 6  # number of classes
names: ['standing', 'walking', 'falling', 'jumping', 'sitting', 'running']
```

#### 训练脚本 (`train.py`)

```python
import torch
from ultralytics import YOLO

# Load the model
model = YOLO('yolov8n.yaml')  # or yolov8s, yolov8x, custom

# Train the model
results = model.train(
    data='path/to/data.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    name='human_actions'
)
```

### 3. PyQt界面开发

创建一个简单的PyQt界面用于展示检测结果、选择图片或视频文件以及启动摄像头实时检测。

#### 主程序 (`MainProgram.py`)

```python
import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QVBoxLayout, QWidget, QPushButton, QFileDialog, QMessageBox
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QTimer
import cv2
import torch
from ultralytics import YOLO
import os

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Human Action Detection System")
        self.setGeometry(100, 100, 640, 480)

        self.initUI()
        self.model = YOLO('runs/train/human_actions/weights/best.pt')

    def initUI(self):
        self.image_label = QLabel(self)
        self.layout = QVBoxLayout()
        self.layout.addWidget(self.image_label)

        self.open_camera_button = QPushButton("Open Camera", self)
        self.open_camera_button.clicked.connect(self.open_camera)
        self.layout.addWidget(self.open_camera_button)

        self.close_camera_button = QPushButton("Close Camera", self)
        self.close_camera_button.clicked.connect(self.close_camera)
        self.layout.addWidget(self.close_camera_button)

        self.upload_image_button = QPushButton("Upload Image", self)
        self.upload_image_button.clicked.connect(self.upload_image)
        self.layout.addWidget(self.upload_image_button)

        self.start_detection_button = QPushButton("Start Detection", self)
        self.start_detection_button.clicked.connect(self.start_detection)
        self.layout.addWidget(self.start_detection_button)

        self.save_results_button = QPushButton("Save Results", self)
        self.save_results_button.clicked.connect(self.save_results)
        self.layout.addWidget(self.save_results_button)

        central_widget = QWidget()
        central_widget.setLayout(self.layout)
        self.setCentralWidget(central_widget)

        self.cap = None
        self.timer = None

    def open_camera(self):
        if self.cap is None:
            self.cap = cv2.VideoCapture(0)
            self.timer = QTimer(self)
            self.timer.timeout.connect(self.update_frame)
            self.timer.start(30)
        else:
            QMessageBox.warning(self, "Warning", "Camera is already open.")

    def close_camera(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            self.timer.stop()
            self.timer = None
        else:
            QMessageBox.warning(self, "Warning", "No camera to close.")

    def upload_image(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Image", "", "Images (*.png *.xpm *.jpg *.bmp)")
        if file_path:
            self.image_path = file_path
            self.show_image(file_path)

    def start_detection(self):
        if self.cap is not None:
            self.detect_video()
        elif hasattr(self, 'image_path'):
            self.detect_image()

    def detect_image(self):
        img = cv2.imread(self.image_path)
        results = self.model(img)
        annotated_img = results[0].plot()
        self.show_image(annotated_img)

    def detect_video(self):
        while True:
            ret, frame = self.cap.read()
            if not ret: break
            results = self.model(frame)
            annotated_frame = results[0].plot()
            self.show_image(annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break
        self.cap.release()

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            self.show_image(frame)

    def show_image(self, img):
        h, w, ch = img.shape
        bytes_per_line = ch * w
        qimg = QImage(img.data, w, h, bytes_per_line, QImage.Format_BGR888)
        pixmap = QPixmap.fromImage(qimg)
        self.image_label.setPixmap(pixmap)

    def save_results(self):
        if hasattr(self, 'image_path'):
            file_name = os.path.basename(self.image_path)
            save_path = os.path.join('output', file_name)
            cv2.imwrite(save_path, cv2.imread(self.image_path))
            QMessageBox.information(self, "Info", f"Results saved to {save_path}")
        else:
            QMessageBox.warning(self, "Warning", "No image to save.")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
```

### 4. 运行项目

1. **安装依赖**：
   ```bash
   pip install torch torchvision torchaudio
   git clone https://github.com/ultralytics/yolov5  # 假设YOLOv8有相似的仓库结构
   cd yolov5
   pip install -r requirements.txt
   ```

2. **运行训练脚本**：
   ```bash
   python train.py
   ```

3. **运行主程序**：
   ```bash
   python MainProgram.py
   ```

### 5. 关键代码解释

#### 数据集配置文件 (`data.yaml`)

- `train`, `val`, `test`: 数据集路径。
- `nc`: 类别数量。
- `names`: 类别名称。

#### 训练脚本 (`train.py`)

- `YOLO('yolov8n.yaml')`: 加载YOLOv8模型。
- `model.train()`: 开始训练模型。

#### 主程序 (`MainProgram.py`)

- `YOLO('runs/train/human_actions/weights/best.pt')`: 加载训练好的模型。
- `open_camera()`, `close_camera()`: 分别处理摄像头的打开和关闭。
- `upload_image()`: 上传图片并显示。
- `start_detection()`: 开始检测图像或视频。
- `detect_image()`, `detect_video()`: 分别处理图像和视频的检测。
- `update_frame()`: 更新摄像头帧。
- `show_image()`: 显示检测结果。
- `save_results()`: 保存检测结果。

通过以上步骤，你可以构建一个完整的基于YOLOv8的人体动作识别系统，并带有GUI界面进行交互。

基于YOLOv8的人体动作识别系统，并且带有GUI界面，我们需要详细说明每个文件的代码和解释。以下是各个文件的代码及解释：

### 1. `data.yaml` (数据集配置文件)

```yaml
train: ./datasets/train
val: ./datasets/val
test: ./datasets/test

nc: 6  # number of classes
names: ['standing', 'walking', 'falling', 'jumping', 'sitting', 'running']
```

**解释**:
- `train`, `val`, `test`: 数据集路径。
- `nc`: 类别数量。
- `names`: 类别名称。

### 2. `train.py` (模型训练脚本)

```python
import torch
from ultralytics import YOLO

# Load the model
model = YOLO('yolov8n.yaml')  # or yolov8s, yolov8x, custom

# Train the model
results = model.train(
    data='path/to/data.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    name='human_actions'
)
```

**解释**:
- `YOLO('yolov8n.yaml')`: 加载YOLOv8模型。
- `model.train()`: 开始训练模型。

### 3. `MainProgram.py` (主程序)

```python
import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QVBoxLayout, QWidget, QPushButton, QFileDialog, QMessageBox
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QTimer
import cv2
import torch
from ultralytics import YOLO
import os

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Human Action Detection System")
        self.setGeometry(100, 100, 640, 480)

        self.initUI()
        self.model = YOLO('runs/train/human_actions/weights/best.pt')

    def initUI(self):
        self.image_label = QLabel(self)
        self.layout = QVBoxLayout()
        self.layout.addWidget(self.image_label)

        self.open_camera_button = QPushButton("Open Camera", self)
        self.open_camera_button.clicked.connect(self.open_camera)
        self.layout.addWidget(self.open_camera_button)

        self.close_camera_button = QPushButton("Close Camera", self)
        self.close_camera_button.clicked.connect(self.close_camera)
        self.layout.addWidget(self.close_camera_button)

        self.upload_image_button = QPushButton("Upload Image", self)
        self.upload_image_button.clicked.connect(self.upload_image)
        self.layout.addWidget(self.upload_image_button)

        self.start_detection_button = QPushButton("Start Detection", self)
        self.start_detection_button.clicked.connect(self.start_detection)
        self.layout.addWidget(self.start_detection_button)

        self.save_results_button = QPushButton("Save Results", self)
        self.save_results_button.clicked.connect(self.save_results)
        self.layout.addWidget(self.save_results_button)

        central_widget = QWidget()
        central_widget.setLayout(self.layout)
        self.setCentralWidget(central_widget)

        self.cap = None
        self.timer = None

    def open_camera(self):
        if self.cap is None:
            self.cap = cv2.VideoCapture(0)
            self.timer = QTimer(self)
            self.timer.timeout.connect(self.update_frame)
            self.timer.start(30)
        else:
            QMessageBox.warning(self, "Warning", "Camera is already open.")

    def close_camera(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            self.timer.stop()
            self.timer = None
        else:
            QMessageBox.warning(self, "Warning", "No camera to close.")

    def upload_image(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Image", "", "Images (*.png *.xpm *.jpg *.bmp)")
        if file_path:
            self.image_path = file_path
            self.show_image(file_path)

    def start_detection(self):
        if self.cap is not None:
            self.detect_video()
        elif hasattr(self, 'image_path'):
            self.detect_image()

    def detect_image(self):
        img = cv2.imread(self.image_path)
        results = self.model(img)
        annotated_img = results[0].plot()
        self.show_image(annotated_img)

    def detect_video(self):
        while True:
            ret, frame = self.cap.read()
            if not ret: break
            results = self.model(frame)
            annotated_frame = results[0].plot()
            self.show_image(annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break
        self.cap.release()

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            self.show_image(frame)

    def show_image(self, img):
        h, w, ch = img.shape
        bytes_per_line = ch * w
        qimg = QImage(img.data, w, h, bytes_per_line, QImage.Format_BGR888)
        pixmap = QPixmap.fromImage(qimg)
        self.image_label.setPixmap(pixmap)

    def save_results(self):
        if hasattr(self, 'image_path'):
            file_name = os.path.basename(self.image_path)
            save_path = os.path.join('output', file_name)
            cv2.imwrite(save_path, cv2.imread(self.image_path))
            QMessageBox.information(self, "Info", f"Results saved to {save_path}")
        else:
            QMessageBox.warning(self, "Warning", "No image to save.")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
```

**解释**:
- `YOLO('runs/train/human_actions/weights/best.pt')`: 加载训练好的模型。
- `open_camera()`, `close_camera()`: 分别处理摄像头的打开和关闭。
- `upload_image()`: 上传图片并显示。
- `start_detection()`: 开始检测图像或视频。
- `detect_image()`, `detect_video()`: 分别处理图像和视频的检测。
- `update_frame()`: 更新摄像头帧。
- `show_image()`: 显示检测结果。
- `save_results()`: 保存检测结果。

### 4. `installPackages.py` (环境安装脚本)

```python
import subprocess

def install_requirements():
    subprocess.check_call(['pip', 'install', '-r', 'requirements.txt'])

if __name__ == "__main__":
    install_requirements()
```

**解释**:
- `subprocess.check_call(['pip', 'install', '-r', 'requirements.txt'])`: 使用pip安装requirements.txt中的依赖包。

### 5. `requirements.txt` (依赖包列表)

```txt
torch
torchvision
torchaudio
PyQt5
opencv-python
ultralytics
```

**解释**:
- 列出了项目所需的Python库。

### 6. `imgTest.py` (图片测试脚本)

```python
import cv2
import torch
from ultralytics import YOLO

model = YOLO('runs/train/human_actions/weights/best.pt')
img = cv2.imread('path/to/image.jpg')

results = model(img)
annotated_img = results[0].plot()
cv2.imshow('Annotated Image', annotated_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

**解释**:
- `YOLO('runs/train/human_actions/weights/best.pt')`: 加载训练好的模型。
- `cv2.imread('path/to/image.jpg')`: 读取图片。
- `model(img)`: 进行检测。
- `results[0].plot()`: 绘制检测结果。
- `cv2.imshow()`: 显示检测结果。

### 7. `VideoTest.py` (视频测试脚本)

```python
import cv2
import torch
from ultralytics import YOLO

model = YOLO('runs/train/human_actions/weights/best.pt')
cap = cv2.VideoCapture('path/to/video.mp4')

while True:
    ret, frame = cap.read()
    if not ret: break
    results = model(frame)
    annotated_frame = results[0].plot()
    cv2.imshow('Annotated Video', annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
```

**解释**:
- `YOLO('runs/train/human_actions/weights/best.pt')`: 加载训练好的模型。
- `cv2.VideoCapture('path/to/video.mp4')`: 打开视频文件。
- `model(frame)`: 进行检测。
- `results[0].plot()`: 绘制检测结果。
- `cv2.imshow()`: 显示检测结果。

### 8. `CameraTest.py` (摄像头测试脚本)

```python
import cv2
import torch
from ultralytics import YOLO

model = YOLO('runs/train/human_actions/weights/best.pt')
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret: break
    results = model(frame)
    annotated_frame = results[0].plot()
    cv2.imshow('Annotated Video', annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
```

**解释**:
- `YOLO('runs/train/human_actions/weights/best.pt')`: 加载训练好的模型。
- `cv2.VideoCapture(0)`: 打开摄像头。
- `model(frame)`:

根据你提供的文件结构，这里将每个关键文件的用途和内容进行简要说明，并提供部分代码示例。这有助于理解整个项目的组成及其功能。

### 文件结构概述

```
- datasets/
  - 包含训练、验证和测试数据集。
- models/
  - 存放训练好的模型文件。
- runs/
  - 训练好的结果文件夹，包括检测结果等。
- save data/
  - 图片或视频存储文件夹，用于保存预测结果。
- TestFiles/
  - 测试图片文件夹，包含用于测试的图片。
- UIProgram/
  - UI界面代码所在文件夹。
- CameraTest.py
  - 摄像头测试脚本。
- Config.py
  - 配置参数设置脚本。
- detect_tools.py
  - 提供检测工具函数。
- imgTest.py
  - 图片测试脚本。
- installPackages.py
  - 环境安装脚本。
- MainProgram.py
  - 程序运行主文件，带有PyQt界面。
- requirements.txt
  - 列出项目所需依赖包。
- setup.cfg, setup.py
  - 项目构建配置文件。
- train.py
  - 模型训练代码。
- VideoTest.py
  - 视频测试脚本。
- yolov8n.pt
  - 预训练模型权重文件。
- 程序运行说明文档.txt
  - 运行程序的说明文档。
- 环境配置文档
  - 环境配置说明文档。
```

### 关键文件代码及解释

#### `installPackages.py` (环境安装脚本)

```python
import subprocess

def install_requirements():
    subprocess.check_call(['pip', 'install', '-r', 'requirements.txt'])

if __name__ == "__main__":
    install_requirements()
```

**解释**: 自动化安装项目所需的Python库。

#### `train.py` (模型训练代码)

```python
from ultralytics import YOLO

# Load the model
model = YOLO('yolov8n.yaml')  # 使用YOLOv8的基础模型

# Train the model
results = model.train(
    data='path/to/data.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    name='human_actions'
)
```

**解释**: 加载预定义的YOLOv8模型并开始训练，指定数据集、训练轮数等参数。

#### `MainProgram.py` (UI界面代码)

```python
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QVBoxLayout, QWidget, QPushButton, QFileDialog, QMessageBox
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QTimer
import cv2
import torch
from ultralytics import YOLO
import os

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.model = YOLO('runs/train/human_actions/weights/best.pt')
        # 初始化UI组件和逻辑
```

**解释**: 创建一个带有按钮控制（如打开摄像头、关闭摄像头、上传图片、开始识别等）的GUI应用程序，使用YOLOv8模型进行人体动作识别。

#### `CameraTest.py`, `imgTest.py`, `VideoTest.py`

这些脚本分别用于测试摄像头实时检测、单张图片检测以及视频文件检测的功能。它们通常会加载模型并对输入源（摄像头、图片、视频）进行处理，显示检测结果。

例如，在`imgTest.py`中：

```python
import cv2
from ultralytics import YOLO

model = YOLO('runs/train/human_actions/weights/best.pt')
img = cv2.imread('path/to/image.jpg')

results = model(img)
annotated_img = results[0].plot()
cv2.imshow('Annotated Image', annotated_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

**解释**: 对给定图片进行人体动作识别，并展示标注后的图像。

### 总结

上述提供的代码片段和解释去理解和实现基于YOLOv8的人体动作识别系统，涵盖从环境配置、模型训练到带有用户界面的应用程序开发。请根据实际使用的YOLOv8版本调整相关API调用，确保兼容性。
