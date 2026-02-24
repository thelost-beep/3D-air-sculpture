# ✋ 3D Air Sculpting System (v2)

A real-time, gesture-controlled 3D sculpting and design engine powered by **MediaPipe** and **OpenGL**. Sculpt in thin air using nothing but your hands and export your work for 3D printing or further processing.

![Concept Preview](https://github.com/thelost-beep/3D-air-sculpture/raw/main/sculpture_preview.png) *(Note: Placeholder image)*

## ✨ Key Features

- **Gesture-Based Sculpting**: Natural hand movements to 'draw' in 3D space.
- **Dynamic Primitive Placement**: Instantly drop Cubes, Spheres, Cylinders, and more.
- **Advanced Camera Controls**: Tilt and scale the scene with intuitive hand gestures.
- **Real-time HUD**: On-screen feedback for gesture modes, pinch distance, and session stats.
- **Multi-Format Export**: Save your creations as `.STL`, `.OBJ`, or `.PLY`.
- **High-Performance Rendering**: Fluid interaction using PyOpenGL and GLFW.

---

## 🖐️ Gesture Controls

The system uses a camera-based hand tracker to interpret your movements:

| Gesture | Action | Details |
| :--- | :--- | :--- |
| **Pinch** (Thumb+Index) | **DRAW** | Draw strokes in 3D space. Distance governs thickness. |
| **Fist** | **UNDO** | Briefly hold to undo the last stroke or shape. |
| **Open Palm** (Flat) | **ERASE** | Acts as a "Duster" to erase objects by 'touching' them. |
| **Peace Sign** (✌️) | **ROTATE** | Tilt your wrist to rotate the 3D model. |
| **Open Palm** | **ZOOM** | Move hand towards/away from camera to scale the scene. |

---

## ⌨️ Keyboard Controls

For precision and system management:

- **Shape Placement** (Hold to drag and position):
  - `A` → **Cube**
  - `Z` → **Sphere**
  - `X` → **Cylinder**
  - `V` → **Cone**
  - `B` → **Torus**
- **System Commands**:
  - `C` → Cycle draw color
  - `S` → Export sculpture (STL → OBJ → PLY)
  - `R` → Reset scene and camera
  - `ESC` → Quit application
- **Manual View Adjustments**:
  - `[` / `]` → Rotate left/right
  - `+` / `-` → Zoom in/out

---

## 🚀 Installation & Setup

### 1. Prerequisites
Ensure you have **Python 3.9+** installed. You will also need a functional webcam.

### 2. Install Dependencies
Clone the repository and install the required modules:

```bash
git clone https://github.com/thelost-beep/3D-air-sculpture.git
cd 3D-air-sculpture
pip install -r requirements.txt
```

### 3. Run the System
```bash
python main.py
```

---

## 📂 System Architecture

The project is modularly designed for clarity and performance:
- `main.py`: Entry point and application loop.
- `hand_tracker.py`: Real-time hand landmark detection (MediaPipe).
- `gesture_engine.py`: Gesture classification and smoothing logic.
- `renderer.py`: OpenGL 3.3 rendering pipeline (Shaders, VBOs).
- `object_manager.py`: Handles 3D primitives and scene state.
- `export_engine.py`: Mesh merging and file serialization logic.

---

## 📜 License
This project is open-source and available under the MIT License.

## 👥 Contributors
Developed by [thelost-beep](https://github.com/thelost-beep).
