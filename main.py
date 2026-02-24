"""
main.py – 3D Air Sculpting System (v2)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
GESTURE CONTROLS:
  Pinch (thumb+index close)  → DRAW strokes
  Fist (all curled)          → UNDO last stroke/shape
  Open palm (4-5 fingers)    → SCALE scene (move hand in/out)
  Peace sign (index+middle)  → ROTATE scene (tilt wrist)

KEYBOARD CONTROLS:
  A  → Place CUBE at hand position
  Z  → Place SPHERE
  X  → Place CYLINDER
  V  → Place CONE
  B  → Place TORUS
  C  → Cycle next draw colour
  S  → Export sculpture (cycles STL→OBJ→PLY)
  R  → Reset / clear everything
  ESC→ Quit
"""

import sys
import time
import numpy as np
import cv2
import glfw

from camera          import Camera
from hand_tracker    import HandTracker
from gesture_engine  import GestureEngine, GestureMode
from stroke_recorder import StrokeRecorder
from object_manager  import ObjectManager
from renderer        import Renderer
from export_engine   import export
from shapes          import SHAPE_NAMES


EXPORT_NAMES = ["sculpture.stl", "sculpture.obj", "sculpture.ply"]
_export_idx  = 0

# Mapping key → shape name
SHAPE_KEYS = {
    glfw.KEY_A: "cube",
    glfw.KEY_Z: "sphere",
    glfw.KEY_X: "cylinder",
    glfw.KEY_V: "cone",
    glfw.KEY_B: "torus",
}

SHAPE_KEY_LABELS = {
    glfw.KEY_A: "A=Cube",
    glfw.KEY_Z: "Z=Sphere",
    glfw.KEY_X: "X=Cylinder",
    glfw.KEY_V: "V=Cone",
    glfw.KEY_B: "B=Torus",
}


def draw_hud(frame, mode, color_rgb, fps, n_strokes, n_objs, is_drawing, pinch3d, pinch_px):
    h, w = frame.shape[:2]
    c_bgr = (int(color_rgb[2]*255), int(color_rgb[1]*255), int(color_rgb[0]*255))

    # Top bar
    ov = frame.copy()
    cv2.rectangle(ov,(0,0),(w,60),(8,8,20),-1)
    cv2.addWeighted(ov,0.55,frame,0.45,0,frame)

    cv2.putText(frame, f"MODE: {mode.name}", (14,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, c_bgr, 2, cv2.LINE_AA)
    cv2.putText(frame, f"{fps:4.0f} FPS", (w-155,40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (160,255,160), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Strokes:{n_strokes}  Shapes:{n_objs}", (w//2-100,40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (210,210,210), 1, cv2.LINE_AA)

    # Pinch 3D gauge (right side)
    ph = int(np.clip((1.0 - pinch3d / 0.40) * 120, 0, 120))
    gx = w - 28
    cv2.rectangle(frame,(gx,h-150),(gx+18,h-30),(30,30,60),-1)
    if ph > 0:
        col = (0,230,100) if pinch3d < 0.16 else (0,180,255)
        cv2.rectangle(frame,(gx,h-30-ph),(gx+18,h-30),col,-1)
    cv2.putText(frame,"PINCH",(gx-12,h-155),cv2.FONT_HERSHEY_SIMPLEX,0.35,(160,160,160),1)
    cv2.putText(frame,f"{pinch3d:.2f}",(gx-8,h-18),cv2.FONT_HERSHEY_SIMPLEX,0.35,(160,160,160),1)

    # Recording indicator
    if is_drawing:
        cv2.circle(frame,(w-52,h-40),14,(0,0,200),-1)
        cv2.circle(frame,(w-52,h-40),14,(0,60,255),2)
        cv2.putText(frame,"REC",(w-108,h-34),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,80,255),2)

    # Current colour swatch
    cv2.rectangle(frame,(14,h-48),(44,h-18),c_bgr,-1)
    cv2.rectangle(frame,(14,h-48),(44,h-18),(200,200,200),1)

    # Bottom help strip
    ov2=frame.copy()
    cv2.rectangle(ov2,(0,h-22),(w,h),(8,8,20),-1)
    cv2.addWeighted(ov2,0.5,frame,0.5,0,frame)
    cv2.putText(frame,
        "PINCH=Draw | FIST=Undo | PEACE=Rotate | OPEN PALM=Duster | R=Reset View",
        (10,h-8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200,200,200), 1, cv2.LINE_AA)


def main():
    global _export_idx

    cam     = Camera(0, 1280, 720)
    tracker = HandTracker()
    gesture = GestureEngine()
    recorder= StrokeRecorder()
    obj_mgr = ObjectManager()
    renderer= Renderer()

    fist_frames  = 0
    fist_active  = False
    last_undo_t  = 0
    key_pressed  = {}        # key → bool (is currently held)
    last_hand    = None      # last known hand (for shape placement)
    preview_obj  = None      # current ghost object being dragged

    dt_buf  = [0.033]*15
    t_last  = time.perf_counter()

    print("\n[3D Air Sculpting] Started!")
    print("  → Pinch (bring thumb+index tips together) to DRAW")
    print("  → A/Z/X/V/B to place shapes at your hand position")

    while not renderer.should_close():
        # ── Frame ────────────────────────────────────────────────────
        ok, frame = cam.read()
        if not ok or frame is None: continue

        t_now = time.perf_counter()
        dt    = max(t_now - t_last, 1e-4); t_last = t_now
        dt_buf.append(dt)
        if len(dt_buf)>20: dt_buf.pop(0)
        fps = 1.0 / (sum(dt_buf)/len(dt_buf))

        # ── Track ────────────────────────────────────────────────────
        hand = tracker.process(frame, fps=fps)
        gst  = gesture.update(hand)
        if hand:
            tracker.draw_skeleton(frame, hand)
            last_hand = hand

        # ── Gesture Actions ──────────────────────────────────────────
        yaw_delta   = 0.0
        scale_delta = 0.0

        if gst.mode == GestureMode.DRAW:
            if not recorder.is_drawing:
                recorder.start(gst.pinch_dist_3d)
            if hand:
                recorder.add_point(hand.pinch_center)
        else:
            recorder.stop()

        if gst.mode == GestureMode.ERASE:
            fist_frames += 1
            now = time.perf_counter()
            # Initial undo on first detection
            if fist_frames == 5:
                if recorder.strokes: recorder.undo()
                else: obj_mgr.undo()
                last_undo_t = now
            # Continuous undo while held (after 0.8s)
            elif fist_frames > 24:
                if now - last_undo_t > 0.3:
                    if recorder.strokes: recorder.undo()
                    else: obj_mgr.undo()
                    last_undo_t = now
        else:
            fist_frames = 0

        if gst.mode == GestureMode.ROTATE:
            # Add a deadzone to prevent accidental slight rotations
            if abs(gst.d_yaw) > 1.2:
                yaw_delta = gst.d_yaw * 1.5

        if gst.mode == GestureMode.DUSTER:
            # ── Duster Erase Logic ───────────────────────────────────
            # Use palm center for collision detection
            d_pos = hand.palm_center
            ERASE_RADIUS = 0.25
            
            # Erase strokes
            to_remove_strokes = []
            for s in recorder.strokes:
                # Check if any point in the stroke is within radius
                if any(np.linalg.norm(pt - d_pos) < ERASE_RADIUS for pt in s.points):
                    to_remove_strokes.append(s)
            for s in to_remove_strokes:
                recorder.strokes.remove(s)
                print("[Duster] Erased stroke")

            # Erase objects
            to_remove_objs = []
            for obj in obj_mgr.objects:
                if np.linalg.norm(obj.position - d_pos) < ERASE_RADIUS:
                    to_remove_objs.append(obj)
            for obj in to_remove_objs:
                obj_mgr.objects.remove(obj)
                print(f"[Duster] Erased {obj.shape_name}")

            # Also allow scaling if not actively erasing (or just always scale)
            # scale_delta = gst.d_scale # gesture scale is now disabled for stability
            pass

        # ── HUD ──────────────────────────────────────────────────────
        draw_hud(frame, gst.mode, recorder.current_color, fps,
                 len(recorder.strokes), len(obj_mgr.objects),
                 recorder.is_drawing,
                 gst.pinch_dist_3d, gst.pinch_dist_px)

        # ── Render ───────────────────────────────────────────────────
        renderer.update_background(frame)
        alive = renderer.draw_scene(
            strokes     = recorder.strokes,
            objects     = obj_mgr.objects,
            live_pts    = recorder.live_points if recorder.is_drawing else None,
            preview_obj = preview_obj,
            duster_pos  = hand.palm_center if gst.mode == GestureMode.DUSTER else None,
            yaw_delta   = yaw_delta,
            scale_delta = scale_delta,
        )
        if not alive: break

        # ── Keyboard Shape Placement (Hold to drag) ──────────────────
        active_key = None
        for key, sname in SHAPE_KEYS.items():
            is_down = glfw.get_key(renderer._win, key) == glfw.PRESS
            was_down = key_pressed.get(key, False)
            key_pressed[key] = is_down

            if is_down:
                active_key = key
                # Start dragging / continue dragging (from pinch center)
                pos = last_hand.pinch_center.copy() if last_hand else np.zeros(3, dtype=np.float32)
                if preview_obj is None or preview_obj.shape_name != sname:
                    from object_manager import SceneObject
                    preview_obj = SceneObject(shape_name=sname, position=pos)
                else:
                    preview_obj.position = pos
            
            # Place on release
            if was_down and not is_down:
                if preview_obj and preview_obj.shape_name == sname:
                    obj_mgr.place(sname, preview_obj.position)
                    preview_obj = None

        if active_key is None:
            preview_obj = None

        # Other keys (Reset, Color, Export)
        def kb_once(key, delay=0.3):
            if glfw.get_key(renderer._win, key) == glfw.PRESS:
                now = time.perf_counter()
                if now - key_pressed.get(f"once_{key}", 0) > delay:
                    key_pressed[f"once_{key}"] = now
                    return True
        if kb_once(glfw.KEY_ESCAPE): break

        if kb_once(glfw.KEY_R):
            recorder.clear(); obj_mgr.clear()
            renderer.reset_view()
            print("[Sculpt] Scene reset (drawings cleared + camera reset)")
        
        # Manual Rotation & Scaling (Keyboard)
        if glfw.get_key(renderer._win, glfw.KEY_LEFT_BRACKET) == glfw.PRESS:
            yaw_delta = -1.5
        if glfw.get_key(renderer._win, glfw.KEY_RIGHT_BRACKET) == glfw.PRESS:
            yaw_delta = 1.5
        if glfw.get_key(renderer._win, glfw.KEY_EQUAL) == glfw.PRESS:
            scale_delta = 0.02 # zoom in
        if glfw.get_key(renderer._win, glfw.KEY_MINUS) == glfw.PRESS:
            scale_delta = -0.02 # zoom out

        if kb_once(glfw.KEY_C):
            recorder.next_color()
        if kb_once(glfw.KEY_S):
            fname = EXPORT_NAMES[_export_idx % len(EXPORT_NAMES)]
            export(recorder.strokes, fname)
            _export_idx += 1

    # Cleanup
    tracker.close()
    cam.release()
    renderer.destroy()
    print("[3D Air Sculpting] Session ended.")


if __name__ == "__main__":
    main()
