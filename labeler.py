# A simple, reliable YOLO bounding-box labeling tool using Tkinter + Pillow.
# Features:
# - Draw boxes with left-click drag
# - Right-click to select a box (then Backspace/Delete to remove)
# - Class picker (dropdown or number keys 0..9)
# - Load/save YOLO txt labels (class_id cx cy w h normalized)
# - Previous/Next image, Undo, Save (keyboard shortcuts: [P]/[N]/[Z]/[S])
# - Crosshair guide for precise annotation
#
# Usage:
#   python yolo_labeler.py --images ./images --labels ./labels --classes ./classes.txt --shuffle
#
# Requirements:
#   pip install pillow

"""A compact YOLO bounding-box labeling tool using Tkinter + Pillow.

Features:
 - Draw boxes with left-click drag
 - Right-click to select a box (then Backspace/Delete to remove)
 - Class picker (dropdown or number keys 0..9)
 - Load/save YOLO txt labels (class_id cx cy w h normalized)
 - Previous/Next image, Undo, Save (keyboard shortcuts: [P]/[N]/[Z]/[S])
 - Crosshair guide for precise annotation

Usage:
    python yolo_labeler.py --images ./images --labels ./labels --classes ./classes.txt --shuffle
"""

from typing import List, Tuple
import argparse
import os
import random
import sys
import copy
from dataclasses import dataclass

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk

# ---------- Config ----------
CANVAS_W = 1280
CANVAS_H = 800
MIN_BOX_PIXELS = 5  # discard tiny accidental drags
BG_COLOR = "#222"
HANDLE_SIZE = 8 # pixels

CONTROLS_HELP_TEXT = """Tips:
- LMB drag on background to draw
- LMB click on a box to select
- Drag handles to resize box
- Drag body to move box
- S save, N next, P prev, Z undo
- Del/Backspace to delete selected"""

HELP_MESSAGE = """YOLO Labeler — Keybinds

Mouse:
  • Left-click + drag on background: draw new box
  • Left-click on box: select it
  • Left-click + drag box body: move selected box
  • Left-click + drag box handle: resize selected box
  • Right-click: select box under cursor

Keyboard:
  • 0..9: set class (and change selected box class)
  • S: Save labels
  • N / P: Next / Prev image (auto-saves current)
  • Z: Undo last box
  • H: Show this help
  • Delete / Backspace: delete selected box"""


@dataclass
class Box:
    """Simple bounding box stored in image pixel coordinates."""
    cls: int
    x1: float
    y1: float
    x2: float
    y2: float

    def to_yolo(self, img_w: int, img_h: int) -> str:
        """Convert the box to a YOLO-formatted line (class cx cy w h normalized).

        Coordinates are clamped to the image bounds. Returns an empty string
        when the box has non-positive area.
        """
        x_min, x_max = sorted((self.x1, self.x2))
        y_min, y_max = sorted((self.y1, self.y2))

        # Clamp to image bounds
        x_min = max(0, x_min)
        y_min = max(0, y_min)
        x_max = min(img_w, x_max)
        y_max = min(img_h, y_max)

        w = x_max - x_min
        h = y_max - y_min
        if w <= 0 or h <= 0:
            return ""

        cx = x_min + w / 2.0
        cy = y_min + h / 2.0

        # Normalize
        cx_n = cx / img_w
        cy_n = cy / img_h
        w_n = w / img_w
        h_n = h / img_h

        return f"{self.cls} {cx_n:.6f} {cy_n:.6f} {w_n:.6f} {h_n:.6f}"


class YoloLabelerApp:
    def __init__(self, root, images_dir, labels_dir, classes_path, shuffle=False):
        self.root = root
        self.root.title("YOLO Labeler (Tkinter)")
        self.root.configure(bg=BG_COLOR)
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        os.makedirs(self.labels_dir, exist_ok=True)

        self.class_names = self._load_classes(classes_path)
        if not self.class_names:
            messagebox.showerror("Error", f"No classes found in: {classes_path}")
            sys.exit(1)
        self.current_class_idx = 0

        self.image_paths = self._gather_images(self.images_dir)
        if not self.image_paths:
            messagebox.showerror("Error", f"No images found in: {self.images_dir}")
            sys.exit(1)
        if shuffle:
            random.shuffle(self.image_paths)
        self.index = 0

        # per-image boxes cache: { image_path: [Box, ...] }
        self.boxes_by_image = {}

        # image state
        self.im = None              # PIL Image (original)
        self.im_W = 1
        self.im_H = 1
        self.tk_im = None           # ImageTk (scaled for canvas)
        self.scale = 1.0
        self.offx = 0
        self.offy = 0

        # interaction state
        self.interaction_mode = 'draw'  # 'draw', 'move', 'resize'
        self.resize_handle = None       # e.g., 'tl', 'br', etc.
        self.drag_start_mouse = (0, 0)  # For moving, in image coords
        self.drag_start_box = None      # For moving/resizing, a copy of the box at drag start
        self.temp_rect = None           # For drawing new boxes
        self.selected_idx = None        # index into boxes list
        self.mouse_pos = None
        self.crosshair_h = None
        self.crosshair_v = None

        self._build_ui()
        self._bind_keys()
        self._load_current_image()

    # ----------- UI -----------
    def _build_ui(self):
        topbar = tk.Frame(self.root, bg=BG_COLOR)
        topbar.pack(side=tk.TOP, fill=tk.X, padx=10, pady=6)

        # Class picker
        tk.Label(topbar, text="Class:", fg="white", bg=BG_COLOR).pack(side=tk.LEFT)
        self.class_var = tk.StringVar(value=self.class_names[self.current_class_idx])
        self.class_menu = ttk.Combobox(
            topbar, textvariable=self.class_var, values=self.class_names, state="readonly", width=24
        )
        self.class_menu.pack(side=tk.LEFT, padx=6)
        self.class_menu.bind("<<ComboboxSelected>>", self._on_class_change)

        # Buttons
        btns = [
            ("Prev [P]", self.prev_image),
            ("Next [N]", self.next_image),
            ("Save [S]", self.save_labels),
            ("Undo [Z]", self.undo_last),
            ("Help [H]", self.show_help),
        ]
        for txt, cmd in btns:
            b = tk.Button(topbar, text=txt, command=cmd)
            b.pack(side=tk.LEFT, padx=4)

        # Filename label
        self.filename_var = tk.StringVar(value="")
        tk.Label(topbar, textvariable=self.filename_var, fg="#ddd", bg=BG_COLOR).pack(side=tk.RIGHT)

        # Main area
        main = tk.Frame(self.root, bg=BG_COLOR)
        main.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)

        # Canvas (fixed size for stability)
        self.canvas = tk.Canvas(main, width=CANVAS_W, height=CANVAS_H, bg="#111", highlightthickness=0, cursor="tcross")
        self.canvas.pack(side=tk.LEFT)
        self.canvas.bind("<Button-1>", self._on_left_press)
        self.canvas.bind("<B1-Motion>", self._on_left_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_left_release)
        self.canvas.bind("<Button-3>", self._on_right_click)
        self.canvas.bind("<Motion>", self._on_mouse_move)
        self.canvas.bind("<Leave>", self._on_mouse_leave)

        # Sidebar: boxes list
        side = tk.Frame(main, width=300, bg=BG_COLOR)
        side.pack(side=tk.LEFT, fill=tk.Y, padx=10)
        tk.Label(side, text="Boxes", fg="white", bg=BG_COLOR, font=("Arial", 11, "bold")).pack(anchor="w")
        self.listbox = tk.Listbox(side, height=30)
        self.listbox.pack(fill=tk.BOTH, expand=True)
        self.listbox.bind("<<ListboxSelect>>", self._on_list_select)

        del_btn = tk.Button(side, text="Delete Selected [Del/Backspace]", command=self.delete_selected)
        del_btn.pack(fill=tk.X, pady=6)

        tk.Label(side, text=CONTROLS_HELP_TEXT, fg="#bbb", bg=BG_COLOR, justify="left").pack(anchor="w", pady=4)

    def _bind_keys(self):
        self.root.bind("<KeyPress>", self._on_key_press)
        # Number keys 0..9 -> class id if exists
        for k in range(10):
            self.root.bind(str(k), self._on_digit_key)

    def _on_key_press(self, e):
        # Note: e.char is empty for special keys. e.keysym is better.
        key = e.keysym.lower()
        if key == 's': self.save_labels()
        elif key == 'n': self.next_image()
        elif key == 'p': self.prev_image()
        elif key == 'z': self.undo_last()
        elif key == 'h': self.show_help()
        elif key in ('delete', 'backspace'): self.delete_selected()

    # ----------- Data Loading / Saving -----------
    def _load_classes(self, path) -> List[str]:
        try:
            with open(path, "r", encoding="utf-8") as f:
                names = [ln.strip() for ln in f if ln.strip()]
            return names
        except Exception as e:
            messagebox.showerror("Error loading classes", f"{e}")
            return []

    def _gather_images(self, d) -> List[str]:
        exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        paths = [os.path.join(d, fn) for fn in os.listdir(d) if fn.lower().endswith(exts)]
        paths.sort()
        return paths

    def _current_image_path(self) -> str:
        return self.image_paths[self.index]

    def _label_path_for(self, img_path: str) -> str:
        base = os.path.splitext(os.path.basename(img_path))[0]
        return os.path.join(self.labels_dir, base + ".txt")

    def _load_current_image(self):
        path = self._current_image_path()
        self.filename_var.set(f"{self.index+1}/{len(self.image_paths)}  {os.path.basename(path)}")
        self.mouse_pos = None
        try:
            im = Image.open(path).convert("RGB")
        except Exception as e:
            messagebox.showerror("Image Error", f"Failed to open {path}\n{e}")
            return
        self.im = im
        self.im_W, self.im_H = im.size
        self._compute_scale_and_offsets()
        self._render_tk_image()
        self._load_labels_for(path)
        self.selected_idx = None
        self._refresh_listbox()
        self._redraw()

    def _load_labels_for(self, img_path):
        if img_path in self.boxes_by_image:
            return  # already loaded this session
        lbl_path = self._label_path_for(img_path)
        boxes: List[Box] = []
        if os.path.exists(lbl_path):
            try:
                with open(lbl_path, "r", encoding="utf-8") as f:
                    for ln in f:
                        parts = ln.strip().split()
                        if len(parts) != 5:
                            continue
                        cid = int(parts[0])
                        cx, cy, w, h = map(float, parts[1:])
                        # convert normalized to image coords
                        x1 = (cx - w/2.0) * self.im_W
                        y1 = (cy - h/2.0) * self.im_H
                        x2 = (cx + w/2.0) * self.im_W
                        y2 = (cy + h/2.0) * self.im_H
                        boxes.append(Box(cid, x1, y1, x2, y2))
            except Exception as e:
                messagebox.showwarning("Label Parse", f"Failed parsing {lbl_path}: {e}")
        self.boxes_by_image[img_path] = boxes

    def save_labels(self, quiet=False):
        path = self._current_image_path()
        lbl_path = self._label_path_for(path)
        boxes = self.boxes_by_image.get(path, [])

        # Avoid creating empty files for images that have never been labeled.
        # If a file exists and boxes are empty, we overwrite it to clear them.
        if not boxes and not os.path.exists(lbl_path):
            return

        try:
            with open(lbl_path, "w", encoding="utf-8") as f:
                for b in boxes:
                    yolo_str = b.to_yolo(self.im_W, self.im_H)
                    if yolo_str:
                        f.write(yolo_str + "\n")
            if not quiet:
                self._status("Saved " + os.path.basename(lbl_path))
        except Exception as e:
            messagebox.showerror("Save Error", f"Failed saving {lbl_path}\n{e}")

    # ----------- Navigation -----------
    def next_image(self):
        self.save_labels(quiet=True)  # Auto-save before switching
        if self.index < len(self.image_paths) - 1:
            self.index += 1
            self._load_current_image()
        else:
            self._status("Last image")

    def prev_image(self):
        self.save_labels(quiet=True)  # Auto-save before switching
        if self.index > 0:
            self.index -= 1
            self._load_current_image()
        else:
            self._status("First image")

    # ----------- Drawing helpers -----------
    def _compute_scale_and_offsets(self):
        # Fit original image into fixed-size canvas, preserve aspect
        W, H = self.im_W, self.im_H
        # ensure positive denom
        sx = CANVAS_W / max(1, W)
        sy = CANVAS_H / max(1, H)
        self.scale = min(sx, sy)
        dispW = max(1, int(W * self.scale))
        dispH = max(1, int(H * self.scale))
        # center image on canvas
        self.offx = (CANVAS_W - dispW) // 2
        self.offy = (CANVAS_H - dispH) // 2

    def _render_tk_image(self):
        W, H = self.im_W, self.im_H
        dispW = max(1, int(W * self.scale))
        dispH = max(1, int(H * self.scale))
        disp = self.im.resize((dispW, dispH), Image.Resampling.LANCZOS)
        self.tk_im = ImageTk.PhotoImage(disp)

    def _img_to_canvas(self, x, y) -> Tuple[float, float]:
        return (self.offx + x * self.scale, self.offy + y * self.scale)

    def _canvas_to_img(self, x, y) -> Tuple[float, float]:
        return ((x - self.offx) / self.scale, (y - self.offy) / self.scale)

    def _inside_image_canvas(self, x, y) -> bool:
        # is canvas point (x,y) inside the displayed image rect?
        dispW = int(self.im_W * self.scale)
        dispH = int(self.im_H * self.scale)
        return (self.offx <= x <= self.offx + dispW) and (self.offy <= y <= self.offy + dispH)

    def _clamp_img_coords(self, x, y) -> Tuple[float, float]:
        return (max(0, min(self.im_W, x)), max(0, min(self.im_H, y)))

    def _redraw(self):
        self.canvas.delete("all")
        # draw image
        self.canvas.create_image(self.offx, self.offy, image=self.tk_im, anchor="nw")
        # draw boxes
        boxes = self.boxes_by_image.get(self._current_image_path(), [])
        for i, b in enumerate(boxes):
            x1_c, y1_c = self._img_to_canvas(min(b.x1, b.x2), min(b.y1, b.y2))
            x2_c, y2_c = self._img_to_canvas(max(b.x1, b.x2), max(b.y1, b.y2))
            outline = "#00ff88" if i == self.selected_idx else "#00a2ff"
            self.canvas.create_rectangle(x1_c, y1_c, x2_c, y2_c, outline=outline, width=2)
            # class label
            label = self.class_names[b.cls] if 0 <= b.cls < len(self.class_names) else str(b.cls)
            self.canvas.create_text(x1_c+4, y1_c+10, text=label, anchor="w", fill="white", font=("Arial", 10, "bold"))

            # Draw handles if selected
            if i == self.selected_idx:
                handles = self._get_handles_for_box(b)
                for handle in handles.values():
                    self.canvas.create_rectangle(handle, fill='#00ff88', outline='black', width=1)

        # temp rect while drawing
        if self.interaction_mode == 'draw' and self.temp_rect is not None:
            (x1, y1, x2, y2) = self.temp_rect
            self.canvas.create_rectangle(x1, y1, x2, y2, outline="#ffcc00", width=2, dash=(4, 2))

    def _refresh_listbox(self):
        self.listbox.delete(0, tk.END)
        boxes = self.boxes_by_image.get(self._current_image_path(), [])
        for i, b in enumerate(boxes):
            clsname = self.class_names[b.cls] if 0 <= b.cls < len(self.class_names) else str(b.cls)
            x1 = int(min(b.x1, b.x2))
            y1 = int(min(b.y1, b.y2))
            x2 = int(max(b.x1, b.x2))
            y2 = int(max(b.y1, b.y2))
            self.listbox.insert(tk.END, f"[{i}] {clsname}  ({x1},{y1})–({x2},{y2})")
        if self.selected_idx is not None and 0 <= self.selected_idx < self.listbox.size():
            self.listbox.select_set(self.selected_idx)
            self.listbox.activate(self.selected_idx)

    # ----------- Mouse handlers -----------
    def _update_crosshairs(self, e):
        # Delete old ones if they exist
        if self.crosshair_h: self.canvas.delete(self.crosshair_h)
        if self.crosshair_v: self.canvas.delete(self.crosshair_v)

        # If dragging or outside image, do nothing
        if self.interaction_mode != 'draw' or not self._inside_image_canvas(e.x, e.y):
            self.crosshair_h, self.crosshair_v = None, None
            return

        # Create new ones
        self.crosshair_h = self.canvas.create_line(0, e.y, CANVAS_W, e.y, fill="#fff", dash=(2, 4), width=1)
        self.crosshair_v = self.canvas.create_line(e.x, 0, e.x, CANVAS_H, fill="#fff", dash=(2, 4), width=1)

    def _get_box_at_coords(self, ix, iy):
        """Find the topmost box index at given image coordinates."""
        boxes = self.boxes_by_image.get(self._current_image_path(), [])
        # Iterate in reverse to find the topmost box first
        for i in range(len(boxes) - 1, -1, -1):
            b = boxes[i]
            x1, y1 = min(b.x1, b.x2), min(b.y1, b.y2)
            x2, y2 = max(b.x1, b.x2), max(b.y1, b.y2)
            if x1 <= ix <= x2 and y1 <= iy <= y2:
                return i
        return None

    def _get_handles_for_box(self, box: Box) -> dict:
        """Get a dictionary of canvas coordinates for a box's resize handles."""
        x1_c, y1_c = self._img_to_canvas(box.x1, box.y1)
        x2_c, y2_c = self._img_to_canvas(box.x2, box.y2)
        
        x_min, x_max = sorted((x1_c, x2_c))
        y_min, y_max = sorted((y1_c, y2_c))

        h_size = HANDLE_SIZE / 2
        return {
            'tl': (x_min - h_size, y_min - h_size, x_min + h_size, y_min + h_size),
            'tr': (x_max - h_size, y_min - h_size, x_max + h_size, y_min + h_size),
            'bl': (x_min - h_size, y_max - h_size, x_min + h_size, y_max + h_size),
            'br': (x_max - h_size, y_max - h_size, x_max + h_size, y_max + h_size),
            't': (x_min + (x_max - x_min)/2 - h_size, y_min - h_size, x_min + (x_max - x_min)/2 + h_size, y_min + h_size),
            'b': (x_min + (x_max - x_min)/2 - h_size, y_max - h_size, x_min + (x_max - x_min)/2 + h_size, y_max + h_size),
            'l': (x_min - h_size, y_min + (y_max - y_min)/2 - h_size, x_min + h_size, y_min + (y_max - y_min)/2 + h_size),
            'r': (x_max - h_size, y_min + (y_max - y_min)/2 - h_size, x_max + h_size, y_min + (y_max - y_min)/2 + h_size),
        }

    def _get_handle_at_coords(self, cx, cy) -> str | None:
        """Check if canvas coordinates are over a handle of the selected box."""
        if self.selected_idx is None:
            return None
        
        boxes = self.boxes_by_image.get(self._current_image_path(), [])
        if not (0 <= self.selected_idx < len(boxes)):
            return None
        selected_box = boxes[self.selected_idx]
        handles = self._get_handles_for_box(selected_box)

        for name, (x1, y1, x2, y2) in handles.items():
            if x1-2 <= cx <= x2+2 and y1-2 <= cy <= y2+2: # Add tolerance
                return name
        return None

    def _on_mouse_move(self, e):
        self.mouse_pos = (e.x, e.y)
        
        # Update crosshairs (but not during move/resize)
        if self.interaction_mode == 'draw':
            self._update_crosshairs(e)
        
        # Update cursor
        if self.interaction_mode != 'draw': # If we are already dragging, don't change cursor
            return

        cursor_to_set = "tcross" # Default
        handle = self._get_handle_at_coords(e.x, e.y)
        
        if handle:
            # Use more cross-platform cursor names
            if handle in ('t', 'b'):
                cursor_to_set = "sb_v_double_arrow"
            elif handle in ('l', 'r'):
                cursor_to_set = "sb_h_double_arrow"
            else: # Diagonal handles ('tl', 'tr', 'bl', 'br')
                # No great universal diagonal cursor, use a general move cursor
                cursor_to_set = "fleur"
        else:
            ix, iy = self._canvas_to_img(e.x, e.y)
            if self._get_box_at_coords(ix, iy) is not None:
                # Use 'fleur' to indicate the box can be moved
                cursor_to_set = "fleur"
        
        # Set cursor with a fallback to prevent crashes
        try:
            if self.canvas.cget("cursor") != cursor_to_set:
                self.canvas.config(cursor=cursor_to_set)
        except tk.TclError:
            # If a cursor is still not found on a specific OS, fallback to a default
            if self.canvas.cget("cursor") != "crosshair":
                self.canvas.config(cursor="crosshair")

    def _on_mouse_leave(self, e):
        self.mouse_pos = None
        self._update_crosshairs(e)

    def _on_left_press(self, e):
        if not self._inside_image_canvas(e.x, e.y):
            return

        ix, iy = self._canvas_to_img(e.x, e.y)
        
        # Check for handle grab first
        handle = self._get_handle_at_coords(e.x, e.y)
        if handle:
            self.interaction_mode = 'resize'
            self.resize_handle = handle
            boxes = self.boxes_by_image.get(self._current_image_path(), [])
            box = boxes[self.selected_idx]
            
            # Set up drag_start_box with corners oriented for resizing
            # This makes the drag logic simpler
            self.drag_start_box = copy.copy(box)
            c_x1, c_y1 = sorted((box.x1, box.x2)), sorted((box.y1, box.y2))
            
            # The point we drag is p1, the opposite corner is p2
            p1, p2 = [0,0], [0,0]
            if 'l' in handle: p1[0] = c_x1[1]; p2[0] = c_x1[0]
            if 'r' in handle: p1[0] = c_x1[0]; p2[0] = c_x1[1]
            if 't' in handle: p1[1] = c_y1[1]; p2[1] = c_y1[0]
            if 'b' in handle: p1[1] = c_y1[0]; p2[1] = c_y1[1]
            
            # For edge handles, one coordinate of p1/p2 is not set, so fix it
            if 'l' in handle or 'r' in handle: p1[1], p2[1] = box.y1, box.y2
            if 't' in handle or 'b' in handle: p1[0], p2[0] = box.x1, box.x2

            box.x1, box.y1 = p1[0], p1[1]
            box.x2, box.y2 = p2[0], p2[1]
            return

        # Check for selection/move
        box_idx = self._get_box_at_coords(ix, iy)
        if box_idx is not None:
            self.interaction_mode = 'move'
            self.selected_idx = box_idx
            boxes = self.boxes_by_image.get(self._current_image_path(), [])
            self.drag_start_box = copy.copy(boxes[self.selected_idx])
            self.drag_start_mouse = (ix, iy)
            self._refresh_listbox()
            self._redraw()
            return

        # If nothing else, start drawing a new box
        self.interaction_mode = 'draw'
        self.selected_idx = None
        self.temp_rect = (e.x, e.y, e.x, e.y)
        self._redraw()

    def _on_left_drag(self, e):
        ix, iy = self._canvas_to_img(e.x, e.y)
        ix, iy = self._clamp_img_coords(ix, iy)

        if self.interaction_mode == 'draw':
            if self.temp_rect is None: return
            x1, y1 = self.temp_rect[0], self.temp_rect[1]
            cx = min(max(e.x, self.offx), self.offx + int(self.im_W * self.scale))
            cy = min(max(e.y, self.offy), self.offy + int(self.im_H * self.scale))
            self.temp_rect = (x1, y1, cx, cy)
            self._redraw()

        elif self.interaction_mode == 'resize':
            if self.selected_idx is None: return
            boxes = self.boxes_by_image.get(self._current_image_path(), [])
            box = boxes[self.selected_idx]
            
            # Here, box.x1,y1 is the corner being dragged, x2,y2 is stationary
            if 'l' in self.resize_handle or 'r' in self.resize_handle: box.x1 = ix
            if 't' in self.resize_handle or 'b' in self.resize_handle: box.y1 = iy
            self._redraw()

        elif self.interaction_mode == 'move':
            if self.selected_idx is None or self.drag_start_box is None: return
            
            dx = ix - self.drag_start_mouse[0]
            dy = iy - self.drag_start_mouse[1]

            boxes = self.boxes_by_image.get(self._current_image_path(), [])
            box = boxes[self.selected_idx]
            
            box.x1 = self.drag_start_box.x1 + dx
            box.y1 = self.drag_start_box.y1 + dy
            box.x2 = self.drag_start_box.x2 + dx
            box.y2 = self.drag_start_box.y2 + dy
            self._redraw()

    def _on_left_release(self, e):
        if self.interaction_mode == 'draw':
            if self.temp_rect is None: return
            x1c, y1c, x2c, y2c = self.temp_rect
            self.temp_rect = None
            
            ix1, iy1 = self._canvas_to_img(x1c, y1c)
            ix2, iy2 = self._canvas_to_img(x2c, y2c)
            
            x1, x2 = sorted([ix1, ix2])
            y1, y2 = sorted([iy1, iy2])

            if (x2 - x1) < MIN_BOX_PIXELS or (y2 - y1) < MIN_BOX_PIXELS:
                self._status("Box too small, ignored")
                self._redraw()
            else:
                b = Box(self.current_class_idx, x1, y1, x2, y2)
                boxes = self.boxes_by_image.get(self._current_image_path(), [])
                boxes.append(b)
                self.boxes_by_image[self._current_image_path()] = boxes
                self.selected_idx = len(boxes) - 1
                self._refresh_listbox()
                self._redraw()

        elif self.interaction_mode in ('resize', 'move'):
            if self.selected_idx is not None:
                # Finalize coordinates by sorting
                boxes = self.boxes_by_image.get(self._current_image_path(), [])
                box = boxes[self.selected_idx]
                x_min, x_max = sorted((box.x1, box.x2))
                y_min, y_max = sorted((box.y1, box.y2))
                box.x1, box.x2 = x_min, x_max
                box.y1, box.y2 = y_min, y_max
            self._refresh_listbox()
            self._redraw()

        # Reset state
        self.interaction_mode = 'draw'
        self.resize_handle = None
        self.drag_start_box = None
        self.canvas.config(cursor="tcross")

    def _on_right_click(self, e):
        # select the first box containing this point (image coords)
        if not self._inside_image_canvas(e.x, e.y):
            return
        ix, iy = self._canvas_to_img(e.x, e.y)
        box_idx = self._get_box_at_coords(ix, iy)
        if box_idx is not None:
            self.selected_idx = box_idx
        else:
            self.selected_idx = None # Deselect if clicking background
        self._refresh_listbox()
        self._redraw()

    # ----------- Listbox/select/delete -----------
    def _on_list_select(self, e):
        sel = self.listbox.curselection()
        if sel:
            self.selected_idx = sel[0]
            self._redraw()

    def delete_selected(self):
        boxes = self.boxes_by_image.get(self._current_image_path(), [])
        if self.selected_idx is None or not (0 <= self.selected_idx < len(boxes)):
            self._status("No selection to delete")
            return
        
        del boxes[self.selected_idx]
        self.selected_idx = None
        self._refresh_listbox()
        self._redraw()

    def undo_last(self):
        boxes = self.boxes_by_image.get(self._current_image_path(), [])
        if boxes:
            boxes.pop()
            self.selected_idx = None
            self._refresh_listbox()
            self._redraw()
        else:
            self._status("Nothing to undo")

    # ----------- Class handling -----------
    def _on_class_change(self, e):
        name = self.class_var.get()
        if name in self.class_names:
            self.current_class_idx = self.class_names.index(name)
            # If a box is selected, change its class
            boxes = self.boxes_by_image.get(self._current_image_path(), [])
            if self.selected_idx is not None and 0 <= self.selected_idx < len(boxes):
                boxes[self.selected_idx].cls = self.current_class_idx
                self._refresh_listbox()
                self._redraw()


    def _on_digit_key(self, e):
        try:
            k = int(e.char)
        except Exception:
            return
        if 0 <= k < len(self.class_names):
            self.current_class_idx = k
            self.class_var.set(self.class_names[k])
            # If a box is selected, change its class
            boxes = self.boxes_by_image.get(self._current_image_path(), [])
            if self.selected_idx is not None and 0 <= self.selected_idx < len(boxes):
                boxes[self.selected_idx].cls = k
                self._refresh_listbox()
                self._redraw()

    # ----------- Help/status -----------
    def _status(self, msg):
        self.filename_var.set(f"{self.index+1}/{len(self.image_paths)}  {os.path.basename(self._current_image_path())}   — {msg}")

    def show_help(self):
        messagebox.showinfo("Help", HELP_MESSAGE)


class PathSelector:
    """A simple GUI to select paths for images, labels, and classes."""
    def __init__(self, root):
        self.root = root
        self.root.title("Select Paths")
        self.paths = {}

        self.root.geometry("600x180")

        # Use ttk for a more modern look
        frame = ttk.Frame(root, padding="10")
        frame.pack(expand=True, fill=tk.BOTH)
        frame.columnconfigure(1, weight=1)

        # Images
        ttk.Label(frame, text="Images Folder:").grid(row=0, column=0, sticky="w", pady=5, padx=5)
        self.images_var = tk.StringVar()
        ttk.Entry(frame, textvariable=self.images_var).grid(row=0, column=1, sticky="ew", padx=5)
        ttk.Button(frame, text="Browse...", command=self.select_images).grid(row=0, column=2, padx=5)

        # Labels
        ttk.Label(frame, text="Labels Folder (optional):").grid(row=1, column=0, sticky="w", pady=5, padx=5)
        self.labels_var = tk.StringVar()
        ttk.Entry(frame, textvariable=self.labels_var).grid(row=1, column=1, sticky="ew", padx=5)
        ttk.Button(frame, text="Browse...", command=self.select_labels).grid(row=1, column=2, padx=5)

        # Classes
        ttk.Label(frame, text="Classes File:").grid(row=2, column=0, sticky="w", pady=5, padx=5)
        self.classes_var = tk.StringVar()
        ttk.Entry(frame, textvariable=self.classes_var).grid(row=2, column=1, sticky="ew", padx=5)
        ttk.Button(frame, text="Browse...", command=self.select_classes).grid(row=2, column=2, padx=5)

        # Start button
        start_button = ttk.Button(frame, text="Start Labeling", command=self.start)
        start_button.grid(row=3, column=1, columnspan=2, pady=15)

    def select_images(self):
        path = filedialog.askdirectory(title="Select Images Folder", initialdir=".")
        if path:
            self.images_var.set(path)

    def select_labels(self):
        path = filedialog.askdirectory(title="Select Labels Folder", initialdir=".")
        if path:
            self.labels_var.set(path)

    def select_classes(self):
        path = filedialog.askopenfilename(title="Select Classes File", filetypes=[("Text files", "*.txt")], initialdir=".")
        if path:
            self.classes_var.set(path)

    def start(self):
        images_dir = self.images_var.get()
        labels_dir = self.labels_var.get()
        classes_path = self.classes_var.get()

        if not images_dir or not os.path.isdir(images_dir):
            messagebox.showerror("Error", "Please select a valid images folder.")
            return
        if not classes_path or not os.path.isfile(classes_path):
            messagebox.showerror("Error", "Please select a valid classes file.")
            return

        if not labels_dir:
            labels_dir = "labels" # Create in CWD
            os.makedirs(labels_dir, exist_ok=True)

        self.paths = {
            "images": images_dir,
            "labels": labels_dir,
            "classes": classes_path,
            "shuffle": False, # Not offered in GUI
        }
        self.root.destroy()

def get_paths_from_gui():
    """Shows a path selection dialog and returns the chosen paths."""
    root = tk.Tk()
    selector = PathSelector(root)
    root.mainloop()
    return selector.paths


def parse_args():
    ap = argparse.ArgumentParser(description="Simple YOLO Labeling Tool (Tkinter)")
    ap.add_argument("--images", required=True, help="Folder with images")
    ap.add_argument("--labels", required=True, help="Folder to write YOLO .txt labels")
    ap.add_argument("--classes", required=True, help="Path to classes.txt (one class per line)")
    ap.add_argument("--shuffle", action="store_true", help="Shuffle image order")
    return ap.parse_args()


def main():
    # If CLI args are given, use them. Otherwise, open path selection GUI.
    if len(sys.argv) > 1:
        args = parse_args()
        images_dir, labels_dir, classes_path, shuffle = args.images, args.labels, args.classes, args.shuffle
    else:
        paths = get_paths_from_gui()
        if not paths:  # User closed the window
            return
        images_dir = paths["images"]
        labels_dir = paths["labels"]
        classes_path = paths["classes"]
        shuffle = paths["shuffle"]

    root = tk.Tk()
    # Use a stable fixed window size to avoid 0-dimension canvas issues
    root.geometry(f"{CANVAS_W+360}x{CANVAS_H+120}")
    root.minsize(CANVAS_W+360, CANVAS_H+120)
    app = YoloLabelerApp(root, images_dir, labels_dir, classes_path, shuffle=shuffle)
    root.mainloop()


if __name__ == "__main__":
    main()
