import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageTk
except ImportError:
    import sys
    import tkinter.messagebox as tkmb
    root = tk.Tk()
    root.withdraw()
    tkmb.showerror("Помилка", "Необхідно встановити бібліотеку Pillow.\nВиконайте в терміналі: pip install Pillow")
    sys.exit(1)

class PatternRecognitionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Лабораторна робота №1: Система розпізнавання")
        self.root.geometry("850x550")
        
        self.grid_rows = 5
        self.grid_cols = 5
        
        self.classes = ['0', '1', '2', '3', '4']
        self.classes_data = {c: [] for c in self.classes}
        self.cluster_centers = {}
        
        self.setup_ui()
        self.init_canvas()
        
    def setup_ui(self):
        # Ліва панель: Полотно для малювання і завантаження
        left_frame = tk.Frame(self.root, padx=10, pady=10)
        left_frame.pack(side=tk.LEFT, fill=tk.Y)
        
        tk.Label(left_frame, text="Малювання образу:", font=("Arial", 12, "bold")).pack()
        self.canvas_width = 250
        self.canvas_height = 250
        self.canvas = tk.Canvas(left_frame, width=self.canvas_width, height=self.canvas_height, bg='white', cursor="cross", relief=tk.SUNKEN, bd=2)
        self.canvas.pack(pady=5)
        
        btn_frame1 = tk.Frame(left_frame)
        btn_frame1.pack(fill=tk.X, pady=5)
        tk.Button(btn_frame1, text="Очистити", command=self.clear_canvas, width=15).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame1, text="Завантажити BMP", command=self.load_image, width=15).pack(side=tk.RIGHT, padx=5)
        
        # Центральна панель: Налаштування та Навчання
        mid_frame = tk.Frame(self.root, padx=10, pady=10)
        mid_frame.pack(side=tk.LEFT, fill=tk.Y)
        
        tk.Label(mid_frame, text="Вибір міри відстані:", font=("Arial", 10, "bold")).pack(anchor=tk.W)
        self.dist_metric = tk.StringVar(value="euclidean")
        tk.Radiobutton(mid_frame, text="Евклідова норма", variable=self.dist_metric, value="euclidean").pack(anchor=tk.W)
        tk.Radiobutton(mid_frame, text="Манхетенська норма", variable=self.dist_metric, value="manhattan").pack(anchor=tk.W)
        tk.Radiobutton(mid_frame, text="Норма Чебишева", variable=self.dist_metric, value="chebyshev").pack(anchor=tk.W)
        
        tk.Label(mid_frame, text="\nРежим навчання:", font=("Arial", 10, "bold")).pack(anchor=tk.W, pady=(10, 0))
        tk.Button(mid_frame, text="Авто-навчання з папки", command=self.train_from_folder, bg="#ffeb99").pack(fill=tk.X, pady=(0, 5))
        tk.Label(mid_frame, text="Намалюйте/завантажте\nта додайте до класу:").pack(anchor=tk.W)
        for c in self.classes:
            tk.Button(mid_frame, text=f"Додати еталон для '{c}'", command=lambda cls=c: self.train_class(cls)).pack(fill=tk.X, pady=2)
            
        tk.Label(mid_frame, text="\nРежим розпізнавання:", font=("Arial", 10, "bold")).pack(anchor=tk.W, pady=(10, 0))
        tk.Button(mid_frame, text="Розпізнати", command=self.recognize, bg="lightgreen", font=("Arial", 10, "bold"), height=2).pack(fill=tk.X, pady=5)
        
        # Права панель: Логи та вектори ознак
        right_frame = tk.Frame(self.root, padx=10, pady=10)
        right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        tk.Label(right_frame, text="Вектори ознак та результати:", font=("Arial", 10, "bold")).pack(anchor=tk.W)
        
        scroll = tk.Scrollbar(right_frame)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.text_log = tk.Text(right_frame, width=40, height=25, yscrollcommand=scroll.set)
        self.text_log.pack(fill=tk.BOTH, expand=True)
        scroll.config(command=self.text_log.yview)
        
    def init_canvas(self):
        self.image1 = Image.new("RGB", (self.canvas_width, self.canvas_height), "white")
        self.draw = ImageDraw.Draw(self.image1)
        self.canvas.bind("<B1-Motion>", self.paint)
        
    def paint(self, event):
        x1, y1 = (event.x - 6), (event.y - 6)
        x2, y2 = (event.x + 6), (event.y + 6)
        self.canvas.create_oval(x1, y1, x2, y2, fill="black", outline="black")
        self.draw.ellipse([x1, y1, x2, y2], fill="black")
        
    def clear_canvas(self):
        self.canvas.delete("all")
        self.image1 = Image.new("RGB", (self.canvas_width, self.canvas_height), "white")
        self.draw = ImageDraw.Draw(self.image1)
        
    def load_image(self):
        filepath = filedialog.askopenfilename(filetypes=[("BMP files", "*.bmp"), ("All files", "*.*")])
        if not filepath:
            return
        try:
            img = Image.open(filepath).convert("RGB")
            # Масштабуємо зображення, щоб воно помістилось на полотно
            img = img.resize((self.canvas_width, self.canvas_height))
            self.image1 = img
            self.draw = ImageDraw.Draw(self.image1)
            
            self.tk_img = ImageTk.PhotoImage(img)
            self.canvas.delete("all")
            self.canvas.create_image(0, 0, image=self.tk_img, anchor=tk.NW)
            self.log("Зображення завантажено.")
        except Exception as e:
            messagebox.showerror("Помилка", f"Не вдалося завантажити зображення: {e}")

    def extract_features(self):

        gray = self.image1.convert('L')
        arr = np.array(gray)
        
        
        black_pixels = np.where(arr < 128)
        if len(black_pixels[0]) == 0:
            return None, None
            
        min_y, max_y = np.min(black_pixels[0]), np.max(black_pixels[0])
        min_x, max_x = np.min(black_pixels[1]), np.max(black_pixels[1])
        
        cropped = arr[min_y:max_y+1, min_x:max_x+1]
        h, w = cropped.shape
        
        abs_vector = []
        cell_h = h / self.grid_rows
        cell_w = w / self.grid_cols
        
        for r in range(self.grid_rows):
            for c in range(self.grid_cols):
                r_start = int(r * cell_h)
                r_end = int((r + 1) * cell_h)
                c_start = int(c * cell_w)
                c_end = int((c + 1) * cell_w)
                
                if r_end == r_start: r_end += 1
                if c_end == c_start: c_end += 1
                
                cell = cropped[r_start:r_end, c_start:c_end]
                
                black_count = np.sum(cell < 128)
                abs_vector.append(black_count)
                
        abs_vector = np.array(abs_vector, dtype=float)
        
        # Нормування вектора ознак
        max_val = np.max(abs_vector)
        if max_val > 0:
            norm_vector = abs_vector / max_val
        else:
            norm_vector = abs_vector
            
        return abs_vector, norm_vector

    def train_from_folder(self):
        folder_path = filedialog.askdirectory(title="Виберіть папку з папками класів (0, 1, 2, 3, 4)")
        if not folder_path:
            return
            
        import os
        loaded_count = 0
        
        for cls in self.classes:
            cls_dir = os.path.join(folder_path, cls)
            if not os.path.exists(cls_dir):
                continue
                
            for filename in os.listdir(cls_dir):
                if filename.lower().endswith('.bmp'):
                    filepath = os.path.join(cls_dir, filename)
                    try:
                        img = Image.open(filepath).convert("RGB")
                        img = img.resize((self.canvas_width, self.canvas_height))
                        
                        self.image1 = img
                        abs_vec, norm_vec = self.extract_features()
                        
                        if norm_vec is not None:
                            self.classes_data[cls].append(norm_vec)
                            loaded_count += 1
                    except Exception as e:
                        print(f"Помилка {filepath}: {e}")
                        
            if self.classes_data[cls]:
                vectors = np.array(self.classes_data[cls])
                self.cluster_centers[cls] = np.mean(vectors, axis=0)
                self.log(f"Клас '{cls}': автоматично вивчено {len(self.classes_data[cls])} еталонів.")
                
        if loaded_count > 0:
            self.clear_canvas()
            messagebox.showinfo("Успіх", f"Авто-навчання завершено!\nЗагалом оброблено {loaded_count} зображень.")
        else:
            messagebox.showwarning("Увага", "Не знайдено .bmp файлів у підпапках (мають називатися 0, 1, 2, 3, 4).")

    def train_class(self, cls):
        abs_vec, norm_vec = self.extract_features()
        if norm_vec is None:
            messagebox.showwarning("Порожньо", "Полотно порожнє! Намалюйте або завантажте зображення.")
            return
            
        self.classes_data[cls].append(norm_vec)
        
        # Формування кластера за математичним сподіванням (метод порівняння з еталоном)
        vectors = np.array(self.classes_data[cls])
        self.cluster_centers[cls] = np.mean(vectors, axis=0)
        
        self.log(f"--- Навчання: Клас '{cls}' ---")
        self.log(f"Абсолютний вектор:\n{np.round(abs_vec, 1).tolist()}")
        self.log(f"Нормований вектор:\n{np.round(norm_vec, 2).tolist()}\n")
        
        messagebox.showinfo("Успіх", f"Образ успішно додано до класу '{cls}' як навчальний зразок.")
        self.clear_canvas()
        
    def recognize(self):
        if not self.cluster_centers:
            messagebox.showwarning("Увага", "Система не навчена! Спочатку додайте еталони до класів.")
            return
            
        abs_vec, norm_vec = self.extract_features()
        if norm_vec is None:
            messagebox.showwarning("Порожньо", "Полотно порожнє! Намалюйте або завантажте зображення.")
            return
            
        self.log("--- РОЗПІЗНАВАННЯ ---")
        self.log(f"Абсолютний вектор:\n{np.round(abs_vec, 1).tolist()}")
        self.log(f"Нормований вектор:\n{np.round(norm_vec, 2).tolist()}")
        
        metric = self.dist_metric.get()
        metric_names = {
            "euclidean": "Евклідова",
            "manhattan": "Манхетенська",
            "chebyshev": "Чебишева"
        }
        self.log(f"Використана відстань: {metric_names[metric]}")
        
        distances = {}
        for cls, center in self.cluster_centers.items():
            if metric == "euclidean":
                d = np.sqrt(np.sum((norm_vec - center)**2))
            elif metric == "manhattan":
                d = np.sum(np.abs(norm_vec - center))
            elif metric == "chebyshev":
                d = np.max(np.abs(norm_vec - center))
            distances[cls] = d
            self.log(f"D(образ, клас '{cls}') = {d:.4f}")
            
        best_class = min(distances, key=distances.get)
        self.log(f">>> РЕЗУЛЬТАТ: Клас '{best_class}' <<<\n")
        
        messagebox.showinfo("Результат", f"Програма розпізнала цифру: {best_class}\nВідстань: {distances[best_class]:.4f}")

    def log(self, text):
        self.text_log.insert(tk.END, text + "\n")
        self.text_log.see(tk.END)

if __name__ == "__main__":
    root = tk.Tk()
    app = PatternRecognitionApp(root)
    root.mainloop()
