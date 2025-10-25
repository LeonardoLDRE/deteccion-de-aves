import tkinter as tk
from tkinter import ttk, filedialog
import cv2
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf
import os
import csv
from datetime import datetime
import threading
import time
import psutil
import shutil

class BirdDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AVIANA - Sistema Profesional de Detección de Aves")
        self.root.geometry("1400x900")
        self.root.configure(bg="#0f172a")
        
        # Variables de estado
        self.is_detecting = False
        self.model = None
        self.class_names = []
        self.ultima_clase = None
        self.detection_count = 0
        self.start_time = None
        
        # Configuración de especies - CLAVES EN MAYÚSCULAS para coincidir con el modelo
        self.species_data = {
            "AMERICAN GOLDFINCH": {"icon": "🦜", "name": "Jilguero Americano", "count": 0, "color": "#f59e0b"},
            "BARN OWL": {"icon": "🦉", "name": "Lechuza Común", "count": 0, "color": "#6b7280"},
            "CARMINE BEE-EATER": {"icon": "🐦", "name": "Abejaruco Carmesí", "count": 0, "color": "#ef4444"},
            "DOWNY WOODPECKER": {"icon": "🐦", "name": "Pájaro Carpintero", "count": 0, "color": "#84cc16"},
            "EMPEROR PENGUN": {"icon": "🐧", "name": "Pingüino Emperador", "count": 0, "color": "#0ea5e9"},
            "FLAMINGO": {"icon": "🦩", "name": "Flamenco", "count": 0, "color": "#ec4899"}
        }
        
        # Configurar el modelo
        self.setup_model()
        
        # Crear interfaz
        self.create_interface()
        
        # Iniciar monitoreo
        self.start_system_monitoring()
    
    def setup_model(self):
        def load_model():
            try:
                model_path = "my_model"
                self.model = tf.keras.layers.TFSMLayer(model_path, call_endpoint="serving_default")
                
                test_dir = "test_images"
                self.class_names = sorted([d for d in os.listdir(test_dir) 
                                         if os.path.isdir(os.path.join(test_dir, d))])
                
                print(f"🔍 Clases detectadas en el modelo: {self.class_names}")
                
                self.log_file = "detecciones_profesional.csv"
                if not os.path.exists(self.log_file):
                    with open(self.log_file, "w", newline="", encoding='utf-8') as f:
                        writer = csv.writer(f)
                        writer.writerow(["Timestamp", "Fecha", "Hora", "Especie", "Confianza (%)"])
                
                self.update_status("✅ Sistema inicializado - Modelo cargado", "success")
                self.start_btn.config(state="normal")
                
            except Exception as e:
                self.update_status(f"❌ Error: {str(e)}", "error")
                print(f"Error cargando modelo: {e}")
        
        threading.Thread(target=load_model, daemon=True).start()
    
    def create_interface(self):
        # Header
        self.create_header()
        
        # Main container
        main_frame = tk.Frame(self.root, bg="#0f172a")
        main_frame.pack(fill="both", expand=True, padx=20, pady=10)
        
        # Left panel
        left_frame = tk.Frame(main_frame, bg="#0f172a")
        left_frame.pack(side="left", fill="both", expand=True, padx=(0, 10))
        
        # Right panel
        right_frame = tk.Frame(main_frame, bg="#0f172a", width=400)
        right_frame.pack(side="right", fill="y", padx=(10, 0))
        right_frame.pack_propagate(False)
        
        self.create_video_section(left_frame)
        self.create_controls_section(left_frame)
        self.create_analytics_section(right_frame)
        self.create_species_section(right_frame)
    
    def create_header(self):
        header = tk.Frame(self.root, bg="#1e293b", height=80)
        header.pack(fill="x", padx=0, pady=0)
        header.pack_propagate(False)
        
        # Logo
        logo_frame = tk.Frame(header, bg="#1e293b")
        logo_frame.pack(side="left", padx=30, pady=20)
        
        tk.Label(
            logo_frame,
            text="🦅 AVIANA",
            font=("Arial", 24, "bold"),
            fg="#60a5fa",
            bg="#1e293b"
        ).pack(side="left")
        
        tk.Label(
            logo_frame,
            text="Sistema Profesional de Detección de Aves",
            font=("Arial", 14),
            fg="#94a3b8",
            bg="#1e293b"
        ).pack(side="left", padx=(15, 0))
        
        # Status
        status_frame = tk.Frame(header, bg="#1e293b")
        status_frame.pack(side="right", padx=30, pady=20)
        
        self.system_status = tk.Label(
            status_frame,
            text="🟢 SISTEMA ACTIVO",
            font=("Arial", 12, "bold"),
            fg="#10b981",
            bg="#1e293b"
        )
        self.system_status.pack(side="right", padx=(20, 0))
        
        self.cpu_usage = tk.Label(
            status_frame,
            text="CPU: 0%",
            font=("Arial", 11),
            fg="#94a3b8",
            bg="#1e293b"
        )
        self.cpu_usage.pack(side="right", padx=(20, 0))
    
    def create_video_section(self, parent):
        video_card = tk.Frame(parent, bg="#1e293b", relief="raised", bd=1)
        video_card.pack(fill="both", expand=True, pady=(0, 15))
        
        # Header
        video_header = tk.Frame(video_card, bg="#334155")
        video_header.pack(fill="x", padx=2, pady=2)
        
        tk.Label(
            video_header,
            text="🎥 VISUALIZACIÓN EN TIEMPO REAL",
            font=("Arial", 16, "bold"),
            fg="white",
            bg="#334155"
        ).pack(side="left", padx=15, pady=12)
        
        self.video_status = tk.Label(
            video_header,
            text="Cámara: Inactiva",
            font=("Arial", 12),
            fg="#94a3b8",
            bg="#334155"
        )
        self.video_status.pack(side="right", padx=15, pady=12)
        
        # Video container
        self.video_container = tk.Frame(video_card, bg="#0f172a")
        self.video_container.pack(fill="both", expand=True, padx=20, pady=20)
        
        self.video_label = tk.Label(
            self.video_container, 
            text="🎬 Inicie la detección para ver el video en tiempo real",
            font=("Arial", 14),
            fg="#64748b",
            bg="#0f172a"
        )
        self.video_label.pack(expand=True)
    
    def create_controls_section(self, parent):
        controls_card = tk.Frame(parent, bg="#1e293b", relief="raised", bd=1)
        controls_card.pack(fill="x", pady=(0, 15))
        
        controls_content = tk.Frame(controls_card, bg="#1e293b")
        controls_content.pack(fill="x", padx=25, pady=20)
        
        # Buttons
        button_frame = tk.Frame(controls_content, bg="#1e293b")
        button_frame.pack(fill="x")
        
        self.start_btn = tk.Button(
            button_frame,
            text="🚀 INICIAR DETECCIÓN",
            command=self.toggle_detection,
            font=("Arial", 14, "bold"),
            bg="#10b981",
            fg="white",
            relief="flat",
            height=2,
            width=20,
            state="disabled"
        )
        self.start_btn.pack(side="left", padx=(0, 15))
        
        tk.Button(
            button_frame,
            text="📊 EXPORTAR REPORTE",
            command=self.export_report,
            font=("Arial", 14),
            bg="#3b82f6",
            fg="white",
            relief="flat",
            height=2,
            width=18
        ).pack(side="left", padx=15)
        
        # Metrics
        metrics_frame = tk.Frame(controls_content, bg="#1e293b")
        metrics_frame.pack(fill="x", pady=(20, 0))
        
        self.current_species = self.create_live_metric(metrics_frame, "Especie Actual", "-", "#3b82f6")
        self.current_confidence = self.create_live_metric(metrics_frame, "Confianza", "0%", "#10b981")
        self.detections_total = self.create_live_metric(metrics_frame, "Detecciones", "0", "#f59e0b")
        self.session_time = self.create_live_metric(metrics_frame, "Tiempo Sesión", "00:00:00", "#ef4444")
    
    def create_live_metric(self, parent, title, value, color):
        metric_frame = tk.Frame(parent, bg="#334155", relief="raised", bd=1)
        metric_frame.pack(side="left", fill="x", expand=True, padx=5)
        
        tk.Label(
            metric_frame,
            text=title,
            font=("Arial", 11),
            fg="#94a3b8",
            bg="#334155"
        ).pack(anchor="w", padx=15, pady=(12, 0))
        
        value_label = tk.Label(
            metric_frame,
            text=value,
            font=("Arial", 18, "bold"),
            fg=color,
            bg="#334155"
        )
        value_label.pack(anchor="w", padx=15, pady=(5, 12))
        
        return value_label
    
    def create_analytics_section(self, parent):
        analytics_card = tk.Frame(parent, bg="#1e293b", relief="raised", bd=1)
        analytics_card.pack(fill="both", pady=(0, 15))
        
        # Header
        analytics_header = tk.Frame(analytics_card, bg="#334155")
        analytics_header.pack(fill="x", padx=2, pady=2)
        
        tk.Label(
            analytics_header,
            text="ANALÍTICAS EN TIEMPO REAL",
            font=("Arial", 16, "bold"),
            fg="white",
            bg="#334155"
        ).pack(side="left", padx=15, pady=12)
        
        # Analytics text area
        chart_frame = tk.Frame(analytics_card, bg="#1e293b")
        chart_frame.pack(fill="both", expand=True, padx=20, pady=20)
        
        self.analytics_text = tk.Text(
            chart_frame,
            height=8,
            bg="#0f172a",
            fg="white",
            font=("Consolas", 10),
            relief="flat",
            wrap=tk.WORD
        )
        self.analytics_text.pack(fill="both", expand=True)
        self.analytics_text.insert("1.0", "=== REGISTRO DE DETECCIONES ===\n\n")
        self.analytics_text.config(state="disabled")
    
    def create_species_section(self, parent):
        species_card = tk.Frame(parent, bg="#1e293b", relief="raised", bd=1)
        species_card.pack(fill="both", expand=True)
        
        # Header
        species_header = tk.Frame(species_card, bg="#334155")
        species_header.pack(fill="x", padx=2, pady=2)
        
        tk.Label(
            species_header,
            text="ESPECIES DETECTADAS",
            font=("Arial", 16, "bold"),
            fg="white",
            bg="#334155"
        ).pack(side="left", padx=15, pady=12)
        
        # Species container
        species_container = tk.Frame(species_card, bg="#1e293b")
        species_container.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Canvas for scrollable species
        canvas = tk.Canvas(species_container, bg="#1e293b", highlightthickness=0)
        scrollbar = tk.Scrollbar(species_container, orient="vertical", command=canvas.yview)
        self.scrollable_frame = tk.Frame(canvas, bg="#1e293b")
        
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Create species cards
        self.species_cards = {}
        for species_key, species_info in self.species_data.items():
            self.create_species_card(species_key, species_info)
    
    def create_species_card(self, species_key, species_info):
        card = tk.Frame(self.scrollable_frame, bg="#334155", relief="raised", bd=1)
        card.pack(fill="x", pady=5, padx=5)
        
        # Icon and name
        top_frame = tk.Frame(card, bg="#334155")
        top_frame.pack(fill="x", padx=15, pady=10)
        
        tk.Label(
            top_frame,
            text=species_info["icon"],
            font=("Arial", 20),
            fg=species_info["color"],
            bg="#334155"
        ).pack(side="left")
        
        tk.Label(
            top_frame,
            text=species_info["name"],
            font=("Arial", 12, "bold"),
            fg="white",
            bg="#334155"
        ).pack(side="left", padx=(10, 0))
        
        # Count
        count_label = tk.Label(
            top_frame,
            text="0",
            font=("Arial", 16, "bold"),
            fg=species_info["color"],
            bg="#334155"
        )
        count_label.pack(side="right")
        
        self.species_cards[species_key] = {
            "count_label": count_label,
            "color": species_info["color"]
        }
    
    def start_system_monitoring(self):
        def monitor():
            while True:
                try:
                    cpu_percent = psutil.cpu_percent()
                    self.cpu_usage.config(text=f"CPU: {cpu_percent:.1f}%")
                    time.sleep(2)
                except Exception as e:
                    print(f"Error en monitoreo: {e}")
                    time.sleep(5)
        
        threading.Thread(target=monitor, daemon=True).start()
    
    def update_status(self, message, type="info"):
        colors = {"success": "#10b981", "error": "#ef4444", "warning": "#f59e0b", "info": "#3b82f6"}
        self.system_status.config(text=message, fg=colors.get(type, "#3b82f6"))
    
    def toggle_detection(self):
        if not self.is_detecting:
            self.start_detection()
        else:
            self.stop_detection()
    
    def start_detection(self):
        self.is_detecting = True
        self.start_time = time.time()
        self.detection_count = 0
        
        self.start_btn.config(
            text="⏸️ PAUSAR DETECCIÓN",
            bg="#f59e0b"
        )
        self.update_status("🎥 DETECCIÓN ACTIVA - Monitoreando en tiempo real", "success")
        self.video_status.config(text="Cámara: Activa")
        
        self.detection_thread = threading.Thread(target=self.run_detection, daemon=True)
        self.detection_thread.start()
        
        self.update_session_time()
    
    def stop_detection(self):
        self.is_detecting = False
        self.start_btn.config(
            text="🚀 INICIAR DETECCIÓN",
            bg="#10b981"
        )
        self.update_status("⏸️ DETECCIÓN PAUSADA", "warning")
        self.video_status.config(text="Cámara: Inactiva")
    
    def update_session_time(self):
        if self.is_detecting:
            elapsed = int(time.time() - self.start_time)
            hours = elapsed // 3600
            minutes = (elapsed % 3600) // 60
            seconds = elapsed % 60
            time_str = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
            self.session_time.config(text=time_str)
            self.root.after(1000, self.update_session_time)
    
    def run_detection(self):
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            self.update_status("❌ Error: No se puede acceder a la cámara", "error")
            return
        
        umbral_confianza = 0.97
        umbral_diferencia = 0.15
        
        while self.is_detecting and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Procesar frame
            img = cv2.resize(frame, (224, 224))
            img_array = np.expand_dims(img.astype("float32") / 255.0, axis=0)
            
            if self.model and self.class_names:
                try:
                    outputs = self.model(img_array, training=False)
                    preds = list(outputs.values())[0].numpy() if isinstance(outputs, dict) else outputs.numpy()
                    
                    sorted_indices = np.argsort(preds[0])[::-1]
                    top1, top2 = sorted_indices[:2]
                    conf1, conf2 = preds[0][top1], preds[0][top2]
                    
                    species_key = self.class_names[top1]
                    
                    # VERIFICAR SI LA ESPECIE EXISTE EN NUESTRO DICCIONARIO
                    if species_key in self.species_data:
                        
                        if conf1 >= umbral_confianza and (conf1 - conf2) >= umbral_diferencia:
                            confidence_percent = conf1 * 100
                            self.update_realtime_data(species_key, confidence_percent)
                            
                            # Dibujar en frame
                            display_name = self.species_data[species_key]["name"]
                            cv2.putText(frame, f"{display_name} ({confidence_percent:.1f}%)", 
                                      (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                            cv2.putText(frame, f"Detecciones: {self.detection_count}", 
                                      (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                        else:
                            cv2.putText(frame, "Buscando aves...", 
                                      (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
                    else:
                        # Especie no reconocida - mostrar mensaje
                        cv2.putText(frame, f"Especie no configurada: {species_key}", 
                                  (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                        print(f"⚠️  Especie no configurada: {species_key}")
                
                except Exception as e:
                    print(f"Error en detección: {e}")
            
            self.update_video_display(frame)
            
            # Control de FPS más relajado
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
    
    def update_realtime_data(self, species_key, confidence):
        if species_key != self.ultima_clase:
            self.ultima_clase = species_key
            self.detection_count += 1
            
            # Actualizar contadores
            self.species_data[species_key]["count"] += 1
            self.detections_total.config(text=str(self.detection_count))
            self.current_species.config(text=self.species_data[species_key]["name"])
            self.current_confidence.config(text=f"{confidence:.1f}%")
            
            # Actualizar analytics
            self.update_analytics_text(species_key, confidence)
            
            # Actualizar tarjetas de especies
            self.update_species_cards()
            
            # Guardar en log
            self.save_detection_log(species_key, confidence)
    
    def update_analytics_text(self, species_key, confidence):
        self.analytics_text.config(state="normal")
        timestamp = datetime.now().strftime('%H:%M:%S')
        species_name = self.species_data[species_key]["name"]
        self.analytics_text.insert("end", f"{timestamp} - {species_name}: {confidence:.1f}%\n")
        
        # Mantener solo las últimas 20 líneas
        lines = self.analytics_text.get("1.0", "end").split('\n')
        if len(lines) > 20:
            self.analytics_text.delete("1.0", f"{len(lines)-20}.0")
        
        self.analytics_text.see("end")
        self.analytics_text.config(state="disabled")
    
    def update_species_cards(self):
        for species_key, card_data in self.species_cards.items():
            count = self.species_data[species_key]["count"]
            card_data["count_label"].config(text=str(count))
    
    def update_video_display(self, frame):
        try:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = frame.shape[:2]
            max_width = 800
            
            if w > max_width:
                ratio = max_width / w
                new_w = max_width
                new_h = int(h * ratio)
                frame_rgb = cv2.resize(frame_rgb, (new_w, new_h))
            
            image = Image.fromarray(frame_rgb)
            photo = ImageTk.PhotoImage(image=image)
            
            self.video_label.config(image=photo, text="")
            self.video_label.image = photo
            
        except Exception as e:
            print(f"Error actualizando video: {e}")
    
    def save_detection_log(self, species_key, confidence):
        try:
            timestamp = datetime.now().isoformat()
            fecha = datetime.now().strftime("%Y-%m-%d")
            hora = datetime.now().strftime("%H:%M:%S")
            especie_nombre = self.species_data[species_key]["name"]
            
            with open(self.log_file, "a", newline="", encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([timestamp, fecha, hora, especie_nombre, f"{confidence:.2f}"])
                
            print(f"✅ Guardado: {especie_nombre} - {confidence:.2f}%")
                
        except Exception as e:
            print(f"Error guardando log: {e}")

    def export_report(self):
        """Exportar reporte completo en formato CSV y mostrar diálogo de guardado"""
        try:
            self.update_status("Generando reporte...", "info")
            
            # Crear nombre de archivo con timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            default_filename = f"reporte_aves_{timestamp}.csv"
            
            # Diálogo para guardar archivo
            file_path = filedialog.asksaveasfilename(
                defaultextension=".csv",
                filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
                initialfile=default_filename,
                title="Guardar reporte de detecciones"
            )
            
            if file_path:
                # Copiar el archivo de log principal al destino seleccionado
                if os.path.exists(self.log_file):
                    shutil.copy2(self.log_file, file_path)
                    self.update_status(f"✅ Reporte exportado: {os.path.basename(file_path)}", "success")
                    
                    # Mostrar estadísticas del reporte
                    with open(file_path, 'r', encoding='utf-8') as f:
                        line_count = sum(1 for line in f) - 1  # Restar header
                    
                    # Actualizar analytics con info del export
                    self.analytics_text.config(state="normal")
                    self.analytics_text.insert("end", f"\n--- REPORTE EXPORTADO ---\n")
                    self.analytics_text.insert("end", f"Archivo: {os.path.basename(file_path)}\n")
                    self.analytics_text.insert("end", f"Registros: {line_count}\n")
                    self.analytics_text.insert("end", f"Hora: {datetime.now().strftime('%H:%M:%S')}\n")
                    self.analytics_text.see("end")
                    self.analytics_text.config(state="disabled")
                    
                    print(f"📄 Reporte exportado: {file_path} ({line_count} registros)")
                else:
                    self.update_status("❌ No hay datos para exportar", "error")
            else:
                self.update_status("⏹️ Exportación cancelada", "warning")
                
        except Exception as e:
            self.update_status(f"❌ Error exportando: {str(e)}", "error")
            print(f"Error en exportación: {e}")

if __name__ == "__main__":
    root = tk.Tk()
    app = BirdDetectionApp(root)
    root.mainloop()