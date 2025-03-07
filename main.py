import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, datasets
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageDraw, ImageTk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import threading
import queue
import time

class DigitRecognizer:
    def __init__(self):
        self.model = None
        self.model_path = 'model.h5'
        self.history = None
        
    def load_and_preprocess_data(self):
        """Load and preprocess MNIST dataset with data augmentation."""
        print("Loading and preprocessing MNIST dataset...")
        
        # Load MNIST dataset
        (self.x_train, self.y_train), (self.x_test, self.y_test) = datasets.mnist.load_data()
        
        # Normalize and reshape data
        self.x_train = self.x_train.reshape(-1, 28, 28, 1).astype('float32') / 255
        self.x_test = self.x_test.reshape(-1, 28, 28, 1).astype('float32') / 255
        
        # One-hot encode labels
        self.y_train = tf.keras.utils.to_categorical(self.y_train, 10)
        self.y_test = tf.keras.utils.to_categorical(self.y_test, 10)
        
        print(f"Loaded {len(self.x_train)} training samples and {len(self.x_test)} test samples")
        
        # Create data augmentation generator
        self.datagen = ImageDataGenerator(
            rotation_range=10,
            width_shift_range=0.1,
            height_shift_range=0.1,
            zoom_range=0.1,
            shear_range=0.1,
            fill_mode='nearest'
        )
        
        # Preview augmented images if needed
        # self._preview_augmented_images()
    
    def _preview_augmented_images(self, num_images=5):
        """Preview augmented images for debugging purposes."""
        samples = self.x_train[:num_images]
        fig, axes = plt.subplots(1, num_images, figsize=(15, 3))
        
        for i, (img, ax) in enumerate(zip(samples, axes)):
            img = img.reshape((1,) + img.shape)
            augmented = next(self.datagen.flow(img, batch_size=1))
            ax.imshow(augmented[0].reshape(28, 28), cmap='gray')
            ax.set_title(f"Sample {i+1}")
            ax.axis('off')
        
        plt.tight_layout()
        plt.savefig('augmented_samples.png')
        plt.close()
    
    def build_model(self):
        """Build CNN model architecture."""
        print("Building CNN model...")
        
        self.model = models.Sequential([
            # First convolutional layer
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            
            # Second convolutional layer
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            
            # Third convolutional layer
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            
            # Flatten layer
            layers.Flatten(),
            
            # Dense layers
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.5),  # Dropout to reduce overfitting
            layers.Dense(10, activation='softmax')
        ])
        
        # Compile model
        self.model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Print model summary
        self.model.summary()
    
    def train_model(self, epochs=15, batch_size=64):
        """Train the CNN model with data augmentation."""
        print(f"Training model for {epochs} epochs with batch size {batch_size}...")
        
        # Create a model checkpoint callback to save the best model
        checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
            self.model_path,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        )
        
        # Early stopping to prevent overfitting
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        )
        
        # Reduce learning rate when a metric has stopped improving
        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=3,
            min_lr=0.00001
        )
        
        # Train the model with data augmentation
        self.history = self.model.fit(
            self.datagen.flow(self.x_train, self.y_train, batch_size=batch_size),
            steps_per_epoch=len(self.x_train) // batch_size,
            epochs=epochs,
            validation_data=(self.x_test, self.y_test),
            callbacks=[checkpoint_callback, early_stopping, reduce_lr]
        )
        
        # Evaluate the model
        test_loss, test_acc = self.model.evaluate(self.x_test, self.y_test)
        print(f"Test accuracy: {test_acc:.4f}")
        
        # Check if accuracy is at least 95%
        if test_acc < 0.95:
            print("Warning: Model accuracy is below 95%.")
            print("Try increasing epochs, adjusting model architecture, or implementing data augmentation.")
        else:
            print(f"Success! Model achieved {test_acc:.2%} accuracy.")
        
        return self.history
    
    def load_model(self):
        """Load a trained model from disk."""
        if os.path.exists(self.model_path):
            print(f"Loading model from {self.model_path}...")
            self.model = models.load_model(self.model_path)
            return True
        else:
            print(f"Model file {self.model_path} not found.")
            return False
    
    def preprocess_image(self, img):
        """Preprocess image for prediction."""
        # Convert to grayscale if needed
        if len(img.shape) == 3 and img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Apply thresholding to get black digits on white background
        _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Resize to 28x28 pixels
        img = cv2.resize(img, (28, 28))
        
        # Reshape and normalize
        img = img.reshape(1, 28, 28, 1).astype('float32') / 255
        
        return img
    
    def predict_digit(self, img):
        """Predict the digit in the given image."""
        if self.model is None:
            print("Model not loaded. Please load or train the model first.")
            return None, 0.0
        
        # Preprocess the image
        processed_img = self.preprocess_image(img)
        
        # Make prediction
        prediction = self.model.predict(processed_img, verbose=0)
        
        # Get predicted digit
        digit = np.argmax(prediction)
        confidence = np.max(prediction)
        
        return digit, confidence
    
    def plot_training_history(self, figure):
        """Plot the training history."""
        if self.history is None:
            return None
        
        figure.clear()
        # Create subplots for accuracy and loss
        ax1 = figure.add_subplot(121)
        ax2 = figure.add_subplot(122)
        
        # Plot accuracy
        ax1.plot(self.history.history['accuracy'], label='Training')
        ax1.plot(self.history.history['val_accuracy'], label='Validation')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True, linestyle='--', alpha=0.6)
        
        # Plot loss
        ax2.plot(self.history.history['loss'], label='Training')
        ax2.plot(self.history.history['val_loss'], label='Validation')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True, linestyle='--', alpha=0.6)
        
        figure.tight_layout()
        return figure


class DrawingCanvas(tk.Canvas):
    """Enhanced drawing canvas with smoother lines."""
    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        self.prev_x = None
        self.prev_y = None
        self.image = Image.new("L", (kwargs['width'], kwargs['height']), color=0)
        self.draw = ImageDraw.Draw(self.image)
        self.brush_size = 15
        
        # Bind mouse events
        self.bind("<Button-1>", self.start_line)
        self.bind("<B1-Motion>", self.draw_line)
        self.bind("<ButtonRelease-1>", self.end_line)
    
    def start_line(self, event):
        """Set starting point for drawing."""
        self.prev_x = event.x
        self.prev_y = event.y
        # Draw initial dot
        self.create_oval(
            event.x-self.brush_size, event.y-self.brush_size, 
            event.x+self.brush_size, event.y+self.brush_size, 
            fill='white', outline='white'
        )
        self.draw.ellipse(
            [(event.x-self.brush_size, event.y-self.brush_size), 
             (event.x+self.brush_size, event.y+self.brush_size)],
            fill=255
        )
    
    def draw_line(self, event):
        """Draw a smooth line between previous and current position."""
        if self.prev_x is not None and self.prev_y is not None:
            # Draw a smooth line with multiple points
            points = self._get_smooth_points(self.prev_x, self.prev_y, event.x, event.y)
            
            for x, y in points:
                # Draw on canvas
                self.create_oval(
                    x-self.brush_size, y-self.brush_size, 
                    x+self.brush_size, y+self.brush_size, 
                    fill='white', outline='white'
                )
                # Draw on image
                self.draw.ellipse(
                    [(x-self.brush_size, y-self.brush_size), 
                     (x+self.brush_size, y+self.brush_size)],
                    fill=255
                )
            
            # Update previous position
            self.prev_x = event.x
            self.prev_y = event.y
    
    def _get_smooth_points(self, x1, y1, x2, y2, steps=5):
        """Generate interpolated points for smooth drawing using Bézier-like curves."""
        points = []
        for i in range(steps + 1):
            t = i / steps
            # Linear interpolation for simplicity 
            # (could be enhanced with cubic Bézier curves for even smoother lines)
            x = x1 + (x2 - x1) * t
            y = y1 + (y2 - y1) * t
            points.append((x, y))
        return points
    
    def end_line(self, event):
        """Reset state when drawing ends."""
        self.prev_x = None
        self.prev_y = None
    
    def clear(self):
        """Clear the canvas and image."""
        self.delete("all")
        self.image = Image.new("L", (self.winfo_width(), self.winfo_height()), color=0)
        self.draw = ImageDraw.Draw(self.image)


class CameraThread(threading.Thread):
    """Thread for handling camera operations."""
    def __init__(self, camera_id=0, frame_width=640, frame_height=480):
        super().__init__()
        self.camera_id = camera_id
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.running = False
        self.daemon = True  # Thread will terminate when main program exits
        
        # Queue for thread-safe communication
        self.frame_queue = queue.Queue(maxsize=2)  # Limit queue size to avoid memory issues
        
        # Error flag
        self.error = None
    
    def run(self):
        """Main thread function to capture and process frames."""
        # Initialize camera
        try:
            self.camera = cv2.VideoCapture(self.camera_id)
            if not self.camera.isOpened():
                self.error = "Failed to open camera"
                return
                
            # Set camera properties
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
            
            self.running = True
            
            # Main capture loop
            while self.running:
                ret, frame = self.camera.read()
                if not ret:
                    self.error = "Failed to capture frame"
                    break
                
                # Put frame in queue, non-blocking (discard if queue is full)
                try:
                    self.frame_queue.put(frame, block=False)
                except queue.Full:
                    # If queue is full, get the latest frame (discard old ones)
                    try:
                        self.frame_queue.get_nowait()
                        self.frame_queue.put(frame, block=False)
                    except:
                        pass
                
                # Small delay to reduce CPU usage
                time.sleep(0.01)
                
        except Exception as e:
            self.error = f"Camera error: {str(e)}"
        
        finally:
            # Clean up
            if hasattr(self, 'camera') and self.camera is not None:
                self.camera.release()
    
    def get_frame(self):
        """Get the latest frame from the queue."""
        if not self.running:
            return None
            
        try:
            return self.frame_queue.get_nowait()
        except queue.Empty:
            return None
    
    def stop(self):
        """Stop the thread."""
        self.running = False
        
        # Wait for thread to finish
        if self.is_alive():
            self.join(timeout=1.0)


class DigitRecognizerApp:
    def __init__(self, recognizer):
     self.recognizer = recognizer
     
      # Create main window
     self.root = tk.Tk()
     self.root.title("Enhanced Handwritten Digit Recognition")
     self.root.geometry("1000x600")
     self.root.minsize(800, 600)
     
     # Configure style
     self.style = ttk.Style()
     self.style.configure("TButton", font=("Arial", 11))
     self.style.configure("TLabel", font=("Arial", 11))
     self.style.configure("Header.TLabel", font=("Arial", 16, "bold"))
     self.style.configure("Result.TLabel", font=("Arial", 24, "bold"))
     
     # Create main frame
     self.main_frame = ttk.Frame(self.root)
     self.main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
     
     # Create notebook for tabs
     self.notebook = ttk.Notebook(self.main_frame)
     self.notebook.pack(fill=tk.BOTH, expand=True)
     
     # Create Drawing Tab
     self.drawing_tab = ttk.Frame(self.notebook)
     self.notebook.add(self.drawing_tab, text="Drawing Mode")
     
     # Create Camera Tab
     self.camera_tab = ttk.Frame(self.notebook)
     self.notebook.add(self.camera_tab, text="Camera Mode")
     
     # Create Analysis Tab
     self.analysis_tab = ttk.Frame(self.notebook)
     self.notebook.add(self.analysis_tab, text="Model Analysis")
     
     # Initialize variables before tab setup
     # Confidence threshold
     self.confidence_threshold = 0.5  # Default value
     
     # Set up tabs
     self.setup_drawing_tab()
     self.setup_camera_tab()
     self.setup_analysis_tab()
     
     # Status bar
     self.status_var = tk.StringVar()
     self.status_var.set("Model loaded and ready")
     self.status_bar = ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W)
     self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)
     
     # Camera thread
     self.camera_thread = None
     self.is_camera_active = False
     
     # Bind tab change event
     self.notebook.bind("<<NotebookTabChanged>>", self.on_tab_changed)
     
     # Bind close event
     self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
     
    
    def setup_drawing_tab(self):
        """Set up the drawing tab."""
        # Create frames
        left_frame = ttk.Frame(self.drawing_tab)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        right_frame = ttk.Frame(self.drawing_tab)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, padx=10, pady=10)
        
        # Instructions
        instructions = ttk.Label(
            left_frame, 
            text="Draw a digit (0-9) in the canvas below", 
            style="Header.TLabel"
        )
        instructions.pack(pady=10)
        
        # Canvas
        self.canvas_size = 280
        self.drawing_canvas = DrawingCanvas(
            left_frame,
            width=self.canvas_size,
            height=self.canvas_size,
            bg='black'
        )
        self.drawing_canvas.pack(pady=10)
        
        # Result display
        result_frame = ttk.LabelFrame(right_frame, text="Recognition Result")
        result_frame.pack(fill=tk.X, pady=10)
        
        self.result_var = tk.StringVar()
        self.result_var.set("Draw a digit")
        self.result_label = ttk.Label(
            result_frame, 
            textvariable=self.result_var,
            style="Result.TLabel",
            padding=10
        )
        self.result_label.pack(pady=10)
        
        self.confidence_var = tk.StringVar()
        self.confidence_label = ttk.Label(
            result_frame, 
            textvariable=self.confidence_var,
            padding=5
        )
        self.confidence_label.pack(pady=5)
        
        # Controls
        controls_frame = ttk.LabelFrame(right_frame, text="Controls")
        controls_frame.pack(fill=tk.X, pady=10)
        
        self.clear_button = ttk.Button(
            controls_frame, 
            text="Clear Canvas", 
            command=self.clear_canvas
        )
        self.clear_button.pack(fill=tk.X, pady=5, padx=10)
        
        self.predict_button = ttk.Button(
            controls_frame, 
            text="Predict Digit", 
            command=self.predict_drawing
        )
        self.predict_button.pack(fill=tk.X, pady=5, padx=10)
        
        # Settings
        settings_frame = ttk.LabelFrame(right_frame, text="Settings")
        settings_frame.pack(fill=tk.X, pady=10)
        
        # Brush size
        brush_frame = ttk.Frame(settings_frame)
        brush_frame.pack(fill=tk.X, pady=5, padx=10)
        
        ttk.Label(brush_frame, text="Brush Size:").pack(side=tk.LEFT)
        
        self.brush_size_var = tk.IntVar(value=15)
        brush_scale = ttk.Scale(
            brush_frame, 
            from_=5, 
            to=30, 
            variable=self.brush_size_var,
            orient=tk.HORIZONTAL,
            command=self.update_brush_size
        )
        brush_scale.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=5)
    
    def setup_camera_tab(self):
        """Set up the camera tab."""
        # Split into left and right frames
        left_frame = ttk.Frame(self.camera_tab)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        right_frame = ttk.Frame(self.camera_tab)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=10, pady=10)
        
        # Instructions
        instructions = ttk.Label(
            left_frame, 
            text="Show handwritten digits to the camera", 
            style="Header.TLabel"
        )
        instructions.pack(pady=10)
        
        # Camera canvas
        self.camera_canvas = tk.Canvas(
            left_frame,
            width=480,
            height=360,
            bg='black'
        )
        self.camera_canvas.pack(pady=10)
        
        # Controls
        controls_frame = ttk.LabelFrame(right_frame, text="Camera Controls")
        controls_frame.pack(fill=tk.X, pady=10)
        
        self.camera_button = ttk.Button(
            controls_frame, 
            text="Start Camera", 
            command=self.toggle_camera
        )
        self.camera_button.pack(fill=tk.X, pady=5, padx=10)
        
        # Settings
        settings_frame = ttk.LabelFrame(right_frame, text="Recognition Settings")
        settings_frame.pack(fill=tk.X, pady=10)
        
        # Confidence threshold
        conf_frame = ttk.Frame(settings_frame)
        conf_frame.pack(fill=tk.X, pady=5, padx=10)
        
        ttk.Label(conf_frame, text="Confidence Threshold:").pack(side=tk.LEFT)
        
        self.threshold_var = tk.DoubleVar(value=self.confidence_threshold)
        threshold_scale = ttk.Scale(
            conf_frame, 
            from_=0.1, 
            to=0.9, 
            variable=self.threshold_var,
            orient=tk.HORIZONTAL,
            command=self.update_threshold
        )
        threshold_scale.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=5)
        
        self.threshold_label = ttk.Label(conf_frame, text=f"{self.confidence_threshold:.1f}")
        self.threshold_label.pack(side=tk.RIGHT, padx=5)
        
        # Information frame
        info_frame = ttk.LabelFrame(right_frame, text="Information")
        info_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        
        info_text = (
            "Instructions:\n\n"
            "1. Click 'Start Camera' to activate your webcam\n"
            "2. Hold a paper with a handwritten digit\n"
            "3. The system will detect and recognize digits\n"
            "4. Adjust the confidence threshold as needed\n\n"
            "Tips:\n"
            "- Use thick, clear handwriting\n"
            "- Ensure good lighting\n"
            "- Hold the paper steady"
        )
        
        info_label = ttk.Label(info_frame, text=info_text, wraplength=250, justify=tk.LEFT)
        info_label.pack(pady=10, padx=10, fill=tk.BOTH, expand=True)
    
    def setup_analysis_tab(self):
        """Set up the analysis tab."""
        # Create matplotlib figure
        self.fig = plt.figure(figsize=(8, 4))
        self.canvas_figure = FigureCanvasTkAgg(self.fig, master=self.analysis_tab)
        self.canvas_widget = self.canvas_figure.get_tk_widget()
        self.canvas_widget.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Add some default text if no history is available
        if self.recognizer.history is None:
            ax = self.fig.add_subplot(111)
            ax.text(0.5, 0.5, "No training history available.\nTrain the model to see performance metrics.", 
                   horizontalalignment='center', verticalalignment='center', transform=ax.transAxes)
            ax.set_axis_off()
            self.fig.tight_layout()
            self.canvas_figure.draw()
        else:
            self.recognizer.plot_training_history(self.fig)
            self.canvas_figure.draw()
    
    def update_brush_size(self, value):
        """Update the brush size."""
        size = int(float(value))
        self.drawing_canvas.brush_size = size
    
    def update_threshold(self, value):
        """Update confidence threshold."""
        self.confidence_threshold = float(value)
        self.threshold_label.config(text=f"{self.confidence_threshold:.1f}")
    
    def clear_canvas(self):
        """Clear the drawing canvas."""
        self.drawing_canvas.clear()
        self.result_var.set("Draw a digit")
        self.confidence_var.set("")
    
    def predict_drawing(self):
        """Predict the digit from the current drawing."""
        # Resize image to 28x28 and convert to numpy array
        img = self.drawing_canvas.image.resize((28, 28), Image.LANCZOS)
        img_array = np.array(img)
        
        # Make prediction
        digit, confidence = self.recognizer.predict_digit(img_array)
        
        # Update result label
        self.result_var.set(f"Predicted: {digit}")
        self.confidence_var.set(f"Confidence: {confidence:.2%}")
    
    def toggle_camera(self):
        """Toggle camera on/off."""
        if self.is_camera_active:
            self.stop_camera()
        else:
            self.start_camera()
    
    def start_camera(self):
        """Start the camera."""
        if self.camera_thread is None or not self.camera_thread.is_alive():
            self.camera_thread = CameraThread()
            self.camera_thread.start()
            
            # Wait a moment for camera to initialize
            self.root.after(100, self.check_camera_started)
        else:
            self.is_camera_active = True
            self.camera_button.config(text="Stop Camera")
            self.process_camera_feed()
    
    def check_camera_started(self):
        """Check if camera started successfully."""
        if self.camera_thread.error:
            messagebox.showerror("Camera Error", self.camera_thread.error)
            self.camera_thread = None
            return
        
        self.is_camera_active = True
        self.camera_button.config(text="Stop Camera")
        self.status_var.set("Camera active: Detecting digits...")
        self.process_camera_feed()
    
    def stop_camera(self):
        """Stop the camera."""
        if self.camera_thread is not None:
            self.camera_thread.stop()
            self.camera_thread = None
        
        self.is_camera_active = False
        self.camera_button.config(text="Start Camera")
        self.status_var.set("Model loaded and ready")
        
        # Reset camera canvas
        self.camera_canvas.delete("all")
        self.camera_canvas.create_text(
            240, 180, 
            text="Camera inactive", 
            fill="white", 
            font=("Arial", 16)
        )
    
    def process_camera_feed(self):
        """Process camera feed for digit recognition."""
        if not self.is_camera_active or self.camera_thread is None:
            return
        
        # Get the latest frame
        frame = self.camera_thread.get_frame()
        
        if frame is not None:
            # Convert to grayscale
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Apply blur to reduce noise
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            
            # Apply adaptive thresholding
            thresh = cv2.adaptiveThreshold(
                blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY_INV, 11, 2
            )
            
            # Find contours
            contours, _ = cv2.findContours(
                thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            
            # Process each contour
            if contours:
                for contour in contours:
                    # Check if contour is large enough to be a digit
                    if cv2.contourArea(contour) > 500:
                        # Get bounding box
                        x, y, w, h = cv2.boundingRect(contour)
                        
                        # Don't process if the bounding box is too large
                        # (likely not a digit, but rather the whole paper)
                        if w > frame.shape[1]/2 or h > frame.shape[0]/2:
                            continue
                        
                        # Make sure the region has a reasonable aspect ratio
                        aspect_ratio = float(w) / h
                        if aspect_ratio > 2.0 or aspect_ratio < 0.5:
                            continue
                        
                        # Draw rectangle around digit
                        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                        
                        # Extract digit and add padding
                        padding = 10
                        roi_y_min = max(0, y-padding)
                        roi_y_max = min(thresh.shape[0], y+h+padding)
                        roi_x_min = max(0, x-padding)
                        roi_x_max = min(thresh.shape[1], x+w+padding)
                        
                        roi = thresh[roi_y_min:roi_y_max, roi_x_min:roi_x_max]
                        
                        if roi.size > 0:
                            # Make it square by finding the max dimension
                            max_dim = max(roi.shape[0], roi.shape[1])
                            square_roi = np.zeros((max_dim, max_dim), dtype=np.uint8)
                            
                            # Center the digit in the square
                            offset_y = (max_dim - roi.shape[0]) // 2
                            offset_x = (max_dim - roi.shape[1]) // 2
                            square_roi[offset_y:offset_y+roi.shape[0], offset_x:offset_x+roi.shape[1]] = roi
                            
                            # Resize to 28x28
                            digit_img = cv2.resize(square_roi, (28, 28))
                            
                            # Make prediction
                            digit, confidence = self.recognizer.predict_digit(digit_img)
                            
                            # Display prediction if confidence is above threshold
                            if confidence > self.confidence_threshold:
                                # Draw text with prediction
                                cv2.putText(
                                    frame, f"{digit} ({confidence:.2f})", 
                                    (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 
                                    0.7, (0, 255, 0), 2
                                )
            
            # Convert frame to RGB for display in Tkinter
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Convert to PhotoImage
            img = Image.fromarray(frame_rgb)
            img = img.resize((self.camera_canvas.winfo_width(), self.camera_canvas.winfo_height()))
            img_tk = ImageTk.PhotoImage(image=img)
            
            # Update canvas
            self.camera_canvas.create_image(0, 0, anchor=tk.NW, image=img_tk)
            self.camera_canvas.image = img_tk  # Keep a reference to prevent garbage collection
        
        # Schedule next frame processing
        self.root.after(10, self.process_camera_feed)
    
    def on_tab_changed(self, event):
        """Handle tab change events."""
        selected_tab = self.notebook.index(self.notebook.select())
        
        # If switching to camera tab
        if selected_tab == 1 and not self.is_camera_active:
            self.camera_canvas.delete("all")
            self.camera_canvas.create_text(
                240, 180, 
                text="Click 'Start Camera' to activate", 
                fill="white", 
                font=("Arial", 16)
            )
        
        # If switching to analysis tab
        elif selected_tab == 2:
            # Update training history plots if available
            if self.recognizer.history is not None:
                self.recognizer.plot_training_history(self.fig)
                self.canvas_figure.draw()
    
    def on_closing(self):
        """Clean up resources when closing the application."""
        if self.camera_thread is not None:
            self.camera_thread.stop()
        
        self.root.destroy()
    
    def run(self):
        """Run the application."""
        self.root.mainloop()


def main():
    """Main function to run the application."""
    print("Starting Handwritten Digit Recognition Application")
    
    # Create digit recognizer
    recognizer = DigitRecognizer()
    
    # Check if model exists
    if not recognizer.load_model():
        print("No pre-trained model found. Training a new model...")
        recognizer.load_and_preprocess_data()
        recognizer.build_model()
        recognizer.train_model(epochs=30)
    
    # Create and run the GUI application
    app = DigitRecognizerApp(recognizer)
    app.run()


if __name__ == "__main__":
    main()