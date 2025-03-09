import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import os

class DigitRecognizer:
    def __init__(self, model_path='digit_recognizer_model.h5'):
        self.model_path = model_path
        self.model = None
        self.history = None
        self.x_train = None
        self.y_train = None
        self.x_test = None
        self.y_test = None
        
    def load_data(self):
        """Load and preprocess MNIST dataset"""
        print("Loading MNIST dataset...")
        # Load dataset
        (self.x_train, self.y_train), (self.x_test, self.y_test) = mnist.load_data()
        
        # Normalize pixel values to range [0, 1]
        self.x_train = self.x_train.astype('float32') / 255.0
        self.x_test = self.x_test.astype('float32') / 255.0
        
        # Reshape images to include channel dimension (28x28x1)
        self.x_train = self.x_train.reshape(-1, 28, 28, 1)
        self.x_test = self.x_test.reshape(-1, 28, 28, 1)
        
        # One-hot encode the labels
        self.y_train = to_categorical(self.y_train, 10)
        self.y_test = to_categorical(self.y_test, 10)
        
        print(f"Dataset loaded: {self.x_train.shape[0]} training samples, {self.x_test.shape[0]} test samples")
        
    def build_model(self):
        """Build CNN model architecture"""
        print("Building CNN model...")
        model = Sequential([
            # First convolutional layer
            Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(28, 28, 1), padding='same'),
            Conv2D(32, kernel_size=(3, 3), activation='relu', padding='same'),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.25),
            
            # Second convolutional layer
            Conv2D(64, kernel_size=(3, 3), activation='relu', padding='same'),
            Conv2D(64, kernel_size=(3, 3), activation='relu', padding='same'),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.25),
            
            # Fully connected layers
            Flatten(),
            Dense(256, activation='relu'),
            Dropout(0.5),
            Dense(10, activation='softmax')
        ])
        
        # Compile model
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        print("Model built successfully.")
        return model
    
    def train_model(self, epochs=15, batch_size=128, validation_split=0.1):
        """Train the model"""
        if self.model is None:
            self.build_model()
            
        if self.x_train is None or self.y_train is None:
            self.load_data()
            
        print(f"Training model for {epochs} epochs...")
        
        # Define callbacks
        checkpoint = ModelCheckpoint(
            self.model_path, 
            monitor='val_accuracy', 
            verbose=1, 
            save_best_only=True, 
            mode='max'
        )
        
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        )
        
        # Train the model
        self.history = self.model.fit(
            self.x_train, self.y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[checkpoint, early_stopping],
            verbose=1
        )
        
        print("Model training completed.")
        return self.history
    
    def evaluate_model(self):
        """Evaluate model performance"""
        if self.model is None:
            if os.path.exists(self.model_path):
                self.load_model()
            else:
                raise ValueError("No model available. Train or load a model first.")
                
        if self.x_test is None or self.y_test is None:
            self.load_data()
            
        print("Evaluating model performance...")
        
        # Evaluate the model
        loss, accuracy = self.model.evaluate(self.x_test, self.y_test, verbose=0)
        print(f"Test Loss: {loss:.4f}")
        print(f"Test Accuracy: {accuracy:.4f}")
        
        # Get predictions
        y_pred = self.model.predict(self.x_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true_classes = np.argmax(self.y_test, axis=1)
        
        # Generate classification report
        print("\nClassification Report:")
        print(classification_report(y_true_classes, y_pred_classes))
        
        # Create confusion matrix
        cm = confusion_matrix(y_true_classes, y_pred_classes)
        
        # Plot confusion matrix
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title('Confusion Matrix')
        plt.show()
        
        return accuracy
    
    def plot_training_history(self):
        """Plot training and validation metrics"""
        if self.history is None:
            raise ValueError("No training history available. Train a model first.")
            
        # Plot accuracy
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.plot(self.history.history['accuracy'], label='Training Accuracy')
        plt.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        
        # Plot loss
        plt.subplot(1, 2, 2)
        plt.plot(self.history.history['loss'], label='Training Loss')
        plt.plot(self.history.history['val_loss'], label='Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        plt.tight_layout()
        plt.show()
    
    def save_model(self, path=None):
        """Save the model"""
        if path is not None:
            self.model_path = path
            
        if self.model is None:
            raise ValueError("No model available to save. Train a model first.")
            
        self.model.save(self.model_path)
        print(f"Model saved to {self.model_path}")
    
    def load_model(self, path=None):
        """Load a saved model"""
        if path is not None:
            self.model_path = path
            
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found at {self.model_path}")
            
        self.model = load_model(self.model_path)
        print(f"Model loaded from {self.model_path}")
        
    def predict_digit(self, image):
        """
        Predict a single digit from an image
        
        Parameters:
        - image: Numpy array of shape (28, 28) or path to image file
        
        Returns:
        - predicted digit (int)
        """
        if self.model is None:
            if os.path.exists(self.model_path):
                self.load_model()
            else:
                raise ValueError("No model available. Train or load a model first.")
        
        # Handle image input types
        if isinstance(image, str):
            # Load image from file path
            from PIL import Image
            img = Image.open(image).convert('L')
            img = img.resize((28, 28))
            image = np.array(img)
            
        # Ensure correct shape and normalization
        image = image.astype('float32') / 255.0
        
        # Reshape for model input
        image = image.reshape(1, 28, 28, 1)
        
        # Get prediction
        prediction = self.model.predict(image, verbose=0)
        digit = np.argmax(prediction)
        confidence = np.max(prediction) * 100
        
        return digit, confidence
    
    def visualize_prediction(self, image, actual_digit=None):
        """
        Visualize an image with its predicted digit
        
        Parameters:
        - image: Numpy array of shape (28, 28) or path to image file
        - actual_digit: Optional actual digit for comparison
        """
        # Load image if needed
        if isinstance(image, str):
            from PIL import Image
            img = Image.open(image).convert('L')
            img = img.resize((28, 28))
            display_img = np.array(img)
        else:
            display_img = image.copy()
            
        # Get prediction
        digit, confidence = self.predict_digit(display_img)
        
        # Create figure
        plt.figure(figsize=(6, 6))
        plt.imshow(display_img, cmap='gray')
        
        title = f"Predicted: {digit} (Confidence: {confidence:.2f}%)"
        if actual_digit is not None:
            title += f"\nActual: {actual_digit}"
            
        plt.title(title)
        plt.axis('off')
        plt.show()

    def create_data_augmentation_pipeline(self):
        """Create and return a data augmentation pipeline"""
        from tensorflow.keras.preprocessing.image import ImageDataGenerator
        
        datagen = ImageDataGenerator(
            rotation_range=10,
            width_shift_range=0.1,
            height_shift_range=0.1,
            zoom_range=0.1,
            shear_range=0.1,
            fill_mode='nearest'
        )
        
        return datagen
    
    def train_with_augmentation(self, epochs=20, batch_size=128, validation_split=0.1):
        """Train the model with data augmentation"""
        if self.model is None:
            self.build_model()
            
        if self.x_train is None or self.y_train is None:
            self.load_data()
            
        # Create data augmentation generator
        datagen = self.create_data_augmentation_pipeline()
        
        # Split data for validation
        split_idx = int(self.x_train.shape[0] * (1 - validation_split))
        x_train_split = self.x_train[:split_idx]
        y_train_split = self.y_train[:split_idx]
        x_val = self.x_train[split_idx:]
        y_val = self.y_train[split_idx:]
        
        # Fit the generator to the training data
        datagen.fit(x_train_split)
        
        # Define callbacks
        checkpoint = ModelCheckpoint(
            self.model_path, 
            monitor='val_accuracy', 
            verbose=1, 
            save_best_only=True, 
            mode='max'
        )
        
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        )
        
        # Train with data augmentation
        print(f"Training model with augmentation for {epochs} epochs...")
        self.history = self.model.fit(
            datagen.flow(x_train_split, y_train_split, batch_size=batch_size),
            steps_per_epoch=len(x_train_split) // batch_size,
            epochs=epochs,
            validation_data=(x_val, y_val),
            callbacks=[checkpoint, early_stopping],
            verbose=1
        )
        
        print("Model training with augmentation completed.")
        return self.history

# Example usage
if __name__ == "__main__":
    # Create a digit recognizer instance
    recognizer = DigitRecognizer()
    
    # Load and preprocess data
    recognizer.load_data()
    
    # Build and train the model
    recognizer.build_model()
    recognizer.train_model(epochs=10)
    
    # Evaluate the model
    recognizer.evaluate_model()
    
    # Plot training history
    recognizer.plot_training_history()
    
    # Test on some examples
    num_examples = 5
    random_indices = np.random.randint(0, recognizer.x_test.shape[0], num_examples)
    
    for i in random_indices:
        image = recognizer.x_test[i].reshape(28, 28)
        actual = np.argmax(recognizer.y_test[i])
        recognizer.visualize_prediction(image, actual)
        
    print("Digit recognizer demonstration completed!")