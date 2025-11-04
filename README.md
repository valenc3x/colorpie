# ColorPie

A deep learning project that predicts Magic: The Gathering card color identities based on their artwork using Convolutional Neural Networks (CNN).

## Overview

ColorPie uses a CNN to analyze Magic: The Gathering card artwork and predict the card's color identity. The model classifies cards into one of seven categories:

- **White**
- **Blue**
- **Black**
- **Red**
- **Green**
- **Colorless**
- **Multicolor**

## Features

- **Automated Data Collection**: Fetches card data and artwork from the Magic: The Gathering API using `mtgsdk`
- **Image Processing**: Automatically crops and processes card images to extract artwork regions
- **CNN Architecture**: Custom convolutional neural network built with Keras for color identity classification
- **Dataset Management**: Splits data into training, validation, and test sets with configurable ratios
- **Model Training & Evaluation**: Complete pipeline for training and evaluating model performance

## Installation

### Prerequisites

- Python 3.x
- pip package manager

### Dependencies

The project requires the following Python libraries:

```bash
pip install numpy
pip install opencv-python
pip install imutils
pip install keras
pip install tensorflow
pip install mtgsdk
pip install scikit-learn
```

## Project Structure

```
colorpie/
├── colorpie/
│   ├── __init__.py           # Package initialization
│   ├── colorpie.py           # Main ColorPie class with CNN model
│   ├── art_gatherer.py       # Card data fetching and processing
│   └── image_processing.py   # Image manipulation utilities
├── main.py                   # Test script and examples
├── contours.py              # Contour detection demo
├── LICENSE                  # MIT License
└── README.md               # This file
```

## Usage

### Basic Example

```python
from colorpie import ArtGatherer, ColorPie, ImageProcessing
from keras import utils

# Fetch a complete card set by set code
cardset = ArtGatherer.get_full_set('KTK')  # Khans of Tarkir

# Initialize ColorPie with the dataset
cp = ColorPie(cardset)

# Build training, validation, and test sets (80% training)
X_train, y_train, X_val, y_val, X_test, y_test = cp.build_sets(0.8)

# Convert labels to categorical format
y_train = utils.to_categorical(y_train, num_classes=7)
y_val = utils.to_categorical(y_val, num_classes=7)
y_test = utils.to_categorical(y_test, num_classes=7)

# Build the CNN model
n, d, h, w = X_train.shape
model = cp.build_cnn(width=w, height=h, depth=d, classes=7)

# Train the model
model.fit(X_train, y_train, batch_size=32, epochs=20, verbose=1)

# Evaluate on validation set
loss, accuracy = model.evaluate(X_val, y_val, verbose=1)
print(f"Accuracy: {accuracy * 100:.2f}%")

# Predict on test set
predictions = model.predict_classes(X_test)
```

### Viewing Card Artwork

```python
from colorpie import ArtGatherer
import cv2

# Get specific cards by multiverse ID
card_ids = [40545, 413581, 420645, 380426, 279712, 151137]
cards = ArtGatherer.get_card_list(card_ids)

# Display artwork
for card in cards:
    cv2.imshow(card.name, card.artwork)
cv2.waitKey(0)
```

### List Available Card Sets

```python
from colorpie import ArtGatherer

# Print all available Magic: The Gathering sets
ArtGatherer.print_cardset_names()
```

## How It Works

### 1. Data Collection

The `ArtGatherer` class fetches card information from the MTG SDK API, including:
- Card images
- Color identity
- Set information
- Metadata

### 2. Image Processing

The `ImageProcessing` class:
- Crops card images to extract only the artwork region
- Uses contour detection to identify the artwork boundary
- Resizes images to a consistent format
- Normalizes pixel values for neural network input

### 3. Dataset Preparation

The `ColorPie` class:
- Splits data into training (80%), validation (10%), and test (10%) sets
- Converts color identities to numerical labels (0-6)
- Normalizes image data (scales pixel values to 0-1 range)
- Reshapes arrays for Keras input format

### 4. CNN Architecture

The neural network consists of:
- **Input Layer**: Accepts normalized artwork images
- **Conv2D Layer 1**: 30 filters, 5x5 kernel, ReLU activation
- **MaxPooling Layer 1**: 2x2 pool size
- **Conv2D Layer 2**: 15 filters, 3x3 kernel, ReLU activation
- **MaxPooling Layer 2**: 2x2 pool size
- **Dropout Layer**: 20% dropout for regularization
- **Flatten Layer**: Converts 2D features to 1D
- **Dense Layer 1**: 128 neurons, ReLU activation
- **Dense Layer 2**: 50 neurons, ReLU activation
- **Output Layer**: 7 neurons (one per color), softmax activation

The model uses categorical cross-entropy loss and the Adam optimizer.

## Technical Details

### Color Identity Mapping

Cards are classified based on their mana colors:
- Single-color cards map directly to their color
- Cards with no colors are classified as "Colorless"
- Cards with multiple colors are classified as "Multicolor"
- Land cards are excluded from the dataset

### Image Processing Pipeline

1. Download card image from Gatherer
2. Resize to standard width (500px)
3. Convert to grayscale
4. Apply Gaussian blur
5. Threshold to binary
6. Detect contours
7. Find rectangular artwork region
8. Crop and return artwork

## Running the Demo

Execute the main test script:

```bash
python main.py
```

This will:
1. Prompt you to select a card set
2. Download and process all cards from that set
3. Build the dataset
4. Train the CNN model
5. Evaluate performance
6. Display predictions

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

Copyright (c) 2017 Ricardo Iván

## Acknowledgments

- [MTG SDK](https://magicthegathering.io/) for providing the Magic: The Gathering API
- OpenCV for image processing capabilities
- Keras/TensorFlow for deep learning framework

## Future Improvements

- Support for more granular color combinations
- Transfer learning with pre-trained models
- Real-time card scanning and prediction
- Web interface for easy model interaction
- Model optimization and hyperparameter tuning
- Support for newer card frames and styles
