# Driver Drowsiness Detection

Computer-vision system that flags a drowsy driver from a webcam feed. Two small CNNs classify
**eye state** (open/closed) and **yawning** from face crops. MediaPipe Face Mesh locates the eyes and
mouth in each frame, and simple temporal rules turn the predictions into an *Alert* / *Drowsy* status.

**Course:** ITC6125 – Machine Learning and Applications, Deree – The American College of Greece (Spring 2025)

## Results

| Model | Input | Test set | Test accuracy |
|---|---|---|---|
| Eye state (open / closed) | 64×64 eye image | 218 images | 98.6% |
| Yawn (yawn / no yawn) | 64×64 mouth crop | 215 crops | 100% |

These scores are likely optimistic. The test images come from the same dataset (and probably the same
people) as the training images, and augmentation was applied before the validation split. See the
*Limitations* section at the end of the notebook.

## How it works
1. **Eye-state CNN:** 3 convolutional blocks trained on augmented 64×64 eye images.
2. **Yawn CNN:** MediaPipe face detection crops the lower 40% of the face (the mouth); 2 convolutional blocks.
3. **Real-time loop:** for each webcam frame, Face Mesh landmarks give the eye and mouth crops. The yawn
   model only runs when the mouth aspect ratio shows the mouth is clearly open. The driver is flagged as
   drowsy when both eyes stay closed for about 2 seconds or a yawn is detected.

## Tech
Python · TensorFlow/Keras (CNNs) · OpenCV · MediaPipe · scikit-learn · NumPy · Matplotlib · seaborn

## Contents
- `ML and Apps Project/drowsiness_detection.ipynb`: the full pipeline (training, evaluation, real-time webcam detection)
- `ML and Apps Project/eye_state_model.keras`: trained eye-state CNN
- `ML and Apps Project/yawn_mouth_simple_cnn2.keras`: trained yawn CNN

## Data
The image dataset is **not included**. The notebook expects a Kaggle-style drowsiness dataset with
`Open`, `Closed`, `yawn` and `no_yawn` classes in
`ML and Apps Project/Drowsiness_dataset_new/Drowsiness_dataset_new/{train,test}/`.
The trained models are included, so the webcam demo (last section of the notebook) runs without the dataset.

## How to run
```bash
pip install tensorflow opencv-python "mediapipe==0.10.21" scikit-learn numpy matplotlib seaborn pillow jupyter
cd "ML and Apps Project"
jupyter notebook drowsiness_detection.ipynb
```
