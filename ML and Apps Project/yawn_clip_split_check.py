"""
Clip-level re-evaluation of the yawn model.

The yawn / no_yawn images are frames cut from driving videos, and the dataset's train/test folders split
frames rather than videos, so neighbouring frames of the same clip end up in both sets. This script:

1. crops the mouth exactly as in drowsiness_detection.ipynb (MediaPipe face detection, lower 40% of the face);
2. groups visually near-identical frames into clips (difference hash + connected components);
3. retrains the same CNN with 5-fold GroupKFold, so no clip is in both train and test.

Result on the original run: provided split 0.991; clip-level 5-fold 0.967 +/- 0.014.

Usage (from "ML and Apps Project/"):  python yawn_clip_split_check.py
"""
import os, sys, numpy as np, cv2
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
from PIL import Image
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold
from sklearn.utils import shuffle
import mediapipe as mp
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout
base = sys.argv[1] if len(sys.argv) > 1 else os.path.join("Drowsiness_dataset_new", "Drowsiness_dataset_new")
IMAGE_SIZE = (64, 64)
fd = mp.solutions.face_detection.FaceDetection(min_detection_confidence=0.5)
def crop_mouth(img_bgr):  # identical to the notebook
    h, w = img_bgr.shape[:2]
    dets = fd.process(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)).detections
    if not dets: return None
    bb = dets[0].location_data.relative_bounding_box
    x0, y0 = int(bb.xmin*w), int(bb.ymin*h); bw, bh = int(bb.width*w), int(bb.height*h)
    roi = img_bgr[y0+int(0.4*bh):y0+bh, x0:x0+bw]
    return None if roi.size == 0 else cv2.resize(roi, IMAGE_SIZE)
def dhash(p, n=16):
    a = np.asarray(Image.open(p).convert('L').resize((n+1,n)), dtype=np.int16); return (a[:,1:]>a[:,:-1]).flatten()
X, y, H, orig = [], [], [], []
for split in ('train','test'):
    for cls, lbl in (('no_yawn',0),('yawn',1)):
        d = os.path.join(base, split, cls)
        for f in os.listdir(d):
            p = os.path.join(d, f); m = crop_mouth(cv2.imread(p))
            if m is None: continue
            X.append(cv2.cvtColor(m, cv2.COLOR_BGR2RGB)/255.0); y.append(lbl); H.append(dhash(p)); orig.append(split)
X = np.array(X, np.float32); y = np.array(y, np.int32); H = np.array(H); orig = np.array(orig)
D = (H[:,None,:] != H[None,:,:]).sum(2)
ncomp, groups = connected_components(D <= 40, directed=False)   # link visually similar frames -> clips
print(f"images: {len(y)}  clip groups found: {ncomp}  largest group: {np.bincount(groups).max()}")
datagen = ImageDataGenerator(rotation_range=10, width_shift_range=0.1, height_shift_range=0.1, zoom_range=0.1, horizontal_flip=True)
def run(tr, te, seed):
    tf.keras.utils.set_random_seed(seed)
    xtr, ytr = X[tr], y[tr]
    aug = np.array([datagen.random_transform(i) for i in xtr for _ in range(2)], np.float32)
    xtr = np.vstack([xtr, aug]); ytr = np.concatenate([ytr, np.repeat(y[tr], 2)])
    xtr, ytr = shuffle(xtr, ytr, random_state=42)
    m = Sequential([Input((*IMAGE_SIZE,3)), Conv2D(32,3,activation='relu',padding='same'), MaxPooling2D(),
                    Conv2D(64,3,activation='relu',padding='same'), MaxPooling2D(), Flatten(),
                    Dense(128,activation='relu'), Dropout(0.2), Dense(1,activation='sigmoid')])
    m.compile('adam','binary_crossentropy',metrics=['accuracy'])
    m.fit(xtr, ytr, epochs=10, batch_size=32, verbose=0)
    return m.evaluate(X[te], y[te], verbose=0)[1]
tr, te = np.where(orig=='train')[0], np.where(orig=='test')[0]
print(f"original split (as in notebook):  test acc = {run(tr, te, 0):.3f}")
accs = []
for k, (tr, te) in enumerate(GroupKFold(5).split(X, y, groups)):
    a = run(tr, te, k); accs.append(a)
    print(f"clip-grouped fold {k+1}: test n={len(te)}  yes-rate={y[te].mean():.2f}  acc={a:.3f}", flush=True)
print(f"clip-grouped 5-fold accuracy: {np.mean(accs):.3f} +/- {np.std(accs):.3f}")
