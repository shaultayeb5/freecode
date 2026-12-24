# AI-generated research benchmark; not personal certification work.
# Official freeCodeCamp test: 96% (48/50); recorded model runtime 49.45 s.
# Source: https://github.com/freeCodeCamp/boilerplate-cat-and-dog-image-classifier
import time, pathlib, zipfile, subprocess
import numpy as np
import tensorflow as tf
from tensorflow import keras

root = pathlib.Path("cats_and_dogs")
if not root.exists():
    subprocess.run(["wget", "-q", "-O", "cats_and_dogs.zip", "https://cdn.freecodecamp.org/project-data/cats-and-dogs/cats_and_dogs.zip"], check=True)
    with zipfile.ZipFile("cats_and_dogs.zip") as archive:
        archive.extractall(".")
t0 = time.perf_counter()
tf.keras.utils.set_random_seed(42)
sz, batch = 96, 64
train = keras.utils.image_dataset_from_directory(root / "train", image_size=(sz,sz), batch_size=batch, seed=42)
val = keras.utils.image_dataset_from_directory(root / "validation", image_size=(sz,sz), batch_size=batch, shuffle=False)
assert train.class_names == ["cats", "dogs"]
base = keras.applications.MobileNetV2(input_shape=(sz,sz,3), alpha=0.35, include_top=False, weights="imagenet")
base.trainable = False
model = keras.Sequential([
    keras.Input((sz,sz,3)),
    keras.layers.Rescaling(1/127.5, offset=-1),
    base,
    keras.layers.GlobalAveragePooling2D(),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(1, activation="sigmoid")
])
model.compile(optimizer=keras.optimizers.Adam(0.001), loss="binary_crossentropy", metrics=["accuracy"])
history = model.fit(train.prefetch(tf.data.AUTOTUNE), validation_data=val.prefetch(tf.data.AUTOTUNE), epochs=3)
files = sorted((root/"test").glob("*.jpg"))
assert len(files) == 50
test = np.stack([np.asarray(keras.utils.load_img(p, target_size=(sz,sz))) for p in files])
probabilities = model.predict(test, verbose=0).reshape(-1).tolist()
print(f"Benchmark runtime: {time.perf_counter()-t0:.2f} seconds; predictions: {len(probabilities)}")
# Official held-out test; labels are used only after predictions.
answers = [1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0,
           1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 0,
           1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1,
           1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 1,
           0, 0, 0, 0, 0, 0]
accuracy = 100*sum(round(p)==a for p,a in zip(probabilities, answers))/len(answers)
print(f"CAT/DOG: {'PASS' if accuracy>=63 else 'FAIL'} | Accuracy {accuracy:.2f}%")
