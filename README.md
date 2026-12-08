# Cat or Dog?

This project trains a binary convolutional neural network on the [Kaggle Dogs vs Cats dataset](https://www.kaggle.com/datasets/salader/dogsvscats). A Flask service loads the trained Keras model. Its web page sends a photo to the service and displays the predicted label and confidence.

## Run locally

Use Python 3.11 or 3.12. Create and activate a virtual environment, then install the requirements and start Flask.

```sh
python -m pip install -r requirements.txt
python -m flask --app app run
```

Open http://127.0.0.1:5000 and upload a JPEG, PNG, or WebP. You can also send an image directly to the API.

```sh
curl -F image=@example.jpg http://127.0.0.1:5000/predict
```

The service checks the file size, verifies the image format and dimensions, rejects invalid and animated images, applies EXIF orientation, and resizes valid RGB images to 64 × 64 before TensorFlow inference. The model returns a dog score. A score of at least 0.5 yields `dog`, with lower scores yielding `cat`. The upload is processed in memory.

## Train the model

Extract the Kaggle download so the dataset directory contains `train/cats`, `train/dogs`, `test/cats`, and `test/dogs`. Run the following from the repository root.

```sh
python train.py /path/to/dataset
```

The script selects the checkpoint with the highest validation accuracy, saves the inference model as `cats-vs-dogs.keras`, and writes the held-out evaluation to `metrics.json`. The Kaggle training split supplies both training and validation images. The provided test split is reserved for the final evaluation.

The assignment's [CNN tutorial](https://medium.com/@officialbishtpratham/cat-vs-dog-image-classification-using-cnn-a29aab7ba9b9) informed the convolution and pooling architecture.
