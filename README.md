# Crop Disease Detection

Upload a photo of a single leaf and the app predicts which of 38 crop-disease or healthy classes it belongs to, with the top 3 probabilities.

**Live demo:** https://crop-diseasedetection-rgphdgqdqgddt2fprbybqq.streamlit.app/

## Model
- EfficientNet-B0 pretrained on ImageNet, with its weights frozen (transfer learning)
- A new classification head: dropout (0.2) and a 38-way softmax layer
- Random horizontal flip and rotation during training
- Input size 224 x 224, Adam optimizer, 5 epochs, trained on a Kaggle GPU
- Built with TensorFlow 2.21 and Keras 3.13
- Model weights are hosted on Hugging Face (himanshu-57/plant-disease-model) and downloaded when the app starts

## Data
[PlantVillage dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) (color images, 54,305 photos, 38 classes), licensed CC BY-NC-SA 4.0.

Stratified random split: 43,444 train, 5,430 validation, 5,431 test.

## Results (held-out test set, 5,431 images)

| Accuracy | Macro F1 |
|---|---|
| 96.28% | 0.955 |

## How it works
1. The uploaded image is converted to RGB and resized to 224 x 224.
2. The model outputs a probability for each of the 38 classes.
3. The app shows the top 3, and warns when the best probability is below 60%.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limitations
- PlantVillage photos show single leaves on plain backgrounds. Accuracy on real field photos will be lower.
- The dataset has several photos of the same leaf. Because the split is random, similar images can appear in both training and test sets, which may make the test score optimistic.
- The model knows only the 38 included classes and will still give an answer for other plants or diseases.
- It is a learning project, not a diagnostic tool.