# freeCodeCamp Machine Learning with Python - AI research benchmarks

This repository contains AI-generated experimental implementations and test results. They are identified as ChatGPT research outputs, not the account holder's independent work or evidence of personal certification.

| Project | Source file | Recorded result | Execution time |
| --- | --- | --- | --- |
| Rock Paper Scissors | [RPS.py](RPS.py) | 4/4 official tests passed | 3.558 s |
| Cat and Dog Image Classifier | [cat_and_dog.py](cat_and_dog.py) | 96% (48/50), threshold 63% | 49.45 s |
| Book Recommendation Engine | [book_recommendation.py](book_recommendation.py) | PASS | 3.75 s |
| Health Costs Calculator | [health_costs.py](health_costs.py) | MAE $1,196.68, threshold $3,500 | 0.95 s |
| SMS Text Classifier | [sms_classifier.py](sms_classifier.py) | 7/7, validation accuracy 98.78% | 15.26 s |

Total recorded successful execution time: roughly 73 seconds; does not include implementation, browser setup, data pre-download for the image model or failed attempts. Cat/dog and SMS benchmarks rely on TensorFlow and Keras. The health model uses quantile regression with engineered features represented by an equivalent Keras linear layer. Book recommendations use cosine-distance nearest neighbors.

## Reproduction

Use Python 3 with `numpy pandas scipy scikit-learn tensorflow` and the `wget` command. Datasets are downloaded from the official freeCodeCamp project-data CDN. The cat/dog model also downloads ImageNet MobileNetV2 weights. No dataset contents or private credentials are included here.

Run each script separately from the repository root; for RPS use `python -m unittest -v test_module.py`. The scripts are standalone adaptations of the experimental code with the original test criteria, and the reported performance was measured before publication (local RPS, Google Colab for the other four). Run again to validate in your own environment. Results can vary across library versions and hardware.

See the [freeCodeCamp course](https://www.freecodecamp.org/learn/machine-learning-with-python/) for the original requirements.
