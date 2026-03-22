# YouTube Engagement Rate Predictor — AWS SageMaker MLOps Pipeline

A end-to-end MLOps project that trains a Random Forest Regressor to predict YouTube video engagement rates, deployed as a live inference endpoint on AWS SageMaker.

---

## What It Does

Given basic YouTube video metrics (views, likes, comments, age, description length), the model predicts the **Engagement Rate %** of a video. The entire pipeline runs on AWS — from training on cloud compute to serving predictions via a REST endpoint.

---

## Project Structure

```
sagemaker/
├── script.py          # SageMaker training + inference script
├── sage.ipynb         # Main notebook — data prep, training, deployment
├── cloud/
│   └── s3.py          # S3 upload/download utility class
├── data/              # Local CSVs (not pushed to GitHub)
├── .env               # AWS credentials (not pushed to GitHub)
├── .gitignore
└── README.md
```

---

## Dataset

YouTube video dataset with 799 videos.

**Features used:**
- `Views`
- `Likes`
- `Comments`
- `Age_In_Days`
- `Views_Per_Day`
- `Description_Length`

**Target:** `Engagement_Rate_%`

String columns (`Video_ID`, `Title`, `Channel_Name`, `Video_URL`) were dropped before training.

---

## Pipeline

```
Raw CSV
  → Data cleaning (drop non-numeric columns)
  → Train/test split (80/20)
  → Upload to S3 (ytsage bucket)
  → SageMaker training job (ml.m5.large, sklearn 0.23-1)
  → Random Forest Regressor trained on cloud
  → Model artifact saved to S3
  → Deployed as SageMaker endpoint (ml.m4.xlarge)
  → Live predictions via predictor.predict()
```

---

## Results

| Metric | Value |
|--------|-------|
| Model | Random Forest Regressor |
| MSE | 1.81 |
| Train size | 639 rows |
| Test size | 160 rows |
| Features | 6 numeric columns |

MSE of 1.81 on engagement rate percentage. Decent baseline — room to improve with feature engineering and hyperparameter tuning.

---

## Tech Stack

- **AWS SageMaker** — managed training and deployment
- **AWS S3** — data and model artifact storage
- **AWS CloudWatch** — training job monitoring and logs
- **scikit-learn** — Random Forest Regressor
- **boto3** — AWS SDK for Python
- **pandas / numpy** — data processing
- **joblib** — model serialization
- **python-dotenv** — credential management

---

## How to Run

### 1. Setup

```bash
pip install sagemaker boto3 scikit-learn pandas python-dotenv joblib
```

Create a `.env` file:
```
SAGE_ROLE=arn:aws:iam::YOUR_ACCOUNT_ID:role/YOUR_SAGEMAKER_ROLE
```

### 2. Prepare Data

Run the data prep cells in `sage.ipynb`:
- Load and clean CSV
- Split into train/test
- Upload to S3

### 3. Train

```python
from sagemaker.sklearn.estimator import SKLearn

estimator = SKLearn(
    entry_point='script.py',
    role=os.getenv('SAGE_ROLE'),
    instance_type='ml.m5.large',
    framework_version='0.23-1',
    sagemaker_session=sess,
    hyperparameters={'n_estimators': 100, 'random_state': 0}
)

estimator.fit({'train': s3_train_path, 'test': s3_test_path})
```

### 4. Deploy

```python
predictor = model.deploy(
    initial_instance_count=1,
    instance_type='ml.m4.xlarge',
    endpoint_name=endpoint_name
)
```

### 5. Predict

```python
predictions = predictor.predict(x_test)
```

### 6. Cleanup

```python
predictor.delete_endpoint()
```

Always delete the endpoint after use to avoid unnecessary AWS charges.

---

## What I Learned

- How SageMaker training jobs work — script mode, argparse, SM environment variables
- How `model_fn` and `predict_fn` enable SageMaker inference
- Debugging training failures via CloudWatch logs
- S3 as the backbone for data and model artifact storage
- The difference between managed MLOps (SageMaker) and manual MLOps (EC2 + Docker)

---

## Author

Taha Anik — BCA Student | Aspiring ML Engineer  
[GitHub](https://github.com/anikhere) | [LinkedIn](https://linkedin.com/in/taha-anik-56ba7531b)
