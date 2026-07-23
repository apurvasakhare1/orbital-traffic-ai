import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv('data/ml_dataset.csv')
X = df.drop(columns=['target'])
y = df['target']

try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print('stratified ok')
    print(y_train.value_counts().to_dict())
    print(y_test.value_counts().to_dict())
except Exception as exc:
    print(type(exc).__name__, exc)
