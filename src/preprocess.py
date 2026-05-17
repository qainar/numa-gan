"""
Preprocessing for the NUMA latency dataset.

Applies:
- StandardScaler to numerical features
- OneHotEncoder to categorical features (thread_node, memory_node, access_pattern)

Resulting feature vector is 13-dimensional:
  6 numerical (num_threads, read_write_ratio, data_size_mb,
               cache_miss_rate, latency_ns, bandwidth_MBps)
+ 2 + 2 + 3 = 7 one-hot categorical
"""

import os
import pickle
import argparse
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder


CATEGORICAL_FEATURES = ['thread_node', 'memory_node', 'access_pattern']
NUMERICAL_FEATURES = [
    'num_threads', 'read_write_ratio', 'data_size_mb',
    'cache_miss_rate', 'latency_ns', 'bandwidth_MBps',
]


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), NUMERICAL_FEATURES),
            ('cat', OneHotEncoder(sparse_output=False, handle_unknown='ignore'),
             CATEGORICAL_FEATURES),
        ]
    )


def preprocess_numa_data(input_csv: str,
                         train_out: str,
                         test_out: str,
                         preprocessor_out: str,
                         test_size: float = 0.2,
                         seed: int = 42):
    df = pd.read_csv(input_csv)
    print(f"Loaded {df.shape[0]} rows × {df.shape[1]} columns from {input_csv}")

    preprocessor = build_preprocessor()
    data_processed = preprocessor.fit_transform(df)

    num_cols = NUMERICAL_FEATURES
    cat_cols = (
        preprocessor.named_transformers_['cat']
        .get_feature_names_out(CATEGORICAL_FEATURES)
    )
    all_cols = list(num_cols) + list(cat_cols)
    df_processed = pd.DataFrame(data_processed, columns=all_cols)

    print(f"Processed feature dim: {df_processed.shape[1]} "
          f"(expected 13)")
    assert df_processed.shape[1] == 13, \
        f"Expected 13-dim feature vector, got {df_processed.shape[1]}"

    train_df, test_df = train_test_split(
        df_processed, test_size=test_size, random_state=seed
    )

    os.makedirs(os.path.dirname(train_out), exist_ok=True)
    train_df.to_pickle(train_out)
    test_df.to_pickle(test_out)
    with open(preprocessor_out, 'wb') as f:
        pickle.dump(preprocessor, f)

    print(f"Train size: {train_df.shape[0]}, Test size: {test_df.shape[0]}")
    print(f"Saved train → {train_out}")
    print(f"Saved test  → {test_out}")
    print(f"Saved preprocessor → {preprocessor_out}")

    return train_df, test_df, preprocessor


def main() -> None:
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default=os.path.join(
        base, 'data', 'numa_latency_measurements.csv'))
    parser.add_argument('--train-out', default=os.path.join(
        base, 'data', 'train_data.pkl'))
    parser.add_argument('--test-out', default=os.path.join(
        base, 'data', 'test_data.pkl'))
    parser.add_argument('--preprocessor-out', default=os.path.join(
        base, 'data', 'preprocessor.pkl'))
    parser.add_argument('--test-size', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    preprocess_numa_data(
        input_csv=args.input,
        train_out=args.train_out,
        test_out=args.test_out,
        preprocessor_out=args.preprocessor_out,
        test_size=args.test_size,
        seed=args.seed,
    )


if __name__ == '__main__':
    main()
