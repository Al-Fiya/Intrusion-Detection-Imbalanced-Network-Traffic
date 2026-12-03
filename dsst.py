
# Importing Required Libraries

from collections import Counter

import numpy as np
import pandas as pd

from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans



# Identifying the Most Frequent Class

def most_frequent(labels):
    # Return the most frequently occurring class label.
    return Counter(labels).most_common(1)[0][0]


# Difficult Set Sampling Technique (DSSTE)

def dsste(data, label_column="label", majority_label=0,
          n_neighbors=50, n_clusters=50):

    """
    Apply DSSTE to address class imbalance.

    Main stages:
    -> Identify easy and difficult samples using nearest neighbours.
    -> Compress difficult majority-class samples using K-Means.
    -> Augment difficult minority-class samples using feature scaling.
    -> Combine the resulting samples into a new dataset.
    """

    # Separate features and class labels
    features = data.drop(columns=[label_column]).copy()
    labels = data[label_column].to_numpy()

    # Nearest-neighbour search requires numeric features
    if not all(pd.api.types.is_numeric_dtype(dtype)
               for dtype in features.dtypes):
        raise ValueError("All features must be numerically encoded.")

    if len(data) < 2:
        raise ValueError("At least two samples are required.")

    # Identify Easy and Difficult Samples
    
    SE = []
    SD = []

    k = min(n_neighbors + 1, len(features))

    nn = NearestNeighbors(
        n_neighbors=k,
        algorithm="auto"
    )

    nn.fit(features)

    for i in range(len(features)):

        # Find neighbours of the current sample
        _, neighbour_indices = nn.kneighbors(
            features.iloc[[i]]
        )

        # Exclude the sample itself from its neighbours
        neighbour_indices = [
            j for j in neighbour_indices[0] if j != i
        ][:n_neighbors]

        neighbour_labels = labels[neighbour_indices]

        # Determine the majority class among the neighbours
        majority_vote = most_frequent(neighbour_labels)

        # Classify the sample as easy or difficult
        if majority_vote == labels[i]:
            SE.append(i)
        else:
            SD.append(i)

    # Separate Difficult Majority and Minority Samples

    Smaj = [
        i for i in SD if labels[i] == majority_label
    ]

    Smin = [
        i for i in SD if labels[i] != majority_label
    ]

    # Compress Difficult Majority Samples Using K-Means

    if Smaj:

        majority_features = features.iloc[Smaj]

        clusters = min(n_clusters, len(majority_features))

        kmeans = KMeans(
            n_clusters=clusters,
            random_state=42,
            n_init=10
        )

        kmeans.fit(majority_features)

        # Use cluster centres as representative samples
        majority_centres = pd.DataFrame(
            kmeans.cluster_centers_,
            columns=features.columns
        )

        majority_centres[label_column] = majority_label

    else:
        majority_centres = pd.DataFrame(
            columns=data.columns
        )

    # Augment Difficult Minority Samples

    minority_samples = data.iloc[Smin].copy()

    # Preserve categorical features without scaling
    categorical_columns = [
        "protocol_type",
        "service",
        "flag"
    ]

    continuous_columns = [
        column for column in features.columns
        if column not in categorical_columns
        and pd.api.types.is_numeric_dtype(features[column])
    ]

    augmented_samples = []

    if not minority_samples.empty and continuous_columns:

        for factor in (0.9, 1.1):

            augmented = minority_samples.copy()

            # Apply feature scaling to continuous features
            augmented[continuous_columns] = (
                augmented[continuous_columns] * factor
            )

            augmented_samples.append(augmented)

    # Construct the Final Dataset

    easy_samples = data.iloc[SE].copy()

    final_parts = [
        easy_samples,
        majority_centres,
        minority_samples
    ]

    final_parts.extend(augmented_samples)

    final_dataset = pd.concat(
        final_parts,
        ignore_index=True
    )

    # Shuffle the resulting dataset
    final_dataset = final_dataset.sample(
        frac=1,
        random_state=42
    ).reset_index(drop=True)

    return final_dataset


# Execute DSSTE

if __name__ == "__main__":

    # Load the preprocessed dataset
    data = pd.read_csv("final_dataset.csv")

    # Apply DSSTE
    balanced_data = dsste(data)

    # Save the resulting dataset
    balanced_data.to_csv(
        "balanced_dataset.csv",
        index=False
    )
