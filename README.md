# Intrusion Detection of Imbalanced Network Traffic Based on Machine Learning and Deep Learning

## Project Overview

This project focuses on network intrusion detection using the NSL-KDD dataset, with particular attention to the challenges posed by imbalanced network traffic data.

It explores data preprocessing and the Difficult Set Sampling Technique (DSSTE) to address class imbalance and prepare network traffic data for intrusion detection.

The broader project also explores machine learning and deep learning-based classification approaches, including LSTM, AlexNet, and Mini-VGGNet. Their implementations are not included in this public repository.

## Objectives

- Prepare and transform network traffic data for analysis.
- Convert categorical network features into numerical representations.
- Group network traffic into five classes.
- Address class imbalance using the Difficult Set Sampling Technique.
- Explore deep learning approaches for network intrusion detection.

## Dataset

**NSL-KDD Dataset**

The project uses the NSL-KDD dataset, which contains network traffic records categorized as normal or different types of attacks.

The attack categories are grouped into five classes:

| Class | Category |
|---|---|
| 0 | Normal |
| 1 | Denial of Service (DoS) |
| 2 | Probe |
| 3 | Remote to Local (R2L) |
| 4 | User to Root (U2R) |

## Methodology

### 1. Data Preprocessing

The preprocessing stage includes:

- Loading the NSL-KDD dataset.
- Assigning feature names.
- Removing the difficulty-level column.
- Encoding categorical features using Label Encoding.
- Mapping individual attack labels into five broader classes.

**File:** `preprocess.py`

### 2. Class Imbalance Handling — DSSTE

The Difficult Set Sampling Technique (DSSTE) is used to address class imbalance.

The implementation includes:

- Identifying easy and difficult samples using nearest-neighbour analysis.
- Applying K-Means clustering to difficult majority-class samples.
- Augmenting difficult minority-class samples through feature scaling.
- Combining the resulting samples into a new dataset.

**File:** `dsste.py`

### 3. Classification Approaches

The broader project explores three deep learning architectures:

- Long Short-Term Memory (LSTM)
- AlexNet
- Mini-VGGNet

The classifier implementations and their training/testing scripts are intentionally not included in this public repository.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- PyCharm Community Edition
- Anaconda (Conda)

## Development Environment

The project was developed using PyCharm Community Edition with an Anaconda-managed Conda environment.

## Scope of Public Repository

This repository provides selected code covering dataset preprocessing and class imbalance handling. It is intended to offer an overview of the project's methodology rather than reproduce the complete experimental implementation.

## Project Focus

**Domain:** Machine Learning | Deep Learning | Cybersecurity | Network Security | Intrusion Detection Systems (IDS)

**Technical Areas:**
- Data Preprocessing and Feature Engineering
- Imbalanced Dataset Handling
- Machine Learning
- Deep Learning
- Network Traffic Classification
- Anomaly and Intrusion Detection

**Methods and Algorithms:**
- Difficult Set Sampling Technique (DSSTE)
- K-Nearest Neighbors (KNN)
- K-Means Clustering
- Label Encoding
- Feature Scaling
- LSTM
- AlexNet
- Mini-VGGNet

**Keywords:** NSL-KDD, Cybersecurity, Network Intrusion Detection, Class Imbalance, Data Analytics, Machine Learning, Deep Learning, Data Preprocessing, Network Traffic Analysis
