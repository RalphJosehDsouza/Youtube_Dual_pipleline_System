# Comprehensive Project Context & Report Guide
## DeepRec: Deep Learning Video Recommendation System

This document provides a structured outline and detailed context to help you write a comprehensive project report. It includes a suggested index, modular explanations, suggested screenshots, tables, and a conclusion.

---

## 1. Suggested Index Page (Table of Contents)

1. **Introduction**
   1.1 Problem Statement
   1.2 Project Objectives
   1.3 System Overview
2. **Literature Review / Background**
   2.1 Deep Neural Networks for YouTube Recommendations
   2.2 Two-Stage Recommendation Pipeline
3. **Dataset & Data Processing**
   3.1 MovieLens 100K Dataset Overview
   3.2 Data Preprocessing (`core/dataset.py`)
4. **System Architecture & Modules**
   4.1 Candidate Generation Model (Stage 1)
   4.2 Ranking Model (Stage 2)
   4.3 Data Export Pipeline
5. **Implementation Details**
   5.1 Model Architecture (TensorFlow 2)
   5.2 Embedding Aggregation & L2 Normalization
   5.3 Training Methodology & Loss Metrics
6. **User Interface & Visualization**
   6.1 Web-based Dashboard (Frontend)
   6.2 2D Neural Embedding Heatmap
   6.3 Real-time Recommendation Interface
7. **Results & Evaluation**
   7.1 Training Metrics (Accuracy & Loss)
   7.2 Qualitative Assessment of Recommendations
8. **Conclusion & Future Scope**
9. **References**

---

## 2. Modular Explanation of the Project

### Module 1: Data Processing (`core/dataset.py` & `data/`)
The system utilizes the MovieLens dataset. This module reads user demographics, movie metadata (genres, year), and user-movie interactions (ratings). It handles the padding of sequences for variable-length watch histories and structures the data into a format suitable for neural network embedding layers.

### Module 2: Deep Learning Candidate Generation Model (`model/candidate_generation.py` & `model/layers.py`)
This is the core neural network (Stage 1). It takes implicit user feedback (watch history) and user demographics. 
- **Embeddings:** It generates embedding vectors for users, watch histories, and movies. 
- **Aggregation:** A custom `MaskedEmbeddingsAggregatorLayer` averages the embeddings of previously watched videos.
- **Concatenation:** These features are concatenated and passed through fully connected (Dense) layers with ReLU activations.
- **Output:** An `L2NormLayer` normalizes the outputs, and a Softmax layer predicts the probability of the next video the user will watch.

### Module 3: Model Training (`train.py`)
This module initializes the Candidate Generation model using the dataset, compiles it with Sparse Categorical Crossentropy loss, and trains it over multiple epochs. It evaluates the accuracy of predicting the next watched video based on user history.

### Module 4: Data Export Pipeline (`export_data.py`)
Instead of a live API server, this project pre-computes recommendations to serve a highly optimized static frontend. It runs the trained model against all users, generates Top-N candidate recommendations, extracts neural embeddings, and bundles everything into `frontend/data.json` for easy visualization.

### Module 5: Interactive Web Dashboard (`frontend/index.html`)
A static UI built with vanilla HTML/CSS/JS and Chart.js. It loads the `data.json` file to simulate the recommendation pipeline. It dynamically displays:
- A simulated video player (with YouTube trailer fallback).
- The user's specific context and demographic data.
- Interactive visual metrics (Accuracy/Loss charts).
- A 2D scatter plot representing the neural embedding space via Chart.js.
- A ranking list of Recommended and Similar videos.

---

## 3. Recommended Screenshots (Images & Numberings)

You should capture the following screenshots from your running frontend or repository to include in your report. 

| Image Number | Image Name / Caption | Description / What it does |
| :--- | :--- | :--- |
| **Figure 1** | `fig1_system_architecture.png` | A block diagram of the Two-Stage Pipeline (Candidate Generation + Ranking) inspired by the original paper. *(You can use the image `model.png` provided in the repo).* |
| **Figure 2** | `fig2_dashboard_overview.png` | A full-screen screenshot of the `index.html` frontend. It shows the video player on the left and the recommendation list on the right. |
| **Figure 3** | `fig3_model_metrics.png` | Screenshot of the "Model Performance Metrics" and "Training Loss Curve" section. It demonstrates the quantitative success of the model's training. |
| **Figure 4** | `fig4_2d_embedding_heatmap.png` | Screenshot of the interactive 2D Neural Embedding Heatmap (scatter plot). It visualizes how the model clustered movies by genre in vector space automatically. |
| **Figure 5** | `fig5_recommendation_feed.png` | Close-up screenshot of the right-side panel showing "Top picks for you" and "SIMILAR CONTENT". It highlights the system's final output for a specific user. |

---

## 4. Suggested Tables and What They Do

| Table Number | Table Name / Title | Description / What it does |
| :--- | :--- | :--- |
| **Table 1** | Dataset Characteristics | Summarizes the MovieLens dataset (e.g., Total Movies: 1682, Total Users: 943, Total Ratings: 100K). Gives the reader context on the data scale. |
| **Table 2** | User Feature Vector Composition | Lists the inputs used for the Candidate Generation model (e.g., User Age, Sex, Occupation, Watch History sequence). |
| **Table 3** | Neural Network Architecture Details | Lists the layers of the model, output shapes, and activation functions used (Embedding -> Aggregation -> Concat -> Dense(ReLU) -> Softmax). |
| **Table 4** | Model Hyperparameters | Documents the parameters used in `core/config.py` (e.g., Learning Rate: 0.003, Embedding Dims: 16, Dense Units: 64). |
| **Table 5** | Training Results | A table showing final metrics: Stage 1 Train Accuracy, Stage 2 Train/Test Accuracy, and Final Loss. |

---

## 5. Conclusion

**Draft Conclusion for the Report:**

This project successfully implemented a deep learning-based video recommendation engine inspired by Google's prominent architecture for YouTube recommendations. By leveraging a neural network pipeline—specifically focusing on the Candidate Generation stage—the model successfully learned complex, non-linear relationships between user demographics, historical watch patterns, and movie metadata. 

The integration of custom aggregation and L2 normalization layers allowed the neural network to effectively process variable-length sequential watch histories. Furthermore, extracting the model's learned embeddings visually proved that the neural network inherently clustered items based on semantic similarities, such as genre, without explicit rules. 

The developed interactive frontend dashboard successfully bridges the gap between raw neural network outputs and user experience, visually demonstrating real-time metrics, embedding spaces, and personalized top-N recommendations. Future enhancements could involve fully implementing a deep Ranking stage, incorporating real-time online learning, and connecting the static frontend to a live RESTful backend API for dynamic, production-scale inference.
