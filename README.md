# E-Commerce Order Status Classification with KNN

A structured machine learning pipeline built with Python and Scikit-Learn to classify transaction fulfillment statuses using K-Nearest Neighbors (KNN).

##  Project Overview
This project constructs a complete predictive data pipeline that ingests a retail dataset, isolates key financial metrics, addresses numerical range bias via preprocessing, and evaluates predictive modeling boundaries on non-linearly correlated multi-class targets.

##  Tech Stack & Workflow
- **Language:** Python
- **Libraries:** Pandas, Scikit-Learn
- **Algorithm:** K-Nearest Neighbors (KNN)
- **Pipeline Architecture:**
  1. **Data Ingestion:** Loads relational e-commerce variables.
  2. **Data Partitioning:** Implements an 80/20 train/test split with deterministic shuffling to eliminate order bias.
  3. **Feature Scaling:** Uses standard scaling to equalize dimensional magnitudes.
  4. **Classification:** Fits a K=5 neighborhood model.
  5. **Diagnostic Validation:** Reports precision, recall, F1-scores, and localized confusion matrices.

##  Performance Analysis
Running the pipeline against transaction metrics yields an overall accuracy of **22.08%**. 

### Analytical Insights:
- **The Noise Factor:** The baseline target classes (`Cancelled`, `Delivered`, `Pending`, `Returned`, `Shipped`) maintain uniform distribution across transaction amounts. Because transactional prices do not logically dictate human behavioral outcomes (e.g., a high-value item has a similar historical likelihood of cancellation as a low-value item), the data features lack structural linear separation.
- **Pipeline Validation:** While the baseline performance matches random probability limits due to data distribution bounds, the codebase successfully executes a flawless data engineering architecture.
