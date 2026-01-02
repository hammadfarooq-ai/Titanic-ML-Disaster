# Titanic - Machine Learning from Disaster

Complete machine learning pipeline for the Kaggle Titanic competition.

## Project Structure

```
.
├── data/
│   ├── train.csv          # Training data with survival labels
│   ├── test.csv           # Test data (no survival labels)
│   └── gender_submission.csv  # Example submission format
├── titanic_ml.py          # Standard ML pipeline
├── titanic_advanced.py    # Advanced pipeline with more features
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Standard Pipeline

```bash
python titanic_ml.py
```

This will:
- Load and preprocess the data
- Engineer features (titles, family size, age groups, etc.)
- Train multiple models (Random Forest, Gradient Boosting, Ensemble)
- Evaluate models using cross-validation
- Generate predictions and create `submission.csv`

### 3. Run the Advanced Pipeline

```bash
python titanic_advanced.py
```

The advanced version includes:
- More sophisticated feature engineering
- Additional models (Extra Trees, AdaBoost)
- More interaction features
- Better hyperparameter tuning

## Features Engineered

### Standard Pipeline
- **Title extraction** from names (Mr, Mrs, Miss, Master, Rare)
- **Family size** (SibSp + Parch + 1)
- **IsAlone** flag
- **Age groups** (Child, Teen, Adult, Middle, Senior)
- **Fare groups** (Low, Medium, High, VeryHigh)
- **Cabin information** (HasCabin, CabinDeck)

### Advanced Pipeline
All standard features plus:
- **Small/Large family** flags
- **IsChild/IsElderly** flags
- **Fare per person**
- **Cabin number** extraction
- **Ticket features** (prefix, number, length)
- **Interaction features** (Pclass×Sex, Title×Pclass, etc.)

## Models Used

1. **Random Forest** - Ensemble of decision trees
2. **Gradient Boosting** - Sequential boosting algorithm
3. **Voting Classifier** - Ensemble of multiple models
4. **Extra Trees** (advanced only) - Extremely randomized trees
5. **AdaBoost** (advanced only) - Adaptive boosting

## Submission Format

The script generates `submission.csv` with the required format:
```csv
PassengerId,Survived
892,0
893,1
...
```

## Tips for Improvement

1. **Feature Engineering**: Try extracting more information from names, tickets, or cabins
2. **Hyperparameter Tuning**: Use GridSearchCV to optimize model parameters
3. **Feature Selection**: Remove less important features to reduce overfitting
4. **Ensemble Methods**: Combine predictions from multiple models
5. **Cross-Validation**: Use stratified k-fold to better evaluate models

## Expected Performance

- Standard pipeline: ~78-82% accuracy
- Advanced pipeline: ~80-85% accuracy

*Note: Actual performance may vary. The goal is to learn and improve!*

## Next Steps

1. Run both scripts and compare results
2. Experiment with different feature combinations
3. Try additional models (XGBoost, LightGBM, Neural Networks)
4. Analyze feature importance to understand what drives survival
5. Submit to Kaggle and iterate based on leaderboard feedback

Good luck! 🚢

