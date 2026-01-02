"""
Titanic - Machine Learning from Disaster
Complete ML Pipeline for Kaggle Competition
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

class TitanicMLPipeline:
    """Complete ML pipeline for Titanic survival prediction"""
    
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='median')
        self.feature_columns = None
        
    def load_data(self, train_path='data/train.csv', test_path='data/test.csv'):
        """Load training and test datasets"""
        print("Loading data...")
        self.train_df = pd.read_csv(train_path)
        self.test_df = pd.read_csv(test_path)
        print(f"Training set shape: {self.train_df.shape}")
        print(f"Test set shape: {self.test_df.shape}")
        return self.train_df, self.test_df
    
    def extract_title(self, name):
        """Extract title from passenger name"""
        title = name.split(',')[1].split('.')[0].strip()
        # Group rare titles
        rare_titles = ['Lady', 'Countess', 'Capt', 'Col', 'Don', 'Dr', 
                      'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona']
        if title in rare_titles:
            return 'Rare'
        elif title == 'Mlle':
            return 'Miss'
        elif title == 'Ms':
            return 'Miss'
        elif title == 'Mme':
            return 'Mrs'
        else:
            return title
    
    def engineer_features(self, df, is_train=True):
        """Create and engineer features"""
        df = df.copy()
        
        # Extract title from name
        df['Title'] = df['Name'].apply(self.extract_title)
        
        # Family size
        df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
        
        # Is alone
        df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
        
        # Age groups
        df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 12, 18, 35, 60, 100], 
                                labels=['Child', 'Teen', 'Adult', 'Middle', 'Senior'])
        df['AgeGroup'] = df['AgeGroup'].astype(str)
        
        # Fare groups
        if is_train:
            fare_bins = pd.qcut(df['Fare'].fillna(df['Fare'].median()), 
                               q=4, labels=['Low', 'Medium', 'High', 'VeryHigh'])
        else:
            # Use same bins from training data
            fare_bins = pd.cut(df['Fare'].fillna(df['Fare'].median()), 
                              bins=[0, 7.91, 14.45, 31.0, 600], 
                              labels=['Low', 'Medium', 'High', 'VeryHigh'])
        df['FareGroup'] = fare_bins.astype(str)
        
        # Cabin information
        df['HasCabin'] = df['Cabin'].notna().astype(int)
        df['CabinDeck'] = df['Cabin'].str[0].fillna('Unknown')
        
        # Ticket prefix (sometimes indicates group)
        df['TicketPrefix'] = df['Ticket'].str.extract('([A-Za-z]+)')[0].fillna('None')
        
        # Sex encoding
        df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
        
        # Embarked encoding
        df['Embarked'] = df['Embarked'].fillna('S')
        df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})
        
        # Pclass as categorical
        df['Pclass'] = df['Pclass'].astype(int)
        
        return df
    
    def prepare_features(self, df, is_train=True):
        """Prepare features for model training"""
        # Select features
        feature_cols = [
            'Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked',
            'FamilySize', 'IsAlone', 'HasCabin'
        ]
        
        # Add title as one-hot encoded
        title_dummies = pd.get_dummies(df['Title'], prefix='Title')
        age_group_dummies = pd.get_dummies(df['AgeGroup'], prefix='AgeGroup')
        fare_group_dummies = pd.get_dummies(df['FareGroup'], prefix='FareGroup')
        
        # Combine all features
        X = df[feature_cols].copy()
        X = pd.concat([X, title_dummies, age_group_dummies, fare_group_dummies], axis=1)
        
        # Store feature columns for test set
        if is_train:
            self.feature_columns = X.columns.tolist()
        else:
            # Ensure test set has same columns as training set
            for col in self.feature_columns:
                if col not in X.columns:
                    X[col] = 0
            X = X[self.feature_columns]
        
        # Handle missing values
        X['Age'] = X['Age'].fillna(X['Age'].median())
        X['Fare'] = X['Fare'].fillna(X['Fare'].median())
        
        return X
    
    def train_models(self, X_train, y_train):
        """Train multiple models"""
        print("\nTraining models...")
        
        # Random Forest
        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        rf.fit(X_train, y_train)
        self.models['RandomForest'] = rf
        print("✓ Random Forest trained")
        
        # Gradient Boosting
        gb = GradientBoostingClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            random_state=42
        )
        gb.fit(X_train, y_train)
        self.models['GradientBoosting'] = gb
        print("✓ Gradient Boosting trained")
        
        # Voting Classifier (ensemble)
        voting = VotingClassifier(
            estimators=[
                ('rf', rf),
                ('gb', gb)
            ],
            voting='soft'
        )
        voting.fit(X_train, y_train)
        self.models['Voting'] = voting
        print("✓ Voting Classifier trained")
        
        return self.models
    
    def evaluate_models(self, X_train, y_train):
        """Evaluate models using cross-validation"""
        print("\nEvaluating models with cross-validation...")
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        results = {}
        for name, model in self.models.items():
            scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
            results[name] = {
                'mean': scores.mean(),
                'std': scores.std(),
                'scores': scores
            }
            print(f"{name}: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
        
        # Select best model
        best_model_name = max(results, key=lambda x: results[x]['mean'])
        print(f"\nBest model: {best_model_name} with accuracy: {results[best_model_name]['mean']:.4f}")
        
        return results, best_model_name
    
    def predict(self, X_test, model_name='Voting'):
        """Make predictions using specified model"""
        model = self.models[model_name]
        predictions = model.predict(X_test)
        return predictions
    
    def create_submission(self, predictions, passenger_ids, filename='submission.csv'):
        """Create submission file in Kaggle format"""
        submission = pd.DataFrame({
            'PassengerId': passenger_ids,
            'Survived': predictions.astype(int)
        })
        submission.to_csv(filename, index=False)
        print(f"\nSubmission file created: {filename}")
        return submission

def main():
    """Main execution function"""
    print("=" * 60)
    print("Titanic - Machine Learning from Disaster")
    print("=" * 60)
    
    # Initialize pipeline
    pipeline = TitanicMLPipeline()
    
    # Load data
    train_df, test_df = pipeline.load_data()
    
    # Feature engineering
    print("\nEngineering features...")
    train_processed = pipeline.engineer_features(train_df, is_train=True)
    test_processed = pipeline.engineer_features(test_df, is_train=False)
    
    # Prepare features
    print("Preparing features...")
    X_train = pipeline.prepare_features(train_processed, is_train=True)
    X_test = pipeline.prepare_features(test_processed, is_train=False)
    y_train = train_df['Survived']
    
    print(f"\nTraining features shape: {X_train.shape}")
    print(f"Test features shape: {X_test.shape}")
    
    # Train models
    pipeline.train_models(X_train, y_train)
    
    # Evaluate models
    results, best_model = pipeline.evaluate_models(X_train, y_train)
    
    # Make predictions with best model
    print(f"\nMaking predictions with {best_model}...")
    predictions = pipeline.predict(X_test, model_name=best_model)
    
    # Create submission file
    submission = pipeline.create_submission(
        predictions, 
        test_df['PassengerId'], 
        filename='submission.csv'
    )
    
    # Display summary statistics
    print("\n" + "=" * 60)
    print("Summary Statistics:")
    print("=" * 60)
    print(f"Survival rate in predictions: {predictions.mean():.2%}")
    print(f"Total predictions: {len(predictions)}")
    print(f"Survived (1): {predictions.sum()}")
    print(f"Deceased (0): {(predictions == 0).sum()}")
    print("\nFirst 10 predictions:")
    print(submission.head(10))
    print("\n" + "=" * 60)
    print("Ready to submit to Kaggle!")
    print("=" * 60)

if __name__ == "__main__":
    main()

