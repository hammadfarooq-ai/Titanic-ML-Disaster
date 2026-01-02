"""
Titanic - Advanced ML Pipeline
Enhanced version with more sophisticated feature engineering and models
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

class AdvancedTitanicPipeline:
    """Advanced ML pipeline with extensive feature engineering"""
    
    def __init__(self):
        self.models = {}
        self.feature_columns = None
        self.title_mapping = {}
        self.fare_bins = None
        
    def load_data(self, train_path='data/train.csv', test_path='data/test.csv'):
        """Load datasets"""
        print("Loading data...")
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        print(f"Training: {train_df.shape}, Test: {test_df.shape}")
        return train_df, test_df
    
    def extract_title(self, name):
        """Extract and normalize titles"""
        title = name.split(',')[1].split('.')[0].strip()
        
        # Normalize titles
        title_mapping = {
            'Mr': 'Mr',
            'Miss': 'Miss',
            'Mrs': 'Mrs',
            'Master': 'Master',
            'Dr': 'Rare',
            'Rev': 'Rare',
            'Col': 'Rare',
            'Major': 'Rare',
            'Mlle': 'Miss',
            'Ms': 'Miss',
            'Mme': 'Mrs',
            'Don': 'Rare',
            'Sir': 'Rare',
            'Lady': 'Rare',
            'Countess': 'Rare',
            'Jonkheer': 'Rare',
            'Capt': 'Rare',
            'Dona': 'Rare'
        }
        return title_mapping.get(title, 'Rare')
    
    def engineer_features(self, df, is_train=True):
        """Advanced feature engineering"""
        df = df.copy()
        
        # Title extraction
        df['Title'] = df['Name'].apply(self.extract_title)
        
        # Family features
        df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
        df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
        df['SmallFamily'] = ((df['FamilySize'] >= 2) & (df['FamilySize'] <= 4)).astype(int)
        df['LargeFamily'] = (df['FamilySize'] > 4).astype(int)
        
        # Age features
        df['Age'] = df['Age'].fillna(df.groupby(['Title', 'Pclass'])['Age'].transform('median'))
        df['Age'] = df['Age'].fillna(df['Age'].median())
        
        df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 12, 18, 35, 60, 100], 
                                labels=[0, 1, 2, 3, 4]).astype(int)
        df['IsChild'] = (df['Age'] < 16).astype(int)
        df['IsElderly'] = (df['Age'] > 60).astype(int)
        
        # Fare features
        df['Fare'] = df['Fare'].fillna(df.groupby('Pclass')['Fare'].transform('median'))
        df['Fare'] = df['Fare'].fillna(df['Fare'].median())
        
        if is_train:
            self.fare_bins = pd.qcut(df['Fare'], q=5, labels=[0, 1, 2, 3, 4], duplicates='drop')
            df['FareGroup'] = self.fare_bins.astype(int)
        else:
            # Use quantiles from training data
            df['FareGroup'] = pd.cut(df['Fare'], 
                                    bins=[-0.001, 7.854, 10.5, 21.679, 39.688, 600],
                                    labels=[0, 1, 2, 3, 4]).astype(int)
        
        df['FarePerPerson'] = df['Fare'] / df['FamilySize']
        df['FarePerPerson'] = df['FarePerPerson'].replace([np.inf, -np.inf], df['Fare'].median())
        
        # Cabin features
        df['HasCabin'] = df['Cabin'].notna().astype(int)
        df['CabinDeck'] = df['Cabin'].str[0].fillna('Unknown')
        df['CabinNumber'] = df['Cabin'].str.extract('(\d+)')[0].astype(float)
        df['CabinNumber'] = df['CabinNumber'].fillna(df['CabinNumber'].median())
        
        # Ticket features
        df['TicketPrefix'] = df['Ticket'].str.extract('([A-Za-z]+)')[0].fillna('None')
        df['TicketNumber'] = df['Ticket'].str.extract('(\d+)')[0].astype(float)
        df['TicketNumber'] = df['TicketNumber'].fillna(df['TicketNumber'].median())
        df['TicketLength'] = df['Ticket'].str.len()
        
        # Interaction features
        df['Pclass_Sex'] = df['Pclass'].astype(str) + '_' + df['Sex']
        df['Title_Pclass'] = df['Title'] + '_' + df['Pclass'].astype(str)
        df['Age_Pclass'] = df['AgeGroup'].astype(str) + '_' + df['Pclass'].astype(str)
        
        # Sex and Embarked encoding
        df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
        df['Embarked'] = df['Embarked'].fillna('S')
        df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})
        
        return df
    
    def prepare_features(self, df, is_train=True):
        """Prepare features for modeling"""
        # Numerical features
        num_features = [
            'Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked',
            'FamilySize', 'IsAlone', 'SmallFamily', 'LargeFamily',
            'AgeGroup', 'IsChild', 'IsElderly', 'FareGroup', 'FarePerPerson',
            'HasCabin', 'CabinNumber', 'TicketNumber', 'TicketLength'
        ]
        
        X = df[num_features].copy()
        
        # Categorical features (one-hot encoding)
        cat_features = ['Title', 'CabinDeck', 'TicketPrefix']
        for feature in cat_features:
            dummies = pd.get_dummies(df[feature], prefix=feature)
            X = pd.concat([X, dummies], axis=1)
        
        # Interaction features (one-hot)
        interaction_features = ['Pclass_Sex', 'Title_Pclass', 'Age_Pclass']
        for feature in interaction_features:
            dummies = pd.get_dummies(df[feature], prefix=feature)
            X = pd.concat([X, dummies], axis=1)
        
        # Store feature columns
        if is_train:
            self.feature_columns = X.columns.tolist()
        else:
            # Ensure same columns as training
            for col in self.feature_columns:
                if col not in X.columns:
                    X[col] = 0
            X = X[self.feature_columns]
        
        # Final missing value handling
        X = X.fillna(X.median())
        
        return X
    
    def train_models(self, X_train, y_train):
        """Train multiple advanced models"""
        print("\nTraining advanced models...")
        
        # Random Forest (tuned)
        rf = RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_split=4,
            min_samples_leaf=2,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1
        )
        rf.fit(X_train, y_train)
        self.models['RandomForest'] = rf
        print("✓ Random Forest")
        
        # Gradient Boosting (tuned)
        gb = GradientBoostingClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.03,
            subsample=0.8,
            random_state=42
        )
        gb.fit(X_train, y_train)
        self.models['GradientBoosting'] = gb
        print("✓ Gradient Boosting")
        
        # Extra Trees
        et = ExtraTreesClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=4,
            random_state=42,
            n_jobs=-1
        )
        et.fit(X_train, y_train)
        self.models['ExtraTrees'] = et
        print("✓ Extra Trees")
        
        # AdaBoost
        ada = AdaBoostClassifier(
            n_estimators=200,
            learning_rate=0.5,
            random_state=42
        )
        ada.fit(X_train, y_train)
        self.models['AdaBoost'] = ada
        print("✓ AdaBoost")
        
        # Ensemble (Voting)
        voting = VotingClassifier(
            estimators=[
                ('rf', rf),
                ('gb', gb),
                ('et', et)
            ],
            voting='soft'
        )
        voting.fit(X_train, y_train)
        self.models['Ensemble'] = voting
        print("✓ Ensemble (Voting)")
        
        return self.models
    
    def evaluate_models(self, X_train, y_train):
        """Evaluate all models"""
        print("\nCross-validation evaluation...")
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        results = {}
        for name, model in self.models.items():
            scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
            results[name] = {
                'mean': scores.mean(),
                'std': scores.std()
            }
            print(f"{name:20s}: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
        
        best = max(results, key=lambda x: results[x]['mean'])
        print(f"\nBest model: {best} ({results[best]['mean']:.4f})")
        return results, best
    
    def predict(self, X_test, model_name='Ensemble'):
        """Make predictions"""
        return self.models[model_name].predict(X_test)
    
    def create_submission(self, predictions, passenger_ids, filename='submission.csv'):
        """Create submission file"""
        submission = pd.DataFrame({
            'PassengerId': passenger_ids,
            'Survived': predictions.astype(int)
        })
        submission.to_csv(filename, index=False)
        print(f"\n✓ Submission saved: {filename}")
        return submission

def main():
    """Main execution"""
    print("=" * 70)
    print("Titanic - Advanced Machine Learning Pipeline")
    print("=" * 70)
    
    pipeline = AdvancedTitanicPipeline()
    
    # Load and process data
    train_df, test_df = pipeline.load_data()
    train_processed = pipeline.engineer_features(train_df, is_train=True)
    test_processed = pipeline.engineer_features(test_df, is_train=False)
    
    # Prepare features
    X_train = pipeline.prepare_features(train_processed, is_train=True)
    X_test = pipeline.prepare_features(test_processed, is_train=False)
    y_train = train_df['Survived']
    
    print(f"\nFeatures: {X_train.shape[1]} features, {X_train.shape[0]} samples")
    
    # Train and evaluate
    pipeline.train_models(X_train, y_train)
    results, best_model = pipeline.evaluate_models(X_train, y_train)
    
    # Predict and submit
    predictions = pipeline.predict(X_test, model_name=best_model)
    submission = pipeline.create_submission(
        predictions, 
        test_df['PassengerId'], 
        filename='submission.csv'
    )
    
    print("\n" + "=" * 70)
    print("Summary:")
    print(f"  Survival rate: {predictions.mean():.2%}")
    print(f"  Survived: {predictions.sum()}, Deceased: {(predictions == 0).sum()}")
    print("=" * 70)

if __name__ == "__main__":
    main()

