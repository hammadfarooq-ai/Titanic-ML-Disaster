"""
Titanic - Best ML Pipeline for Maximum Accuracy
Ultimate optimization with advanced techniques
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier, StackingClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

class BestTitanicPipeline:
    """Best optimized pipeline for maximum accuracy"""
    
    def __init__(self):
        self.models = {}
        self.feature_columns = None
        self.fare_bins = None
        self.age_bins = None
        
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
        title_mapping = {
            'Mr': 'Mr', 'Miss': 'Miss', 'Mrs': 'Mrs', 'Master': 'Master',
            'Dr': 'Rare', 'Rev': 'Rare', 'Col': 'Rare', 'Major': 'Rare',
            'Mlle': 'Miss', 'Ms': 'Miss', 'Mme': 'Mrs', 'Don': 'Rare',
            'Sir': 'Rare', 'Lady': 'Rare', 'Countess': 'Rare',
            'Jonkheer': 'Rare', 'Capt': 'Rare', 'Dona': 'Rare'
        }
        return title_mapping.get(title, 'Rare')
    
    def engineer_features(self, df, is_train=True):
        """Ultimate feature engineering"""
        df = df.copy()
        
        # Title extraction
        df['Title'] = df['Name'].apply(self.extract_title)
        
        # Family features
        df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
        df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
        df['SmallFamily'] = ((df['FamilySize'] >= 2) & (df['FamilySize'] <= 4)).astype(int)
        df['LargeFamily'] = (df['FamilySize'] > 4).astype(int)
        df['FamilySizeSquared'] = df['FamilySize'] ** 2
        
        # Advanced Age imputation
        df['Age'] = df['Age'].fillna(df.groupby(['Title', 'Pclass', 'Sex'])['Age'].transform('median'))
        df['Age'] = df['Age'].fillna(df.groupby(['Title', 'Pclass'])['Age'].transform('median'))
        df['Age'] = df['Age'].fillna(df.groupby('Title')['Age'].transform('median'))
        df['Age'] = df['Age'].fillna(df.groupby('Pclass')['Age'].transform('median'))
        df['Age'] = df['Age'].fillna(df['Age'].median())
        
        # Age features
        if is_train:
            self.age_bins = pd.qcut(df['Age'], q=6, labels=[0, 1, 2, 3, 4, 5], duplicates='drop')
            df['AgeGroup'] = self.age_bins.astype(int)
        else:
            df['AgeGroup'] = pd.cut(df['Age'], 
                                   bins=[-0.001, 12, 18, 25, 32, 45, 80],
                                   labels=[0, 1, 2, 3, 4, 5]).astype(int)
        
        df['IsChild'] = (df['Age'] < 16).astype(int)
        df['IsElderly'] = (df['Age'] > 60).astype(int)
        df['IsYoungAdult'] = ((df['Age'] >= 18) & (df['Age'] <= 25)).astype(int)
        df['Age*Class'] = df['Age'] * df['Pclass']
        df['Age*Sex'] = df['Age'] * df['Sex'].map({'male': 0, 'female': 1})
        df['Age*Fare'] = df['Age'] * df['Fare'].fillna(df['Fare'].median())
        
        # Advanced Fare imputation
        df['Fare'] = df['Fare'].fillna(df.groupby(['Pclass', 'Embarked', 'Title'])['Fare'].transform('median'))
        df['Fare'] = df['Fare'].fillna(df.groupby(['Pclass', 'Embarked'])['Fare'].transform('median'))
        df['Fare'] = df['Fare'].fillna(df.groupby('Pclass')['Fare'].transform('median'))
        df['Fare'] = df['Fare'].fillna(df['Fare'].median())
        
        # Fare features
        if is_train:
            self.fare_bins = pd.qcut(df['Fare'], q=6, labels=[0, 1, 2, 3, 4, 5], duplicates='drop')
            df['FareGroup'] = self.fare_bins.astype(int)
        else:
            df['FareGroup'] = pd.cut(df['Fare'], 
                                    bins=[-0.001, 7.225, 8.05, 15.5, 26.0, 52.0, 600],
                                    labels=[0, 1, 2, 3, 4, 5]).astype(int)
        
        df['FarePerPerson'] = df['Fare'] / df['FamilySize']
        df['FarePerPerson'] = df['FarePerPerson'].replace([np.inf, -np.inf], df['Fare'].median())
        df['Fare*Class'] = df['Fare'] * df['Pclass']
        df['FareSquared'] = df['Fare'] ** 2
        df['LogFare'] = np.log1p(df['Fare'])
        
        # Cabin features
        df['HasCabin'] = df['Cabin'].notna().astype(int)
        df['CabinDeck'] = df['Cabin'].str[0].fillna('Unknown')
        df['CabinNumber'] = df['Cabin'].str.extract(r'(\d+)')[0].astype(float)
        df['CabinNumber'] = df['CabinNumber'].fillna(df['CabinNumber'].median())
        df['NumCabins'] = df['Cabin'].str.count(' ') + 1
        df['NumCabins'] = df['NumCabins'].fillna(0)
        
        # Ticket features
        df['TicketPrefix'] = df['Ticket'].str.extract(r'([A-Za-z]+)')[0].fillna('None')
        df['TicketNumber'] = df['Ticket'].str.extract(r'(\d+)')[0].astype(float)
        df['TicketNumber'] = df['TicketNumber'].fillna(df['TicketNumber'].median())
        df['TicketLength'] = df['Ticket'].str.len()
        df['TicketIsNumeric'] = df['Ticket'].str.isnumeric().astype(int)
        
        # Name features
        df['NameLength'] = df['Name'].str.len()
        df['Surname'] = df['Name'].str.split(',').str[0]
        df['HasParenthesis'] = df['Name'].str.contains(r'\(').astype(int)
        
        # Sex encoding
        df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
        
        # Embarked encoding
        df['Embarked'] = df['Embarked'].fillna('S')
        df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})
        
        # Pclass features
        df['Pclass1'] = (df['Pclass'] == 1).astype(int)
        df['Pclass2'] = (df['Pclass'] == 2).astype(int)
        df['Pclass3'] = (df['Pclass'] == 3).astype(int)
        
        # Interaction features
        df['Pclass_Sex'] = df['Pclass'].astype(str) + '_' + df['Sex'].astype(str)
        df['Title_Pclass'] = df['Title'] + '_' + df['Pclass'].astype(str)
        df['Title_Sex'] = df['Title'] + '_' + df['Sex'].astype(str)
        df['AgeGroup_Pclass'] = df['AgeGroup'].astype(str) + '_' + df['Pclass'].astype(str)
        df['Embarked_Pclass'] = df['Embarked'].astype(str) + '_' + df['Pclass'].astype(str)
        df['Title_Embarked'] = df['Title'] + '_' + df['Embarked'].astype(str)
        
        return df
    
    def prepare_features(self, df, is_train=True):
        """Prepare features for modeling"""
        # Numerical features
        num_features = [
            'Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked',
            'FamilySize', 'IsAlone', 'SmallFamily', 'LargeFamily', 'FamilySizeSquared',
            'AgeGroup', 'IsChild', 'IsElderly', 'IsYoungAdult', 'Age*Class', 'Age*Sex', 'Age*Fare',
            'FareGroup', 'FarePerPerson', 'Fare*Class', 'FareSquared', 'LogFare',
            'HasCabin', 'CabinNumber', 'NumCabins',
            'TicketNumber', 'TicketLength', 'TicketIsNumeric',
            'NameLength', 'HasParenthesis',
            'Pclass1', 'Pclass2', 'Pclass3'
        ]
        
        X = df[num_features].copy()
        
        # Categorical features (one-hot encoding)
        cat_features = ['Title', 'CabinDeck', 'TicketPrefix']
        for feature in cat_features:
            dummies = pd.get_dummies(df[feature], prefix=feature)
            X = pd.concat([X, dummies], axis=1)
        
        # Interaction features (one-hot)
        interaction_features = ['Pclass_Sex', 'Title_Pclass', 'Title_Sex', 
                              'AgeGroup_Pclass', 'Embarked_Pclass', 'Title_Embarked']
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
        """Train best models with optimal hyperparameters"""
        print("\nTraining best models...")
        
        # Optimized Random Forest
        rf = RandomForestClassifier(
            n_estimators=1000,
            max_depth=20,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features='sqrt',
            bootstrap=True,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced_subsample'
        )
        rf.fit(X_train, y_train)
        self.models['RandomForest'] = rf
        print("✓ Random Forest (1000 trees, depth=20)")
        
        # Optimized Gradient Boosting
        gb = GradientBoostingClassifier(
            n_estimators=1000,
            max_depth=8,
            learning_rate=0.01,
            subsample=0.9,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=42
        )
        gb.fit(X_train, y_train)
        self.models['GradientBoosting'] = gb
        print("✓ Gradient Boosting (1000 trees, lr=0.01)")
        
        # Extra Trees
        et = ExtraTreesClassifier(
            n_estimators=1000,
            max_depth=20,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features='sqrt',
            bootstrap=True,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced_subsample'
        )
        et.fit(X_train, y_train)
        self.models['ExtraTrees'] = et
        print("✓ Extra Trees (1000 trees)")
        
        # Neural Network
        nn = MLPClassifier(
            hidden_layer_sizes=(200, 100, 50),
            activation='relu',
            solver='adam',
            alpha=0.001,
            learning_rate='adaptive',
            max_iter=1000,
            random_state=42,
            early_stopping=True
        )
        nn.fit(X_train, y_train)
        self.models['NeuralNetwork'] = nn
        print("✓ Neural Network")
        
        # Ensemble (Voting)
        voting = VotingClassifier(
            estimators=[
                ('rf', rf),
                ('gb', gb),
                ('et', et),
                ('nn', nn)
            ],
            voting='soft',
            weights=[1.2, 1.3, 1.1, 0.8]
        )
        voting.fit(X_train, y_train)
        self.models['Voting'] = voting
        print("✓ Voting Ensemble (4 models)")
        
        # Stacking Classifier
        base_models = [
            ('rf', rf),
            ('gb', gb),
            ('et', et)
        ]
        meta_model = LogisticRegression(random_state=42, max_iter=2000, C=0.1)
        stacking = StackingClassifier(
            estimators=base_models,
            final_estimator=meta_model,
            cv=5,
            n_jobs=1
        )
        stacking.fit(X_train, y_train)
        self.models['Stacking'] = stacking
        print("✓ Stacking Ensemble")
        
        return self.models
    
    def evaluate_models(self, X_train, y_train):
        """Evaluate all models"""
        print("\nCross-validation evaluation (10-fold)...")
        cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        
        results = {}
        for name, model in self.models.items():
            scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
            results[name] = {
                'mean': scores.mean(),
                'std': scores.std(),
                'min': scores.min(),
                'max': scores.max()
            }
            print(f"{name:20s}: {scores.mean():.4f} (+/- {scores.std() * 2:.4f}) "
                  f"[{scores.min():.4f}, {scores.max():.4f}]")
        
        best = max(results, key=lambda x: results[x]['mean'])
        print(f"\n🏆 Best model: {best}")
        print(f"   Mean CV Accuracy: {results[best]['mean']:.4f}")
        print(f"   Std Dev: {results[best]['std']:.4f}")
        print(f"   Range: [{results[best]['min']:.4f}, {results[best]['max']:.4f}]")
        
        return results, best
    
    def predict_ensemble(self, X_test, use_models=None, weights=None):
        """Make predictions using weighted ensemble"""
        if use_models is None:
            use_models = ['RandomForest', 'GradientBoosting', 'ExtraTrees', 'NeuralNetwork']
        if weights is None:
            weights = [1.2, 1.3, 1.1, 0.8]
        
        predictions = []
        for i, name in enumerate(use_models):
            if name in self.models:
                pred = self.models[name].predict_proba(X_test)[:, 1]
                predictions.append(pred * weights[i])
        
        # Weighted average probabilities
        total_weight = sum(weights[:len(predictions)])
        avg_proba = np.sum(predictions, axis=0) / total_weight
        final_predictions = (avg_proba >= 0.5).astype(int)
        
        return final_predictions
    
    def predict(self, X_test, model_name='Stacking'):
        """Make predictions using specified model"""
        if model_name == 'Ensemble':
            return self.predict_ensemble(X_test)
        else:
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
    print("Titanic - BEST ML Pipeline for Maximum Accuracy")
    print("=" * 70)
    
    pipeline = BestTitanicPipeline()
    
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
    
    # Try multiple prediction strategies
    print("\n" + "=" * 70)
    print("Generating predictions with different strategies...")
    print("=" * 70)
    
    # Strategy 1: Best single model
    pred1 = pipeline.predict(X_test, model_name=best_model)
    print(f"Strategy 1 - {best_model}: {pred1.sum()} survived")
    
    # Strategy 2: Stacking
    pred2 = pipeline.predict(X_test, model_name='Stacking')
    print(f"Strategy 2 - Stacking: {pred2.sum()} survived")
    
    # Strategy 3: Voting
    pred3 = pipeline.predict(X_test, model_name='Voting')
    print(f"Strategy 3 - Voting: {pred3.sum()} survived")
    
    # Strategy 4: Custom weighted ensemble
    pred4 = pipeline.predict_ensemble(X_test, 
                                     use_models=['RandomForest', 'GradientBoosting', 'ExtraTrees'],
                                     weights=[1.2, 1.3, 1.1])
    print(f"Strategy 4 - Weighted Ensemble: {pred4.sum()} survived")
    
    # Use best strategy (usually stacking or voting)
    final_predictions = pred2  # Stacking typically performs best
    
    # Create submission
    submission = pipeline.create_submission(
        final_predictions, 
        test_df['PassengerId'], 
        filename='submission.csv'
    )
    
    print("\n" + "=" * 70)
    print("Final Summary:")
    print("=" * 70)
    print(f"  Model used: Stacking Ensemble")
    print(f"  Best CV Accuracy: {results[best_model]['mean']:.4f} ({best_model})")
    print(f"  Survival rate: {final_predictions.mean():.2%}")
    print(f"  Survived: {final_predictions.sum()}, Deceased: {(final_predictions == 0).sum()}")
    print("\n  First 10 predictions:")
    print(submission.head(10).to_string(index=False))
    print("\n" + "=" * 70)
    print("🎯 Ready to submit to Kaggle!")
    print("=" * 70)

if __name__ == "__main__":
    main()

