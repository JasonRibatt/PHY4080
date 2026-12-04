# Three-Body Outcome Classification

Predicts whether a three-body system ends in Ejection, Survived or Collision, from its initial conditions and early trajectory.

## Files
- `data.py`: data loading, splits and feature sets
- `train.py`: trains logistic regression and MLP models
- `evaluate.py`: scores the test set and makes the results table and figures

## Run
Put the data files in `data/`, then:
```
pip install numpy pandas scikit-learn torch matplotlib joblib
python train.py
python evaluate.py
```

## Results
The best model (MLP, initial conditions + state at t=20) reaches 83.8% test accuracy against a chaos ceiling of 86.6–91.0%.
