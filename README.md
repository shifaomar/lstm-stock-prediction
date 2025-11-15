To setup on windows
- python3 -m venv .venv
- .venv/Scripts/activate
- pip install -r requirements.txt

To run on windows (make sure .venv is activated)
- python process.py
- python train.py
- python visualize.py







talking points:
- overal project idea
- overal lstm infrastructure and how it predicts
- preprocessing method, mention addition of new calculated features
- show/explain acf/pacf plots and how that leads to the feature choice
- show/explain pca_increase_decrease plot to show current features are not sufficient (if our model sucks)

todo:
- think of new scaling method. MinMaxScaler aint it chief
- graph showing trained model predictions
- more models in train.py so we have multiple models for presentation/report and we're balling
- other visualizations