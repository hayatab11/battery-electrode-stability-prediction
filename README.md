# battery-electrode-stability-prediction
Machine learning model to predict thermodynamic stability (stability_charge, eV/atom) of battery electrode materials
using data from the Materials Project API.

Download from Kaggle: https://www.kaggle.com/datasets/hasandafa1201/battery-dataset-from-mp-api

Once downloaded, place the CSV in the same folder as main.py. The dataset has around 6,683 battery
materials with electrochemical properties and composition data.

# To run
Install dependencies:
pip install -r requirements.txt

Then run:
python main.py

#Feature Sets
I tested four different ways of representing the materials:
FS1 — electrochemical features (voltage, capacity, energy density, etc.)
FS2— one-hot encoding of elements present in the formula
FS3 — elemental property statistics (mean, std, min, max of electronegativity, atomic radius, ionization energy, valence electrons, period, group)
FS4— FS1 + FS3 combined, which ended up performing the best

#Models
- Linear Regression (baseline)
- Random Forest (200 trees)
- Gradient Boosting (200 estimators, lr=0.05, max_depth=4)
All wrapped in sklearn Pipelines with StandardScaler to avoid data leakage.


#Output files
All figures/results are saved to figures/:
fig1— MAE and R² for every model/feature set combination
fig2— predicted vs actual plots
fig3 — top 20 features for the best model
fig4 — distribution of stability_charge
results_table.csv— full results

Also random seed is set to 42 so results should be reproducible. Best model was Random Forest on FS4
with MAE=0.0348 eV/atom and R²=0.64.
