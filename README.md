## Overview
This project builds a **Neural Collaborative Filtering (NCF)** recommendation system for musical artists using PyTorch.
The system trains on the **LastFM-2K** dataset to predict user preferences and suggest personalized artists.

The model treats user-artist interactions as implicit feedback. It adds negative sampling to balance the data. It also uses dropout and early stopping to avoid overfitting.

## Usage
1. **Train the Model**: Run the `train.ipynb` notebook. It will download the dataset, preprocess data, train the NCF model, and evaluate it.
2. **Generate Recommendations**: Use the `recommend_artists_for_users` function inside `recommend.py` to get suggestions for specific user IDs. The output will include artist names and confidence scores.

## Example output
```
Top 10 artists recommended for User 100:
(id: 2128) The Rascals: 0.9869
(id: 1966) Someone Still Loves You Boris Yeltsin: 0.9860
(id: 2055) Andrew Lloyd Webber: 0.9852
(id: 2091) 4minute: 0.9799
(id: 2130) Brandon Flowers: 0.9796
(id: 2820) Sakura: 0.9757
(id: 2278) Lake: 0.9729
(id: 2613) Mr Hudson & The Library: 0.9729
(id: 2500) Scooter: 0.9707
(id: 2108) OreSkaBand: 0.9700
```