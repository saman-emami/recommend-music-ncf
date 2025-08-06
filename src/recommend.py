import torch
from torch import nn
from sklearn.preprocessing import LabelEncoder
from typing import List, Dict, Optional
import numpy as np
from .config import Config


def recommend_artists_for_users(
    user_ids: List[int],
    artist_ids: List[int],
    user_encoder: LabelEncoder,
    artist_encoder: LabelEncoder,
    model: nn.Module,
    top_k: int = 10,
    artist_id_to_name: Optional[Dict[int, str]] = None,
    device: torch.device = Config.device,
) -> Dict[int, Dict]:
    user_encodings = np.array(user_encoder.transform(user_ids))
    artist_encodings = np.array(artist_encoder.transform(artist_ids))

    model.eval()
    user_recommendations = {}
    with torch.no_grad():
        for user_encoding in user_encodings:
            user_tensor = torch.tensor(
                [user_encoding] * len(artist_encodings), dtype=torch.long
            ).to(device)

            artist_tensor = torch.tensor(artist_encodings, dtype=torch.long).to(device)

            scores = model(user_tensor, artist_tensor).cpu().numpy()
            top_indices = np.argsort(scores)[-top_k:][::-1]

            recommendations = []
            for index in top_indices:
                artist_id = artist_ids[index]
                if artist_id_to_name and artist_id in artist_id_to_name:
                    name = artist_id_to_name[artist_id]
                else:
                    name = f"Artist_{artist_id}"

                confidence = float(scores[index])

                recommendation = {
                    "name": name,
                    "artist_id": artist_id,
                    "confidence": confidence,
                }

                recommendations.append(recommendation)

            user_id = user_encoder.inverse_transform([user_encoding])[0]
            user_recommendations[user_id] = recommendations

    return user_recommendations
