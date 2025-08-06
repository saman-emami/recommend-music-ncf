import os
import pandas as pd
import numpy as np
from tqdm import tqdm
from urllib import request
from zipfile import ZipFile
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from .config import Config


class LastFmPreprocessor:
    def __init__(
        self,
        dataset_url: str = Config.DATASET_URL,
        dataset_folder: str = Config.DATASET_FOLDER,
        dataset_zip: str = Config.DATASET_ZIP,
    ):
        self._download_dataset(dataset_url, dataset_folder, dataset_zip)

        interactions_file_path = os.path.join(dataset_folder, "user_artists.dat")
        artists_file_path = os.path.join(dataset_folder, "artists.dat")

        self.interactions_df = self._load_interactions_df(interactions_file_path)
        self.artists_df = self._load_artists__df(artists_file_path)

        self.user_encoder = LabelEncoder()
        self.artist_encoder = LabelEncoder()

        self.user_encoder.fit(self.interactions_df["user_id"])
        self.num_users = len(self.user_encoder.classes_)

        self.artist_encoder.fit(self.artists_df["artist_id"])
        self.num_artists = len(self.artist_encoder.classes_)

        self.artist_offset = self.num_users

        self._preprocess_interactions_df()
        self._preprocess_artists_df()

        print(f"Users: {self.num_users}, Artists: {self.num_artists}")

    def _download_dataset(
        self, dataset_url: str, dataset_folder: str, dataset_zip: str
    ):
        if os.path.exists(dataset_folder):
            return

        print("Downloading dataset...")
        request.urlretrieve(dataset_url, dataset_zip)

        with ZipFile(dataset_zip, "r") as zip_ref:
            print("Extracting dataset...")
            zip_ref.extractall(dataset_folder)

    def _load_interactions_df(self, interactions_file_path: str):
        print("Loading User-Artist interactions...")
        interactions_df = pd.read_csv(
            interactions_file_path,
            sep="\t",
            header=0,
            names=["user_id", "artist_id", "weight"],
            dtype={"weight": "int", "user_id": "int", "artist_id": "int"},
        )

        # Use only positive interactions (weight > 0)
        interactions_df = interactions_df[interactions_df["weight"] > 0]

        return interactions_df

    def _load_artists__df(self, artists_file_path: str):
        print("Loading artists...")
        artists_df = pd.read_csv(
            artists_file_path,
            sep="\t",
            header=0,
            names=["artist_id", "artist_name", "url", "picture_url"],
            usecols=["artist_id", "artist_name"],
            dtype={"artist_id": "int", "artist_name": "str"},
        )

        return artists_df

    def _preprocess_interactions_df(self):
        self.interactions_df["user_enc"] = self.user_encoder.fit_transform(
            self.interactions_df["user_id"]
        )
        self.interactions_df["artist_enc"] = self.artist_encoder.transform(
            self.interactions_df["artist_id"]
        )
        # Offset artist encodings
        self.interactions_df["artist_enc"] = (
            self.interactions_df["artist_enc"] + self.artist_offset
        )

    def _preprocess_artists_df(self):
        self.artists_df["artist_enc"] = self.artist_encoder.transform(
            self.artists_df["artist_id"]
        )
        # Offset artist encodings
        self.artists_df["artist_enc"] = (
            self.artists_df["artist_enc"] + self.artist_offset
        )

    def get_artist_id_to_name(self):
        artist_enc_to_name = pd.Series(
            self.artists_df["artist_name"].values,
            index=self.artists_df["artist_id"].values,
        ).to_dict()

        return artist_enc_to_name

    def _generate_negative_pairs(self, negative_sampling_ratio: int):
        negative_pairs = []
        interactions_grouped = self.interactions_df.groupby("user_enc")[
            "artist_enc"
        ].apply(set)

        for user in tqdm(range(self.num_users), desc="Generating negative pairs"):
            interacted_artists = interactions_grouped.get(user, set())

            num_neg = min(
                negative_sampling_ratio * len(interacted_artists),
                self.num_artists - len(interacted_artists),
            )

            if num_neg < 1:
                continue

            all_artists = set(
                range(self.artist_offset, self.artist_offset + self.num_artists)
            )

            neg_artists = np.random.choice(
                list(all_artists - interacted_artists),
                num_neg,
                replace=False,
            )

            negative_pairs.extend([(user, neg_artist) for neg_artist in neg_artists])

        negative_pairs = np.array(negative_pairs)

        return negative_pairs

    def get_data_splits(
        self, negative_sampling_ratio: int = Config.negative_sampling_ratio
    ):
        negative_pairs = self._generate_negative_pairs(negative_sampling_ratio)

        positive_pairs = np.column_stack(
            (
                self.interactions_df["user_enc"].values.tolist(),
                self.interactions_df["artist_enc"].values.tolist(),
            )
        )

        all_pairs = np.vstack((positive_pairs, negative_pairs))
        labels = np.hstack(
            (np.ones(len(positive_pairs)), np.zeros(len(negative_pairs)))
        )

        train_pairs, temp_pairs, train_labels, temp_labels = train_test_split(
            all_pairs, labels, test_size=0.2, random_state=42
        )
        val_pairs, test_pairs, val_labels, test_labels = train_test_split(
            temp_pairs, temp_labels, test_size=0.5, random_state=42
        )

        return {
            "train": (train_pairs, train_labels),
            "validation": (val_pairs, val_labels),
            "test": (test_pairs, test_labels),
        }
