"""Use a trained model for one-shot recognition.

    model = SignLanguageModel("runs:/<run_id>/<artifact_path>")   # MLflow model URI
    model.add_new_sign("hello", "data/hello.npy")   # one example is enough
    model.add_new_sign("thanks", "data/thanks.npy")
    model.predict("data/query.npy")                 # -> ["hello"]

Inputs are preprocessed keypoint files of shape (60, 258) (output of preprocess.py).
For a video path, the old convention is kept: ".../signs/x.mp4" is mapped to
".../signs_same_length_keypoint/x.npy", which must already exist.
"""
import torch

from dataloader import load_keypoint
from metrics import get_prediction


class SignLanguageModel:
    def __init__(self, model_path, device=None, tracking_uri=None) -> None:
        import mlflow

        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        self.device = torch.device(
            device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        self.model = mlflow.pytorch.load_model(model_path, map_location=self.device)
        self.model.eval()
        self.encodings = {}  # {sign_name: embedding (D,)}

    def add_new_sign(self, sign_name, file_path):
        """Store one reference embedding for a sign. No retraining."""
        self.encodings[sign_name] = self.encode(file_path)

    def predict(self, file_path):
        """Return [name of the closest stored sign]."""
        encoded = self.encode(file_path).reshape(1, -1)  # (1, D)
        return get_prediction(self.encodings, encoded)

    def encode(self, file_path):
        file_loc = self.get_file_path(file_path)
        with torch.no_grad():
            keypoint = load_keypoint(file_loc)  # (60, 258)
            batch = keypoint.unsqueeze(0).to(self.device)  # (1, 60, 258)
            return self.model(batch)[0].cpu().numpy()  # (D,)

    @staticmethod
    def get_file_path(pth):
        pth = str(pth)
        if pth.endswith(".npy"):
            return pth
        return pth.replace("signs", "signs_same_length_keypoint").replace(".mp4", ".npy")
