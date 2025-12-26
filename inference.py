import pickle
import torch.nn as nn
import pandas as pd
import numpy as np
import torch


with open("models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
class NNmodel(nn.Module):
    def __init__(self, hidden_dim, droput_rate):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(9, hidden_dim),
            nn.ReLU(),
            nn.Dropout(droput_rate),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

model = NNmodel(hidden_dim=27, droput_rate=0.10078503524838187)
model.load_state_dict(
    torch.load("models/model_clean.pth", map_location=device)
)
model.to(device)
model.eval()



def infeer(x_input):
    numeric_cols = ["footfall","AQ","USS","CS","VOC","RP","IP","Temperature"]
    x_numeric = pd.DataFrame([{k: x_input[k] for k in numeric_cols}])
    x_scaled = scaler.transform(x_numeric)
    temp_col = np.array([[x_input["tempMode"]]], dtype=np.float32)
    x_final = np.concatenate([x_scaled, temp_col], axis=1)
    x_tensor = torch.tensor(x_final, dtype=torch.float32).to(device)

    with torch.no_grad():
        y_pred = model(x_tensor)
        label = (y_pred > 0.3).int().item()

    return label


