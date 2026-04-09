import torch
import torch.nn as nn
import torch.optim as optim
from ray import tune, air
from ray.tune.schedulers import ASHAScheduler
from ray.tune.search.optuna import OptunaSearch

# ---------------------------
# 1. Definimos el modelo
# ---------------------------
class SimpleNet(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(10, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1)
        )

    def forward(self, x):
        return self.net(x)

# ---------------------------
# 2. Entrenamiento por trial
# ---------------------------
def train_model(config):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = SimpleNet(config["hidden_size"]).to(device)
    optimizer = getattr(optim, config["optimizer"])(
        model.parameters(), lr=config["lr"]
    )
    loss_fn = nn.MSELoss()

    # Datos sintéticos
    x = torch.randn(512, 10).to(device)
    y = torch.randn(512, 1).to(device)

    for epoch in range(30):
        optimizer.zero_grad()
        y_pred = model(x)
        loss = loss_fn(y_pred, y)
        loss.backward()
        optimizer.step()

        tune.report({ "loss": loss.item() })

# ---------------------------
# 3. Espacio de búsqueda
# ---------------------------
search_space = {
    "lr": tune.loguniform(1e-5, 1e-2),
    "hidden_size": tune.choice([32, 64, 128, 256, 512]),
    "optimizer": tune.choice(["Adam", "SGD", "RMSprop"]),
}

# ---------------------------
# 4. Scheduler y búsqueda
# ---------------------------
scheduler = ASHAScheduler(metric="loss", mode="min")
search_alg = OptunaSearch(metric="loss", mode="min")

# ---------------------------
# 5. Configuración de Ray Tune
# ---------------------------

tuner = tune.Tuner(
    tune.with_resources(train_model, {"gpu": 1}),
    tune_config=tune.TuneConfig(
        num_samples=1000,
        max_concurrent_trials=30
    ),
    run_config=air.RunConfig(
        name="gpu_tuning_experiment",
        storage_path="/home/ray_results",
    ),
    param_space=search_space,
)

# ---------------------------
# 6. Ejecutar
# ---------------------------
if __name__ == "__main__":
    results = tuner.fit()
    best_result = results.get_dataframe().sort_values("loss").iloc[0]
    best_result.to_csv("best_hyperparameters.csv")
