import torch
import torch.nn as nn
import numpy as np
import time

# Ensure train_cnn3d_model function is available in the global scope
# (It should have been defined in previous cells)

class CNN3DEnsemble(nn.Module):
    """
    A class to manage an ensemble of CNN3D models.
    Handles instantiation, training, and making ensemble predictions.
    """
    def __init__(self, model_class, n_models, device, model_params=None):
        super().__init__()
        self.n_models = n_models
        self.device = device
        self.model_class = model_class
        self.models = nn.ModuleList()
        self.histories = []
        self.weights = []

        print(f"Initializing CNN3D ensemble with {n_models} models...")
        for i in range(n_models):
            # Instantiate model_class using model_params if provided
            model = model_class(**(model_params if model_params is not None else {})).to(device)
            self.models.append(model)
            print(f"  Model {i+1}/{n_models} initialized.")

    def train_ensemble(self, train_loader, val_loader, config):
        """
        Trains each model in the ensemble using the provided loaders and config.
        Calculates and stores weights based on validation performance.
        """
        print(f"\nStarting CNN3D ensemble training for {self.n_models} models, each for {config.get('epochs', 'N/A')} epochs.")
        self.histories = []
        self.weights = []

        for i, model in enumerate(self.models):
            print(f"\n--- Training CNN3D Ensemble Member {i+1}/{self.n_models} ---")

            # Pass a copy of the config to avoid modification issues between models
            member_config = config.copy()
            member_config['model_params'] = config.get('model_params') # Ensure model_params is passed if exists

            # train_cnn3d_model should be defined globally or passed as an argument
            trained_model, history = train_cnn3d_model(model, train_loader, val_loader, member_config)
            self.histories.append(history)

            # Use the best validation correlation over epochs as the performance score for weighting
            best_val_corr = max(history['val_corr']) if history['val_corr'] else 0.0

            # Use a non-negative weight, setting negative correlations to zero
            perf_weight = max(best_val_corr, 0.0)
            self.weights.append(perf_weight)

        # Normalize weights so they sum to 1
        total_weight_sum = sum(self.weights)
        if total_weight_sum > 0:
            self.weights = [w / total_weight_sum for w in self.weights]
            print("Final normalized CNN3D ensemble weights (based on best validation correlation):", [f'{w:.4f}' for w in self.weights])
        else:
            # If all correlations were <= 0, assign equal weights
            self.weights = [1.0 / self.n_models] * self.n_models
            print("All CNN3D model correlations were non-positive. Assigning equal weights to ensemble members.")

        return self

    def predict(self, X_test, return_uncertainty=False):
        """
        Makes ensemble predictions on the test data.
        X_test: A numpy array or torch.Tensor of input features.
        return_uncertainty: If True, returns mean, std, and confidence intervals.
        """
        self.eval() # Set all models to evaluation mode
        predictions_per_model = []

        # Convert X_test to tensor and move to device once if it's numpy
        if isinstance(X_test, np.ndarray):
            X_test_tensor = torch.FloatTensor(X_test).to(self.device)
        else:
            X_test_tensor = X_test.to(self.device) # Assume it's already a tensor

        with torch.no_grad():
            for model in self.models:
                pred = model(X_test_tensor).cpu().numpy().flatten()
                predictions_per_model.append(pred)

        predictions_np = np.array(predictions_per_model) # Shape: (n_models, n_samples)

        # Calculate weighted mean prediction
        mean_prediction = np.average(predictions_np, axis=0, weights=self.weights)

        if not return_uncertainty:
            return mean_prediction
        else:
            std_dev = np.std(predictions_np, axis=0) # Standard deviation of member predictions
            # Simple percentile-based confidence interval
            lower_bound = np.percentile(predictions_np, 2.5, axis=0)
            upper_bound = np.percentile(predictions_np, 97.5, axis=0)

            return {
                'mean': mean_prediction,
                'std': std_dev,
                'lower_ci': lower_bound,
                'upper_ci': upper_bound,
                'ci_95': upper_bound - lower_bound, # The width of the CI
                'ensemble_members': predictions_np # All individual member predictions
            }

    def save_ensemble(self, path):
        """
        Saves the entire ensemble state to a file.
        """
        ensemble_state = {
            'n_models': self.n_models,
            'model_class': self.model_class,
            'model_states': [model.state_dict() for model in self.models],
            'model_params': self.models[0].__init__.__globals__['TRAINING_CONFIG_CNN3D']['model_params'] if self.models and 'TRAINING_CONFIG_CNN3D' in self.models[0].__init__.__globals__ else None, # Attempt to get model params from global config if available
            'histories': self.histories,
            'weights': self.weights,
            'device': str(self.device)
        }
        torch.save(ensemble_state, path)
        print(f"CNN3D ensemble saved to {path}")

    @classmethod
    def load_ensemble(cls, path, device):
        """
        Loads an ensemble state from a file.
        """
        checkpoint = torch.load(path, map_location=device)
        n_models = checkpoint['n_models']
        model_class = checkpoint['model_class']
        model_params = checkpoint.get('model_params') # Use .get for robustness

        ensemble = cls(model_class, n_models, device, model_params=model_params)
        for i, state_dict in enumerate(checkpoint['model_states']):
            ensemble.models[i].load_state_dict(state_dict)
        ensemble.histories = checkpoint['histories']
        ensemble.weights = checkpoint['weights']
        print(f"CNN3D ensemble loaded from {path} to {device}")
        return ensemble

print("CNN3DEnsemble class defined successfully!")