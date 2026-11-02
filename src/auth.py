import numpy as np
from scipy.linalg import fractional_matrix_power

class KeystrokeEngine:
    def __init__(self, initial_training_data):
        print("[SYSTEM] Booting Adaptive Keystroke Engine...")
        self.training_data = np.array(initial_training_data, dtype=np.float64)
        self.phi = None
        self.threshold = None
        self.calibrate_model()

    def calibrate_model(self):
        """Calculates the Phi matrix and the Dynamic Threshold based on current data."""
        # 1. Calculate Covariance and Phi
        cov_matrix = np.cov(self.training_data, rowvar=False)
        self.phi = fractional_matrix_power(cov_matrix, -0.5)

        # 2. Calculate Dynamic Threshold (Leave-one-out method)
        internal_distances = []
        for i in range(len(self.training_data)):
            test_vec = self.training_data[i]
            rest = np.delete(self.training_data, i, axis=0)
            
            trans_test = np.matmul(test_vec, self.phi)
            trans_rest = np.matmul(rest, self.phi)
            
            dists = (np.abs(trans_rest - trans_test)).sum(axis=1)
            internal_distances.append(np.min(dists))

        # Set threshold to the max internal variance + 20% safety buffer
        self.threshold = np.max(internal_distances) * 1.2
        print(f"[CALIBRATION] Engine updated. Training size: {len(self.training_data)} | New Threshold: {self.threshold:.4f}")

    def authenticate(self, attempt_vector):
        """Tests a login attempt and triggers retraining if genuine."""
        attempt_vector = np.array(attempt_vector, dtype=np.float64)
        
        # Transform data spaces
        trans_train = np.matmul(self.training_data, self.phi)
        trans_attempt = np.matmul(attempt_vector, self.phi)
        
        # Calculate Manhattan distances
        distances = (np.abs(trans_train - trans_attempt)).sum(axis=1)
        min_distance = np.min(distances)
        
        # Decision Gate
        if min_distance < self.threshold:
            print(f"✅ [ACCESS GRANTED] Score: {min_distance:.4f} is under threshold {self.threshold:.4f}")
            self._train_as_you_go(attempt_vector)
            return True
        else:
            print(f"❌ [ACCESS DENIED] Score: {min_distance:.4f} exceeded threshold {self.threshold:.4f}")
            return False

    def _train_as_you_go(self, new_genuine_vector):
        """Silently appends the new genuine login to the training set and recalibrates."""
        # Add the new row to our matrix
        self.training_data = np.vstack([self.training_data, new_genuine_vector])
        
        # Optional: Prevent the matrix from growing infinitely (Keep the 50 most recent attempts)
        if len(self.training_data) > 50:
            self.training_data = self.training_data[-50:]
            
        print("[UPDATE] Adding new typing pattern to profile...")
        self.calibrate_model()

# ==========================================
# TESTING THE ADAPTIVE ENGINE
# ==========================================
if __name__ == "__main__":
    # Your original 30 attempts
    synthetic_training_data = [
        [112, 86, 91, 78], [108, 89, 94, 81], [115, 84, 88, 76], [110, 87, 92, 79],
        [118, 91, 96, 83], [105, 82, 89, 77], [113, 88, 93, 80], [109, 85, 90, 78],
        [116, 90, 95, 82], [111, 86, 91, 79], [107, 83, 89, 76], [114, 87, 92, 81],
        [119, 92, 97, 84], [106, 84, 88, 77], [112, 89, 94, 80], [110, 85, 91, 78],
        [117, 88, 95, 82], [108, 86, 90, 79], [115, 91, 96, 83], [111, 87, 93, 80],
        [109, 84, 89, 77], [113, 88, 92, 81], [116, 90, 97, 84], [105, 82, 87, 75],
        [114, 86, 91, 79], [110, 89, 94, 82], [118, 93, 98, 85], [107, 85, 90, 78],
        [112, 87, 93, 80], [115, 89, 95, 83]
    ]

    # Initialize the engine
    engine = KeystrokeEngine(synthetic_training_data)

    print("\n--- Test 1: Genuine User Login ---")
    genuine_attempt = [113, 88, 92, 80]
    engine.authenticate(genuine_attempt)
    # Notice that after this succeeds, the Training Size increases to 31, and the threshold shifts!

    print("\n--- Test 2: Imposter Login ---")
    imposter_attempt = [165, 132, 145, 119]
    engine.authenticate(imposter_attempt)
    # Fails. The system does NOT add this to the profile.

    print("\n--- Test 3: Genuine User Login Again (Slightly different) ---")
    genuine_attempt_2 = [111, 85, 90, 79]
    engine.authenticate(genuine_attempt_2)
    # Succeeds. Training Size increases to 32.
