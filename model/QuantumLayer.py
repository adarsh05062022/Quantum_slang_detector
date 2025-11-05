import torch
import torch.nn as nn
import pennylane as qml



class QuantumLayer(nn.Module):
    """Enhanced Quantum layer using PennyLane"""

    def __init__(self, n_qubits: int = 6, n_layers: int = 3):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        # Create quantum device
        self.dev = qml.device('default.qubit', wires=n_qubits)

        # Initialize quantum weights
        self.q_weights = nn.Parameter(
            torch.randn(n_layers, n_qubits, 3) * 0.1
        )

        # Classical preprocessing layer to reduce ensemble output to quantum input size
        # Input size is now 1536 (768 BERT + 768 RoBERTa)
        self.classical_layer = nn.Linear(1536, n_qubits)

        # Create quantum circuit
        self.quantum_circuit = qml.QNode(self._circuit, self.dev, interface='torch')

    def _circuit(self, inputs, weights):
        """Enhanced quantum circuit definition"""
        # Data encoding with RY rotations
        for i in range(self.n_qubits):
            qml.RY(inputs[i], wires=i)

        # Variational layers with more complex entanglement
        for layer in range(self.n_layers):
            # Create entangling gates in a circular pattern
            for i in range(self.n_qubits):
                qml.CNOT(wires=[i, (i + 1) % self.n_qubits])

            # Add additional entanglement for better expressivity
            if self.n_qubits >= 4:
                for i in range(0, self.n_qubits - 2, 2):
                    qml.CNOT(wires=[i, i + 2])

            # Parameterized gates
            for i in range(self.n_qubits):
                qml.Rot(*weights[layer, i], wires=i)

        # Final entangling layer
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])

        # Measurement - use both Z and X measurements for richer output
        measurements = []
        for i in range(self.n_qubits // 2):
            measurements.append(qml.expval(qml.PauliZ(wires=i)))
        for i in range(self.n_qubits // 2, self.n_qubits):
            measurements.append(qml.expval(qml.PauliX(wires=i)))

        return measurements

    def forward(self, x):
        # Reduce dimensionality from ensemble output (1536) to quantum input size
        x = self.classical_layer(x)
        x = torch.tanh(x)  # Normalize to [-1, 1] for quantum encoding

        # Apply quantum circuit
        batch_size = x.shape[0]
        quantum_outputs = []

        for i in range(batch_size):
            q_out = self.quantum_circuit(x[i], self.q_weights)
            quantum_outputs.append(torch.stack(q_out))

        quantum_outputs = torch.stack(quantum_outputs)

        # Ensure output is float32
        return quantum_outputs.to(torch.float32)
