import numpy as np
import matplotlib.pyplot as plt
 
class Perceptron:
    def __init__(self, learning_rate=0.1, n_iterations=10):
        self.lr = learning_rate
        self.n_iter = n_iterations
        self.weights = None
        self.bias = None
        self.errors = []
 
    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)  
        self.bias = 0
        self.errors = []
        for _ in range(self.n_iter):          
            error_count = 0
            for idx, x_i in enumerate(X):    
                linear_output = np.dot(x_i, self.weights) + self.bias
                y_predicted = self._unit_step_func(linear_output)
                # Regla Delta: W = W + lr*(T-Y)*X
                update = self.lr * (y[idx] - y_predicted)
                self.weights += update * x_i
                self.bias += update
                error_count += int(update != 0.0)
            self.errors.append(error_count)
 
    def predict(self, X):
        linear_output = np.dot(X, self.weights) + self.bias
        return self._unit_step_func(linear_output)
 
    def _unit_step_func(self, x):            
        return np.where(x >= 0, 1, 0)
 
#  Dataset: Compuerta AND 
X = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([0, 0, 0, 1])
 
# Entrenamiento 
p = Perceptron(learning_rate=0.1, n_iterations=20)
p.fit(X, y)
 
# Gráfica 1: Error por época 
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(p.errors)+1), p.errors, marker='o', color='red')
plt.xlabel('Épocas')
plt.ylabel('Número de errores')
plt.title('Error del Perceptrón durante el Entrenamiento')
plt.grid(True)
plt.savefig('perceptron_error_plot.png')
plt.close()
 
# Gráfica 2: Frontera de decisión 
plt.figure(figsize=(8, 6))
x_min, x_max = X[:,0].min()-0.5, X[:,0].max()+0.5
y_min, y_max = X[:,1].min()-0.5, X[:,1].max()+0.5
xx, yy = np.meshgrid(np.arange(x_min,x_max,0.02),
                     np.arange(y_min,y_max,0.02))
Z = p.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)
plt.contourf(xx, yy, Z, alpha=0.3, cmap='coolwarm')
plt.scatter(X[:,0], X[:,1], c=y, edgecolors='k', cmap='coolwarm', s=100)
plt.xlabel('Entrada X1')  ;  plt.ylabel('Entrada X2')
plt.title('Frontera de Decisión del Perceptrón')
plt.savefig('perceptron_decision_boundary.png')
plt.close()
 
#RESULTADOS
print(f'Pesos finales: {p.weights}')
print(f'Sesgo (bias) final: {p.bias}')