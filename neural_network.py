import numpy as np
from plot import DynamicPlotter


class NeuralNetwork:
    def __init__(self, layers, activator):
        assert len(layers)>=2
        self.structure = layers

        self.biases = [np.zeros((shape,1)) for shape in layers[1:]]
        self.weights = []
        for i, shape in enumerate(layers[1:]):
            prev_shape = layers[i]
            rows, columns = shape, prev_shape
            weight_matrix = np.zeros((rows,columns))
            self.weights.append(weight_matrix)

        # List of layers, each layer being a (M,K) matrix
        # K is the size of the last processed batch of inputs
        self.activations = [np.zeros((shape,1)) for shape in layers]
        self.z = [np.zeros((shape,1)) for shape in layers]

        self.activator = activator['function']
        self.activator_prime = activator['derivative']


    # --- Randomization ---

    def random_array_uniform(self, shape, range):
        minvalue, maxvalue = min(range), max(range)
        return np.random.uniform(low=minvalue, high=maxvalue, size=shape)
    
    def random_array_gaussian(self, shape, scale):
        # Gaussian = Normal with mean 0
        return np.random.normal(loc=0, scale=scale, size=shape)

    def randomize_parameters(self, weight_scale=1, bias_scale=1e-3):
        for i, (weight_matrix, bias_vector) in enumerate(zip(self.weights,self.biases)):
            self.biases[i] = self.random_array_gaussian(bias_vector.shape, bias_scale)
            input_neuron_count = self.weights[i].shape[1]
            scale = np.sqrt(2.0/input_neuron_count)
            self.weights[i] = self.random_array_gaussian(weight_matrix.shape, scale*weight_scale)

    # --- Formatting ---

    def format_vector_batches(self, v, N, allow_3d=True):
        """
        N: Dimension of the vector, K: Batch size
        v needs to be of shape (N,K)
        """
        v = np.asarray(v)
        v = np.squeeze(v) # Remove trailing dimension 1

        """ Supported inputs: (N,) (N,K) (K,N) (w,h,K) (K,w,h)
        and any number of 1s added to it """

        # If input is (N,), it becomes (N, 1)
        if v.ndim == 1:
            v = v.reshape(-1, 1)
        # If v is passed as (K,N), transpose it to (N,K)
        elif v.ndim == 2 and v.shape[0]!=N:
            v = v.T
        # If v is a 3D vector, check if it's list of matrices (width,height)
        elif allow_3d and v.ndim == 3:
            # Option 1: (Batch, w, h)
            width, height = v.shape[1], v.shape[2]
            if width*height==N: # (K,n,n)->(K,N)->(N,K)
                v = v.reshape(-1, N).T
            # Option 2: (w, h, Batch)
            else:
                width, height = v.shape[0], v.shape[1]
                if width*height==N: # (n,n,K)->(N,K)
                    v = v.reshape(N, -1)
        
        """Now v is (N,K) with K the batch size (>=1)"""
        if len(v.shape)==2 and v.shape[0]==N and v.shape[1]>=1:
            return v, v.shape
        else: return None, v.shape

    def format_input(self, x):
        """
        N: Number of input neurons, K: Batch size
        x needs to be of shape (N,K)
        """
        x, shape = self.format_vector_batches(x, self.structure[0], allow_3d=True)
        if x is None: print(f"WARNING: Bad x input dimension: {shape}")
        return x
    
    def format_label(self, y):
        """
        D: Number of output neurons, K: Batch size
        y needs to be of shape (D,K)
        """
        y, shape = self.format_vector_batches(y, self.structure[-1], allow_3d=False)
        if y is None: print(f"WARNING: Bad y label dimension: {shape}")
        return y


    # --- Main Action ---

    def forward(self, x, format_x=True):
        """
        N: Number of input neurons, K: Batch size
        x: Shape (N,K)
        """
        if format_x: x = self.format_input(x)
        if x is None: raise ValueError("Forward Stopped: Bad Input Shape")

        self.activations[0] = x
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            # a_in: (M,K) with M the number of neurons in the previous layer
            a_in = self.activations[i]
            # w:(M',M) @ a_in:(M,K) -> (M',K) with M' the number of neurons in the next layer
            z = w @ a_in + b
            self.z[i+1] = z
            a_out = self.activator(z)
            # a_out: (M',K)
            self.activations[i+1] = a_out
        
        return self.activations[-1] # (N_out,K) with N_out the number of output neurons


    def backpropagate(self, y, cost_derivative):
        y = self.format_label(y)
        if y is None: raise ValueError("Backpropagate Stopped: Bad Label Shape")
        # y: (D,K) with K batch size and D output dimension
        K = y.shape[1]

        # dC/dz_end = dC/da_end * da_end/dz_end = C_prime(a_end, y) * activator_prime(z_end)
        a_end, z_end = self.activations[-1], self.z[-1] # Matrices (D,K)
        dC_dzEnd = cost_derivative(a_end, y) * self.activator_prime(z_end)
        """
        dC/dz_prev(i) = da_prev(i)/dz_prev(i) * SUM_next_neurons( dC/da_prev(i) )
                      = activator_prime( z_prev(i) ) * SUM( dC/dz_next(j) * dz_next(j)/da_prev(i) )
                      = activator_prime( z_prev(i) ) * SUM( dC/dz_next(j) * weight_ji )
        => dC/dz_prev = activator_prime(z_prev) * ( weights.T @ dC_dZ )
        """
        dC_dz = dC_dzEnd
        weight_gradients, bias_gradients = [], []

        for i in range(len(self.weights)-1, -1, -1): # Loop backwards
            # Compute parameter gradients - dC/dWji = dC/dZj * dZj/dWji = dC/dZj * a_prev_i
            # dC_dz shape (M,K), matrix multiplication sums over K, dividing by K makes an average, result: shape (M,M_prev)
            dC_dw = (dC_dz @ self.activations[i].T)/K # Note: index i of weights is index i-1 of activations (by construction)
            dC_db = np.mean(dC_dz, axis=1, keepdims=True) # Shape (M,1)
            weight_gradients.append(dC_dw)
            bias_gradients.append(dC_db)

            # Don't compute dC_dZ of input layer
            if i==0: break

            # Propagate dC/dZ
            z_prev = self.z[i]
            prev_neuron_grad = self.activator_prime( z_prev )
            # weights(M_next,M_prev).T @ dC/dz(M_next,K) = (M_prev,K)
            propagation_grad = self.weights[i].T @ dC_dz
            dC_dz = prev_neuron_grad * propagation_grad

        return weight_gradients[::-1], bias_gradients[::-1]
    

    def feed_data(self, x, y, cost_derivative, rate=1e-3, L2=True, L2_rate=1e-5):
        x = self.format_input(x)
        
        self.forward(x, format_x=False)
        weight_grads, bias_grads = self.backpropagate(y, cost_derivative)

        decay = L2_rate/float(x.shape[1]) if L2 else 0

        for i in range(len(self.weights)):
            self.weights[i] = (1-decay)*self.weights[i] - rate*weight_grads[i]
            self.biases[i] = self.biases[i] - rate*bias_grads[i]

    def predict(self, x):
        y = self.forward(x)
        # forward outputs an array of unit vectors, convert them to integers
        digit = np.argmax(y, axis=0)
        return digit
            




#region activators

def sigmoid(z): return 1.0 / (1.0 + np.exp(-z))
def sigmoid_prime(z): return sigmoid(z) * (1-sigmoid(z))
SIGMOID = {'function':sigmoid, 'derivative':sigmoid_prime}

def ReLU(z): return np.maximum(0, z)
def ReLU_prime(z): return (z > 0).astype(float)
RELU = {'function':ReLU, 'derivative':ReLU_prime}

# region Costs

def MSE_function(y_eval, y_data): return (1/2) * ( (np.asarray(y_eval) - np.asarray(y_data))**2 )
def MSE_derivative(y_eval, y_data): return np.asarray(y_eval) - np.asarray(y_data)
MSE = {'function':MSE_function, 'derivative':MSE_derivative}








if __name__=='__main__':
    input_shape, output_shape = 784, 10
    structure = [input_shape, 100, output_shape]
    Model = NeuralNetwork(structure, activator=RELU)
    Model.randomize_parameters()



    # Data setup
    import time, sys, traceback
    import data

    train_set, val_set, test_set = data.load_data_wrapper()
    train_x, train_y = train_set
    data_size = train_x.shape[1]
    val_size = val_set[0].shape[1]

    """
    N: Number of input neurons (input vector dimension). K: Number of data points.
    x_shape: (N,K)
    y_shape for training: (10,K) unit vector data
    y_shape for validation and test: (K,) list of scalar data
    """

    print("training shape:", train_x.shape, train_y.shape)
    print("validation shape:", val_set[0].shape, val_set[1].shape)
    print("testing shape:", test_set[0].shape, test_set[1].shape)


    # Visualize data
    train_vis, val_vis, test_vis = data.load_data()
    data.visualize_mnist_stats(train_vis)
    del train_vis, test_vis
    import gc
    gc.collect()


    # Visualization setup
    plotter = DynamicPlotter(layout=(1, 2), figsize=(12, 5))
    plotter.activate_pause_onclick()
    # Cost and accuracy
    plotter.setup_axis(1, title="stats_ax", xlabel="Iteration", ylabel="Error", is_log=True)
    plotter.add_element("cost_curve", 1, kind='line', color='green', label="Cost")
    plotter.add_element("accuracy_curve", 1, kind='line', color='red', label="Accuracy")
    # Stat text
    plotter.add_text("stats_txt", 1, 0.05, 0.95, text="Stats", fontsize=12,
                    verticalalignment='top', bbox=dict(facecolor='white', alpha=0.5))
    # Validation visualization
    grid_w, grid_h = 4, 4
    num_samples = grid_w*grid_h
    plotter.add_image_grid("validation_samples", 0, grid_size=(grid_w, grid_h))
    def update_validation_grid(data_x, pred_y, data_y=None):
        labels = [f"{v}" for v in pred_y[:num_samples]]
        color_mask = data_y[:num_samples]==pred_y[:num_samples] if data_y is not None else None
        plotter.update_image_grid("validation_samples", images=data_x[:num_samples], titles=labels, color_mask=color_mask)

    update_validation_grid(data_x=val_vis[0], pred_y=val_vis[1])
    
    plotter.refresh()
    plotter.wait_for_user()
    

    # Training Parameters
    iteration = 0
    compute_cost = True
    cost_history = []
    accuracy_history = []

    cost_function = MSE
    rate = 1e-3
    batch_size = 64
    val_sample_size = 1000

    initial_accuracy = 0
    local_max_accuracy = 0
    accuracy_increases = 0
    convergence_iterations = 50

    print_frequency = 10000
    last_i = 0


    # Training Loop
    while True:
        try:
            iteration += 1

            # train_x (N,K) train_y (10,K) -> Randomize data size K
            indices = np.random.permutation(data_size)
            train_x, train_y = train_x[:, indices], train_y[:, indices]

            for i in range(0, data_size, batch_size):
                batch_x = train_x[:, i:i+batch_size]
                batch_y = train_y[:, i:i+batch_size]
                Model.feed_data(batch_x, batch_y, cost_derivative=cost_function['derivative'], rate=rate)

                if i>=last_i or data_size-i<=batch_size:
                    last_i += print_frequency
                    print("Training Example:", i)

            # Stats per epoch
            last_i = 0
            val_indices = np.random.permutation(val_size)
            val_x, val_y = val_set[0][:, val_indices], val_set[1][val_indices]
            pred_y = Model.predict(val_x)
            accuracy = np.mean(pred_y == val_y) * 100
            stat_text = f"Epoch: {iteration}\nAccuracy: {accuracy:.6f}"

            if compute_cost:
                current_cost = np.mean( cost_function['function'](val_y, pred_y) )
                cost_history.append(current_cost)
                plotter.update_element("cost_curve", range(iteration), cost_history, dynamic_lim=True)
                stat_text += f"\nCost: {current_cost:.6f}"

            accuracy_history.append(accuracy)
            plotter.update_element("accuracy_curve", range(iteration), accuracy_history, dynamic_lim=True)
            plotter.update_text("stats_txt", stat_text)

            # Visualization of sample predictions
            # val_vis[0] shape (K,N) and pred_y shape (K)
            update_validation_grid(data_x=val_vis[0][val_indices], data_y=val_vis[1][val_indices], pred_y=pred_y)


            plotter.refresh()


            # Not training
            if not plotter.is_open(): break

            # Explosion Prevention
            if iteration == 1: initial_accuracy = accuracy

            if accuracy < initial_accuracy and accuracy < local_max_accuracy:
                local_max_accuracy = accuracy
                accuracy_increases += 1
            if accuracy_increases >= 15:
                plotter.add_text("stats_txt", 1, 0.1, 0.5, text="EXPLOSION !", fontsize=50, color='red')
                plotter.keep_open()
                break

            # Convergence Detection
            if len(accuracy_history) > convergence_iterations:
                last_accuracies = np.array(accuracy_history[-convergence_iterations:])
                if abs(100.0-np.mean(last_accuracies)) < 1e-5:
                    plotter.add_text("stats_text", 1, 0.1, 0.5, text="DONE !", fontsize=60, color='green')
                    plotter.keep_open()
                    break

            time.sleep(0.1)

        except KeyboardInterrupt:
            print("Loop ended by user")
            break
        except Exception as e:
            traceback.print_exc(file=sys.stderr)
            break