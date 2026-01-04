import pickle
import gzip
import numpy as np
import scipy.ndimage as scimg
import os, sys

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(DATA_DIR, 'mnist.pkl.gz')

def load_data(augment_data=False):
    """Return the MNIST data as a tuple containing the training data,
    the validation data, and the test data. Each being a tuple (x,y).
    x (image): 28*28=784 vector, y (label): digit
    """
    # 50000, 10000, 10000
    f = gzip.open(DATA_PATH, 'rb')
    training_data, validation_data, test_data = pickle.load(f, encoding='latin1')
    f.close()

    if augment_data:
        training_data = add_rotations(training_data)

    return (training_data, validation_data, test_data)

def load_data_wrapper():
    """Same as load_data, but the format of the data is modified"""
    
    # ``x`` is a 784-dimensional numpy.ndarray containing the input image.
    # ``validation_data`` and ``test_data``: ``y`` is the digit represented in the image.
    # ``training_data``: ``y`` is a 10-dimensional numpy.ndarray representing the unit vector.
   
    tr_d, va_d, te_d = load_data()

    training_inputs = np.asarray(tr_d[0]).T
    training_results = np.asarray([vectorized_result(y).squeeze() for y in tr_d[1]]).T
    training_data = (training_inputs, training_results)

    validation_inputs = np.asarray(va_d[0]).T
    validation_results = np.asarray(va_d[1])
    validation_data = (validation_inputs, validation_results)
    
    test_inputs = np.asarray(te_d[0]).T
    test_results = np.asarray(te_d[1])
    test_data = (test_inputs, test_results)

    return (training_data, validation_data, test_data)

def vectorized_result(j):
    """Return a 10-dimensional unit vector with a 1.0 in the jth
    position and zeroes elsewhere."""
    e = np.zeros((10, 1))
    e[j] = 1.0
    return e



# Data Augmentation

def rotate_images(images, angle_deg, width=None):
    """Input shape(K,N) with N=width*height"""
    K, N = images.shape
    if width:
        w, h = width, N//width
    else:
        n = np.sqrt(N)
        w, h = int(n), int(n)
    try:
        images = images.reshape(K,w,h)
        rotated = scimg.rotate(images, angle_deg, axes=(1, 2), reshape=False)
        return rotated.reshape(K,N)
    except: return

def add_rotations(data, angle_range=(-6.0,6.0), angle_step=1.0): # Angles in degrees
    """Input: list/tuple[shape(K,N),shape(K,D)] with N=width*height"""
    original_x, original_y = data[0], data[1]
    angle_min, angle_max = angle_range
    K, N = original_x.shape
    D = original_y.shape[1] if original_y.ndim>1 else 1
    original_y = original_y.reshape(K,D)

    # K -> Augmented_K = (num_rotations + 1) * K
    angles = np.arange(angle_min, angle_max+angle_step, angle_step)
    K_final = len(angles) * K
    final_x, final_y = np.zeros((K_final,N)), np.zeros((K_final,D))
    if 0.0 not in angles:
        final_x = np.append(final_x, original_x, axis=0)
        final_y = np.append(final_y, original_y, axis=0)

    for i, angle in enumerate(angles):
        rotated_x = rotate_images(images=original_x, angle_deg=angle)
        if rotated_x is None: return final_x[:i*K], final_y[:i*K]
        # Safety if not enough slots were allocated
        if (i+1)*K>final_x.shape[0]:
            try:
                final_x = np.append(final_x, rotated_x, axis=0)
                final_y = np.append(final_y, original_y, axis=0)
            finally: break
        # Allocate as usual
        final_x[i*K:(i+1)*K, :] = rotated_x
        final_y[i*K:(i+1)*K, :] = original_y

    return final_x, final_y







import matplotlib.pyplot as plt

def visualize_mnist_stats(training_data):
    images, labels = training_data
    
    # --- 1. Statistical Distribution ---
    unique, counts = np.unique(labels, return_counts=True)
    
    fig = plt.figure(figsize=(14, 6))
    
    # Plotting the bar chart
    ax1 = fig.add_subplot(1, 2, 1)
    colors = plt.cm.viridis(np.linspace(0, 1, 10))
    ax1.bar(unique, counts, color=colors, edgecolor='black', alpha=0.7)
    ax1.set_title("Label Distribution (Training Set)", fontsize=14)
    ax1.set_xlabel("Digit", fontsize=12)
    ax1.set_ylabel("Frequency", fontsize=12)
    ax1.set_xticks(range(10))
    for i, v in enumerate(counts):
        ax1.text(i, v + 50, str(v), ha='center', fontweight='bold')

    # --- 2. Example Grid ---
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.axis('off')
    
    # Create a 4x4 grid of random samples
    grid_size = 4
    indices = np.random.choice(len(images), grid_size**2, replace=False)
    
    for i, idx in enumerate(indices):
        inner_ax = fig.add_subplot(grid_size, grid_size * 2, (i // grid_size) * (grid_size * 2) + (i % grid_size) + (grid_size + 1))
        # Reshape 784 back to 28x28 for display
        img = images[idx].reshape(28, 28)
        inner_ax.imshow(img, cmap='gray_r') # gray_r makes it black ink on white paper
        inner_ax.set_title(f"Label: {labels[idx]}", fontsize=8)
        inner_ax.axis('off')

    plt.tight_layout()
    plt.show()

# --- Execution ---
if __name__ == "__main__":
    train, val, test = load_data()
    visualize_mnist_stats(train)